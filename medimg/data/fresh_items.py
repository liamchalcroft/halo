"""Fresh eval items of the same kind as brain_v3b test, cut from public scans of patients brain_v3b never used.

    python3 -m medimg.data.fresh_items --out <dir> [--n 200] [--seed 0] [--cache <dir>]

Lesion slices come from SOOP (OpenNeuro ds004889, DWI TRACE and ADC) subjects outside brain_v3b, lesion-free ones from
those subjects and from IXI subjects the brain_v3b build never downloaded (``brain_download.is_ixi_kept`` false), T1 and
T2. Every brain_v3b patient (``brain_v3b_patients.txt``, all splits) is excluded, so ``eval_set.split_kind`` places the
set as external. Slices are chosen, cropped to 480 x 480 and boxed by ``lesion_slices.extract_volume``, as brain_v3b's
were; all are unstripped, with NEGATIVE_FRACTION lesion-free, as in brain_v3b's unstripped group. The output is an eval
set (``eval_set.json``, ``rows.jsonl``, ``images/``) for ``medimg.eval.eval_run --eval-set <dir>`` (no ``--final``),
plus ``manifest.jsonl`` (the full slice rows) and ``provenance.json``. Downloads go to --cache, about 2 MB per SOOP
subject and 6 MB per IXI volume; --n 200 fetched 186 MB in 137 s.
"""

import argparse
import hashlib
import json
import logging
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np

from medimg.data import brain_download, lesion_slices
from medimg.data.index import read_case
from medimg.data.slices import integer_labels, load_volume
from medimg.data.sources import ixi_cases, soop_cases
from medimg.eval import contract, eval_set

logger = logging.getLogger(__name__)

PATIENTS = Path(__file__).with_name("brain_v3b_patients.txt")
SOOP = "ds004889/"
MASKS = f"{SOOP}derivatives/lesion_masks/"
# brain_v3b's share of lesion-free slices per skull group (build_brain.NEGATIVE_FRACTION; build_brain needs modal).
NEGATIVE_FRACTION = 0.22
IXI_SEQUENCES = ("T1", "T2")
# One in this many eligible IXI subjects (by seeded hash) is taken, so different seeds draw different subjects from the
# streamed prefix of each tar.
IXI_TAKE_ONE_IN = 3


def rank(seed: int, name: str) -> str:
    return hashlib.sha256(f"fresh-{seed}:{name}".encode()).hexdigest()


def brain_v3b_patients() -> set[str]:
    return set(PATIENTS.read_text().split())


def soop_subjects(excluded: set[str], seed: int) -> list[str]:
    """SOOP subjects with a TRACE-space lesion mask and no brain_v3b slice, in seeded order."""
    keys = brain_download.list_openneuro(MASKS)
    subjects = {k.split("/")[3] for k in keys if k.endswith("_space-TRACE_desc-lesion_mask.nii.gz")}
    return sorted((s for s in subjects if f"soop/{s}" not in excluded), key=lambda s: rank(seed, s))


def fetch_soop_subject(cache: Path, subject: str, mask_keys: set[str]) -> bool:
    """Download one subject's lesion masks; when the main one is non-empty, its TRACE and ADC images and the union
    mask ``sources.soop_cases`` reads (as ``brain_download.union_soop_masks`` writes it). True if lesioned."""
    folder = f"derivatives/lesion_masks/{subject}/dwi/{subject}_space-TRACE_desc-lesion"
    main = f"{SOOP}{folder}_mask.nii.gz"
    brain_download.fetch_openneuro([main], cache / "soop", SOOP)
    if not np.asanyarray(nib.load(cache / "soop" / main.removeprefix(SOOP)).dataobj).any():
        return False
    extra = [f"{SOOP}{folder}{kind}_mask.nii.gz" for kind in ("Acute", "Chronic")]
    images = [f"{SOOP}{subject}/dwi/{subject}_rec-{rec}_dwi.nii.gz" for rec in ("TRACE", "ADC")]
    brain_download.fetch_openneuro([k for k in extra if k in mask_keys] + images, cache / "soop", SOOP)
    paths = [cache / "soop" / k.removeprefix(SOOP) for k in [main] + extra if k == main or k in mask_keys]
    parts = [load_volume(p) for p in paths]
    if any(p.shape != parts[0].shape for p in parts):
        raise ValueError(f"{subject}: SOOP lesion masks are on different grids")
    union = np.any(
        [integer_labels(np.asanyarray(m.dataobj), p) != 0 for m, p in zip(parts, paths, strict=True)], axis=0
    )
    nib.save(nib.Nifti1Image(union.astype(np.uint8), parts[0].affine), cache / "soop" / f"{folder}Union_mask.nii.gz")
    return True


def extract(cache: Path, cases: list, out: Path) -> list[dict]:
    rows = []
    for case in cases:
        rows += lesion_slices.extract_volume(cache, read_case(cache, case) | {"split": "fresh"}, out)
    return [row | {"skull_stripped": False} for row in rows]


def soop_rows(cache: Path, slices: Path, seed: int, excluded: set[str], positives: int) -> list[dict]:
    """Slices of fresh SOOP subjects, taken in seeded order until there are ``positives`` lesion slices. A lesion-free
    SOOP slice is kept only for a subject with a chronic-lesion mask, as in brain_v3b (``build_brain._trusted``)."""
    mask_keys = set(brain_download.list_openneuro(MASKS))
    rows: list[dict] = []
    for subject in soop_subjects(excluded, seed):
        if sum(bool(r["box_count"]) for r in rows) >= positives:
            break
        if not fetch_soop_subject(cache, subject, mask_keys):
            continue
        chronic = f"{MASKS}{subject}/dwi/{subject}_space-TRACE_desc-lesionChronic_mask.nii.gz" in mask_keys
        cases = [c for c in soop_cases(cache) if c.patient_id == subject]
        rows += [r for r in extract(cache, cases, slices) if r["box_count"] or chronic]
        logger.info("soop %s: %d slices so far", subject, len(rows))
    return rows


def fetch_ixi(cache: Path, sequence: str, seed: int, excluded: set[str], volumes: int) -> list[str]:
    """Stream IXI's ``sequence`` tar, writing the volumes of eligible subjects (never downloaded for brain_v3b, not in
    it, one in IXI_TAKE_ONE_IN by seeded hash) until ``volumes`` are on disk; return their subjects."""
    taken = []
    url = brain_download.IXI_URL.format(sequence=sequence)
    with urllib.request.urlopen(url, timeout=120) as response, tarfile.open(fileobj=response, mode="r|") as archive:
        for member in archive:
            subject = Path(member.name).name.split("-")[0]
            eligible = not brain_download.is_ixi_kept(subject) and f"ixi/{subject}" not in excluded
            if not member.isfile() or not eligible or int(rank(seed, subject), 16) % IXI_TAKE_ONE_IN:
                continue
            dest = cache / "ixi" / sequence / Path(member.name).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, dest.open("wb") as f:
                shutil.copyfileobj(src, f, length=1 << 22)
            taken.append(subject)
            if len(taken) == volumes:
                break
    return taken


def ixi_rows(cache: Path, slices: Path, seed: int, excluded: set[str], negatives: int) -> list[dict]:
    """Normal slices (NORMAL_SLICES per volume) of fresh IXI subjects, split between T1 and T2."""
    per_sequence = -(-negatives // (2 * lesion_slices.NORMAL_SLICES)) + 1
    subjects = {s for sequence in IXI_SEQUENCES for s in fetch_ixi(cache, sequence, seed, excluded, per_sequence)}
    return extract(cache, [c for c in ixi_cases(cache) if c.patient_id in subjects], slices)


def select(rows: list[dict], n: int, seed: int) -> list[dict]:
    """``n`` slices in seeded order: round(n * NEGATIVE_FRACTION) lesion-free, half from IXI where there are enough,
    the rest with lesions."""
    ordered = sorted(rows, key=lambda r: rank(seed, r["image"]))
    lesion = [r for r in ordered if r["box_count"]]
    ixi = [r for r in ordered if not r["box_count"] and r["dataset"] == "ixi"]
    soop = [r for r in ordered if not r["box_count"] and r["dataset"] != "ixi"]
    free = round(n * NEGATIVE_FRACTION)
    from_soop = min(len(soop), free - min(len(ixi), free // 2))
    chosen = lesion[: n - free] + soop[:from_soop] + ixi[: free - from_soop]
    if len(chosen) != n:
        raise ValueError(f"{len(chosen)} slices for --n {n}: {len(lesion)} lesion, {len(ixi) + len(soop)} lesion-free")
    return sorted(chosen, key=lambda r: r["image"])


def write_set(out: Path, slices: Path, manifest: list[dict], seed: int) -> dict:
    """The eval set in ``out`` (its rows as ``eval_set.build_brain_v3b`` writes them) and the slices' manifest."""
    for row in manifest:
        (out / "images" / row["image"]).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(slices / row["image"], out / "images" / row["image"])
    rows = [
        {"image": f"images/{r['image']}", "case": r["patient_id"], "sequence": r["sequence"], "gold": r["boxes"]}
        for r in manifest
    ]
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in manifest)
    (out / "manifest.jsonl").write_text(text)
    source = f"fresh items, seed {seed}: SOOP ds004889 and IXI patients outside brain_v3b, manifest sha256 "
    eval_set.write_rows(
        out, f"brain-fresh-s{seed}-n{len(rows)}", source + hashlib.sha256(text.encode()).hexdigest(), rows
    )
    meta, loaded = eval_set.load(out)
    kind, _ = eval_set.split_kind(contract.load(), loaded)
    if kind != "external":
        raise ValueError(f"the fresh set places as {kind}, not external")
    return meta


def build(out: Path, cache: Path, n: int, seed: int) -> dict:
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    slices = cache / "slices"
    excluded = brain_v3b_patients()
    free = round(n * NEGATIVE_FRACTION)
    rows = soop_rows(cache, slices, seed, excluded, n - free)
    soop_free = sum(not r["box_count"] for r in rows)
    rows += ixi_rows(cache, slices, seed, excluded, max(free // 2, free - soop_free))
    manifest = select(rows, n, seed)
    meta = write_set(out, slices, manifest, seed)
    provenance = {
        **meta,
        "seed": seed,
        "n": n,
        "generator": "medimg.data.fresh_items",
        "excluded_patients": len(excluded),
        "patients": {d: len({r["patient_id"] for r in manifest if r["dataset"] == d}) for d in ("soop", "ixi")},
        "slices": {
            "lesion": sum(bool(r["box_count"]) for r in manifest),
            "lesion_free_soop": sum(not r["box_count"] and r["dataset"] == "soop" for r in manifest),
            "normal_ixi": sum(r["dataset"] == "ixi" for r in manifest),
        },
        "boxes": sum(r["box_count"] for r in manifest),
        "sequences": {s: sum(r["sequence"] == s for r in manifest) for s in sorted({r["sequence"] for r in manifest})},
        "seconds": round(time.monotonic() - started, 1),
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")
    return provenance


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[fresh] %(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="a new directory for the eval set")
    parser.add_argument("--n", type=int, default=200, help="slices in the set")
    parser.add_argument("--seed", type=int, default=0, help="which subjects and slices are drawn")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "brainloc-fresh", help="raw downloads")
    args = parser.parse_args()
    logger.info("built: %s", json.dumps(build(args.out, args.cache, args.n, args.seed)))


if __name__ == "__main__":
    main()

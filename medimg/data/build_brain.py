"""Modal app that builds the brain lesion slice set and the NOVA eval manifest on the `halo-brain-data` volume.

From the repository root: `modal run medimg/data/build_brain.py --stage all` (or one of STAGES). Raw data
lands in /raw (HD-BET-stripped IXI in /raw/ixi_stripped, ReMIND converted from DICOM in /raw/remind), the
frozen splits and index in /brain, NOVA in /nova, and the slice set in /brain_v3b: a manifest balanced so that
skull presence is independent of lesion presence, every extracted row left out of it, both IXI variants, and each
IXI slice's HD-BET brain mask in its frame under /brain_v3b/brain_masks.
/brain, /brain_v2 and /brain_v3 hold earlier slice sets, which this code no longer writes.
"""

import json
import logging
import random
import shutil
import subprocess
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

import modal

logger = logging.getLogger(__name__)

MOUNT = Path("/data")
RAW = MOUNT / "raw"
OUT = MOUNT / "brain"
SLICES = MOUNT / "brain_v3b"
BRAIN_DATASETS = ("isles22", "msd_brain", "mslesseg", "ixi", "soop", "arc", "remind")
NORMAL_DATASETS = ("ixi",)
STRIPPED_DATASETS = ("isles22", "msd_brain", "mslesseg")
DOWNLOADS = ("isles22", "msd_brain", "mslesseg", "ixi", "soop", "arc", "nova")
STAGES = ("download", "prepare", "remind", "index", "strip", "slices", "brain_masks", "usage")
EXAMPLES = 12
# Share of negatives within each skull group (stripped, unstripped), and the most lesion images one dataset
# may contribute, as a share of all kept lesion images.
NEGATIVE_FRACTION = 0.22
DATASET_CAP = 0.35

app = modal.App("halo-brain-data")
volume = modal.Volume.from_name("halo-brain-data", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "nibabel==5.3.2",
        "numpy==2.2.6",
        "scipy==1.15.3",
        "pillow==11.3.0",
        "pyarrow==20.0.0",
        "huggingface_hub==0.30.2",
    )
    .add_local_dir(Path(__file__).resolve().parents[1], remote_path="/root/medimg", ignore=["**/__pycache__", "tests"])
)
with image.imports():
    import pyarrow as pa
    import pyarrow.parquet as pq

    from medimg.data import balance, brain_download, lesion_slices
    from medimg.data.index import freeze_splits, read_case
    from medimg.data.sources import SOURCES

strip_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("hd-bet==2.0.1", "nibabel==5.3.2")
    .run_commands("python -c 'from HD_BET.checkpoint_download import maybe_download_parameters as m; m()'")
    .add_local_dir(Path(__file__).resolve().parents[1], remote_path="/root/medimg", ignore=["**/__pycache__", "tests"])
)
with strip_image.imports():
    from medimg.data import skull_strip

remind_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("idc-index==0.13.5", "highdicom==0.29.0", "nibabel==5.3.2", "scipy==1.15.3")
    .add_local_dir(Path(__file__).resolve().parents[1], remote_path="/root/medimg", ignore=["**/__pycache__", "tests"])
)
with remind_image.imports():
    from idc_index import IDCClient

    from medimg.data import remind

worker = {"image": image, "volumes": {MOUNT: volume}, "cpu": 1.0, "memory": 4096}


@app.function(**worker, timeout=2 * 3600)
def download(dataset: str) -> str:
    match dataset:
        case "isles22":
            brain_download.download_isles22(RAW, Path("/tmp/isles22"))
            result = "isles22 extracted"
        case "mslesseg":
            brain_download.download_mslesseg(RAW, Path("/tmp/mslesseg"))
            result = "mslesseg extracted"
        case "msd_brain":
            result = f"msd_brain: {brain_download.download_msd_brain(RAW)} files"
        case "ixi":
            result = f"ixi: {[brain_download.download_ixi(RAW, s) for s in ('T1', 'T2')]} T1/T2 files"
        case "soop":
            result = f"soop: {brain_download.download_soop(RAW, Path('/tmp/soop'))} subjects with a lesion"
        case "arc":
            result = f"arc: {brain_download.download_arc(RAW)} masks"
        case "nova":
            result = f"nova: {brain_download.download_nova(MOUNT)}"
    volume.commit()
    return result


@app.function(**worker, timeout=1800, max_containers=40)
def split_msd(cases: list[str]) -> int:
    for case in cases:
        brain_download.split_msd_channels(RAW, case)
    volume.commit()
    return len(cases)


@app.function(**worker, timeout=3600)
def prepare() -> str:
    channels = RAW / "msd_brain" / "channels"
    cases = [p.name.removesuffix(".nii.gz") for p in sorted((RAW / "msd_brain" / "imagesTr").glob("BRATS_*.nii.gz"))]
    todo = [c for c in cases if len(list(channels.glob(f"{c}_*.nii.gz"))) != 4]
    done = sum(split_msd.map([todo[i : i + 10] for i in range(0, len(todo), 10)]))
    soop = brain_download.union_soop_masks(RAW)
    volume.commit()
    return f"msd_brain: {len(cases)} cases, split {done} now; soop union masks: {soop}"


@app.function(image=remind_image, volumes={MOUNT: volume}, cpu=2.0, memory=8192, timeout=3600, max_containers=12)
def convert_remind(pairs: list[dict]) -> tuple[list[dict], list[dict]]:
    client = IDCClient()
    converted, failures = [], []
    for pair in pairs:
        seg_dir, mr_dir = Path("/tmp/seg") / pair["seg_uid"], Path("/tmp/mr") / pair["mr_uid"]
        out = RAW / "remind" / pair["patient_id"] / pair["sequence"]
        try:
            client.download_from_selection(
                seriesInstanceUID=[pair["seg_uid"]], downloadDir=str(seg_dir), dirTemplate=None
            )
            client.download_from_selection(
                seriesInstanceUID=[pair["mr_uid"]], downloadDir=str(mr_dir), dirTemplate=None
            )
            name = pair["description"]
            converted.append(
                pair | remind.convert_pair(seg_dir, mr_dir, out / f"{name}.nii.gz", out / f"{name}_tumour.nii.gz")
            )
        except Exception as error:
            failures.append(pair | {"error": repr(error)})
        shutil.rmtree(seg_dir, ignore_errors=True)
        shutil.rmtree(mr_dir, ignore_errors=True)
    volume.commit()
    return converted, failures


@app.function(image=remind_image, volumes={MOUNT: volume}, cpu=2.0, memory=8192, timeout=3600)
def build_remind() -> dict:
    pairs = remind.remind_pairs(IDCClient())
    converted, failures = [], []
    for batch_converted, batch_failures in convert_remind.map([pairs[i : i + 10] for i in range(0, len(pairs), 10)]):
        converted += batch_converted
        failures += batch_failures
    volume.reload()
    _write_jsonl(RAW / "remind" / "conversions.jsonl", converted)
    _write_jsonl(RAW / "remind" / "conversion_failures.jsonl", failures)
    volume.commit()
    return {
        "pairs": len(pairs),
        "converted": dict(Counter(p["sequence"] for p in converted)),
        "patients": len({p["patient_id"] for p in converted}),
        "failures": [f"{f['patient_id']} {f['description']}: {f['error'][:160]}" for f in failures],
        "source_dois": sorted({p["source_doi"] for p in pairs}),
    }


@app.function(**worker, timeout=1800, max_containers=50)
def index_cases(dataset: str, case_ids: list[str]) -> tuple[list[dict], list[dict]]:
    cases = {c.case_id: c for c in SOURCES[dataset](RAW)}
    rows, failures = [], []
    for case_id in case_ids:
        try:
            rows.append(read_case(RAW, cases[case_id]))
        except Exception as error:
            failures.append({"dataset": dataset, "case_id": case_id, "error": repr(error)})
    return rows, failures


@app.function(**worker, timeout=3600)
def build_index() -> dict:
    jobs = []
    for dataset in BRAIN_DATASETS:
        ids = [c.case_id for c in SOURCES[dataset](RAW)]
        if not ids:
            raise FileNotFoundError(f"no {dataset} cases under {RAW}; run the download stage first")
        jobs += [(dataset, ids[i : i + 25]) for i in range(0, len(ids), 25)]
    rows, failures = [], []
    for batch_rows, batch_failures in index_cases.starmap(jobs):
        rows += batch_rows
        failures += batch_failures
    OUT.mkdir(parents=True, exist_ok=True)
    freeze_splits(rows, OUT / "splits.json")
    rows.sort(key=lambda r: (r["dataset"], r["case_id"]))
    _write_jsonl(OUT / "index.jsonl", rows)
    _write_jsonl(OUT / "index_failures.jsonl", failures)
    volume.commit()
    if failures:
        raise RuntimeError(f"{len(failures)} cases failed to read; see {OUT / 'index_failures.jsonl'}: {failures[:3]}")
    return _index_summary(rows)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def _index_summary(rows: list[dict]) -> dict:
    labelled = [r for r in rows if r["label_path"]]
    return {
        "volumes": dict(Counter(f"{r['dataset']}/{r['sequence']}" for r in rows)),
        "patients_by_split": dict(
            Counter(f"{d}/{s}" for d, s, _ in {(r["dataset"], r["split"], r["patient_id"]) for r in rows})
        ),
        "orientations": dict(Counter(f"{r['dataset']}/{r['orientation']}" for r in rows)),
        "label_affine_diff_over_1e-3": dict(
            Counter(r["dataset"] for r in labelled if r["label_affine_max_abs_diff"] > 1e-3)
        ),
        "qform_ne_sform": dict(Counter(r["dataset"] for r in rows if not r["qform_matches_sform"])),
    }


@app.function(image=strip_image, gpu="T4", volumes={MOUNT: volume}, cpu=4.0, memory=16384, timeout=3600)
def strip_ixi(sequence: str) -> dict:
    """HD-BET brain masks for every IXI volume of one sequence, applied on the original voxel grid."""
    source, masks = RAW / "ixi" / sequence, Path("/tmp/hdbet")
    subprocess.run(
        ["hd-bet", "-i", str(source), "-o", str(masks), "-device", "cuda", "--save_bet_mask", "--no_bet_image"],
        check=True,
    )
    out = RAW / "ixi_stripped" / sequence
    results = {}
    for path in sorted(source.glob("IXI*.nii.gz")):
        mask = masks / f"{path.name.removesuffix('.nii.gz')}_bet.nii.gz"
        results[path.name] = skull_strip.apply_brain_mask(path, mask, out / path.name)
        (out / "masks").mkdir(exist_ok=True)
        shutil.copy(mask, out / "masks" / mask.name)
    (out / "strip_report.json").write_text(json.dumps(results, indent=1) + "\n")
    volume.commit()
    return results


@app.function(**worker, timeout=1800, max_containers=80)
def extract(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    out, failures = [], []
    for row in rows:
        try:
            out += lesion_slices.extract_volume(RAW, row, SLICES / "slices")
        except Exception as error:
            failures.append({"dataset": row["dataset"], "case_id": row["case_id"], "error": repr(error)})
    volume.commit()
    return out, failures


@app.function(**worker, timeout=3600)
def build_slices() -> dict:
    with (OUT / "index.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    with (MOUNT / "nova" / "manifest.jsonl").open() as f:
        nova = [json.loads(line) for line in f]
    normals = [r for r in rows if r["dataset"] in NORMAL_DATASETS]
    stripped = [
        r | {"image_path": r["image_path"].replace("ixi/", "ixi_stripped/", 1), "case_id": f"{r['case_id']}_stripped"}
        for r in normals
    ]
    todo = [r for r in rows if r["label_path"]] + normals + stripped
    if SLICES.exists():
        shutil.rmtree(SLICES)
    SLICES.mkdir()
    volume.commit()
    extracted, failures = [], []
    for batch_rows, batch_failures in extract.map([todo[i : i + 8] for i in range(0, len(todo), 8)]):
        extracted += batch_rows
        failures += batch_failures
    volume.reload()
    for row in extracted:
        is_ixi = row["dataset"] in NORMAL_DATASETS
        row["skull_stripped"] = row["case_id"].endswith("_stripped") if is_ixi else row["dataset"] in STRIPPED_DATASETS
    extracted.sort(key=lambda r: r["image"])
    manifest = balance.balance([r for r in extracted if _trusted(r)], NEGATIVE_FRACTION, DATASET_CAP)
    kept = {r["image"] for r in manifest}
    _write_jsonl(SLICES / "manifest.jsonl", manifest)
    pq.write_table(pa.Table.from_pylist(manifest), SLICES / "manifest.parquet")
    _write_jsonl(SLICES / "excluded.jsonl", [r for r in extracted if r["image"] not in kept])
    for name, is_stripped in (("ixi_stripped", True), ("ixi_unstripped", False)):
        ixi = [r for r in extracted if r["dataset"] in NORMAL_DATASETS and r["skull_stripped"] == is_stripped]
        _write_jsonl(SLICES / f"{name}.jsonl", [r | {"in_manifest": r["image"] in kept} for r in ixi])
    _write_jsonl(SLICES / "slice_failures.jsonl", failures)
    stats = lesion_slices.summarise(manifest)
    stats["nova"] = lesion_slices.box_stats([r["boxes"] for r in nova])
    stats["skull_by_lesion"] = {
        split: dict(
            Counter(
                f"{'stripped' if r['skull_stripped'] else 'unstripped'}/{'lesion' if r['box_count'] else 'no_lesion'}"
                for r in manifest
                if split == "all" or r["split"] == split
            )
        )
        for split in ("all", "train", "dev", "test")
    }
    stats["share_by_dataset"] = {
        d: round(n / len(manifest), 4) for d, n in Counter(r["dataset"] for r in manifest).items()
    }
    stats["images_by_dataset_kind"] = dict(sorted(Counter(f"{r['dataset']}/{r['kind']}" for r in manifest).items()))
    stats["extracted_by_dataset_kind"] = dict(
        sorted(Counter(f"{r['dataset']}/{r['kind']}" for r in extracted).items())
    )
    stats["volumes_sliced"] = len(todo) - len(failures)
    stats["untrusted_negatives_left_out"] = dict(Counter(r["dataset"] for r in extracted if not _trusted(r)))
    (SLICES / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    examples = SLICES / "examples"
    examples.mkdir()
    for row in _pick_examples(manifest):
        lesion_slices.draw_example(SLICES / "slices", row, examples / Path(row["image"]).name)
    volume.commit()
    if failures:
        raise RuntimeError(f"{len(failures)} volumes failed; see {SLICES / 'slice_failures.jsonl'}: {failures[:3]}")
    return stats


@app.function(**worker, timeout=1800, max_containers=40)
def cut_brain_masks(rows: list[dict]) -> int:
    for row in rows:
        case = row["case_id"].removesuffix("_stripped")
        mask = RAW / "ixi_stripped" / row["sequence"] / "masks" / f"{case}_bet.nii.gz"
        lesion_slices.save_brain_mask(mask, row, SLICES / "brain_masks")
    volume.commit()
    return len(rows)


@app.function(**worker, timeout=3600)
def build_brain_masks() -> dict:
    """The HD-BET mask of every IXI slice, stripped or not, cut into the slice's frame: the brain an unstripped slice
    shows, which intensity alone cannot separate from orbits and scalp on inferior slices."""
    by_case = defaultdict(list)
    for name in ("ixi_stripped", "ixi_unstripped"):
        with (SLICES / f"{name}.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                by_case[row["case_id"]].append(row)
    written = sum(cut_brain_masks.map(list(by_case.values())))
    volume.reload()
    return {"cases": len(by_case), "masks": written}


def _trusted(row: dict) -> bool:
    """False for a lesion-free slice whose labels may miss lesions: any ReMIND one (the SEGs cover the tumour,
    not the FLAIR change around it) and a SOOP one from a subject without a chronic-lesion mask."""
    if row["box_count"] or row["dataset"] not in ("remind", "soop"):
        return True
    subject = row["patient_id"]
    chronic = (
        RAW
        / "soop"
        / "derivatives"
        / "lesion_masks"
        / subject
        / "dwi"
        / f"{subject}_space-TRACE_desc-lesionChronic_mask.nii.gz"
    )
    return row["dataset"] == "soop" and chronic.exists()


def _pick_examples(manifest: list[dict]) -> list[dict]:
    """One slice per (dataset, sequence, size bin or kind), shuffled per dataset and dealt round-robin."""
    first = {}
    for row in manifest:
        first.setdefault((row["dataset"], row["sequence"], row["size_bin"] or row["kind"]), row)
    by_dataset = defaultdict(list)
    for key, row in sorted(first.items()):
        by_dataset[key[0]].append(row)
    for rows in by_dataset.values():
        random.Random(0).shuffle(rows)
    dealt = [row for group in zip_longest(*by_dataset.values()) for row in group if row]
    return dealt[:EXAMPLES]


@app.function(**worker, timeout=900)
def usage() -> str:
    return subprocess.run(
        ["du", "-sh", *map(str, sorted(MOUNT.glob("*/*"))), str(MOUNT)], capture_output=True, text=True
    ).stdout


@app.local_entrypoint()
def main(stage: str = "all", downloads: str = ",".join(DOWNLOADS)) -> None:
    if stage not in (*STAGES, "all"):
        raise SystemExit(f"--stage must be one of {(*STAGES, 'all')}")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if stage in ("download", "all"):
        for result in download.map(downloads.split(","), return_exceptions=True):
            logger.info(result)
    if stage in ("prepare", "all"):
        logger.info(prepare.remote())
    if stage in ("remind", "all"):
        logger.info(json.dumps(build_remind.remote(), indent=1))
    if stage in ("index", "all"):
        logger.info(json.dumps(build_index.remote(), indent=1))
    if stage in ("strip", "all"):
        for sequence, results in zip(("T1", "T2"), strip_ixi.map(("T1", "T2")), strict=True):
            brain_ml = sorted(r["brain_ml"] for r in results.values())
            logger.info(
                "IXI %s: %d stripped, brain mL min %s median %s max %s, mask affine diff max %s",
                sequence,
                len(results),
                brain_ml[0],
                brain_ml[len(brain_ml) // 2],
                brain_ml[-1],
                max(r["mask_affine_max_abs_diff"] for r in results.values()),
            )
    if stage in ("slices", "all"):
        logger.info(json.dumps(build_slices.remote(), indent=1))
    if stage in ("brain_masks", "all"):
        logger.info(json.dumps(build_brain_masks.remote(), indent=1))
    if stage in ("usage", "all"):
        logger.info(usage.remote())

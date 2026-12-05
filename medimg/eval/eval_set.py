"""The localiser eval's input: a self-contained eval set (``eval_set.json``, ``rows.jsonl`` and the slices under
``images/``), built from a brain_v3b or NOVA manifest, read from a local directory or a public Hub dataset, and placed
against the frozen splits: brain_v3b dev (selection), brain_v3b test (sealed), external (NOVA, fresh items) or
synthetic (forged IXI-train slices, exploratory runs only). Standard library only.

    python3 -m medimg.eval.eval_set brain_v3b --manifest <manifest.jsonl> --slices <slices dir> --split dev \
        --images medimg/eval/splits/brain_v3b_dev300_images.txt --out <dir>
    python3 -m medimg.eval.eval_set nova --manifest <manifest.jsonl> --root <nova dir> --out <dir>
"""

import argparse
import base64
import csv
import hashlib
import json
import logging
import pathlib
import random
import shutil
from collections import defaultdict
from typing import Any

from medimg.eval import contract

logger = logging.getLogger(__name__)

ROWS = "rows.jsonl"
META = "eval_set.json"
# The prompt of the localiser's training rows, and NOVA's, whose sequence is only in a caption the eval never shows.
NOVA_PROMPT = "A brain MRI slice. Find every focal lesion and give its bounding box."
SPLIT_KINDS = ("dev", "test", "external", "synthetic")
# The row field that marks a forged slice (its program and render provenance).
FORGERY_FIELD = "forgery"
NOVA_REPO = "c-i-ber/Nova"
# The NOVA release behind every reported NOVA number, and the sha256 of the rows it builds.
NOVA_REVISION = "ff1a4ae40cc4352011f1d3e0fd293c26a93c418b"
NOVA_ROWS_SHA256 = "bfd60ca0be787e5bb1a00de94cea18b38736d3e36ceccee8e2179f655b213460"


def brain_prompt(sequence: str) -> str:
    return f"A {sequence} brain MRI slice. Find every focal lesion and give its bounding box."


def prompt(row: dict[str, Any]) -> str:
    return brain_prompt(row["sequence"]) if row["sequence"] else NOVA_PROMPT


def write_rows(out: pathlib.Path, name: str, source: str, rows: list[dict[str, Any]]) -> None:
    """The set's rows and its metadata (with the rows' sha256) into ``out``, which already holds its images."""
    text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    (out / ROWS).write_text(text)
    meta = {
        "name": name,
        "source": source,
        "rows": len(rows),
        "cases": len({row["case"] for row in rows}),
        "rows_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    (out / META).write_text(json.dumps(meta, indent=1) + "\n")


def _write(out: pathlib.Path, name: str, source: str, rows: list[dict[str, Any]], images: dict[str, pathlib.Path]):
    out.mkdir(parents=True, exist_ok=False)
    for relative, path in images.items():
        (out / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out / relative)
    write_rows(out, name, source, rows)


def build_brain_v3b(
    manifest: pathlib.Path, slices: pathlib.Path, split: str, image_list: str | None, out: pathlib.Path
):
    """Rows of brain_v3b's ``split``, only the images ``image_list`` names (a committed split file) where given."""
    wanted = set(contract.read_ids(image_list)) if image_list else None
    entries = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    entries = [e for e in entries if e["split"] == split and (wanted is None or e["image"] in wanted)]
    if wanted is not None and len(entries) != len(wanted):
        raise SystemExit(f"{manifest} holds {len(entries)} of the {len(wanted)} images {image_list} names")
    entries.sort(key=lambda e: e["image"])
    rows = [
        {"image": f"images/{e['image']}", "case": e["patient_id"], "sequence": e["sequence"], "gold": e["boxes"]}
        for e in entries
    ]
    name = f"brain_v3b-{split}" + (f"-{len(rows)}" if wanted is not None else "")
    _write(
        out,
        name,
        f"brain_v3b manifest sha256 {contract.sha256(manifest)}",
        rows,
        {f"images/{e['image']}": slices / e["image"] for e in entries},
    )


def _nova_rows(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"image": f"images/{e['image']}", "case": e["case_id"], "sequence": None, "gold": e["boxes"]}
        for e in sorted(entries, key=lambda e: e["image"])
    ]


def build_nova(manifest: pathlib.Path, root: pathlib.Path, out: pathlib.Path):
    entries = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    _write(
        out,
        "nova",
        f"nova manifest sha256 {contract.sha256(manifest)}",
        _nova_rows(entries),
        {f"images/{e['image']}": root / e["image"] for e in entries},
    )


def nova_hub_entries(release: pathlib.Path) -> list[dict[str, Any]]:
    """One manifest entry per slice of a NOVA release directory (its images/ and bboxes_gold.csv), as
    medimg.data.brain_download lays the release out under nova/hf."""
    boxes = defaultdict(list)
    with (release / "bboxes_gold.csv").open() as f:
        for r in csv.DictReader(f):
            boxes[r["filename"]].append([float(r[k]) for k in ("x", "y", "width", "height")])
    return [
        {"image": f"hf/images/{path.name}", "case_id": path.stem.split("_")[0], "boxes": boxes.get(path.name, [])}
        for path in sorted((release / "images").glob("case*.png"))
    ]


def build_nova_hub(out: pathlib.Path) -> None:
    """NOVA's eval set from its pinned Hub release, downloaded without a token; raises unless its rows are the ones
    every reported NOVA number was measured on."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415  in the training image only

    release = pathlib.Path(
        snapshot_download(
            NOVA_REPO,
            repo_type="dataset",
            revision=NOVA_REVISION,
            token=False,
            allow_patterns=["bboxes_gold.csv", "images/case*.png"],
        )
    )
    entries = nova_hub_entries(release)
    _write(
        out,
        "nova",
        f"{NOVA_REPO}@{NOVA_REVISION}",
        _nova_rows(entries),
        {f"images/{e['image']}": release / "images" / pathlib.Path(e["image"]).name for e in entries},
    )
    built = json.loads((out / META).read_text())["rows_sha256"]
    if built != NOVA_ROWS_SHA256:
        raise SystemExit(f"{out / ROWS} has sha256 {built}, not the reported NOVA set's {NOVA_ROWS_SHA256}")


def image_data_uri(path: str) -> str:
    """The slice at ``path`` as the PNG data URI an episode shows: its file's bytes, unchanged."""
    return "data:image/png;base64," + base64.b64encode(pathlib.Path(path).read_bytes()).decode("ascii")


def resolve(reference: str) -> pathlib.Path:
    """A local eval-set directory, or a Hub dataset id downloaded without a token (``repo@revision`` pins one)."""
    path = pathlib.Path(reference)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download  # noqa: PLC0415  in the training image only

    repo, _, revision = reference.partition("@")
    return pathlib.Path(snapshot_download(repo, repo_type="dataset", revision=revision or None, token=False))


def load(directory: pathlib.Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The set's metadata (its rows' sha256 checked) and its rows, each with its prompt and image path resolved."""
    meta = json.loads((directory / META).read_text())
    text = (directory / ROWS).read_text()
    if hashlib.sha256(text.encode()).hexdigest() != meta["rows_sha256"]:
        raise SystemExit(f"{directory / ROWS} does not match the sha256 its {META} records")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    for row in rows:
        row["prompt"] = prompt(row)
        row["path"] = str(directory / row["image"])
    return meta, rows


def split_kind(terms: dict[str, Any], rows: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """Where ``rows`` stand against the frozen splits, and how the set differs from the contract: a dev set from the
    frozen dev images, a synthetic set always (so it runs only as exploratory). Raises on a set that mixes brain_v3b
    test patients with others, forged slices with real ones, or forged slices of a dev or test patient."""
    splits = terms["splits"]
    cases = {row["case"] for row in rows}
    forged = sum(FORGERY_FIELD in row for row in rows)
    if forged:
        if forged != len(rows):
            raise SystemExit(f"the eval set mixes {forged} forged slices with {len(rows) - forged} real ones")
        held = cases & set(contract.read_ids(splits["test_patients"]) + contract.read_ids(splits["dev_patients"]))
        if held:
            raise SystemExit(f"forged slices of brain_v3b dev or test patients: {sorted(held)}")
        return "synthetic", ["eval set: synthetic (forged IXI-train slices), exploratory only"]
    test = cases & set(contract.read_ids(splits["test_patients"]))
    if test:
        if test != cases:
            raise SystemExit(f"the eval set mixes {len(test)} brain_v3b test patients with {len(cases - test)} others")
        return "test", []
    if cases <= set(contract.read_ids(splits["dev_patients"])):
        images = sorted(row["image"].removeprefix("images/") for row in rows)
        frozen = contract.read_ids(splits["dev_images"])
        return "dev", [] if images == frozen else [f"dev images: {len(images)} differ from {splits['dev_images']}"]
    return "external", []


def subset(rows: list[dict[str, Any]], limit: int, seed: int = 0) -> list[dict[str, Any]]:
    """The first ``limit`` rows (0: all) of a seeded shuffle of ``rows`` in image order, for an exploratory run."""
    rows = sorted(rows, key=lambda row: row["image"])
    if limit and limit < len(rows):
        rows = sorted(random.Random(seed).sample(rows, limit), key=lambda row: row["image"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sources = parser.add_subparsers(dest="source", required=True)
    brain = sources.add_parser("brain_v3b")
    brain.add_argument("--manifest", type=pathlib.Path, required=True)
    brain.add_argument("--slices", type=pathlib.Path, required=True, help="the directory manifest images are under")
    brain.add_argument("--split", choices=("dev", "test"), required=True)
    brain.add_argument("--images", help="a committed list of the split's images to keep (default: all)")
    brain.add_argument("--out", type=pathlib.Path, required=True)
    nova = sources.add_parser("nova")
    nova.add_argument("--manifest", type=pathlib.Path, required=True)
    nova.add_argument("--root", type=pathlib.Path, required=True)
    nova.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    if args.source == "brain_v3b":
        build_brain_v3b(args.manifest, args.slices, args.split, args.images, args.out)
    else:
        build_nova(args.manifest, args.root, args.out)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("%s", (args.out / META).read_text())


if __name__ == "__main__":
    main()

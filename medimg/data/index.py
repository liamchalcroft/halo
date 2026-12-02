"""Build the case index: one JSON row per scan with its header geometry, labels and patient-level split."""

import argparse
import hashlib
import json
import logging
import math
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np

from medimg.data.slices import integer_labels, load_volume
from medimg.data.sources import SOURCES, Case

logger = logging.getLogger(__name__)

TEST_FRACTION = 0.2
DEV_FRACTION = 0.1
AFFINE_ATOL_MM = 1e-3


def _finite_or_none(value: float) -> float | None:
    return None if math.isnan(value) else float(value)


def read_case(root: Path, case: Case) -> dict:
    """Read one case's header and full voxel data (a truncated file raises here) into an index row."""
    image = load_volume(root / case.image)
    header = image.header
    voxels = np.asanyarray(image.dataobj)
    row = {
        "dataset": case.dataset,
        "case_id": case.case_id,
        "patient_id": case.patient_id,
        "modality": case.modality,
        "sequence": case.sequence,
        "source_split": case.source_split,
        "licence": case.licence,
        "image_path": str(case.image),
        "label_path": str(case.label) if case.label else None,
        "shape": list(image.shape),
        "voxel_spacing_mm": np.linalg.norm(image.affine[:3, :3], axis=0).round(6).tolist(),
        "pixdim": [float(z) for z in header.get_zooms()],
        "affine": image.affine.round(6).tolist(),
        "orientation": "".join(nib.aff2axcodes(image.affine)),
        "qform_code": int(header["qform_code"]),
        "sform_code": int(header["sform_code"]),
        "qform_matches_sform": bool(np.allclose(header.get_qform(), header.get_sform(), atol=AFFINE_ATOL_MM)),
        "scl_slope": _finite_or_none(header["scl_slope"]),
        "scl_inter": _finite_or_none(header["scl_inter"]),
        "dtype": str(header.get_data_dtype()),
        "intensity_range": [float(voxels.min()), float(voxels.max())],
        "label_names": {str(value): name for value, name in case.label_names.items()},
        "label_affine_max_abs_diff": None,
        "label_voxels": {},
    }
    if case.label is None:
        return row
    label = load_volume(root / case.label)
    if label.shape != image.shape:
        raise ValueError(f"{case.case_id}: label shape {label.shape} differs from image shape {image.shape}")
    integral = integer_labels(np.asanyarray(label.dataobj), case.label)
    counts = np.bincount(integral.ravel())
    unknown = set(np.flatnonzero(counts[1:]) + 1) - set(case.label_names)
    if unknown:
        raise ValueError(f"{case.case_id}: label values {sorted(unknown)} are not in the {case.dataset} label map")
    row["label_affine_max_abs_diff"] = float(np.abs(label.affine - image.affine).max())
    row["label_voxels"] = {
        case.label_names[value]: int(counts[value])
        for value in sorted(case.label_names)
        if value < len(counts) and counts[value]
    }
    return row


def assign_splits(rows: list[dict]) -> None:
    """Set `split` and `split_stratum` on every row so that each patient lands in exactly one split.

    Patients are stratified by dataset and the set of modalities they were scanned with, ranked by a hash
    of their id, and the first 20% (rounded) of each stratum go to test, the next 10% to dev. The split is
    recomputed from the rows given, so adding cases can move a patient: freeze it before training on it.
    """
    modalities = defaultdict(set)
    for row in rows:
        modalities[(row["dataset"], row["patient_id"])].add(row["modality"])
    strata = defaultdict(list)
    for (dataset, patient), mods in modalities.items():
        strata[f"{dataset}/{'+'.join(sorted(mods))}"].append((dataset, patient))
    split_of = {}
    for stratum, patients in strata.items():
        patients.sort(key=lambda p: hashlib.sha256(f"{p[0]}:{p[1]}".encode()).hexdigest())
        n_test = int(len(patients) * TEST_FRACTION + 0.5)
        n_dev = int(len(patients) * DEV_FRACTION + 0.5)
        for rank, patient in enumerate(patients):
            split = "test" if rank < n_test else "dev" if rank < n_test + n_dev else "train"
            split_of[patient] = (split, stratum)
    for row in rows:
        row["split"], row["split_stratum"] = split_of[(row["dataset"], row["patient_id"])]


def freeze_splits(rows: list[dict], split_file: Path) -> None:
    """Assign splits like `assign_splits`, then pin every patient already in `split_file` to its recorded
    split and record the new patients there, so later additions never move a patient between splits."""
    frozen = json.loads(split_file.read_text()) if split_file.exists() else {}
    assign_splits(rows)
    for row in rows:
        row["split"] = frozen.setdefault(f"{row['dataset']}/{row['patient_id']}", row["split"])
    split_file.write_text(json.dumps(dict(sorted(frozen.items())), indent=1) + "\n")


def build_index(root: Path, datasets: list[str]) -> tuple[list[dict], list[dict]]:
    """Return the index rows of every readable case and a record of each case that failed to read."""
    rows, failures = [], []
    for dataset in datasets:
        for case in SOURCES[dataset](root):
            try:
                rows.append(read_case(root, case))
            except Exception as error:
                failures.append({"dataset": dataset, "case_id": case.case_id, "error": repr(error)})
                logger.error("%s/%s failed: %r", dataset, case.case_id, error)
            else:
                logger.info("%s/%s read", dataset, case.case_id)
    return rows, failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="data root holding the dataset folders")
    parser.add_argument("--datasets", nargs="+", default=list(SOURCES), choices=list(SOURCES))
    parser.add_argument("--split-file", type=Path, help="frozen patient splits to keep and extend")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows, failures = build_index(args.root, args.datasets)
    if args.split_file:
        freeze_splits(rows, args.split_file)
    else:
        assign_splits(rows)
    with (args.root / "index.jsonl").open("w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    with (args.root / "index_failures.jsonl").open("w") as f:
        f.writelines(json.dumps(failure) + "\n" for failure in failures)
    logger.info("wrote %d rows to %s", len(rows), args.root / "index.jsonl")
    if failures:
        raise SystemExit(f"{len(failures)} cases failed to read; see {args.root / 'index_failures.jsonl'}")


if __name__ == "__main__":
    main()

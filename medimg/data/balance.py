"""Choose manifest rows so that no dataset dominates and skull presence carries no information about lesions."""

import hashlib
from collections import defaultdict


def _rank(row: dict) -> str:
    return hashlib.sha256(row["image"].encode()).hexdigest()


def dataset_quota(counts: dict[str, int], cap: float) -> int:
    """The largest per-dataset count q with q <= cap * sum(min(n, q)): water-filling on the dataset sizes."""
    if cap * len(counts) < 1:
        raise ValueError(f"a cap of {cap} cannot hold {len(counts)} datasets")
    quota = max(counts.values())
    while quota > cap * sum(min(n, quota) for n in counts.values()):
        quota -= 1
    return quota


def balance(rows: list[dict], negative_fraction: float, dataset_cap: float) -> list[dict]:
    """Keep each dataset's lesion rows (box_count > 0) up to `dataset_cap` of all kept lesion rows, then, per
    `skull_stripped` group, the negatives that make up `negative_fraction` of that group, so the lesion rate is
    the same with and without skull. Ties break on a hash of the image path. Raises ValueError when a group
    has too few negatives."""
    positives, negatives = defaultdict(list), defaultdict(list)
    for row in sorted(rows, key=_rank):
        (positives[row["dataset"]] if row["box_count"] else negatives[row["skull_stripped"]]).append(row)
    quota = dataset_quota({d: len(v) for d, v in positives.items()}, dataset_cap)
    kept = [row for group in positives.values() for row in group[:quota]]
    for stripped in {row["skull_stripped"] for row in kept}:
        pool = negatives[stripped]
        lesion_rows = sum(row["skull_stripped"] == stripped for row in kept)
        need = round(lesion_rows * negative_fraction / (1 - negative_fraction))
        if need > len(pool):
            raise ValueError(f"skull_stripped={stripped}: {need} negatives needed, {len(pool)} available")
        kept += pool[:need]
    return sorted(kept, key=lambda r: r["image"])

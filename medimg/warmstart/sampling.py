"""The stratified sample of training slices the teacher runs on: strata by dataset, lesion size bin, single or multiple
lesions and skull state, lesion-free slices at their natural share, and a deterministic, patient-spread pick inside each
stratum."""

import fnmatch
import hashlib
import math
from collections import defaultdict


def stratum_of(row: dict) -> str:
    """``dataset/size_bin/lesions/skull`` of a manifest row; a lesion-free slice has size bin ``none``."""
    lesions = "neg" if not row["box_count"] else "single" if row["box_count"] == 1 else "multi"
    skull = "stripped" if row["skull_stripped"] else "skull"
    return f"{row['dataset']}/{row['size_bin'] or 'none'}/{lesions}/{skull}"


def in_strata(row: dict, patterns: list[str]) -> bool:
    """Whether ``row``'s stratum matches any of the shell-style ``patterns`` (``*/s/*/*`` is every small-lesion
    stratum, ``*/*/multi/*`` every multi-lesion one); no patterns match everything."""
    return not patterns or any(fnmatch.fnmatchcase(stratum_of(row), pattern) for pattern in patterns)


def allocate(counts: dict[str, int], total: int, power: float) -> dict[str, int]:
    """Per stratum, how many rows to draw so the draws sum to ``min(total, sum(counts))``: targets proportional to
    ``count ** power`` (1 is proportional, 0.5 lifts rare strata), every stratum at least one while the total allows,
    none above its count, and the rounding settled by largest remainder with ties broken by name."""
    total = min(total, sum(counts.values()))
    if total == 0:
        return dict.fromkeys(counts, 0)
    weights = {name: count**power for name, count in counts.items() if count}
    scale = sum(weights.values())
    target = {name: total * weight / scale for name, weight in weights.items()}
    by_weight = sorted(weights, key=lambda name: (-weights[name], name))
    alloc = dict.fromkeys(counts, 0)
    for name in by_weight[:total]:
        alloc[name] = min(counts[name], max(1, math.floor(target[name])))
    while sum(alloc.values()) > total:
        name = min((n for n in weights if alloc[n] > 1), key=lambda n: (target[n] - alloc[n], n))
        alloc[name] -= 1
    while sum(alloc.values()) < total:
        name = max((n for n in weights if alloc[n] < counts[n]), key=lambda n: (target[n] - alloc[n], n))
        alloc[name] += 1
    return alloc


def _rank(row: dict, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{row['image']}".encode()).hexdigest()


def _pick(rows: list[dict], count: int, seed: int) -> list[dict]:
    """``count`` rows in hash order, each patient once before any patient twice."""
    ordered = sorted(rows, key=lambda row: _rank(row, seed))
    seen, first, rest = set(), [], []
    for row in ordered:
        (rest if row["patient_id"] in seen else first).append(row)
        seen.add(row["patient_id"])
    return (first + rest)[:count]


def stratified_sample(
    rows: list[dict], total: int, power: float = 0.5, seed: int = 0, lesion_free_share: float | None = None
) -> list[dict]:
    """``total`` rows: lesion-free ones at ``lesion_free_share`` of them (None: their share of ``rows``) and lesion ones
    split by :func:`allocate` within each group. Returned stratum by stratum in round-robin order, so a run stopped
    early has touched every stratum."""
    groups: dict[bool, dict[str, list[dict]]] = {False: defaultdict(list), True: defaultdict(list)}
    for row in rows:
        groups[bool(row["box_count"])][stratum_of(row)].append(row)
    share = sum(len(v) for v in groups[False].values()) / len(rows) if lesion_free_share is None else lesion_free_share
    negatives = round(total * share)
    picked: dict[str, list[dict]] = {}
    for has_lesion, budget in ((False, negatives), (True, total - negatives)):
        strata = groups[has_lesion]
        for name, count in allocate({n: len(v) for n, v in strata.items()}, budget, power).items():
            picked[name] = _pick(strata[name], count, seed)
    order = sorted(picked)
    return [
        picked[name][index]
        for index in range(max(map(len, picked.values()), default=0))
        for name in order
        if index < len(picked[name])
    ]

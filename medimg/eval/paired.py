"""The paired difference of two models' runs on one eval set (b - a), each the mean over its sampling seeds, with a
case-clustered bootstrap interval: every draw resamples cases (patients) with replacement, a drawn case carrying its
images in every seed of both runs (medimg.eval.nova_scorer's DEFINITIONS, "Paired bootstrap"). Reads the
``<set>.predictions.jsonl`` that medimg.eval.eval_run writes:

    python3 -m medimg.eval.paired <a>.predictions.jsonl <b>.predictions.jsonl --out paired.json
"""

import argparse
import json
import logging
import pathlib
from collections.abc import Sequence
from typing import Any

import numpy as np

from medimg.eval import contract, nova_scorer

logger = logging.getLogger(__name__)


def read(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _by_seed(records: Sequence[dict[str, Any]]) -> dict[int, dict[str, dict[str, Any]]]:
    seeds: dict[int, dict[str, dict[str, Any]]] = {}
    for record in records:
        seeds.setdefault(record["seed"], {})[record["image"]] = record
    return seeds


def _prediction_sets(seeds: dict[int, dict[str, dict[str, Any]]]) -> list[dict[str, list[nova_scorer.Prediction]]]:
    return [
        {
            image: [nova_scorer.Prediction(tuple(p["box"]), p["confidence"]) for p in record["predictions"]]
            for image, record in seeds[seed].items()
        }
        for seed in sorted(seeds)
    ]


def paired(
    records_a: Sequence[dict[str, Any]],
    records_b: Sequence[dict[str, Any]],
    resamples: int,
    confidence_level: float,
    seed: int,
) -> dict[str, Any]:
    """Per metric of nova_scorer.METRICS: ``a`` and ``b`` (each the mean over its seeds), ``difference`` (b - a), its
    percentile interval ``low``/``high`` and ``p_le_0``, the share of draws whose difference is at most 0. Raises
    unless both runs hold the same seeds, each over the same images with the same gold boxes and cases."""
    seeds_a, seeds_b = _by_seed(records_a), _by_seed(records_b)
    if sorted(seeds_a) != sorted(seeds_b):
        raise ValueError(f"the runs hold different seeds: {sorted(seeds_a)} and {sorted(seeds_b)}")
    first = seeds_a[min(seeds_a)]
    gold = {image: record["gold"] for image, record in first.items()}
    case = {image: record["case"] for image, record in first.items()}
    for seeds in (seeds_a, seeds_b):
        for s, images in seeds.items():
            if {i: (r["gold"], r["case"]) for i, r in images.items()} != {i: (gold[i], case[i]) for i in gold}:
                raise ValueError(f"seed {s} differs from the first run's images, gold boxes or cases")
    matches_a = [nova_scorer._match_all(p, gold) for p in _prediction_sets(seeds_a)]
    matches_b = [nova_scorer._match_all(p, gold) for p in _prediction_sets(seeds_b)]

    def mean(matches: list[dict[str, nova_scorer.ImageMatches]], images: Sequence[str]) -> dict[str, float]:
        scores = [nova_scorer.score_matches([m[image] for image in images]) for m in matches]
        return {metric: float(np.mean([s[metric] for s in scores])) for metric in nova_scorer.METRICS}

    point_a, point_b = mean(matches_a, list(gold)), mean(matches_b, list(gold))
    draws = {metric: np.empty(resamples) for metric in nova_scorer.METRICS}
    for r, drawn in enumerate(nova_scorer._case_resamples(gold, case, resamples, seed)):
        a, b = mean(matches_a, drawn), mean(matches_b, drawn)
        for metric in nova_scorer.METRICS:
            draws[metric][r] = b[metric] - a[metric]
    tail = (1 - confidence_level) / 2 * 100
    return {
        "images": len(gold),
        "cases": len(set(case.values())),
        "seeds": sorted(seeds_a),
        "resamples": resamples,
        "confidence_level": confidence_level,
        "bootstrap_seed": seed,
        "metrics": {
            metric: {
                "a": point_a[metric],
                "b": point_b[metric],
                "difference": point_b[metric] - point_a[metric],
                "low": float(np.percentile(draws[metric], tail)),
                "high": float(np.percentile(draws[metric], 100 - tail)),
                "p_le_0": float(np.mean(draws[metric] <= 0)),
            }
            for metric in nova_scorer.METRICS
        },
    }


def compare(path_a: pathlib.Path, path_b: pathlib.Path) -> dict[str, Any]:
    """:func:`paired` of two predictions files under the frozen contract's bootstrap terms."""
    scoring = contract.load()["scoring"]
    result = paired(
        read(path_a),
        read(path_b),
        scoring["bootstrap_resamples"],
        scoring["confidence_level"],
        scoring["bootstrap_seed"],
    )
    return {"a": str(path_a), "b": str(path_b), **result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("a", type=pathlib.Path, help="the reference run's <set>.predictions.jsonl")
    parser.add_argument("b", type=pathlib.Path, help="the compared run's <set>.predictions.jsonl")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    result = compare(args.a, args.b)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    m = result["metrics"]["map30"]
    logger.info("mAP30 b - a %+.4f [%+.4f, %+.4f], P(diff<=0) %.3f", m["difference"], m["low"], m["high"], m["p_le_0"])


if __name__ == "__main__":
    main()

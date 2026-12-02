"""The localiser eval's splits, its per-episode prediction records and their aggregation: the NOVA metrics with
case-clustered intervals, and the episode statistics (answer and parse rates, turns, failed cells, empty answers)."""

import json
import random
from collections.abc import Sequence
from typing import Any

import numpy as np

from medimg.env.rewards import parse_answer
from medimg.eval import nova_scorer

# brain_v3b's held-out patient split the eval reads; train is never evaluated.
BRAIN_VAL_SPLIT = "dev"
# The training rows name the slice's sequence; NOVA's sequence is only in its caption, which the eval never shows.
NOVA_PROMPT = "A brain MRI slice. Find every focal lesion and give its bounding box."
# Off, and sent so the engine never fills them from the checkpoint's generation_config.json.
PENALTIES_OFF = {"presence_penalty": 0.0, "frequency_penalty": 0.0}


def brain_prompt(sequence: str) -> str:
    """The prompt of the localiser's training rows."""
    return f"A {sequence} brain MRI slice. Find every focal lesion and give its bounding box."


def _limited(rows: list[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    """The first ``limit`` rows (0: all) of a seeded shuffle of ``rows`` in image order."""
    rows = sorted(rows, key=lambda row: row["image"])
    if limit and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    return rows


def brain_val_rows(manifest: Sequence[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    """Eval rows of brain_v3b's ``BRAIN_VAL_SPLIT``, clustered by patient."""
    rows = [
        {
            "image": f"brain_v3b/slices/{row['image']}",
            "case": row["patient_id"],
            "prompt": brain_prompt(row["sequence"]),
            "gold": row["boxes"],
        }
        for row in manifest
        if row["split"] == BRAIN_VAL_SPLIT
    ]
    return _limited(rows, limit, seed)


def nova_rows(manifest: Sequence[dict[str, Any]], limit: int, seed: int) -> list[dict[str, Any]]:
    """Eval rows of NOVA, clustered by case (one patient each)."""
    rows = [
        {"image": f"nova/{row['image']}", "case": row["case_id"], "prompt": NOVA_PROMPT, "gold": row["boxes"]}
        for row in manifest
    ]
    return _limited(rows, limit, seed)


def seed_overlay(seed: int) -> str:
    """The request-body overlay (``HALO_EVAL_EXTRA_BODY``) of one sampling seed's pass."""
    return json.dumps({"seed": seed, **PENALTIES_OFF})


def merge_seed_passes(
    passes: Sequence[tuple[int, dict[str, Any], list[dict[str, Any]]]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The run's contract and all records, in seed order, from ``(seed, contract, records)`` per pass. Raises when the
    passes disagree on anything but the seed, or a pass holds another seed's records."""
    contracts = {json.dumps(contract, sort_keys=True) for _, contract, _ in passes}
    if len(contracts) != 1:
        raise ValueError(f"seed passes ran under {len(contracts)} different contracts; every seed must share one")
    merged = []
    for seed, _, pass_records in sorted(passes, key=lambda p: p[0]):
        if any(record["seed"] != seed for record in pass_records):
            raise ValueError(f"the pass of seed {seed} holds records of another seed")
        merged += pass_records
    return passes[0][1], merged


def _without_image_bytes(message: dict[str, Any], image: str) -> dict[str, Any]:
    content = message.get("content")
    if not isinstance(content, list):
        return message
    parts = [
        {"type": "image_url", "image_url": {"url": image}} if part.get("type") == "image_url" else part
        for part in content
    ]
    return {**message, "content": parts}


def episode_record(row: dict[str, Any], seed: int, sample: dict[str, Any]) -> dict[str, Any]:
    """One prediction record from an eval sample (``collect_results`` with ``collect_trajectories``): the parsed
    boxes ([x1, y1, x2, y2] pixels) of a completed episode's final answer, none for an episode that never answered or
    whose answer does not parse, and the episode's statistics. The image's data URI is replaced by its id."""
    trajectory = sample.get("trajectory") or {}
    info = trajectory.get("info") or {}
    stats = sample.get("stats") or {}
    completed = bool(info.get("completed"))
    final_response = info.get("final_response") if completed else None
    answer = parse_answer(final_response) if final_response else None
    predictions = (
        []
        if answer is None
        else [
            {"box": [float(v) for v in box], "confidence": float(c)}
            for box, c in zip(answer.boxes, answer.confidences, strict=True)
        ]
    )
    return {
        "image": row["image"],
        "case": row["case"],
        "seed": seed,
        "gold": row["gold"],
        "lesion": bool(row["gold"]),
        "completed": completed,
        "parsed": answer is not None,
        "predictions": predictions,
        "turns": stats.get("generations", 0),
        "tool_calls": info.get("total_tool_calls", 0),
        "failed_cells": len(info.get("errored_turns", ())),
        "guard_refusals": info.get("guard_refusals", 0),
        "length_capped": bool(stats.get("length_capped")),
        "completion_tokens": stats.get("completion_tokens", 0),
        "reward": sample.get("reward"),
        "error": sample.get("error"),
        "generation_error": sample.get("generation_error"),
        "final_response": final_response,
        "messages": [_without_image_bytes(m, row["image"]) for m in trajectory.get("messages", ())],
    }


def _rate(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def episode_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Episode statistics over ``records``. ``answer_rate``: episodes that ended in a final answer within the turn
    cap; ``parse_rate``: episodes whose final answer parses; ``tool_cell_failure_rate``: failed or refused cells over
    tool calls; ``empty_answer_rate``: parsed answers listing no box, on lesion-free and on lesion slices."""
    n = len(records)
    calls = sum(r["tool_calls"] for r in records)
    empty = {}
    for kind, lesion in (("lesion_free", False), ("lesion", True)):
        parsed = [r for r in records if r["lesion"] == lesion and r["parsed"]]
        empty[kind] = {
            "episodes": sum(r["lesion"] == lesion for r in records),
            "parsed": len(parsed),
            "rate": _rate(sum(not r["predictions"] for r in parsed), len(parsed)),
        }
    return {
        "episodes": n,
        "answer_rate": _rate(sum(r["completed"] for r in records), n),
        "parse_rate": _rate(sum(r["parsed"] for r in records), n),
        "mean_turns": float(np.mean([r["turns"] for r in records])) if n else None,
        "mean_tool_calls": calls / n if n else None,
        "tool_cell_failure_rate": _rate(sum(r["failed_cells"] for r in records), calls),
        "length_capped_rate": _rate(sum(r["length_capped"] for r in records), n),
        "mean_completion_tokens": float(np.mean([r["completion_tokens"] for r in records])) if n else None,
        "mean_boxes_per_answer": _rate(sum(len(r["predictions"]) for r in records), sum(r["parsed"] for r in records)),
        "empty_answer_rate": empty,
        "episode_errors": sum(r["error"] is not None for r in records),
        "generation_errors": sum(r["generation_error"] is not None for r in records),
    }


def split_metrics(
    records: Sequence[dict[str, Any]],
    sampling: dict[str, Any],
    resamples: int = 2000,
    confidence_level: float = 0.95,
    bootstrap_seed: int = 0,
) -> dict[str, Any]:
    """NOVA metrics as the mean over sampling seeds, with case-clustered percentile intervals that resample each case
    with its episodes from every seed, and the episode statistics pooled over seeds and per seed. ``sampling`` is the
    run's sampling contract, recorded as given. Raises unless every seed played the same images."""
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for record in records:
        by_seed.setdefault(record["seed"], []).append(record)
    seeds = sorted(by_seed)
    images = {seed: sorted(r["image"] for r in by_seed[seed]) for seed in seeds}
    if any(images[seed] != images[seeds[0]] for seed in seeds):
        raise ValueError(f"seeds {seeds} played different images; every seed must play each image once")
    first = by_seed[seeds[0]]
    gold = {r["image"]: r["gold"] for r in first}
    cases = {r["image"]: r["case"] for r in first}
    prediction_sets = [
        {
            r["image"]: [nova_scorer.Prediction(tuple(p["box"]), p["confidence"]) for p in r["predictions"]]
            for r in by_seed[seed]
        }
        for seed in seeds
    ]
    return {
        "images": len(first),
        "cases": len(set(cases.values())),
        "gold_boxes": sum(len(boxes) for boxes in gold.values()),
        "sampling": {**sampling, "seeds": seeds},
        "metrics": nova_scorer.bootstrap(prediction_sets, gold, cases, resamples, confidence_level, bootstrap_seed),
        "bootstrap": {
            "resamples": resamples,
            "confidence_level": confidence_level,
            "seed": bootstrap_seed,
            "unit": "case, with its episodes from every sampling seed",
        },
        "episodes": episode_summary(records),
        "episodes_per_seed": {str(seed): episode_summary(by_seed[seed]) for seed in seeds},
        "definitions": nova_scorer.DEFINITIONS,
    }

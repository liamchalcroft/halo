"""The localiser eval's per-episode prediction records and their aggregation: the NOVA metrics with case-clustered
intervals, the episode statistics (answer and parse rates, turns, failed cells, empty answers, context overflows) and
the run's validity (no episode ended on a generation, request or episode error)."""

import json
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from halo.environments.rollouts.episode_loop import is_context_overflow
from medimg.env.rewards import FRAME_SIZE, parse_answer
from medimg.eval import nova_scorer, prompt_variants

# Gold-box size groups: area as a fraction of the 480 x 480 frame, small below the first edge, large from the second.
SIZE_EDGES = {"small": 0.005, "large": 0.02}
FRAME_AREA = 480 * 480
# A call of the focal_anomalies helper written in a cell's source.
_FOCAL_CALL = re.compile(r"\bfocal_anomalies\s*\(")
SUBGROUP_DEFINITIONS = """\
Recall30 per group: the fraction of the group's gold boxes some prediction matched at IoU 0.30 (the scorer's matching),
mean over sampling seeds. Size: a gold box's area over the 480 x 480 frame, small < 0.5%, mid 0.5-2%, large >= 2%.
single / multi: gold boxes of slices with one gold box / with two or more. Satisfaction-of-search miss rate: over
multi-lesion slices where at least one gold box was matched, the fraction of their gold boxes left unmatched.
focal_anomalies calls: written calls of the helper in the cells an episode ran, mean per episode."""
# The status an OpenAI client error's description carries (``describe_exception``).
_STATUS = re.compile(r"Error code: (\d{3})")
# Off, and sent so the engine never fills them from the checkpoint's generation_config.json.
PENALTIES_OFF = {"presence_penalty": 0.0, "frequency_penalty": 0.0}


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


def _cell_sources(messages: Sequence[dict[str, Any]]) -> list[str]:
    sources = []
    for message in messages:
        for call in message.get("tool_calls") or ():
            arguments = (call.get("function") or {}).get("arguments") or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    continue
            if isinstance(arguments, dict) and isinstance(arguments.get("code"), str):
                sources.append(arguments["code"])
    return sources


def episode_record(
    row: dict[str, Any], seed: int, sample: dict[str, Any], box_convention: str = "pixel_xy"
) -> dict[str, Any]:
    """One prediction record from an eval sample (``collect_results`` with ``collect_trajectories``): the parsed
    boxes ([x1, y1, x2, y2] pixels) of a completed episode's final answer, read in ``box_convention``
    (:mod:`medimg.eval.prompt_variants`), none for an episode that never answered or whose answer does not parse, and
    the episode's statistics. The image's data URI is replaced by its id."""
    trajectory = sample.get("trajectory") or {}
    info = trajectory.get("info") or {}
    stats = sample.get("stats") or {}
    completed = bool(info.get("completed"))
    final_response = info.get("final_response") if completed else None
    answer = (
        parse_answer(prompt_variants.frame_answer(final_response, box_convention, FRAME_SIZE))
        if final_response
        else None
    )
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
        "focal_anomalies_calls": sum(
            len(_FOCAL_CALL.findall(code)) for code in _cell_sources(trajectory.get("messages", ()))
        ),
        "failed_cells": len(info.get("errored_turns", ())),
        "guard_refusals": info.get("guard_refusals", 0),
        "length_capped": bool(stats.get("length_capped")),
        "completion_tokens": stats.get("completion_tokens", 0),
        "reward": sample.get("reward"),
        "error": sample.get("error"),
        "generation_error": sample.get("generation_error"),
        # The turn a lost generation or request ended the episode on (a timeout past every retry among them).
        "request_error": info.get("error"),
        "final_response": final_response,
        "messages": [_without_image_bytes(m, row["image"]) for m in trajectory.get("messages", ())],
    }


def overflowed(record: dict[str, Any]) -> bool:
    """Whether the episode's own transcript outgrew the served context: it ends unanswered, as it would in training,
    and is the model's doing, not a lost request."""
    error = record["request_error"] or ""
    status = _STATUS.search(error)
    return status is not None and is_context_overflow(int(status.group(1)), error)


def _rate(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def episode_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Episode statistics over ``records``. ``answer_rate``: episodes that ended in a final answer within the turn
    cap; ``parse_rate``: episodes whose final answer parses; ``tool_cell_failure_rate``: failed or refused cells over
    tool calls; ``empty_answer_rate``: parsed answers listing no box, on lesion-free and on lesion slices;
    ``context_overflows``: episodes whose transcript outgrew the context; ``generation_errors``: episodes a lost
    generation or request ended otherwise (a timeout past every retry, a driver fault)."""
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
        "mean_focal_anomalies_calls": float(np.mean([r["focal_anomalies_calls"] for r in records])) if n else None,
        "tool_cell_failure_rate": _rate(sum(r["failed_cells"] for r in records), calls),
        "length_capped_rate": _rate(sum(r["length_capped"] for r in records), n),
        "mean_completion_tokens": float(np.mean([r["completion_tokens"] for r in records])) if n else None,
        "mean_boxes_per_answer": _rate(sum(len(r["predictions"]) for r in records), sum(r["parsed"] for r in records)),
        "empty_answer_rate": empty,
        "episode_errors": sum(r["error"] is not None for r in records),
        "context_overflows": sum(overflowed(r) for r in records),
        "generation_errors": sum(
            r["generation_error"] is not None or (r["request_error"] is not None and not overflowed(r))
            for r in records
        ),
    }


def validity(records: Sequence[dict[str, Any]], request_timeouts: int, limits: dict[str, int]) -> dict[str, Any]:
    """Whether the run is valid under the contract's ``[validity]`` limits, and the counts they bound."""
    summary = episode_summary(records)
    counts = {
        "generation_errors": summary["generation_errors"],
        "episode_errors": summary["episode_errors"],
        "request_timeouts": request_timeouts,
    }
    valid = all(counts[name] <= limits[f"max_{name}"] for name in counts)
    return {"valid": valid, **counts, "context_overflows": summary["context_overflows"]}


def _size_group(box_xywh: Sequence[float]) -> str:
    fraction = box_xywh[2] * box_xywh[3] / FRAME_AREA
    return "small" if fraction < SIZE_EDGES["small"] else "large" if fraction >= SIZE_EDGES["large"] else "mid"


def seed_subgroups(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """One seed's recall30 by gold-box size and by lesion count, and its satisfaction-of-search miss rate
    (:data:`SUBGROUP_DEFINITIONS`), each with the gold boxes it is over."""
    hits: dict[str, list[bool]] = {group: [] for group in ("small", "mid", "large", "single", "multi")}
    sos_missed = sos_gold = 0
    for record in records:
        predictions = [nova_scorer.Prediction(tuple(p["box"]), p["confidence"]) for p in record["predictions"]]
        matched = nova_scorer.match_image(predictions, record["gold"]).gold_matched30
        for box, hit in zip(record["gold"], matched, strict=True):
            hits[_size_group(box)].append(bool(hit))
            hits["single" if len(record["gold"]) == 1 else "multi"].append(bool(hit))
        if len(record["gold"]) > 1 and matched.any():
            sos_missed += int((~matched).sum())
            sos_gold += len(matched)
    groups = {f"recall30_{group}": {"value": _rate(sum(h), len(h)), "gold_boxes": len(h)} for group, h in hits.items()}
    return {**groups, "sos_miss_rate": {"value": _rate(sos_missed, sos_gold), "gold_boxes": sos_gold}}


def subgroups(by_seed: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
    """:func:`seed_subgroups` per seed and each value's mean over the seeds (None where a seed has no such box)."""
    per_seed = {str(seed): seed_subgroups(records) for seed, records in sorted(by_seed.items())}
    first = next(iter(per_seed.values()))
    means = {}
    for name in first:
        values = [groups[name]["value"] for groups in per_seed.values()]
        means[name] = {
            "value": None if None in values else float(np.mean(values)),
            "gold_boxes_per_seed": first[name]["gold_boxes"] if name != "sos_miss_rate" else None,
        }
    return {"mean": means, "per_seed": per_seed, "definitions": SUBGROUP_DEFINITIONS}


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
        "subgroups": subgroups(by_seed),
        "episodes": episode_summary(records),
        "episodes_per_seed": {str(seed): episode_summary(by_seed[seed]) for seed in seeds},
        "definitions": nova_scorer.DEFINITIONS,
    }

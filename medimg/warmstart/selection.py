"""Which teacher trajectories become demonstrations: deterministic acceptance checks on each raw record (every cell ran,
the answer parses, the environment's outcome clears its threshold, the final text quotes only numbers the tools or the
prompt produced, the student's output budget holds), then per-image and per-stratum caps so easy strata cannot crowd out
hard ones. Gold boxes never enter a demonstration: a trajectory is kept or dropped whole."""

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from medimg.env import rewards

_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?%?(?![\w])")
_JSON_BLOCK = re.compile(r"```json.*?```", re.DOTALL)
# Characters per student token, to estimate a reasoning summary's length from its text.
CHARS_PER_TOKEN = 4


@dataclass(frozen=True)
class Criteria:
    """``min_outcome`` on lesion slices; ``negative_min_outcome`` on lesion-free ones, where 1 means an empty answer
    after both hemispheres were examined. The token limits are the student's per-turn, thinking and per-episode
    budgets; ``count_think`` charges each turn's reasoning summary to them, as the export then writes it into the
    turn's think block."""

    max_turn_tokens: int
    max_think_tokens: int
    max_episode_tokens: int
    count_think: bool = True
    min_outcome: float = 0.5
    negative_min_outcome: float = 1.0


def _cell_code(arguments: str) -> str | None:
    try:
        payload = json.loads(arguments)
    except json.JSONDecodeError:
        return None
    return payload.get("code") if isinstance(payload, dict) else None


def tool_cells(record: dict[str, Any]) -> list[tuple[str | None, str | None]]:
    """(code, output) of every call the trajectory made, in order: ``None`` code for arguments that are not a JSON
    object with ``code``, ``None`` output for a call with no reply."""
    outputs = {m["tool_call_id"]: m["content"] for m in record["messages"] if m["role"] == "tool"}
    return [
        (_cell_code(call["function"]["arguments"]), outputs.get(call["id"]))
        for message in record["messages"]
        for call in message.get("tool_calls") or []
    ]


def _quoted_value_matches(quoted: str, pool: list[float]) -> bool:
    """A quote rounds a value: ``0.62`` matches 0.6234, ``62%`` matches 0.62."""
    text = quoted.rstrip("%")
    decimals = len(text.partition(".")[2])
    candidates = [(float(text), decimals)]
    if quoted.endswith("%"):
        candidates.append((float(text) / 100, decimals + 2))
    return any(abs(v - q) <= 0.5 * 10**-d + 1e-9 for q, d in candidates for v in pool)


def unsupported_numbers(final_text: str, sources: list[str]) -> list[str]:
    """Numbers the final text quotes outside its answer block that no source (tool outputs, cell code, the prompt)
    holds to the precision quoted."""
    pool = [float(n.rstrip("%")) for text in sources for n in _NUMBER.findall(text)]
    claims = _NUMBER.findall(_JSON_BLOCK.sub("", final_text))
    return [n for n in claims if not _quoted_value_matches(n, pool)]


def rejection_reasons(record: dict[str, Any], criteria: Criteria) -> list[str]:
    """Every reason ``record`` fails the acceptance checks; empty when it passes."""
    reasons = []
    info = record["info"]
    if record["crash"]:
        reasons.append("crashed")
    if record["error"]:
        reasons.append("episode_error")
    if not record["completed"]:
        reasons.append("truncated" if record["truncated"] else "no_answer")
    answer = rewards.parse_answer(record["final_response"]) if record["completed"] else None
    if record["completed"] and answer is None:
        reasons.append("answer_invalid")
    cells = tool_cells(record)
    if not cells:
        reasons.append("no_tool_call")
    if info.get("errored_turns") or info.get("guard_refusals") or any(None in cell for cell in cells):
        reasons.append("cell_failed")
    if any(m.get(flag) for m in record["messages"] for flag in ("truncated", "empty", "calls_rejected")):
        reasons.append("recovered_turn")
    if answer is not None and "localiser_metrics" in info:
        outcome = info["localiser_metrics"]["r_out"]
        if record["box_count"] and outcome < criteria.min_outcome:
            reasons.append("low_outcome")
        if not record["box_count"] and len(answer.boxes):
            reasons.append("false_positive")
        elif not record["box_count"] and outcome < criteria.negative_min_outcome:
            reasons.append("negative_unexamined")
        prompts = [m["content"] for m in record["messages"] if m["role"] in ("system", "user")]
        sources = [text for cell in cells for text in cell if text] + prompts
        if unsupported_numbers(record["final_response"], sources):
            reasons.append("unsupported_number")
    think = [
        math.ceil(turn.get("reasoning_summary_chars", 0) / CHARS_PER_TOKEN) if criteria.count_think else 0
        for turn in record["turns"]
    ]
    turn_tokens = [turn["visible_tokens"] + tokens for turn, tokens in zip(record["turns"], think, strict=True)]
    if (
        any(tokens > criteria.max_think_tokens for tokens in think)
        or any(tokens > criteria.max_turn_tokens for tokens in turn_tokens)
        or sum(turn_tokens) > criteria.max_episode_tokens
    ):
        reasons.append("over_length")
    return reasons


def _rank(image: str) -> str:
    return hashlib.sha256(image.encode()).hexdigest()


def apply_quotas(
    accepted: list[dict[str, Any]], sampled: dict[str, int], per_image_cap: int, stratum_cap_factor: float
) -> list[dict[str, Any]]:
    """Per stratum at most ``ceil(stratum_cap_factor * images sampled from it)`` records and per image at most
    ``per_image_cap``, taken a round at a time (each image's lowest attempt first) so distinct images come first."""
    by_stratum: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for record in accepted:
        by_stratum[record["stratum"]][record["image"]].append(record)
    kept = []
    for stratum in sorted(by_stratum):
        images = by_stratum[stratum]
        cap = math.ceil(stratum_cap_factor * sampled[stratum])
        order = sorted(images, key=_rank)
        taken = 0
        for round_index in range(per_image_cap):
            for image in order:
                attempts = sorted(images[image], key=lambda r: r["attempt"])
                if round_index < len(attempts) and taken < cap:
                    kept.append(attempts[round_index])
                    taken += 1
    return kept


def cap_lesion_free(kept: list[dict[str, Any]], fraction: float) -> list[dict[str, Any]]:
    """``kept`` with lesion-free records cut so they make at most ``fraction`` (< 1) of the rows, the ones kept taken
    round-robin across their strata in each stratum's quota order; lesion records are untouched and order is kept."""
    negatives: dict[str, list[dict]] = defaultdict(list)
    for record in kept:
        if not record["box_count"]:
            negatives[record["stratum"]].append(record)
    lesion_rows = len(kept) - sum(map(len, negatives.values()))
    allowed = math.floor(fraction * lesion_rows / (1 - fraction) + 1e-9)
    order = [
        group[index]
        for index in range(max(map(len, negatives.values()), default=0))
        for _, group in sorted(negatives.items())
        if index < len(group)
    ]
    chosen = {id(record) for record in order[:allowed]}
    return [record for record in kept if record["box_count"] or id(record) in chosen]


def selection_stats(
    records: list[dict[str, Any]], reasons: list[list[str]], kept: list[dict[str, Any]], sampled: dict[str, int]
) -> dict[str, Any]:
    """Counts per stratum (images sampled, episodes, accepted, kept), rejection reasons overall and per stratum, the
    kept outcome, and the spend."""
    kept_ids = {(r.get("run_id"), r["image"], r["attempt"]) for r in kept}
    strata: dict[str, Counter] = defaultdict(Counter)
    reasons_by_stratum: dict[str, Counter] = defaultdict(Counter)
    for record, why in zip(records, reasons, strict=True):
        counts = strata[record["stratum"]]
        counts["episodes"] += 1
        counts["accepted"] += not why
        counts["kept"] += (record.get("run_id"), record["image"], record["attempt"]) in kept_ids
        reasons_by_stratum[record["stratum"]].update(why)
    outcomes = [r["info"]["localiser_metrics"]["r_out"] for r in kept]
    requests = [turn.get("request") or {} for r in records for turn in r["turns"]]
    with_temperature = sum("temperature" in request for request in requests)
    return {
        "episodes": len(records),
        "accepted": sum(not why for why in reasons),
        "kept": len(kept),
        "kept_lesion_free": sum(not r["box_count"] for r in kept),
        "kept_mean_outcome": round(sum(outcomes) / len(outcomes), 4) if outcomes else None,
        "rejection_reasons": dict(Counter(reason for why in reasons for reason in why).most_common()),
        "strata": {
            name: {"images_sampled": sampled.get(name, 0), **strata[name], "reasons": dict(reasons_by_stratum[name])}
            for name in sorted(strata)
        },
        "turns_with_temperature": with_temperature,
        "turns_without_temperature": len(requests) - with_temperature,
        "attempt_diversity": "temperature schedule"
        if with_temperature == len(requests)
        else (
            "the model's own sampling: temperature was not sent on "
            f"{len(requests) - with_temperature} of {len(requests)} turns (unsupported by the model, or a dry run)"
        ),
        "cost_usd": round(sum(r["cost_usd"] for r in records), 4),
        "visible_tokens": sum(r["visible_tokens"] for r in records),
        "usage": dict(sum((Counter(turn["usage"]) for r in records for turn in r["turns"]), Counter())),
    }

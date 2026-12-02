"""Which teacher trajectories become demonstrations: deterministic acceptance checks on each raw record (every cell ran,
the answer parses, the environment's outcome clears its threshold, the final text quotes only numbers the tools or the
prompt produced, no reasoning or answer misquotes a tool result, the student's output budget holds), then per-image and
per-stratum caps so easy strata cannot crowd out hard ones. A trajectory is kept or dropped whole, its text unedited."""

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from medimg.env import rewards
from medimg.warmstart import export

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?%?(?![\w])")
_JSON_BLOCK = re.compile(r"```json.*?```", re.DOTALL)
# Where the model points, not what a tool measured: a box or point literal (closed or cut short), a bare box (four
# comma-separated integers), an x/y/column coordinate or extent.
_LOCATION = re.compile(
    r"[\[(]\s*[~≈]?\s*\d+(?:\s*,\s*\d+){1,3}(?![\d.])|(?<![\d.])\d+(?:\s*,\s*\d+){3}(?![\d.])"
    r"|(?i:(?<![a-z])(?:[xy]|column|row)\s*(?:≈|~|=|:)?\s*~?\s*\d+(?:\.\d+)?(?:\s*(?:-|\u2011|\u2013|to)\s*\d+(?:\.\d+)?)?)"
)
_LIST_MARKER = re.compile(r"(?m)^(\s*(?:[-*+]\s+)?(?:\*\*)?)\d+[.)](?=\s|\*)")
# A count with a thousands separator (``7,676 px``); a three-digit lead is a coordinate pair (``114,213``).
_THOUSANDS = re.compile(r"(?<![\d,\[(])(\d{1,2}),(\d{3})(?![\d,])")
# A bound (``≤50 px``), a ratio (``7×``) or a size (``12×10 px``) the model states, not a value it quotes.
_ESTIMATE = re.compile(
    r"(?:≤|≥|<=|>=|<|>|\b(?:under|below|above|over)\s)\s*~?\s*-?\d+(?:\.\d+)?%?|\d+(?:\.\d+)?\s*×\s*(?:\d+(?:\.\d+)?)?"
)
_RANGE = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)(%?)\s*(?:-|\u2011|\u2013|to)\s*(-?\d+(?:\.\d+)?)(%?)(?![\w.])")
_APPROXIMATE = re.compile(r"(?i)(?:~|≈|\babout|\baround|\broughly|\bapproximately|\bnearly)\s*$")
_VALUE = r"(?:np\.\w+\()?(-?\d+(?:\.\d+)?)"
# A labelled number a cell printed: a dict entry (``'z_vs_head': 2.31``) or a ``label: value`` / ``label = value`` line.
_PRINTED = re.compile(r"['\"]?([A-Za-z][\w \-]*?)['\"]?\s*[:=]\s*" + _VALUE)
# A tool quantity quoted in prose: its name, a few linking words, then the number. A percentage, the first of a
# coordinate pair ("at 114,213") and the start of a range ("around 0.3-0.4", an estimate) are not quotes.
_QUOTED = re.compile(
    r"(?i)\b(z[\s_-]?scores?|z_vs_head|z|mean[\s_]diff|mirror[\s_]mean|abs(?:olute)?[\s_]diff(?:erence)?"
    r"|mean(?:\s+(?:intensity|brightness|value|signal))?|average(?:\s+intensity)?|median|std|standard deviation"
    r"|correlation)\b[\s:=(]*(?:(?:of|is|was|were|at|around|about|approximately|roughly|only|just|~|≈|=)\s*)*"
    r"(-?\d+(?:\.\d+)?)(?![\d.]*\s*(?:%|,\s*\d|[-\u2013]\s*\.?\d))"
)
_BOX = re.compile(r"\[\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\s*\]")
_CODE_BOX = re.compile(r"(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)")
# A full stop before a space ends a sentence even after a number (``at y=225. I'll give``); a decimal point does not.
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)|\n")
# A difference the model works out between two values (``the difference in median is 0.04``), not a printed value.
_DIFFERENCE = re.compile(r"(?i)(?:difference|diff|\u0394)\s+(?:in|of)\s+(?:the\s+)?$")
# Past-tense reporting verbs: they present a sentence's box as something a tool printed, not a plan or a proposal.
_ATTRIBUTION = re.compile(r"(?i)\b(returned|printed|reported|listed|gave|showed)\b")
BOX_TOLERANCE_PX = 1


@dataclass(frozen=True)
class Criteria:
    """``min_outcome`` on lesion slices; ``negative_min_outcome`` on lesion-free ones, where 1 means an empty answer
    after both hemispheres were examined. The token limits are the student's per-turn, thinking and per-episode
    budgets, charged with what :func:`turn_tokens` measures."""

    max_turn_tokens: int
    max_think_tokens: int
    max_episode_tokens: int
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


def _supports(quoted: str, pool: list[float], approximate: bool = False) -> bool:
    """A quote rounds or truncates a pool value: ``0.62`` matches 0.6234 and 0.6291, ``62%`` matches 0.62, an unsigned
    quote matches a value's magnitude, and an approximate integer's trailing zeros are not significant (``~3200``
    matches 3186)."""
    text = quoted.rstrip("%")
    decimals = len(text.partition(".")[2])
    unit = 10.0**-decimals
    if approximate and not decimals and text.strip("-") != "0":
        unit = 10.0 ** (len(text) - len(text.rstrip("0")))
    candidates = [(float(text), unit)]
    if quoted.endswith("%"):
        candidates.append((float(text) / 100, unit / 100))
    negative = text.startswith("-")
    for value in pool:
        if negative and value > 0:
            continue
        for target, step in candidates:
            gap = abs(value) - abs(target)
            if abs(gap) <= 0.5 * step + 1e-9 or 0 <= gap < step:
                return True
    return False


def _range_supported(match: re.Match, pool: list[float]) -> bool:
    """A quoted range summarises the values it spans: it holds when one pool value (by magnitude) lies inside it."""
    low, high = match.group(1), match.group(3)
    decimals = max(len(low.partition(".")[2]), len(high.partition(".")[2]))
    a, b = sorted((abs(float(low)), abs(float(high))))
    if match.group(2) or match.group(4):
        a, b, decimals = a / 100, b / 100, decimals + 2
    slack = 10.0**-decimals
    return any(a - slack < abs(v) < b + slack for v in pool)


def unsupported_numbers(final_text: str, sources: list[str]) -> list[str]:
    """Numbers the final text quotes outside its answer block that no source (tool outputs, cell code, the prompt, the
    answer block) holds at the precision quoted. Not quotes, so never checked: locations (box and point literals,
    x/y coordinates), list markers, bounds, ratios and sizes, and a range that spans a source value."""
    pool = [float(n.rstrip("%")) for text in sources for n in _NUMBER.findall(text.replace("\u2212", "-"))]
    text = _JSON_BLOCK.sub("", final_text).replace("\u2212", "-")
    text = _LIST_MARKER.sub(r"\1", _LOCATION.sub(" ", text))
    text = _ESTIMATE.sub(" ", _THOUSANDS.sub(r"\1\2", text))
    text = _RANGE.sub(lambda m: " " if _range_supported(m, pool) else m.group(0), text)
    return [
        m.group(0)
        for m in _NUMBER.finditer(text)
        if not _supports(m.group(0), pool, bool(_APPROXIMATE.search(text[max(0, m.start() - 16) : m.start()])))
    ]


def _quantity(label: str) -> str | None:
    """The helper quantity a printed or quoted label names, or None for any other label."""
    words = set(re.findall(r"[a-z0-9]+", label.lower()))
    differs, absolute = bool(words & {"diff", "difference"}), bool(words & {"abs", "absolute"})
    if words & {"z", "zscore", "zscores"}:
        return "z"
    if "mean" in words and differs:
        return "mean_diff"
    if absolute and differs:
        return "abs_diff"
    if "mean" in words and "mirror" in words:
        return "mirror_mean"
    if "mean" in words and "display" in words:
        return "mean_display"
    if words & {"mean", "average"}:
        return "mean"
    for name in ("std", "median", "correlation"):
        if name in words or (name == "std" and "deviation" in words):
            return name
    return None


def _read_printed(line: str, printed: dict[str, list[float]]) -> None:
    """Adds the quantities ``line`` prints to ``printed``. A helper's dict pairs each number with its key; a free-form
    line (``gray min/max/mean: 0 255 103.2``) cannot, so every number on it counts for each quantity it names."""
    for label, value in _PRINTED.findall(line):
        quantity = _quantity(label)
        if quantity is not None:
            printed[quantity].append(float(value))
    if line.lstrip().startswith(("{", "[")):
        return
    numbers = [float(n.rstrip("%")) for n in _NUMBER.findall(line)]
    for quantity in {_quantity(word) for word in re.findall(r"[A-Za-z][\w-]*", line)} - {None}:
        printed[quantity].extend(numbers)


def _quote_matches(quoted: str, printed: list[float]) -> bool:
    """A quote rounds or truncates a printed value: within one unit of its last quoted decimal."""
    decimals = len(quoted.partition(".")[2])
    return any(abs(value - float(quoted)) < 10**-decimals + 1e-9 for value in printed)


def _box_matches(box: tuple[int, ...], boxes: list[tuple[int, ...]]) -> bool:
    return any(all(abs(a - b) <= BOX_TOLERANCE_PX for a, b in zip(box, other, strict=True)) for other in boxes)


def _misquotes(
    text: str, printed: dict[str, list[float]], everything: list[float], boxes: list[tuple[int, ...]]
) -> list[dict[str, Any]]:
    """The tool results ``text`` misquotes: a named quantity whose quoted value matches none the tools printed for it
    nor any number they printed at all (a mirror box's ``mirror_mean`` is quoted as its mean, a grid prints bare
    tuples), and a sentence presenting a box as tool output where no box it quotes is one the tools printed or a cell
    passed."""
    found = []
    for match in _QUOTED.finditer(text):
        quantity, quoted = _quantity(match.group(1)), match.group(2)
        # A helper prints rounded floats, so a quote without decimals is a threshold or a rough figure, not a quote.
        if quantity is None or not printed.get(quantity) or "." not in quoted:
            continue
        if _DIFFERENCE.search(text[max(0, match.start() - 24) : match.start()]):
            continue
        if not _quote_matches(quoted, printed[quantity]) and not _supports(quoted, everything):
            found.append({"quantity": quantity, "quoted": quoted, "printed": sorted(set(printed[quantity]))[:8]})
    for sentence in _SENTENCE_END.split(text):
        quoted_boxes = [tuple(map(int, b)) for b in _BOX.findall(sentence)]
        attributed = boxes and quoted_boxes and _ATTRIBUTION.search(sentence)
        if attributed and not any(_box_matches(box, boxes) for box in quoted_boxes):
            found.append({"quantity": "box", "quoted": [list(b) for b in quoted_boxes], "sentence": sentence[:200]})
    return found


def tool_contradictions(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Every place an assistant turn's reasoning or text (outside its answer block) states a tool result that
    contradicts what the cells printed before it, read deterministically from labelled numbers and boxes; each entry
    names the turn. A quantity the cells never printed under its name is not checked."""
    printed: dict[str, list[float]] = defaultdict(list)
    everything: list[float] = []
    boxes: list[tuple[int, ...]] = []
    found, turn = [], 0
    for message in record["messages"]:
        if message["role"] == "tool":
            output = message["content"] or ""
            everything.extend(float(n.rstrip("%")) for n in _NUMBER.findall(output))
            for line in output.splitlines():
                _read_printed(line, printed)
            boxes.extend(tuple(map(int, b)) for b in _BOX.findall(output))
            continue
        if message["role"] != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            boxes.extend(
                tuple(map(int, b)) for b in _CODE_BOX.findall(_cell_code(call["function"]["arguments"]) or "")
            )
        text = f"{message.get('reasoning_content') or ''}\n{_JSON_BLOCK.sub('', message.get('content') or '')}"
        found.extend(
            {"turn": turn, **entry} for entry in _misquotes(text.replace("\u2212", "-"), printed, everything, boxes)
        )
        turn += 1
    return found


def turn_tokens(row: dict[str, Any], tokenizer: "PreTrainedTokenizerBase") -> list[tuple[int, int]]:
    """(reasoning tokens, generated tokens) of each assistant turn of the SFT ``row`` as the student generates it,
    counted by ``tokenizer``, which carries the student's chat template: a turn generates the
    render through it less the render of what precedes it with the generation prompt. Raises when the template renders
    an earlier turn differently once a later one follows, since that difference is no turn's generation."""

    def render(messages: list[dict], generation_prompt: bool) -> str:
        return tokenizer.apply_chat_template(
            messages, tools=row["tools"], tokenize=False, add_generation_prompt=generation_prompt
        )

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    messages, lengths = row["prompt"], []
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prompt, through = render(messages[:index], True), render(messages[: index + 1], False)
        if not through.startswith(prompt):
            raise ValueError(f"the chat template re-renders the conversation before assistant message {index}")
        # The newline after the end-of-turn token is the template's, not generated.
        generated = through[len(prompt) :].rstrip("\n")
        lengths.append((count((message.get("reasoning_content") or "").strip()), count(generated)))
    return lengths


def _over_budget(lengths: list[tuple[int, int]], criteria: Criteria) -> dict[str, Any]:
    """The budgets ``lengths`` exceeds: each turn over the think or turn cap as [turn, tokens], the episode's total."""
    over: dict[str, Any] = {
        "think": [[turn, think] for turn, (think, _) in enumerate(lengths) if think > criteria.max_think_tokens],
        "turn": [[turn, total] for turn, (_, total) in enumerate(lengths) if total > criteria.max_turn_tokens],
    }
    episode = sum(total for _, total in lengths)
    if episode > criteria.max_episode_tokens:
        over["episode"] = episode
    return {key: value for key, value in over.items() if value}


def rejections(
    record: dict[str, Any], criteria: Criteria, tokenizer: "PreTrainedTokenizerBase", think: str
) -> dict[str, Any]:
    """Every check ``record`` fails, each with what failed it (the unsupported numbers, the misquotes, the budgets
    over) or ``None``; empty when it passes. The budgets are charged :func:`turn_tokens` of the record's SFT row under
    ``think`` (one of ``export.THINK_MODES``), except on a record with a call whose arguments are not a code object:
    it has no SFT row, and ``cell_failed`` rejects it."""
    found: dict[str, Any] = {}
    info = record["info"]
    if record["crash"]:
        found["crashed"] = None
    if record["error"]:
        found["episode_error"] = None
    if not record["completed"]:
        found["truncated" if record["truncated"] else "no_answer"] = None
    answer = rewards.parse_answer(record["final_response"]) if record["completed"] else None
    if record["completed"] and answer is None:
        found["answer_invalid"] = None
    cells = tool_cells(record)
    if not cells:
        found["no_tool_call"] = None
    if info.get("errored_turns") or info.get("guard_refusals") or any(None in cell for cell in cells):
        found["cell_failed"] = None
    if any(m.get(flag) for m in record["messages"] for flag in ("truncated", "empty", "calls_rejected")):
        found["recovered_turn"] = None
    if answer is not None and "localiser_metrics" in info:
        outcome = info["localiser_metrics"]["r_out"]
        if record["box_count"] and outcome < criteria.min_outcome:
            found["low_outcome"] = None
        if not record["box_count"] and len(answer.boxes):
            found["false_positive"] = None
        elif not record["box_count"] and outcome < criteria.negative_min_outcome:
            found["negative_unexamined"] = None
        prompts = [m["content"] for m in record["messages"] if m["role"] in ("system", "user")]
        sources = [text for cell in cells for text in cell if text] + prompts
        unsupported = unsupported_numbers(
            record["final_response"], sources + _JSON_BLOCK.findall(record["final_response"])
        )
        if unsupported:
            found["unsupported_number"] = unsupported
    contradictions = tool_contradictions(record)
    if contradictions:
        found["tool_contradiction"] = contradictions
    if all(code is not None for code, _ in cells):
        over = _over_budget(turn_tokens(export.sft_row(record, think), tokenizer), criteria)
        if over:
            found["over_length"] = over
    return found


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
        "tool_contradiction_rejections": sum("tool_contradiction" in why for why in reasons),
        "tool_contradiction_only_rejections": sum(why == ["tool_contradiction"] for why in reasons),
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

"""Scripted-oracle demonstrations for the localiser's warm start: a planner that knows a slice's gold boxes and writes a
radiologist-style search (a global look, a jittered inspection and a threshold outline per lesion, sometimes a control
region), and a teacher stand-in that plays the plan through the student's environment, so every printed number is the
real tool's, its think text quotes only those numbers and its answer boxes come from the threshold outputs."""

import ast
import hashlib
import json
import logging
import os
import random
import traceback
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from halo.environments.registry import build_environment
from medimg.credentials import is_credential
from medimg.env import rewards, tools
from medimg.env.environment import decode_slice, panel_frame
from medimg.warmstart import episodes, export, sampling, selection, stages
from medimg.warmstart.run_options import STUDENT_CONFIG
from medimg.warmstart.teacher import Attempt, TeacherTurn, redact

logger = logging.getLogger(__name__)

# What an oracle row's think blocks hold, for its metadata.
ORACLE_THINK = "the scripted oracle's templated reasoning; every number in it is one a tool printed or a cell passed"
# Tool turns before the answer: short confident episodes beside longer searches.
LESION_TOOL_TURNS = {1: 0.15, 2: 0.3, 3: 0.3, 4: 0.15, 5: 0.1}
NEGATIVE_TOOL_TURNS = {1: 0.4, 2: 0.4, 3: 0.2}
# Threshold levels the planner tries inside an inspection box: [t, 1] for a bright lesion, [DARK_FLOOR, t] for a dark
# one (the floor keeps the zero background out).
THRESHOLD_LEVELS = tuple(round(0.15 + 0.05 * i, 2) for i in range(17))
DARK_FLOOR = 0.05
# A printed component joins a lesion's outline when at least this share of its box lies inside the gold box.
OUTLINE_INSIDE = 0.5
COUNT_WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")

# The environment each worker process plays its episodes in.
worker_state: dict[str, Any] = {}

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Read:
    """One printed line of a cell: its kind, the lesion it concerns (None: none) and its source."""

    kind: str
    lesion: int | None
    line: str


@dataclass
class Lesion:
    gold: Box
    region: Box
    interval: tuple[float, float]
    min_area: int
    bright: bool
    where: str
    mirror: bool


@dataclass
class Plan:
    """The tool turns (each a list of calls, each a list of reads) and what the think text says about the slice."""

    turns: list[list[list[Read]]]
    lesions: list[Lesion]
    style: str
    coarse_bright: bool = True
    outputs: dict[tuple[str, int | None], list[dict]] = field(default_factory=dict)


def _box_text(box: Box) -> str:
    return ", ".join(str(v) for v in box)


def _iou(a: Box, b: Box) -> float:
    return float(rewards.box_iou(np.array([a], float), np.array([b], float))[0, 0])


def _inside_share(part: Box, whole: Box) -> float:
    area = rewards.box_area(np.array(part, float))
    return float(rewards.box_intersection(np.array([part], float), np.array([whole], float))[0, 0] / max(area, 1e-9))


def inspection_box(gold: Box, rng: np.random.Generator, size: int = rewards.FRAME_SIZE) -> Box:
    """A box holding all of ``gold`` with a random margin on each side, at most twice its width and height, so the
    environment's evidence credit (:func:`rewards.supported_gold`) counts it."""
    x1, y1, x2, y2 = gold
    out = []
    for low, high in ((x1, x2), (y1, y2)):
        extent = high - low
        extra = int(rng.uniform(0.3, 0.95) * extent)
        before = int(rng.uniform(0.2, 0.8) * extra)
        out.append((max(0, low - before), min(size, high + extra - before)))
    (nx1, nx2), (ny1, ny2) = out
    return nx1, ny1, nx2, ny2


def outline(boxes: list[Box], gold: Box) -> tuple[Box, list[Box]] | None:
    """The answer box for ``gold`` from printed component boxes: the best single one, or the union of those lying
    mostly inside ``gold`` when it overlaps ``gold`` more; with the components used. None when no component overlaps
    ``gold``."""
    if not boxes:
        return None
    best = max(boxes, key=lambda box: _iou(box, gold))
    if _iou(best, gold) == 0:
        return None
    parts = [box for box in boxes if _inside_share(box, gold) >= OUTLINE_INSIDE]
    if len(parts) > 1:
        union = (
            min(b[0] for b in parts),
            min(b[1] for b in parts),
            max(b[2] for b in parts),
            max(b[3] for b in parts),
        )
        if _iou(union, gold) > _iou(best, gold):
            return union, parts
    return best, [best]


def _min_area(gold: Box) -> int:
    area = (gold[2] - gold[0]) * (gold[3] - gold[1])
    return 5 if area < 150 else 10 if area < 600 else 20


def best_interval(helpers: dict, gold: Box, region: Box, bright: bool) -> tuple[tuple[float, float], int, float]:
    """The threshold interval of the lesion's polarity (``bright``: [t, 1], else [DARK_FLOOR, t]) and the ``min_area``
    whose components inside ``region`` outline ``gold`` best, with that IoU."""
    min_area = _min_area(gold)
    if bright:
        candidates = [(level, 1.0) for level in THRESHOLD_LEVELS]
    else:
        candidates = [(DARK_FLOOR, level) for level in THRESHOLD_LEVELS]
    best = (candidates[0], 0.0)
    for interval in candidates:
        out = helpers["threshold_regions"](*interval, min_area, box=region)
        found = outline([tuple(r["box"]) for r in out["regions"]], gold)
        iou = _iou(found[0], gold) if found else 0.0
        if iou > best[1] + 1e-9:
            best = (interval, iou)
    return best[0], min_area, best[1]


def describe_location(box: Box, anatomy: rewards.Anatomy) -> str:
    """Where ``box`` sits in the displayed head: the image's left or right half (or the midline) and its upper,
    middle or lower part."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    rows, cols = np.flatnonzero(anatomy.foreground.any(axis=1)), np.flatnonzero(anatomy.foreground.any(axis=0))
    top, bottom = (rows[0], rows[-1] + 1) if rows.size else (0, rewards.FRAME_SIZE)
    left, right = (cols[0], cols[-1] + 1) if cols.size else (0, rewards.FRAME_SIZE)
    third = min(2, max(0, int(3 * (cy - top) / max(bottom - top, 1))))
    height = ("upper", "middle", "lower")[third]
    panel = next(
        (p for p in anatomy.panels if p.bounds[0] <= cx < p.bounds[2] and p.bounds[1] <= cy < p.bounds[3]), None
    )
    if panel is not None and panel.midline is not None:
        (px, py), (dx, dy) = panel.midline.point, panel.midline.direction
        across = (cx - px) * dy - (cy - py) * dx
    else:
        across = cx - (left + right) / 2
    if abs(across) < 0.08 * (right - left):
        return f"near the midline in the {height} part of the head"
    side = "right" if across > 0 else "left"
    return f"in the {height} part of the image's {side} half"


def _choose(rng: np.random.Generator, options: list[str] | tuple[str, ...]) -> str:
    return options[int(rng.integers(len(options)))]


def _weighted(rng: np.random.Generator, weights: dict[int, float]) -> int:
    keys = list(weights)
    return int(rng.choice(keys, p=np.array([weights[k] for k in keys]) / sum(weights.values())))


def _credited(reads: list[Read], regions: Callable[[Read], int]) -> int:
    return min(tools.CREDITED_REGIONS_PER_CELL, sum(regions(read) for read in reads))


def _pack(groups: list[list[Read]], regions: Callable[[Read], int]) -> list[list[Read]]:
    """Groups of reads as calls, a group never split, a group joining the call before it only when the environment
    still credits every region of both there (``tools.CREDITED_REGIONS_PER_CELL`` caps a cell); ``regions`` is how
    many boxed regions a read logs."""
    calls: list[list[Read]] = []
    for group in groups:
        if calls and _credited(calls[-1] + group, regions) == _credited(calls[-1], regions) + _credited(
            group, regions
        ):
            calls[-1].extend(group)
        else:
            calls.append(list(group))
    return calls


def _control_box(lesions: list[Lesion], frame: dict, anatomy: rewards.Anatomy, rng: np.random.Generator) -> Box | None:
    """A region the size of the first inspection box, on the mirror side when that misses every gold box, else a
    random head region that does; None when no such region is found."""
    region = lesions[0].region
    golds = np.array([lesion.gold for lesion in lesions], float)
    shape = anatomy.foreground.shape

    def clear(box: Box) -> bool:
        return not rewards.box_intersection(np.array([box], float), golds).any()

    try:
        mirrored = tools.mirror_box(region, frame, shape)
    except ValueError:
        mirrored = None
    if mirrored is not None and mirrored[2] - mirrored[0] > 1 and mirrored[3] - mirrored[1] > 1 and clear(mirrored):
        return mirrored
    ys, xs = np.nonzero(anatomy.foreground)
    width, height = region[2] - region[0], region[3] - region[1]
    for _ in range(64):
        pick = int(rng.integers(len(xs)))
        x1, y1 = int(xs[pick]) - width // 2, int(ys[pick]) - height // 2
        box = (max(0, x1), max(0, y1), min(shape[1], x1 + width), min(shape[0], y1 + height))
        if box[2] - box[0] > 1 and box[3] - box[1] > 1 and clear(box):
            return box
    return None


def _runs(helpers: dict, read: Read) -> bool:
    """Whether ``read``'s line runs without error on this slice (a symmetry read needs a midline)."""
    call = ast.parse(read.line).body[0].value.args[0]
    args = [ast.literal_eval(arg) for arg in call.args]
    kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
    try:
        helpers[call.func.id](*args, **kwargs)
    except ValueError:
        return False
    return True


def _split(turns: list[list[list[Read]]], max_calls: int, max_tool_turns: int) -> list[list[list[Read]]]:
    """Each turn holding more than ``max_calls`` calls cut into turns of at most that many, in order. Raises when that
    leaves more than ``max_tool_turns`` turns."""
    split = [turn[i : i + max_calls] for turn in turns for i in range(0, len(turn), max_calls)]
    if len(split) > max_tool_turns:
        raise ValueError(f"the search needs {len(split)} tool turns, above the episode's {max_tool_turns}")
    return split


def plan_episode(
    gold_xywh: list[list[float]],
    pixels: np.ndarray,
    frame: dict,
    anatomy: rewards.Anatomy,
    rng: np.random.Generator,
    max_calls: int,
    max_tool_turns: int,
) -> Plan | None:
    """The scripted search of one slice (``pixels`` in [0, 1] as a cell sees them, ``frame`` the cell's panels and
    midlines) within the environment's caps of ``max_calls`` calls a turn and ``max_tool_turns`` tool turns; None when
    the slice offers no whole-slice symmetry comparison."""
    log = tools.RegionLog()
    helpers = tools.build_helpers(pixels, frame, log)
    global_read = Read("global", None, "print(symmetry_diff())")
    if not _runs(helpers, global_read):
        return None
    golds = [tuple(int(round(v)) for v in box) for box in rewards.xywh_to_xyxy(gold_xywh)]
    if not golds:
        return _plan_negative(helpers, global_read, rng)
    lesions = []
    for gold in golds:
        region = inspection_box(gold, rng)
        bright = helpers["crop_stats"](*gold)["z_vs_head"] >= 0
        interval, min_area, _ = best_interval(helpers, gold, region, bright)
        mirror_read = Read("mirror", None, f"print(symmetry_diff({_box_text(region)}))")
        lesion = Lesion(gold, region, interval, min_area, bright, describe_location(gold, anatomy), False)
        lesion.mirror = bool(rng.random() < 0.5) and _runs(helpers, mirror_read)
        lesions.append(lesion)
    coarse_bright = sum(lesion.bright for lesion in lesions) * 2 >= len(lesions)
    level = _choose(rng, ("0.6", "0.65", "0.7", "0.75")) if coarse_bright else _choose(rng, ("0.2", "0.25", "0.3"))
    coarse_line = (
        f"print(threshold_regions({level}, 1.0))" if coarse_bright else f"print(threshold_regions(0.05, {level}))"
    )
    coarse = Read("coarse", None, coarse_line)

    def measure(k: int) -> list[Read]:
        lesion = lesions[k]
        reads = [Read("crop", k, f"print(crop_stats({_box_text(lesion.region)}))")]
        if lesion.mirror:
            reads.append(Read("mirror", k, f"print(symmetry_diff({_box_text(lesion.region)}))"))
        return reads

    def threshold(k: int) -> list[Read]:
        lesion = lesions[k]
        lo, hi = lesion.interval
        line = f"print(threshold_regions({lo}, {hi}, min_area={lesion.min_area}, box=({_box_text(lesion.region)})))"
        return [Read("threshold", k, line)]

    counts: dict[Read, int] = {}

    def regions(read: Read) -> int:
        if read not in counts:
            before = log.box_reads
            _runs(helpers, read)
            counts[read] = log.box_reads - before
        return counts[read]

    def _pack_here(groups: list[list[Read]]) -> list[list[Read]]:
        return _pack(groups, regions)

    every = range(len(lesions))
    turns_wanted = _weighted(rng, LESION_TOOL_TURNS)
    with_coarse = bool(rng.random() < 0.4)
    first = [global_read, coarse] if with_coarse else [global_read]
    control_box = _control_box(lesions, frame, anatomy, rng) if turns_wanted >= 4 else None
    control = [Read("control", None, f"print(crop_stats({_box_text(control_box)}))")] if control_box else []
    if turns_wanted == 1:
        turns = [_pack_here([first, *[measure(k) + threshold(k) for k in every]])]
        style = "direct"
    elif turns_wanted == 2:
        turns = [_pack_here([first]), _pack_here([measure(k) + threshold(k) for k in every])]
        style = "survey-outline"
    elif turns_wanted == 3 and len(lesions) > 1 and rng.random() < 0.5:
        rest = [measure(k) + threshold(k) for k in every if k]
        turns = [_pack_here([first]), _pack_here([measure(0) + threshold(0)]), _pack_here(rest)]
        style = "sequential"
    elif turns_wanted == 3 or not control:
        turns = [
            _pack_here([first]),
            _pack_here([measure(k) for k in every]),
            _pack_here([threshold(k) for k in every]),
        ]
        style = "survey-measure-outline"
    elif turns_wanted == 4:
        turns = [
            _pack_here([first]),
            _pack_here([measure(k) for k in every]),
            _pack_here([threshold(k) for k in every]),
        ]
        turns.append(_pack_here([control]))
        style = "survey-measure-outline-control"
    else:
        turns = [_pack_here([[global_read]]), _pack_here([[coarse]]), _pack_here([measure(k) for k in every])]
        turns += [_pack_here([threshold(k) for k in every]), _pack_here([control])]
        style = "survey-coarse-measure-outline-control"
    return Plan(_split(turns, max_calls, max_tool_turns), lesions, style, coarse_bright)


def _plan_negative(helpers: dict, global_read: Read, rng: np.random.Generator) -> Plan:
    """A lesion-free slice: the whole-slice comparison, then up to two of its most asymmetric cells looked at closely,
    or a coarse threshold."""
    turns_wanted = _weighted(rng, NEGATIVE_TOOL_TURNS)
    coarse = Read("coarse", None, f"print(threshold_regions({_choose(rng, ('0.6', '0.7', '0.75'))}, 1.0))")
    if turns_wanted == 1:
        reads = [global_read, coarse] if rng.random() < 0.5 else [global_read]
        return Plan([[reads]], [], "survey")
    cells = [tuple(cell["box"]) for cell in helpers["symmetry_diff"]()["most_asymmetric"]]
    if not cells:
        return Plan([[[global_read]]], [], "survey")
    flagged = []
    for cell in cells[:2]:
        mirror = Read("mirror", None, f"print(symmetry_diff({_box_text(cell)}))")
        crop = Read("flag_crop", None, f"print(crop_stats({_box_text(cell)}))")
        flagged.append(mirror if rng.random() < 0.5 and _runs(helpers, mirror) else crop)
    turns = [[[global_read]]]
    if turns_wanted == 3 and rng.random() < 0.5:
        turns.append([[coarse]])
    turns.append([flagged[:1]])
    if turns_wanted == 3 and len(turns) < 3 and len(flagged) > 1:
        turns.append([flagged[1:2]])
    return Plan(turns, [], f"survey-flagged-{len(turns)}")


def _parse_outputs(text: str) -> list[dict]:
    return [ast.literal_eval(line) for line in text.splitlines() if line.startswith("{")]


def _f2(value: float) -> str:
    return f"{value:.2f}"


def _count(n: int) -> str:
    return COUNT_WORDS[n] if n < len(COUNT_WORDS) else str(n)


class OracleTeacher:
    """Plays a :class:`Plan` as a teacher: each turn's think comments on the outputs the environment returned for the
    turn before and states the next step; the answer outlines each lesion from its threshold output and gives it a
    confidence that rises with that outline's overlap with the gold box."""

    model = "scripted-oracle"
    backend = "oracle"
    reasoning_kind = "scripted"
    carries_reasoning = False
    sampling: dict[str, float] = {}

    def __init__(self, plan: Plan, rng: np.random.Generator):
        self.plan = plan
        self.rng = rng

    def respond(self, messages: list[dict[str, Any]], tools_schema: list[dict], attempt: Attempt) -> TeacherTurn:
        turn = sum(message["role"] == "assistant" for message in messages)
        notes = self._read_last_turn(messages, turn) if turn else []
        if turn < len(self.plan.turns):
            think = " ".join([*notes, self._intent(turn)])
            calls = []
            for index, reads in enumerate(self.plan.turns[turn]):
                code = "\n".join(read.line for read in reads)
                call = {"id": f"call_{turn}_{index}", "type": "function"}
                call["function"] = {"name": "python", "arguments": json.dumps({"code": code})}
                calls.append(call)
            tokens = (len(think) + sum(len(c["function"]["arguments"]) for c in calls)) // 3 + 16
            return TeacherTurn("", calls, "tool_calls", {"completion_tokens": tokens}, reasoning=think)
        think = " ".join([*notes, self._closing()])
        text = self._answer_text()
        return TeacherTurn(
            text, [], "stop", {"completion_tokens": (len(think) + len(text)) // 3 + 16}, reasoning=think
        )

    def _read_last_turn(self, messages: list[dict[str, Any]], turn: int) -> list[str]:
        """Records the parsed outputs of turn ``turn - 1`` and returns the think sentences commenting on them."""
        last = max(i for i, message in enumerate(messages) if message["role"] == "assistant")
        replies = [message["content"] for message in messages[last + 1 :] if message["role"] == "tool"]
        calls = self.plan.turns[turn - 1]
        if len(replies) != len(calls):
            raise RuntimeError(f"turn {turn - 1} made {len(calls)} calls but {len(replies)} replies came back")
        notes = []
        for reads, reply in zip(calls, replies, strict=True):
            outputs = _parse_outputs(reply)
            if len(outputs) != len(reads):
                raise RuntimeError(f"a cell printed {len(outputs)} results for {len(reads)} reads: {reply[:300]}")
            for read, output in zip(reads, outputs, strict=True):
                self.plan.outputs.setdefault((read.kind, read.lesion), []).append(output)
                notes.append(self._comment(read, output))
        return [note for note in notes if note]

    def _comment(self, read: Read, out: dict) -> str:
        rng, lesions = self.rng, self.plan.lesions
        if read.kind == "global":
            head = f"The two hemispheres differ by a mean abs_diff of {_f2(out['abs_diff'])}"
            if not out["most_asymmetric"]:
                return f"{head}, with no cell standing out."
            top = out["most_asymmetric"][0]
            hits = [
                cell
                for cell in out["most_asymmetric"]
                if any(
                    _iou(tuple(cell["box"]), lesion.gold) > 0 or _inside_share(lesion.gold, tuple(cell["box"])) > 0
                    for lesion in lesions
                )
            ]
            if not lesions:
                return (
                    f"{head}; the most asymmetric cell is [{_box_text(tuple(top['box']))}] at abs_diff "
                    f"{_f2(top['abs_diff'])}."
                )
            if hits:
                return f"{head}, and the asymmetric cell [{_box_text(tuple(hits[0]['box']))}] lies over the finding."
            return f"{head}; the most asymmetric cells miss the finding, so I go to it directly."
        if read.kind == "coarse":
            return _choose(
                rng,
                (
                    f"The coarse threshold lists {out['count']} components.",
                    f"The coarse threshold gives {out['count']} components, mostly normal tissue.",
                ),
            )
        if read.kind in ("crop", "control", "flag_crop"):
            z = out["z_vs_head"]
            box = _box_text(tuple(out["box"]))
            if read.kind == "control":
                return f"For comparison, the control region [{box}] reads z_vs_head {_f2(z)}."
            if read.kind == "flag_crop":
                return f"The flagged cell [{box}] reads z_vs_head {_f2(z)} with mean {_f2(out['mean'])}, no discrete focus."
            lesion = lesions[read.lesion]
            signed = z if lesion.bright else -z
            tone = "brighter" if lesion.bright else "darker"
            feel = (
                f"clearly {tone} than the head average"
                if signed > 1
                else f"{tone} than the head average"
                if signed > 0.3
                else "so the box mixes the focus with the tissue around it"
            )
            return f"[{box}] reads z_vs_head {_f2(z)}, {feel} (median {_f2(out['median'])}, p95 {_f2(out['p95'])})."
        if read.kind == "mirror":
            diff = out["mean_diff"]
            sense = "about the same as" if abs(diff) < 0.02 else "brighter than" if diff > 0 else "darker than"
            if read.lesion is None:
                return (
                    f"Against its mirror the flagged cell has mean_diff {_f2(diff)} and correlation "
                    f"{_f2(out['correlation'])}: no discrete focus."
                )
            return f"It is {sense} its mirror [{_box_text(tuple(out['mirror_box']))}], mean_diff {_f2(diff)}."
        lesion = lesions[read.lesion]
        found = outline([tuple(r["box"]) for r in out["regions"]], lesion.gold)
        if found is None:
            return "The threshold finds no component over the focus, so it is left out."
        box, parts = found
        if len(parts) > 1:
            pieces = " and ".join(f"[{_box_text(part)}]" for part in parts)
            return f"The threshold splits the focus into {pieces}; together they span [{_box_text(box)}]."
        return f"The threshold outlines the focus as [{_box_text(box)}]."

    def _intent(self, turn: int) -> str:
        plan, rng = self.plan, self.rng
        kinds = {read.kind for reads in plan.turns[turn] for read in reads}
        if turn == 0:
            return self._opening(kinds)
        if kinds == {"coarse"}:
            tissue = "bright" if plan.coarse_bright else "dark"
            return f"Next, a coarse threshold of the {tissue} tissue to see what stands out."
        if kinds <= {"control"}:
            return _choose(rng, ("Check a control region before answering.", "One control region, then answer."))
        if kinds <= {"mirror", "flag_crop"}:
            return _choose(rng, ("Look closer at that cell.", "Measure that cell before calling the slice normal."))
        lesions_here = sorted({read.lesion for reads in plan.turns[turn] for read in reads if read.lesion is not None})
        which = "it" if len(lesions_here) == 1 else "each one"
        if turn > 1 and plan.style == "sequential":
            more = _count(len(lesions_here))
            return f"Keep searching after the first finding: {more} more {self._focus_word(len(lesions_here))} to measure and outline."
        if "threshold" in kinds and ("crop" in kinds or "mirror" in kinds):
            return f"Measure {which} in a box around it and outline it with a threshold inside that box."
        if "threshold" in kinds:
            return f"Outline {which} with a threshold inside its box."
        mirror = any(lesion.mirror for k in lesions_here for lesion in [plan.lesions[k]])
        return f"Measure {which} in a box around it" + (" and compare with the mirror side." if mirror else ".")

    def _focus_word(self, n: int) -> str:
        return "focus" if n == 1 else "foci"

    def _opening(self, kinds: set[str]) -> str:
        plan, rng = self.plan, self.rng
        coarse = " and a coarse threshold" if "coarse" in kinds else ""
        if not plan.lesions:
            return _choose(
                rng,
                (
                    f"No focal abnormality stands out on the image. Confirm with a whole-slice symmetry comparison{coarse}.",
                    f"The slice looks symmetric with no discrete focus. Check both hemispheres with symmetry_diff(){coarse}.",
                ),
            )
        first = plan.lesions[0]
        tone = "bright" if first.bright else "dark"
        others = len(plan.lesions) - 1
        extra = f", and {_count(others)} more {self._focus_word(others)} elsewhere" if others else ""
        seen = f"There is a {tone} focus {first.where}{extra}."
        if plan.style == "direct":
            return f"{seen} Measure and outline {'it' if not others else 'each one'} directly, with a whole-slice symmetry check{coarse}."
        return f"{seen} Start with a whole-slice comparison of the two hemispheres{coarse}."

    def _closing(self) -> str:
        if not self.plan.lesions:
            return _choose(
                self.rng,
                (
                    "Both hemispheres are examined and nothing focal stands out. The slice is normal.",
                    "Both sides were compared; no lesion. Empty answer.",
                ),
            )
        n = len(self._outlines())
        if n == 0:
            return "No threshold outlined a focus."
        return _choose(
            self.rng,
            (
                f"{'The focus is' if n == 1 else 'Both foci are' if n == 2 else 'All ' + _count(n) + ' foci are'} outlined. "
                "Write the answer.",
                "Each finding has an outline from its threshold. Answer with those boxes.",
            ),
        )

    def _outlines(self) -> list[tuple[int, Box, float]]:
        """(lesion, answer box, IoU with its gold box) of each outlined lesion, a box once, the best
        ``rewards.MAX_ANSWER_BOXES`` by IoU, in lesion order."""
        found: dict[Box, tuple[int, float]] = {}
        for k, lesion in enumerate(self.plan.lesions):
            out = self.plan.outputs.get(("threshold", k))
            result = outline([tuple(r["box"]) for r in out[0]["regions"]], lesion.gold) if out else None
            if result is not None and result[0] not in found:
                found[result[0]] = (k, _iou(result[0], lesion.gold))
        best = sorted(found.items(), key=lambda item: -item[1][1])[: rewards.MAX_ANSWER_BOXES]
        return sorted(((k, box, iou) for box, (k, iou) in best), key=lambda item: item[0])

    def _answer_text(self) -> str:
        plan = self.plan
        boxes, lines = [], []
        for k, box, iou in self._outlines():
            lesion = plan.lesions[k]
            confidence = round(float(np.clip(0.45 + 0.5 * iou + self.rng.uniform(-0.04, 0.04), 0.3, 0.97)), 2)
            boxes.append({"box": list(box), "confidence": confidence})
            crop = plan.outputs.get(("crop", k))
            z = crop[0]["z_vs_head"] if crop else 0.0
            evidence = f", z_vs_head {_f2(z)}" if (z if lesion.bright else -z) > 0.3 else ""
            tone = "bright" if lesion.bright else "dark"
            lines.append(f"A {tone} lesion {lesion.where}: [{_box_text(box)}]{evidence}.")
        payload = json.dumps({"boxes": boxes, "search_complete": True})
        if not boxes:
            summary = "Both hemispheres examined; no focal lesion on this slice."
        else:
            summary = (
                f"{_count(len(boxes)).capitalize()} {'lesion' if len(boxes) == 1 else 'lesions'} found. "
                + " ".join(lines)
            )
        return f"{summary}\n\n```json\n{payload}\n```"


def _image_rank(seed: int, image: str) -> str:
    return hashlib.sha256(f"{seed}:{image}".encode()).hexdigest()


def episode_rng(seed: int, image: str) -> np.random.Generator:
    return np.random.default_rng(int(_image_rank(seed, image)[:16], 16))


def play_row(env: Any, protocol: episodes.StudentProtocol, row: dict, seed: int) -> dict[str, Any]:
    """The raw record of the oracle's episode on ``row`` through ``env`` (the student's environment), as the teacher
    stage writes one, plus the stratum, the lesion count and the plan's style and tool turns."""
    path = row[protocol.images_field]
    image, _ = decode_slice(episodes.image_data_uri(path), rewards.FRAME_SIZE)
    anatomy = rewards.build_anatomy(image)
    pixels = (image / np.float32(255)).astype(np.float32)
    rng = episode_rng(seed, path)
    plan = plan_episode(
        row[protocol.gold_field],
        pixels,
        panel_frame(anatomy),
        anatomy,
        rng,
        env.max_tool_calls_per_turn,
        env.max_turns - 1,
    )
    attempt = Attempt(0, seed=seed, temperature=0.0)
    if plan is None:
        record = episodes.episode_record(row, protocol, attempt, OracleTeacher, crash="no whole-slice symmetry")
        style = {"style": None, "tool_turns": 0}
    else:
        record = episodes.play_teacher_episode(env, protocol, OracleTeacher(plan, rng), row, attempt)
        style = {"style": plan.style, "tool_turns": len(plan.turns)}
    return record | {"stratum": sampling.stratum_of(row), "box_count": row["box_count"], "oracle": style}


def build_oracle_environment(protocol: episodes.StudentProtocol) -> Any:
    """The student's environment with its cells on the local subprocess backend, which runs them unconfined: the cells
    are the oracle's own code. Raises while a credential is in this process's environment."""
    config = protocol.environment.to_env_config()
    config.pop("sandbox_options", None)
    config.update(sandbox_backend="local", allow_unisolated_sandbox=True)
    return build_environment(protocol.environment.environment_type, config)


def _start_worker(protocol: episodes.StudentProtocol) -> None:
    for name in [name for name in os.environ if is_credential(name)]:
        del os.environ[name]
    worker_state["env"] = build_oracle_environment(protocol)
    worker_state["protocol"] = protocol


def _play_in_worker(row: dict, seed: int) -> dict[str, Any]:
    protocol = worker_state["protocol"]
    try:
        return play_row(worker_state["env"], protocol, row, seed)
    except Exception:  # a planning fault is recorded as the episode's crash, never fatal to the run
        crash = redact(traceback.format_exc(limit=12))
        record = episodes.episode_record(
            row, protocol, Attempt(0, seed=seed, temperature=0.0), OracleTeacher, crash=crash
        )
        return record | {"stratum": sampling.stratum_of(row), "box_count": row["box_count"], "oracle": {}}


def _cap_negatives(records: list[dict], allowed: int) -> list[dict]:
    """``records`` with at most ``allowed`` lesion-free ones, chosen as :func:`selection.cap_lesion_free` chooses."""
    lesion = sum(bool(r["box_count"]) for r in records)
    if not allowed or not lesion:
        negatives = [r for r in records if not r["box_count"]][:allowed]
        return [r for r in records if r["box_count"] or any(r is n for n in negatives)]
    return selection.cap_lesion_free(records, allowed / (allowed + lesion))


def build(
    output_id: str,
    teacher_export: str,
    seed: int,
    workers: int,
    limit: int,
    lesion_free_fraction: float,
    min_outcome: float,
    negative_min_outcome: float,
    *,
    commit: Callable[[], None],
) -> dict:
    """One oracle episode per training slice (``limit`` > 0: a stratified sample of that many), graded by the
    environment and kept under the teacher's acceptance checks, mixed with the teacher export ``teacher_export`` with
    lesion-free rows capped at ``lesion_free_fraction`` of the mix, under /runs/warmstart/<output_id>/: sft.jsonl and
    sft_meta.jsonl (shuffled, line-aligned), oracle_raw.jsonl, rejections.jsonl and stats.json."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("medimg").setLevel(logging.INFO)
    out = stages.OUT / output_id
    out.mkdir(parents=True, exist_ok=True)
    protocol = episodes.load_protocol(stages.REPO / STUDENT_CONFIG)
    rows = stages.training_rows()
    teacher_rows = stages.read_jsonl(stages.OUT / teacher_export / "sft.jsonl")
    teacher_meta = stages.read_jsonl(stages.OUT / teacher_export / "sft_meta.jsonl")
    off_split = sorted({meta["image"] for meta in teacher_meta} - {row["image"] for row in rows})
    if off_split:
        raise ValueError(f"{teacher_export} holds {len(off_split)} images off the train split, e.g. {off_split[0]}")
    if limit:
        rows = sampling.stratified_sample(rows, limit, seed=seed)
    rows.sort(key=lambda row: _image_rank(seed, row["image"]))
    with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=(protocol,)) as pool:
        records = []
        for record in pool.map(_play_in_worker, rows, [seed] * len(rows), chunksize=4):
            records.append(record)
            if len(records) % 250 == 0:
                logger.info("%d/%d oracle episodes played", len(records), len(rows))
    stages.write_jsonl(out / "oracle_raw.jsonl", records)
    commit()

    student, tokenizer = stages.student_tokenizer(protocol)
    criteria = selection.Criteria(
        max_turn_tokens=protocol.max_turn_tokens,
        max_think_tokens=protocol.max_think_tokens,
        max_episode_tokens=protocol.max_episode_tokens,
        min_outcome=min_outcome,
        negative_min_outcome=negative_min_outcome,
    )
    found = [selection.rejections(record, criteria, tokenizer, "raw") for record in records]
    accepted = [record for record, why in zip(records, found, strict=True) if not why]
    teacher_negatives = sum(meta["stratum"].split("/")[2] == "neg" for meta in teacher_meta)
    lesion_rows = sum(bool(r["box_count"]) for r in accepted) + len(teacher_meta) - teacher_negatives
    allowed = max(0, int(lesion_free_fraction * lesion_rows / (1 - lesion_free_fraction)) - teacher_negatives)
    kept = _cap_negatives(accepted, allowed)

    mixed = [
        (export.sft_row(r, "raw"), export.sft_meta(r, "raw") | {"think": ORACLE_THINK, "source": "oracle"})
        for r in kept
    ]
    mixed += [(row, meta | {"source": "teacher"}) for row, meta in zip(teacher_rows, teacher_meta, strict=True)]
    random.Random(seed).shuffle(mixed)
    stages.write_jsonl(out / "sft.jsonl", [row for row, _ in mixed])
    stages.write_jsonl(out / "sft_meta.jsonl", [meta for _, meta in mixed])
    stages.write_jsonl(
        out / "rejections.jsonl",
        [
            {
                "image": r["image"],
                "stratum": r["stratum"],
                "oracle": r["oracle"],
                "reasons": list(why),
                "details": {reason: detail for reason, detail in why.items() if detail is not None},
            }
            for r, why in zip(records, found, strict=True)
            if why
        ],
    )
    metas = [meta for _, meta in mixed]
    kept_lesion = [r for r in kept if r["box_count"]]
    stats = {
        "output_id": output_id,
        "teacher_export": teacher_export,
        "seed": seed,
        "criteria": asdict(criteria),
        "lengths_measured_with": {"tokenizer": student, "chat_template": protocol.chat_template},
        "think_content": {"oracle": ORACLE_THINK, "teacher": export.THINK_CONTENT["raw"]},
        "rows": len(mixed),
        "lesion_free_fraction": round(sum(m["stratum"].split("/")[2] == "neg" for m in metas) / len(metas), 4),
        "rows_by_source": dict(Counter(m["source"] for m in metas)),
        "rows_by_source_and_lesions": dict(
            sorted(Counter(f"{m['source']}/{m['stratum'].split('/')[2]}" for m in metas).items())
        ),
        "rows_by_source_and_dataset": dict(
            sorted(Counter(f"{m['source']}/{m['stratum'].split('/')[0]}" for m in metas).items())
        ),
        "rows_by_stratum": dict(sorted(Counter(m["stratum"] for m in metas).items())),
        "oracle_lesion_free_dropped_by_cap": len(accepted) - len(kept),
        "oracle_kept_styles": dict(Counter(r["oracle"]["style"] for r in kept).most_common()),
        "oracle_kept_tool_turns": dict(sorted(Counter(r["oracle"]["tool_turns"] for r in kept).items())),
        "oracle_kept_lesion_mean": {
            name: round(float(np.mean([r["info"]["localiser_metrics"][name] for r in kept_lesion])), 4)
            for name in ("r_out", "r_evidence", "recall30", "fp30")
        }
        if kept_lesion
        else {},
        "oracle": selection.selection_stats(
            records, [list(why) for why in found], kept, dict(Counter(r["stratum"] for r in records))
        ),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    commit()
    return stats

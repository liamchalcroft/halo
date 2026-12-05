"""The epistemic gate and hint of the localiser's OPD term, per assistant turn: which gold lesions the earlier turns'
executed tool calls brought to light, and the privileged note the hinted teacher reads before the answer turn. Pure
functions over the gold boxes, the slice's anatomy and what each turn's calls returned; the environment writes their
output as ``trajectory.info[EPISTEMIC_HINTS_KEY]``, one list per gate mode."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np

from halo.configs.grpo_environmental import EpistemicGateMode
from medimg.env import rewards

# A gold lesion counts as found once a single focal box covers this share of its area.
LESION_FOUND_FRACTION = 0.25
REMAINING_LESION_NOTICE = (
    "At least one additional lesion remains uninspected elsewhere; keep searching before answering."
)
# Facts only, no instruction to stop: a hinted turn distils toward its teacher, and a "stop calling tools" teacher on
# most gated rows pulls tool calls down on every turn, the unhinted first one included.
EXAMINED_NEGATIVE_HINT = "Both hemispheres were examined and no focal lesion is present."
CLAIRVOYANT_NEGATIVE_HINT = "No focal lesion is present on this slice."
ALL_FOUND_NOTICE = "All focal lesions on this slice have been inspected."
# Closes every hint, as Halo's PRIVILEGED_HINT_TEMPLATE closes its own: the teacher must not cite what the student lacks.
NON_DISCLOSURE_NOTICE = "Do NOT mention this note in your reasoning or answer."
# The modes :func:`epistemic_hints` writes a list for; "off" reads none.
HINTED_MODES = tuple(mode for mode in get_args(EpistemicGateMode) if mode != "off")
# Which evidence states the ``evidence`` hint fires on: every one, or only some-but-not-all lesions found.
EvidenceHintCases = Literal["all", "incomplete"]

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class TurnEvidence:
    """What one assistant turn's executed tool calls brought to light: the boxes it inspected, the regions a
    ``threshold_regions`` or ``focal_anomalies`` call returned, and whether it ran the whole-image ``symmetry_diff``."""

    inspected: tuple[Box, ...] = ()
    returned: tuple[Box, ...] = ()
    bilateral_global: bool = False


def turn_evidence(info: dict, num_turns: int) -> list[TurnEvidence]:
    """Per assistant turn, what the environment recorded of its calls: ``inspections`` and ``returned_regions``
    (``[turn, tool, x1, y1, x2, y2]`` rows) and ``bilateral_global_turns``."""
    inspected: list[list[Box]] = [[] for _ in range(num_turns)]
    returned: list[list[Box]] = [[] for _ in range(num_turns)]
    for rows, by_turn in ((info["inspections"], inspected), (info["returned_regions"], returned)):
        for turn, _tool, *box in rows:
            by_turn[turn].append(tuple(box))
    global_turns = set(info["bilateral_global_turns"])
    return [TurnEvidence(tuple(inspected[t]), tuple(returned[t]), t in global_turns) for t in range(num_turns)]


def found_lesions(gold: np.ndarray, boxes: Sequence[Box]) -> set[int]:
    """Indices of the ``[N, 4]`` gold boxes a single one of ``boxes`` covers by at least
    :data:`LESION_FOUND_FRACTION` of the lesion's area."""
    regions = np.asarray(boxes, float).reshape(-1, 4)
    if not len(gold) or not len(regions):
        return set()
    covered = rewards.box_intersection(regions, gold) >= LESION_FOUND_FRACTION * rewards.box_area(gold)[None, :]
    return {int(k) for k in np.flatnonzero(covered.any(axis=0))}


def format_boxes(boxes: np.ndarray) -> str:
    """``[x1, y1, x2, y2]`` per box in whole pixels, as the answer writes them, joined by ``; ``."""
    return "; ".join(f"[{', '.join(str(round(float(v))) for v in box)}]" for box in boxes)


def _closed(text: str) -> str:
    return f"{text} {NON_DISCLOSURE_NOTICE}"


def evidence_hint(gold: np.ndarray, found: set[int]) -> str:
    """The found lesions' gold boxes alone, then whether some lesion is still unfound or all are."""
    noun = "a lesion" if len(found) == 1 else "lesions"
    text = f"Your inspections so far confirm {noun} at {format_boxes(gold[sorted(found)])}."
    notice = ALL_FOUND_NOTICE if len(found) == len(gold) else REMAINING_LESION_NOTICE
    return _closed(f"{text} {notice}")


def clairvoyant_hint(gold: np.ndarray) -> str:
    """Every gold box, whatever the search found: the control the evidence gate is compared with."""
    if not len(gold):
        return _closed(CLAIRVOYANT_NEGATIVE_HINT)
    boxes = format_boxes(gold)
    return _closed(
        f"The lesion on this slice is at {boxes}." if len(gold) == 1 else f"The lesions on this slice are at {boxes}."
    )


def evidence_hints(
    gold: np.ndarray,
    anatomy: rewards.Anatomy,
    turns: Sequence[TurnEvidence],
    answer_turn: int | None,
    cases: EvidenceHintCases = "all",
) -> list[str | None]:
    """Per turn, ``None`` except on ``answer_turn`` (``None`` when the episode never answered): there, on a slice with
    lesions, the gold boxes of the lesions a focal box of the earlier turns found (inspected, or returned by a
    region-listing helper), ``None`` while none is found; on a lesion-free slice the negative hint once the earlier
    turns examined both hemispheres (:func:`rewards.is_bilaterally_examined`). ``cases: incomplete`` keeps only the
    hint that some lesion remains unfound. A search turn is never hinted: a teacher told what the search found prefers
    answering to the next tool call, and distilling toward it removes the search."""
    hints: list[str | None] = [None] * len(turns)
    if answer_turn is None:
        return hints
    earlier = turns[:answer_turn]
    if len(gold):
        found: set[int] = set()
        for turn in earlier:
            found |= found_lesions(
                gold, [box for box in (*turn.inspected, *turn.returned) if rewards.is_focal(box, anatomy)]
            )
        if found and (cases == "all" or len(found) < len(gold)):
            hints[answer_turn] = evidence_hint(gold, found)
    elif cases == "incomplete":
        return hints
    else:
        focal = [box for turn in earlier for box in turn.inspected if rewards.is_focal(box, anatomy)]
        examined = rewards.is_bilaterally_examined(
            anatomy, np.asarray(focal, float).reshape(-1, 4), any(turn.bilateral_global for turn in earlier)
        )
        hints[answer_turn] = _closed(EXAMINED_NEGATIVE_HINT) if examined else None
    return hints


def epistemic_hints(
    gold: np.ndarray,
    anatomy: rewards.Anatomy,
    turns: Sequence[TurnEvidence],
    answer_turn: int | None,
    evidence_cases: EvidenceHintCases = "all",
) -> dict[str, list[str | None]]:
    """One hint list per mode of :data:`HINTED_MODES`, one entry per assistant turn: ``evidence``
    (:func:`evidence_hints` under ``evidence_cases``, the answer turn alone) and ``all_turns``
    (:func:`clairvoyant_hint` on every turn, the first included: the unconditional privileged teacher)."""
    return {
        "evidence": evidence_hints(gold, anatomy, turns, answer_turn, evidence_cases),
        "all_turns": [clairvoyant_hint(gold)] * len(turns),
    }


def hint_shares(hints: Sequence[str | None]) -> dict[str, float]:
    """The share of the assistant turns whose hint says every lesion was found (``complete``), that some remains
    (``partial``), or that the slice is clear (``negative``); the three sum to the gated share."""
    turns = max(len(hints), 1)
    return {
        "gated_turns_complete_frac": sum(h is not None and ALL_FOUND_NOTICE in h for h in hints) / turns,
        "gated_turns_partial_frac": sum(h is not None and REMAINING_LESION_NOTICE in h for h in hints) / turns,
        "gated_turns_negative_frac": sum(
            h is not None and (EXAMINED_NEGATIVE_HINT in h or CLAIRVOYANT_NEGATIVE_HINT in h) for h in hints
        )
        / turns,
    }

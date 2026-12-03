from typing import get_args

import numpy as np
import pytest

from halo.configs.grpo_environmental import EpistemicGateMode
from medimg.env import epistemic, rewards
from medimg.env.epistemic import (
    ALL_FOUND_NOTICE,
    CLAIRVOYANT_NEGATIVE_HINT,
    EXAMINED_NEGATIVE_HINT,
    NON_DISCLOSURE_NOTICE,
    REMAINING_LESION_NOTICE,
    TurnEvidence,
    epistemic_hints,
    evidence_hints,
    found_lesions,
    hint_shares,
)
from medimg.tests.brains import synthetic_brain

LEFT = (150, 200, 180, 230)
RIGHT = (300, 260, 320, 280)
# Each side of the synthetic head examined by a focal box (as in test_rewards' bilateral cases).
LEFT_LOOK = (100, 150, 230, 320)
RIGHT_LOOK = (250, 150, 380, 320)


@pytest.fixture(scope="module")
def anatomy() -> rewards.Anatomy:
    return rewards.build_anatomy(synthetic_brain(lesions=(LEFT, RIGHT)))


@pytest.fixture(scope="module")
def clean_anatomy() -> rewards.Anatomy:
    return rewards.build_anatomy(synthetic_brain())


def gold(*boxes) -> np.ndarray:
    return np.array(boxes, float).reshape(-1, 4)


def closed(text: str) -> str:
    return f"{text} {NON_DISCLOSURE_NOTICE}"


FOUND_LEFT = "Your inspections so far confirm a lesion at [150, 200, 180, 230]."
BOTH = "[150, 200, 180, 230]; [300, 260, 320, 280]"


def test_the_hint_lists_are_written_for_exactly_the_gated_modes(anatomy):
    hints = epistemic_hints(gold(LEFT), anatomy, [TurnEvidence()] * 3)
    assert set(hints) == {mode for mode in get_args(EpistemicGateMode) if mode != "off"} == set(epistemic.HINTED_MODES)
    assert all(len(turns) == 3 for turns in hints.values())


def test_evidence_never_hints_turn_zero_while_the_control_hints_every_turn(anatomy, clean_anatomy):
    """Turn 0 has no earlier tool output to ground an evidence hint in; the clairvoyant control is unconditional."""
    covering = TurnEvidence(inspected=(LEFT, RIGHT), bilateral_global=True)
    for slice_gold, slice_anatomy in ((gold(LEFT, RIGHT), anatomy), (gold(), clean_anatomy)):
        hints = epistemic_hints(slice_gold, slice_anatomy, [covering, covering])
        assert hints["evidence"][0] is None and hints["evidence"][1] is not None
        assert hints["all_turns"][0] is not None and hints["all_turns"][0] == hints["all_turns"][1]


def test_every_hint_closes_with_the_non_disclosure_notice(anatomy, clean_anatomy):
    covering = [TurnEvidence(inspected=(LEFT,), bilateral_global=True), TurnEvidence(inspected=(RIGHT,))] * 2
    for slice_gold, slice_anatomy in ((gold(LEFT, RIGHT), anatomy), (gold(), clean_anatomy)):
        for hints in epistemic_hints(slice_gold, slice_anatomy, covering).values():
            assert all(hint.endswith(NON_DISCLOSURE_NOTICE) for hint in hints if hint is not None)


def test_a_lesion_counts_as_found_only_from_a_quarter_of_its_area():
    box = gold(LEFT)  # 30 x 30
    assert found_lesions(box, [(150, 200, 180, 208)]) == {0}  # 30 x 8 of 900 = 27 percent
    assert found_lesions(box, [(150, 200, 180, 206)]) == set()  # 20 percent
    # Two boxes each under a quarter do not add up: one inspection must cover it.
    assert found_lesions(box, [(150, 200, 180, 206), (150, 206, 180, 212)]) == set()


def test_partial_coverage_reveals_only_the_found_lesion_and_says_the_search_is_not_over(anatomy):
    turns = [TurnEvidence(inspected=((140, 190, 190, 240),)), TurnEvidence(), TurnEvidence()]
    hints = evidence_hints(gold(LEFT, RIGHT), anatomy, turns)
    assert hints[0] is None
    assert hints[1] == hints[2] == closed(f"{FOUND_LEFT} {REMAINING_LESION_NOTICE}")
    assert "300" not in hints[1], "an unfound lesion's box must never reach the hint"


def test_every_lesion_covered_reveals_all_and_says_so(anatomy):
    turns = [TurnEvidence(inspected=(LEFT,)), TurnEvidence(returned=(RIGHT,)), TurnEvidence()]
    hints = evidence_hints(gold(LEFT, RIGHT), anatomy, turns)
    assert REMAINING_LESION_NOTICE in hints[1] and "[300" not in hints[1]
    assert hints[2] == closed(f"Your inspections so far confirm lesions at {BOTH}. {ALL_FOUND_NOTICE}")


def test_a_turns_own_inspection_hints_only_the_turns_after_it(anatomy):
    turns = [TurnEvidence(), TurnEvidence(), TurnEvidence(inspected=(LEFT,)), TurnEvidence()]
    assert [hint is not None for hint in evidence_hints(gold(LEFT), anatomy, turns)] == [False, False, False, True]


def test_a_whole_frame_read_or_region_finds_nothing(anatomy):
    """A non-focal box covers every lesion, so a whole-image call would leak the answer."""
    turns = [TurnEvidence(inspected=((0, 0, 480, 480),), returned=((0, 0, 480, 480),)), TurnEvidence()]
    assert evidence_hints(gold(LEFT), anatomy, turns) == [None, None]


def test_a_returned_region_finds_a_lesion_as_an_inspection_does(anatomy):
    turns = [TurnEvidence(returned=((148, 198, 182, 232),)), TurnEvidence()]
    assert evidence_hints(gold(LEFT), anatomy, turns)[1] == closed(f"{FOUND_LEFT} {ALL_FOUND_NOTICE}")


@pytest.mark.parametrize(
    ("turns", "hinted"),
    [
        ([TurnEvidence(inspected=(LEFT_LOOK,)), TurnEvidence(), TurnEvidence()], [False, False, False]),
        (
            [TurnEvidence(inspected=(LEFT_LOOK,)), TurnEvidence(inspected=(RIGHT_LOOK,)), TurnEvidence()],
            [False, False, True],
        ),
        ([TurnEvidence(bilateral_global=True), TurnEvidence()], [False, True]),
        ([TurnEvidence(inspected=((0, 0, 480, 480),)), TurnEvidence()], [False, False]),
    ],
    ids=["one-side", "both-sides-by-turn-2", "global-symmetry", "whole-frame"],
)
def test_a_lesion_free_slice_is_hinted_once_both_hemispheres_were_examined(clean_anatomy, turns, hinted):
    expected = [closed(EXAMINED_NEGATIVE_HINT) if on else None for on in hinted]
    assert evidence_hints(gold(), clean_anatomy, turns) == expected


def test_all_turns_hints_every_turn_with_every_gold_box(anatomy, clean_anatomy):
    hints = epistemic_hints(gold(LEFT, RIGHT), anatomy, [TurnEvidence()] * 3)["all_turns"]
    assert hints == [closed(f"The lesions on this slice are at {BOTH}.")] * 3
    one = epistemic_hints(gold(LEFT), anatomy, [TurnEvidence()] * 2)["all_turns"]
    assert one == [closed("The lesion on this slice is at [150, 200, 180, 230].")] * 2
    clear = epistemic_hints(gold(), clean_anatomy, [TurnEvidence()] * 2)["all_turns"]
    assert clear == [closed(CLAIRVOYANT_NEGATIVE_HINT)] * 2


def test_the_evidence_mode_gates_off_turns_the_clairvoyant_control_hints(anatomy):
    hints = epistemic_hints(gold(LEFT), anatomy, [TurnEvidence()] * 3)
    assert hints["evidence"] == [None, None, None] and all(hints["all_turns"])


def test_the_hint_shares_split_the_gated_turns_by_what_their_hint_says(anatomy, clean_anatomy):
    turns = [TurnEvidence(inspected=(LEFT,)), TurnEvidence(inspected=(RIGHT,)), TurnEvidence(), TurnEvidence()]
    shares = hint_shares(evidence_hints(gold(LEFT, RIGHT), anatomy, turns))
    assert shares == {
        "gated_turns_complete_frac": 0.5,
        "gated_turns_partial_frac": 0.25,
        "gated_turns_negative_frac": 0.0,
    }
    clear = hint_shares(evidence_hints(gold(), clean_anatomy, [TurnEvidence(bilateral_global=True), TurnEvidence()]))
    assert clear["gated_turns_negative_frac"] == 0.5 and clear["gated_turns_complete_frac"] == 0.0
    assert hint_shares([]) == dict.fromkeys(shares, 0.0)


def test_the_recorded_calls_are_read_per_turn(anatomy):
    info = {
        "inspections": [[0, "crop_stats", 10, 10, 40, 40], [2, "window", *LEFT]],
        "returned_regions": [[1, "focal_anomalies", *RIGHT]],
        "bilateral_global_turns": [2],
    }
    turns = epistemic.turn_evidence(info, 4)
    assert turns == [
        TurnEvidence(inspected=((10, 10, 40, 40),)),
        TurnEvidence(returned=(RIGHT,)),
        TurnEvidence(inspected=(LEFT,), bilateral_global=True),
        TurnEvidence(),
    ]
    hints = evidence_hints(gold(LEFT, RIGHT), anatomy, turns)
    assert hints[:2] == [None, None] and REMAINING_LESION_NOTICE in hints[2] and "[300" in hints[2]
    assert ALL_FOUND_NOTICE in hints[3]


@pytest.mark.parametrize(
    "text", [ALL_FOUND_NOTICE, EXAMINED_NEGATIVE_HINT, CLAIRVOYANT_NEGATIVE_HINT], ids=["all_found", "examined", "clairvoyant"]
)
def test_a_hint_states_facts_and_never_tells_the_turn_to_stop(text):
    lowered = text.lower()
    assert "stop" not in lowered and "conclude" not in lowered

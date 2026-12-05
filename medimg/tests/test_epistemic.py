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


def last(turns) -> int:
    return len(turns) - 1


def test_the_hint_lists_are_written_for_exactly_the_gated_modes(anatomy):
    hints = epistemic_hints(gold(LEFT), anatomy, [TurnEvidence()] * 3, 2)
    assert set(hints) == {mode for mode in get_args(EpistemicGateMode) if mode != "off"} == set(epistemic.HINTED_MODES)
    assert all(len(turns) == 3 for turns in hints.values())


def test_evidence_hints_only_the_answer_turn_while_the_control_hints_every_turn(anatomy, clean_anatomy):
    """A search turn is never hinted, even once every lesion is found: it competes with the next tool call."""
    covering = TurnEvidence(inspected=(LEFT, RIGHT, LEFT_LOOK, RIGHT_LOOK), bilateral_global=True)
    for slice_gold, slice_anatomy in ((gold(LEFT, RIGHT), anatomy), (gold(), clean_anatomy)):
        hints = epistemic_hints(slice_gold, slice_anatomy, [covering] * 4, 3)
        assert hints["evidence"][:3] == [None] * 3 and hints["evidence"][3] is not None
        assert all(hint is not None for hint in hints["all_turns"])


def test_an_episode_that_never_answered_is_not_hinted(anatomy):
    turns = [TurnEvidence(inspected=(LEFT,))] * 3
    assert evidence_hints(gold(LEFT), anatomy, turns, None) == [None, None, None]


def test_an_answer_on_the_first_turn_has_no_evidence_to_be_hinted_with(anatomy, clean_anatomy):
    assert evidence_hints(gold(LEFT), anatomy, [TurnEvidence(inspected=(LEFT,))], 0) == [None]
    assert evidence_hints(gold(), clean_anatomy, [TurnEvidence(bilateral_global=True)], 0) == [None]


def test_every_hint_closes_with_the_non_disclosure_notice(anatomy, clean_anatomy):
    covering = [TurnEvidence(inspected=(LEFT,), bilateral_global=True), TurnEvidence(inspected=(RIGHT,))] * 2
    for slice_gold, slice_anatomy in ((gold(LEFT, RIGHT), anatomy), (gold(), clean_anatomy)):
        for hints in epistemic_hints(slice_gold, slice_anatomy, covering, last(covering)).values():
            assert all(hint.endswith(NON_DISCLOSURE_NOTICE) for hint in hints if hint is not None)


def test_a_lesion_counts_as_found_only_from_a_quarter_of_its_area():
    box = gold(LEFT)  # 30 x 30
    assert found_lesions(box, [(150, 200, 180, 208)]) == {0}  # 30 x 8 of 900 = 27 percent
    assert found_lesions(box, [(150, 200, 180, 206)]) == set()  # 20 percent
    # Two boxes each under a quarter do not add up: one inspection must cover it.
    assert found_lesions(box, [(150, 200, 180, 206), (150, 206, 180, 212)]) == set()


def test_a_premature_answer_reveals_only_the_found_lesion_and_says_the_search_is_not_over(anatomy):
    turns = [TurnEvidence(inspected=((140, 190, 190, 240),)), TurnEvidence(), TurnEvidence()]
    hints = evidence_hints(gold(LEFT, RIGHT), anatomy, turns, 2)
    assert hints[:2] == [None, None]
    assert hints[2] == closed(f"{FOUND_LEFT} {REMAINING_LESION_NOTICE}")
    assert "300" not in hints[2], "an unfound lesion's box must never reach the hint"


def test_an_answer_after_every_lesion_was_covered_reveals_all_and_says_so(anatomy):
    turns = [TurnEvidence(inspected=(LEFT,)), TurnEvidence(returned=(RIGHT,)), TurnEvidence()]
    hints = evidence_hints(gold(LEFT, RIGHT), anatomy, turns, 2)
    assert hints == [None, None, closed(f"Your inspections so far confirm lesions at {BOTH}. {ALL_FOUND_NOTICE}")]


def test_the_answer_turns_own_calls_do_not_count_as_evidence(anatomy):
    turns = [TurnEvidence(), TurnEvidence(), TurnEvidence(inspected=(LEFT,))]
    assert evidence_hints(gold(LEFT), anatomy, turns, 2) == [None, None, None]
    assert evidence_hints(gold(LEFT), anatomy, [*turns, TurnEvidence()], 3)[3] is not None


def test_a_whole_frame_read_or_region_finds_nothing(anatomy):
    """A non-focal box covers every lesion, so a whole-image call would leak the answer."""
    turns = [TurnEvidence(inspected=((0, 0, 480, 480),), returned=((0, 0, 480, 480),)), TurnEvidence()]
    assert evidence_hints(gold(LEFT), anatomy, turns, 1) == [None, None]


def test_a_returned_region_finds_a_lesion_as_an_inspection_does(anatomy):
    turns = [TurnEvidence(returned=((148, 198, 182, 232),)), TurnEvidence()]
    assert evidence_hints(gold(LEFT), anatomy, turns, 1)[1] == closed(f"{FOUND_LEFT} {ALL_FOUND_NOTICE}")


@pytest.mark.parametrize(
    ("turns", "hinted"),
    [
        ([TurnEvidence(inspected=(LEFT_LOOK,)), TurnEvidence(), TurnEvidence()], False),
        ([TurnEvidence(inspected=(LEFT_LOOK,)), TurnEvidence(inspected=(RIGHT_LOOK,)), TurnEvidence()], True),
        ([TurnEvidence(bilateral_global=True), TurnEvidence()], True),
        ([TurnEvidence(inspected=((0, 0, 480, 480),)), TurnEvidence()], False),
    ],
    ids=["one-side", "both-sides", "global-symmetry", "whole-frame"],
)
def test_a_lesion_free_answer_is_hinted_once_both_hemispheres_were_examined(clean_anatomy, turns, hinted):
    expected = [None] * last(turns) + [closed(EXAMINED_NEGATIVE_HINT) if hinted else None]
    assert evidence_hints(gold(), clean_anatomy, turns, last(turns)) == expected


def test_all_turns_hints_every_turn_with_every_gold_box(anatomy, clean_anatomy):
    hints = epistemic_hints(gold(LEFT, RIGHT), anatomy, [TurnEvidence()] * 3, 2)["all_turns"]
    assert hints == [closed(f"The lesions on this slice are at {BOTH}.")] * 3
    one = epistemic_hints(gold(LEFT), anatomy, [TurnEvidence()] * 2, None)["all_turns"]
    assert one == [closed("The lesion on this slice is at [150, 200, 180, 230].")] * 2
    clear = epistemic_hints(gold(), clean_anatomy, [TurnEvidence()] * 2, 1)["all_turns"]
    assert clear == [closed(CLAIRVOYANT_NEGATIVE_HINT)] * 2


def test_the_evidence_mode_gates_off_an_answer_with_no_evidence(anatomy):
    hints = epistemic_hints(gold(LEFT), anatomy, [TurnEvidence()] * 3, 2)
    assert hints["evidence"] == [None, None, None] and all(hints["all_turns"])


def test_the_hint_shares_split_the_gated_turns_by_what_their_hint_says(anatomy, clean_anatomy):
    turns = [TurnEvidence(inspected=(LEFT,)), TurnEvidence(inspected=(RIGHT,)), TurnEvidence(), TurnEvidence()]
    complete = hint_shares(evidence_hints(gold(LEFT, RIGHT), anatomy, turns, 3))
    assert complete == {
        "gated_turns_complete_frac": 0.25,
        "gated_turns_partial_frac": 0.0,
        "gated_turns_negative_frac": 0.0,
    }
    partial = hint_shares(evidence_hints(gold(LEFT, RIGHT), anatomy, turns[:2], 1))
    assert partial["gated_turns_partial_frac"] == 0.5 and partial["gated_turns_complete_frac"] == 0.0
    clear = hint_shares(
        evidence_hints(gold(), clean_anatomy, [TurnEvidence(bilateral_global=True), TurnEvidence()], 1)
    )
    assert clear["gated_turns_negative_frac"] == 0.5 and clear["gated_turns_complete_frac"] == 0.0
    assert hint_shares([]) == dict.fromkeys(complete, 0.0)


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
    early = evidence_hints(gold(LEFT, RIGHT), anatomy, turns[:3], 2)[2]
    assert REMAINING_LESION_NOTICE in early and "[300" in early and "[150" not in early
    assert ALL_FOUND_NOTICE in evidence_hints(gold(LEFT, RIGHT), anatomy, turns, 3)[3]


@pytest.mark.parametrize(
    "text",
    [ALL_FOUND_NOTICE, EXAMINED_NEGATIVE_HINT, CLAIRVOYANT_NEGATIVE_HINT],
    ids=["all_found", "examined", "clairvoyant"],
)
def test_a_hint_states_facts_and_never_tells_the_turn_to_stop(text):
    lowered = text.lower()
    assert "stop" not in lowered and "conclude" not in lowered


@pytest.mark.parametrize(
    ("found", "hinted"),
    [((LEFT,), True), ((LEFT, RIGHT), False)],
    ids=["one-of-two-found", "both-found"],
)
def test_the_incomplete_cases_hint_only_while_some_lesion_remains_unfound(anatomy, found, hinted):
    turns = [TurnEvidence(inspected=found), TurnEvidence()]
    every = evidence_hints(gold(LEFT, RIGHT), anatomy, turns, 1)
    incomplete = evidence_hints(gold(LEFT, RIGHT), anatomy, turns, 1, cases="incomplete")
    assert every[1] is not None
    assert incomplete == ([None, every[1]] if hinted else [None, None])
    if hinted:
        assert REMAINING_LESION_NOTICE in incomplete[1]


def test_the_incomplete_cases_never_hint_a_lesion_free_slice(clean_anatomy):
    turns = [TurnEvidence(bilateral_global=True), TurnEvidence()]
    assert evidence_hints(gold(), clean_anatomy, turns, 1)[1] == closed(EXAMINED_NEGATIVE_HINT)
    assert evidence_hints(gold(), clean_anatomy, turns, 1, cases="incomplete") == [None, None]
    hints = epistemic_hints(gold(), clean_anatomy, turns, 1, evidence_cases="incomplete")
    assert hints["evidence"] == [None, None] and hints["all_turns"][1] is not None

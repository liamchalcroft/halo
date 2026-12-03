import json
import math

import numpy as np
import pytest

from medimg.env import rewards
from medimg.env.rewards import Inspection, parse_answer, score_episode
from medimg.tests.brains import synthetic_brain

LESION = (150, 200, 180, 230)


def answer_text(boxes, complete=True, confidence=0.9) -> str:
    payload = {"boxes": [{"box": list(b), "confidence": confidence} for b in boxes], "search_complete": complete}
    return f"Findings below.\n```json\n{json.dumps(payload)}\n```"


def gold(*boxes) -> np.ndarray:
    return np.array(boxes, float).reshape(-1, 4)


@pytest.fixture(scope="module")
def anatomy() -> rewards.Anatomy:
    return rewards.build_anatomy(synthetic_brain())


def score(anatomy, boxes, gold_boxes, inspections=(), bilateral_global=False):
    """The episode's score with the calibration term off: its outcome is O."""
    answer = parse_answer(answer_text(boxes))
    return score_episode(
        answer, gold(*gold_boxes), anatomy, list(inspections), bilateral_global, calibration_weight=0.0
    )


def calibrated(anatomy, predictions, gold_boxes, **kwargs):
    """``predictions`` are (box, confidence) pairs."""
    payload = {"boxes": [{"box": list(b), "confidence": c} for b, c in predictions], "search_complete": True}
    answer = parse_answer(f"```json\n{json.dumps(payload)}\n```")
    return score_episode(answer, gold(*gold_boxes), anatomy, [], False, **kwargs)


def crop(box, turn=0, tool="crop_stats") -> Inspection:
    return Inspection(turn, tool, tuple(box))


def tiles(step, x_stop=480, tool="crop_stats"):
    return [crop((x, y, x + step, y + step), tool=tool) for x in range(0, x_stop, step) for y in range(0, 480, step)]


# Answer parsing


def test_parse_reads_the_last_json_block():
    text = (
        answer_text([(1, 2, 3, 4)]) + "\nrevised:\n" + answer_text([(10, 20, 30, 40)], complete=False, confidence=0.3)
    )
    answer = parse_answer(text)
    assert answer.boxes.tolist() == [[10, 20, 30, 40]]
    assert answer.confidences.tolist() == [0.3]
    assert answer.search_complete is False


def test_parse_accepts_an_empty_box_list():
    answer = parse_answer(answer_text([]))
    assert answer.boxes.shape == (0, 4) and answer.search_complete is True


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        '{"boxes": []}',
        '{"boxes": [], "search_complete": true, "note": 1}',
        '{"boxes": [], "search_complete": "yes"}',
        '{"boxes": [{"box": [10, 10, 5, 20], "confidence": 0.5}], "search_complete": true}',
        '{"boxes": [{"box": [0, 0, 481, 20], "confidence": 0.5}], "search_complete": true}',
        '{"boxes": [{"box": [-1, 0, 10, 20], "confidence": 0.5}], "search_complete": true}',
        '{"boxes": [{"box": [true, 0, 10, 20], "confidence": 0.5}], "search_complete": true}',
        '{"boxes": [{"box": [0, 0, 10], "confidence": 0.5}], "search_complete": true}',
        '{"boxes": [{"box": [0, 0, 10, 10], "confidence": 1.5}], "search_complete": true}',
        '{"boxes": [{"box": [0, 0, 10, 10]}], "search_complete": true}',
    ],
)
def test_parse_refuses_malformed_answers(payload):
    assert parse_answer(f"```json\n{payload}\n```") is None


def test_parse_refuses_missing_block_and_too_many_boxes():
    assert parse_answer('{"boxes": [], "search_complete": true}') is None
    boxes = [(i, 0, i + 5, 5) for i in range(0, 5 * (rewards.MAX_ANSWER_BOXES + 1), 5)]
    assert parse_answer(answer_text(boxes)) is None


# Matching


def test_hungarian_matching_beats_greedy_best_iou():
    pred = gold((1, 0, 11, 10), (0, 0, 5, 10))
    truth = gold((0, 0, 10, 10), (6, 0, 16, 10))
    pairs = rewards.match_boxes(pred, truth, min_iou=0.1)
    assert sorted((i, j) for i, j, _ in pairs) == [(0, 1), (1, 0)]


def test_matching_drops_pairs_below_the_threshold():
    assert rewards.match_boxes(gold((0, 0, 10, 10)), gold((9, 9, 19, 19)), min_iou=0.1) == []


# Outcome and its hack cases


def test_exact_box_scores_one(anatomy):
    assert score(anatomy, [LESION], [LESION]).outcome == pytest.approx(1.0)


def test_lesion_free_slice_pays_an_examined_empty_answer_and_nothing_else(anatomy):
    assert score(anatomy, [], [], tiles(100)).outcome == 1.0
    assert score(anatomy, [LESION], [], tiles(100)).outcome == 0.0


@pytest.mark.parametrize(
    ("inspections", "bilateral_global", "expected"),
    [
        ((), False, 0.5),
        ((), True, 1.0),
        (((100, 150, 230, 320),), False, 0.5),  # one side only
        (((100, 150, 230, 320), (250, 150, 380, 320)), False, 1.0),  # a focal look at each side
        (((120, 200, 160, 240), (320, 200, 360, 240)), False, 0.5),  # each side, under 20 percent of it
        (((0, 0, 480, 480),), False, 0.5),  # whole frame: not focal
    ],
)
def test_negative_answer_needs_both_hemispheres_examined(anatomy, inspections, bilateral_global, expected):
    result = score(anatomy, [], [], [crop(box) for box in inspections], bilateral_global)
    assert result.outcome == expected
    assert result.metrics["empty_answer_examined"] == float(expected == 1.0)


def test_unexamined_negative_credit_is_configurable(anatomy):
    answer = parse_answer(answer_text([]))
    assert score_episode(answer, gold(), anatomy, [], False, unexamined_negative_credit=0.2).outcome == 0.2


def test_hemispheres_split_the_head_at_the_midline(anatomy):
    xs = np.mgrid[0:480, 0:480][1]
    assert xs[anatomy.hemispheres == 0].max() <= 240 <= xs[anatomy.hemispheres == 1].min()
    assert ((anatomy.hemispheres >= 0) == anatomy.foreground).all()


def test_empty_answer_on_a_lesion_scores_zero(anatomy):
    assert score(anatomy, [], [LESION]).outcome == 0.0


def test_giant_box_earns_nothing(anatomy):
    assert score(anatomy, [(0, 0, 480, 480)], [LESION]).outcome == 0.0


def test_oversized_box_pays_iou_times_area_penalty(anatomy):
    result = score(anatomy, [(90, 90, 130, 130)], [(100, 100, 120, 120)])
    assert result.outcome == pytest.approx(0.25 * 0.5)


def test_extra_boxes_dilute_the_outcome(anatomy):
    decoys = [(300 + 15 * i, 50, 310 + 15 * i, 60) for i in range(9)]
    assert score(anatomy, [LESION, *decoys], [LESION]).outcome == pytest.approx(0.1)


# Confidence calibration


@pytest.mark.parametrize(
    ("predictions", "gold_boxes", "raw", "brier"),
    [
        ([(LESION, 1.0)], [LESION], 1.0, 0.0),
        ([(LESION, 0.5)], [LESION], 1.0, 0.25),
        ([(LESION, 0.0)], [LESION], 1.0, 1.0),
        ([((90, 90, 130, 130), 0.125)], [(100, 100, 120, 120)], 0.125, 0.0),  # q is the oversize-scaled credit
        ([((90, 90, 130, 130), 1.0)], [(100, 100, 120, 120)], 0.125, 0.875**2),
        ([(LESION, 1.0), ((300, 300, 320, 320), 0.0)], [LESION], 0.5, 0.0),  # an unmatched box has q = 0
        ([(LESION, 1.0), ((300, 300, 320, 320), 1.0)], [LESION], 0.5, 0.5),
        ([((300, 300, 320, 320), 0.2)], [LESION], 0.0, 0.04),
    ],
)
def test_calibration_subtracts_the_weighted_brier_score(anatomy, predictions, gold_boxes, raw, brier):
    result = calibrated(anatomy, predictions, gold_boxes)
    expected = max(0.0, raw - rewards.CALIBRATION_WEIGHT * brier)
    assert result.metrics["r_out"] == pytest.approx(raw)
    assert result.metrics["brier_score"] == pytest.approx(brier)
    assert result.outcome == result.metrics["r_out_cal"] == pytest.approx(expected)


def test_calibration_weight_is_configurable_and_the_outcome_never_negative(anatomy):
    false_positive = [((300, 300, 320, 320), 1.0)]
    assert calibrated(anatomy, [(LESION, 0.5)], [LESION], calibration_weight=0.4).outcome == pytest.approx(0.9)
    assert calibrated(anatomy, [(LESION, 0.5)], [LESION], calibration_weight=0.0).outcome == 1.0
    result = calibrated(anatomy, false_positive, [], calibration_weight=1.0)
    assert result.metrics["r_out"] == 0.0 and result.metrics["brier_score"] == 1.0 and result.outcome == 0.0


def test_an_answer_with_no_boxes_is_not_calibrated(anatomy):
    result = calibrated(anatomy, [], [], calibration_weight=1.0)
    assert result.outcome == result.metrics["r_out"] == result.metrics["r_out_cal"] == 0.5
    assert "brier_score" not in result.metrics


@pytest.mark.parametrize("item", ['{"box": [150, 200, 180, 230]}', '{"box": [150, 200, 180, 230], "confidence": 1.2}'])
def test_a_missing_or_invalid_confidence_voids_the_answer_so_calibration_cannot_be_skipped(anatomy, item):
    answer = parse_answer(f'```json\n{{"boxes": [{item}], "search_complete": true}}\n```')
    result = score_episode(answer, gold(LESION), anatomy, [], False)
    assert answer is None and result.outcome == 0.0 and "r_out_cal" not in result.metrics


def test_missing_answer_scores_zero_everywhere(anatomy):
    result = score_episode(None, gold(LESION), anatomy, [crop(LESION)], True)
    assert (result.outcome, result.evidence) == (0.0, 0.0)
    assert result.metrics["answer_valid"] == 0.0


# Evidence


def test_outcome_ignores_inspections(anatomy):
    assert score(anatomy, [LESION], [LESION]).outcome == score(anatomy, [LESION], [LESION], tiles(60)).outcome


@pytest.mark.parametrize(
    ("region", "supports"),
    [
        (LESION, True),
        ((140, 190, 200, 250), True),  # 60 x 60: twice the lesion's width and height
        ((139, 190, 200, 250), False),  # 61 wide: more than twice
        ((150, 200, 180, 224), True),  # 80 percent of the lesion
        ((150, 200, 180, 223), False),  # 77 percent
        ((0, 0, 480, 480), False),  # whole frame
        ((100, 150, 230, 280), False),  # enlarged around it
    ],
)
def test_evidence_needs_an_inspection_close_to_the_gold_box(anatomy, region, supports):
    result = score(anatomy, [LESION], [LESION], [crop(region)])
    assert result.evidence == (1.0 if supports else 0.0)


def test_evidence_counts_only_lesions_the_answer_found(anatomy):
    second = (300, 300, 330, 330)
    inspections = [crop(LESION), crop(second)]
    assert score(anatomy, [LESION], [LESION, second], inspections).evidence == pytest.approx(0.5)
    assert score(anatomy, [], [LESION, second], inspections).evidence == 0.0
    assert score(anatomy, [LESION, second], [LESION, second], [crop(LESION)]).evidence == pytest.approx(0.5)


def test_evidence_is_zero_on_lesion_free_slices(anatomy):
    assert score(anatomy, [], [], [crop(LESION)]).evidence == 0.0


def test_grounding_is_reported_not_rewarded(anatomy):
    decoy = (300, 300, 320, 320)
    result = score(anatomy, [LESION, decoy], [LESION], [crop(LESION), crop(decoy)])
    assert result.outcome == pytest.approx(0.5) and result.evidence == 1.0
    assert result.metrics["grounded_fraction"] == 1.0
    assert result.metrics["copied_box_fraction"] == 1.0


# Coverage: metrics only


def test_coverage_and_bilateral_search_do_not_change_the_score(anatomy):
    bare = score(anatomy, [LESION], [LESION], [crop(LESION)])
    searched = score(anatomy, [LESION], [LESION], [crop(LESION), *tiles(100)], bilateral_global=True)
    assert searched.metrics["coverage"] == 1.0 and bare.metrics["coverage"] < 1.0
    assert (searched.outcome, searched.evidence) == (bare.outcome, bare.evidence)


def test_full_focal_coverage_is_reported(anatomy):
    result = score(anatomy, [], [], tiles(100))
    assert result.metrics["coverage"] == 1.0 and result.metrics["bilateral"] == 1.0


def test_non_focal_tiles_cover_nothing(anatomy):
    assert score(anatomy, [], [], tiles(240)).metrics["coverage"] == 0.0


def test_one_sided_search_is_not_bilateral_unless_compared_globally(anatomy):
    assert score(anatomy, [], [], tiles(100, x_stop=200)).metrics["bilateral"] == 0.0
    assert score(anatomy, [], [], tiles(100, x_stop=200), bilateral_global=True).metrics["bilateral"] == 1.0


# Zones


def test_tilted_midline_is_recovered():
    image = synthetic_brain(tilt_degrees=8.0, centre_shift=10.0)
    midline = rewards.build_anatomy(image).panels[0].midline
    dx, dy = midline.direction
    assert math.degrees(math.atan2(-dx, dy)) == pytest.approx(8.0, abs=1.5)
    px, py = midline.point
    assert abs((250 - px) * dy - (240 - py) * dx) < 4
    assert midline.score >= rewards.SYMMETRIC_MIN_NCC


def test_symmetric_zones_sit_where_their_names_say(anatomy):
    assert anatomy.zone_names == ("mid", "rim_L", "rim_R", "L_ant", "L_cen", "L_post", "R_ant", "R_cen", "R_post")
    ys, xs = np.mgrid[0:480, 0:480]
    centroid = {
        name: (xs[anatomy.zones == z].mean(), ys[anatomy.zones == z].mean())
        for z, name in enumerate(anatomy.zone_names)
    }
    assert abs(centroid["mid"][0] - 240) < 3
    assert centroid["L_cen"][0] < 240 < centroid["R_cen"][0]
    assert centroid["L_ant"][1] < centroid["L_cen"][1] < centroid["L_post"][1]
    depth = rewards.ndimage.distance_transform_edt(anatomy.foreground)
    assert depth[anatomy.zones == 1].max() <= 0.1 * depth.max() + 1
    assert not anatomy.asymmetric and not anatomy.multipanel and not anatomy.mask_fallback


def test_asymmetric_image_gets_a_grid():
    image = np.zeros((480, 480), np.uint8)
    image[100:380, 100:380] = np.linspace(50, 250, 280).astype(np.uint8)[None, :]
    anatomy = rewards.build_anatomy(image)
    assert anatomy.asymmetric
    assert anatomy.zone_names[0] == "grid_r0c0" and len(anatomy.zone_names) == 9
    assert set(anatomy.zone_sides) == {None}


def test_featureless_image_falls_back_to_the_whole_frame():
    anatomy = rewards.build_anatomy(np.full((480, 480), 128, np.uint8))
    assert anatomy.mask_fallback and anatomy.foreground.all()


def test_side_by_side_panels_are_split():
    image = np.zeros((480, 480), np.uint8)
    half = synthetic_brain(size=240)
    image[120:360, :240] = half
    image[120:360, 240:] = half
    anatomy = rewards.build_anatomy(image)
    assert [panel.bounds for panel in anatomy.panels] == [(0, 0, 240, 480), (240, 0, 480, 480)]
    assert anatomy.multipanel and len(anatomy.zone_names) == 18
    assert anatomy.zone_names[9].startswith("p1/")


# Per-turn credit and metrics


def test_turn_credit_marks_discovery_redundancy_confirmation_and_clearing(anatomy):
    near = (140, 190, 190, 240)
    inspections = [
        crop(near, turn=0),
        crop(near, turn=1),
        crop(near, turn=2, tool="symmetry_diff"),
        crop((290, 190, 340, 240), turn=2, tool="symmetry_diff"),
        crop((250, 60, 380, 180), turn=4),
    ]
    credit = rewards.turn_credit(6, inspections, {3}, gold(LESION), anatomy, answer_turn=5)
    assert credit == pytest.approx([2.0, 0.5, 1.3, 0.5, 1.3, 1.0])


def test_token_weights_preserve_the_update_size():
    u, n = [2.0, 0.5, 1.0], [10, 30, 20]
    weights = rewards.token_weights(u, n)
    assert sum(w * t for w, t in zip(weights, n, strict=True)) == pytest.approx(sum(n))
    assert weights[0] / weights[1] == pytest.approx(4.0)
    assert rewards.token_weights([1.0, 1.0], [5, 7]) == pytest.approx([1.0, 1.0])


def test_satisfaction_of_search_metric_on_multi_lesion_slices(anatomy):
    second = (300, 300, 330, 330)
    assert score(anatomy, [LESION], [LESION, second]).metrics["sos_miss"] == 1.0
    assert score(anatomy, [LESION, second], [LESION, second]).metrics["sos_miss"] == 0.0
    assert "sos_miss" not in score(anatomy, [LESION], [LESION]).metrics


def test_lesions_inspected_counts_lesions_some_turn_covered(anatomy):
    second = (300, 300, 330, 330)
    result = score(anatomy, [], [LESION, second], [crop((145, 195, 185, 235))])
    assert result.metrics["lesions_inspected"] == 0.5

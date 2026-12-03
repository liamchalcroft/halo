import numpy as np
import pytest

from medimg.eval import nova_scorer
from medimg.eval.nova_scorer import Prediction, score


def p(x1, y1, x2, y2, confidence=0.5) -> Prediction:
    return Prediction((x1, y1, x2, y2), confidence)


def test_a_perfect_prediction_scores_one_everywhere():
    result = score({"a": [p(10, 10, 30, 30)]}, {"a": [[10, 10, 20, 20]]})
    assert result == {"map30": 1.0, "map50": 1.0, "map50_95": 1.0, "tp30": 1.0, "fp30": 0.0, "acc50": 1.0}


def test_ap_matches_a_hand_computed_101_point_curve():
    gold = {"a": [[0, 0, 10, 10]], "b": [[100, 100, 10, 10]]}
    predictions = {
        "a": [p(0, 0, 10, 10, 0.9)],
        "b": [p(300, 300, 310, 310, 0.8), p(100, 100, 110, 110, 0.7)],
    }
    # Ranked TP, FP, TP: precision 1, 1/2, 2/3 at recall 1/2, 1/2, 1; envelope 1, 2/3, 2/3. Recall points 0..0.50 read
    # precision 1 (51 points), 0.51..1 read 2/3 (50 points).
    expected = (51 * 1.0 + 50 * 2 / 3) / 101
    result = score(predictions, gold)
    assert result["map30"] == pytest.approx(expected)
    assert result["map50"] == pytest.approx(expected)
    assert (result["tp30"], result["fp30"], result["acc50"]) == (2.0, 1.0, 1.0)


def test_unpredicted_images_still_count_their_gold_boxes():
    gold = {"a": [[0, 0, 10, 10]], "b": [[100, 100, 10, 10]]}
    result = score({"a": [p(0, 0, 10, 10)]}, gold)
    assert result["map30"] == pytest.approx(51 / 101)
    assert result["acc50"] == 0.5


def test_each_gold_box_matches_once_and_confidence_decides_which():
    gold = {"a": [[0, 0, 10, 10]]}
    weaker_but_first = p(0, 0, 10, 13, 0.9)  # IoU 100/130
    exact_but_second = p(0, 0, 10, 10, 0.4)
    result = score({"a": [exact_but_second, weaker_but_first]}, gold)
    assert (result["tp30"], result["fp30"]) == (1.0, 1.0)
    # IoU 0.77: at 0.50..0.75 the first-ranked box is the TP (AP 1); at 0.80..0.95 it misses and the exact box
    # matches after it (precision 1/2, AP 1/2).
    assert result["map50_95"] == pytest.approx(np.mean([1.0] * 6 + [0.5] * 4))


def test_iou_between_the_thresholds_counts_at_30_only():
    gold = {"a": [[0, 0, 10, 10]]}
    result = score({"a": [p(0, 0, 10, 25)]}, gold)  # IoU 0.4
    assert result["map30"] == 1.0 and result["map50"] == 0.0 and result["acc50"] == 0.0


def test_acc50_ignores_matching():
    gold = {"a": [[0, 0, 10, 10]]}
    result = score({"a": [p(0, 0, 10, 10, 0.9), p(0, 0, 10, 10, 0.8)]}, gold)
    assert result["acc50"] == 1.0 and result["fp30"] == 1.0


def test_predictions_for_unknown_images_are_refused():
    with pytest.raises(ValueError, match="without gold"):
        score({"z": [p(0, 0, 1, 1)]}, {"a": [[0, 0, 1, 1]]})


def test_bootstrap_of_identical_sets_is_degenerate_at_zero():
    gold = {f"img{i}": [[10 * i, 0, 10, 10]] for i in range(6)}
    predictions = {f"img{i}": [p(10 * i, 0, 10 * i + 10, 10, 0.1 * i)] for i in range(0, 6, 2)}
    result = nova_scorer.paired_bootstrap(predictions, predictions, gold, lambda image: image, resamples=50)
    assert all(v == {"difference": 0.0, "low": 0.0, "high": 0.0} for v in result.values())


def test_bootstrap_resamples_whole_cases():
    gold = {f"img{i}": [[10 * i, 0, 10, 10]] for i in range(6)}
    worse = {}
    better = {f"img{i}": [p(10 * i, 0, 10 * i + 10, 10)] for i in range(6)}
    one_case = nova_scorer.paired_bootstrap(worse, better, gold, dict.fromkeys(gold, "case"), resamples=50)
    assert one_case["map30"] == {"difference": 1.0, "low": 1.0, "high": 1.0}
    half = {f"img{i}": [p(10 * i, 0, 10 * i + 10, 10)] for i in range(3)}
    per_image = nova_scorer.paired_bootstrap(worse, half, gold, lambda image: image, resamples=200, seed=1)
    assert per_image["tp30"]["low"] < per_image["tp30"]["difference"] == 3.0 < per_image["tp30"]["high"]


def test_single_set_bootstrap_brackets_its_value_and_collapses_on_one_case():
    gold = {f"i{k}": [[0, 0, 10, 10]] for k in range(20)}
    half = {f"i{k}": [p(0, 0, 10, 10)] for k in range(10)}
    one_case = nova_scorer.bootstrap([half], gold, dict.fromkeys(gold, "case"), resamples=50)
    assert one_case["acc50"] == {"value": 0.5, "per_set": [0.5], "low": 0.5, "high": 0.5}
    per_image = nova_scorer.bootstrap([half], gold, lambda image: image, resamples=200, seed=1)
    assert per_image["acc50"]["low"] < 0.5 < per_image["acc50"]["high"]
    assert per_image["map30"]["value"] == pytest.approx(score(half, gold)["map30"])


def test_single_set_bootstrap_draws_the_paired_bootstraps_cases():
    gold = {f"i{k}": [[0, 0, 10, 10]] for k in range(12)}
    some = {f"i{k}": [p(0, 0, 10, 10)] for k in range(5)}
    single = nova_scorer.bootstrap([some], gold, lambda image: image, resamples=100, seed=3)
    paired = nova_scorer.paired_bootstrap({}, some, gold, lambda image: image, resamples=100, seed=3)
    assert paired["acc50"]["low"] == pytest.approx(single["acc50"]["low"])
    assert paired["acc50"]["high"] == pytest.approx(single["acc50"]["high"])


def test_seed_sets_report_the_mean_of_their_metrics():
    gold = {f"i{k}": [[0, 0, 10, 10]] for k in range(10)}
    sets = [{f"i{k}": [p(0, 0, 10, 10)] for k in range(n)} for n in (2, 4, 9)]
    result = nova_scorer.bootstrap(sets, gold, lambda image: image, resamples=50)
    assert result["acc50"]["per_set"] == [0.2, 0.4, 0.9]
    assert result["acc50"]["value"] == pytest.approx(0.5)
    assert result["tp30"]["value"] == pytest.approx(5.0)
    assert result["map30"]["value"] == pytest.approx(np.mean([score(s, gold)["map30"] for s in sets]))


def test_a_drawn_case_brings_its_images_from_every_seed():
    # Case "a" is hit by seed 0 only, case "b" by seed 1 only, so every draw of the two cases averages to the same
    # acc50 only if each drawn case carries its images in both seeds' sets.
    gold = {"a1": [[0, 0, 10, 10]], "b1": [[0, 0, 10, 10]]}
    sets = [{"a1": [p(0, 0, 10, 10)]}, {"b1": [p(0, 0, 10, 10)]}]
    result = nova_scorer.bootstrap(sets, gold, {"a1": "a", "b1": "b"}, resamples=200, seed=2)
    assert result["acc50"]["value"] == 0.5
    assert result["acc50"]["low"] == result["acc50"]["high"] == 0.5


def test_definitions_name_every_reported_metric():
    for phrase in ("AP@t", "mAP30", "mAP50:95", "TP30", "ACC50", "101 recall points", "Paired bootstrap"):
        assert phrase in nova_scorer.DEFINITIONS


def test_each_gold_box_records_whether_it_was_matched_at_iou_030():
    gold = [[0, 0, 10, 10], [100, 100, 10, 10], [300, 300, 10, 10]]
    predictions = [
        Prediction((0, 0, 10, 10), 0.9),
        Prediction((100, 100, 112, 112), 0.5),
        Prediction((0, 0, 10, 10), 0.4),
    ]
    matches = nova_scorer.match_image(predictions, gold)
    assert matches.gold_matched30.tolist() == [True, True, False]

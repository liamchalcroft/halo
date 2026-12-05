import pytest

from medimg.eval import paired


def records(predictions_by_seed: dict[int, dict[str, list[list[float]]]]) -> list[dict]:
    gold = {"a.png": [[10, 10, 20, 20]], "b.png": [[100, 100, 20, 20]], "c.png": [[200, 200, 20, 20]]}
    case = {"a.png": "c1", "b.png": "c2", "c.png": "c3"}
    return [
        {
            "seed": seed,
            "image": image,
            "gold": boxes,
            "case": case[image],
            "predictions": [{"box": box, "confidence": 0.9} for box in predictions_by_seed[seed].get(image, [])],
        }
        for seed in predictions_by_seed
        for image, boxes in gold.items()
    ]


HIT_A = {"a.png": [[10, 10, 30, 30]]}
HIT_AB = {"a.png": [[10, 10, 30, 30]], "b.png": [[100, 100, 120, 120]]}


def test_a_run_against_itself_differs_by_exactly_zero_on_every_draw():
    run = records({0: HIT_A, 1: HIT_AB})
    result = paired.paired(run, run, resamples=200, confidence_level=0.95, seed=0)
    for metric in result["metrics"].values():
        assert (metric["difference"], metric["low"], metric["high"], metric["p_le_0"]) == (0.0, 0.0, 0.0, 1.0)


def test_the_difference_is_of_the_seed_means_and_a_strictly_better_run_is_positive():
    a = records({0: HIT_A, 1: HIT_A})
    b = records({0: HIT_AB, 1: HIT_A})
    result = paired.paired(a, b, resamples=500, confidence_level=0.95, seed=0)
    acc50 = result["metrics"]["acc50"]
    # a finds 1 of 3 slices in both seeds; b finds 2 of 3 in seed 0 and 1 of 3 in seed 1.
    assert acc50["a"] == pytest.approx(1 / 3) and acc50["b"] == pytest.approx(0.5)
    assert acc50["difference"] == pytest.approx(1 / 6)
    assert acc50["low"] >= 0 and acc50["high"] > 0
    assert result["metrics"]["map30"]["difference"] > 0


def test_runs_with_other_seeds_or_other_gold_are_refused():
    with pytest.raises(ValueError, match="different seeds"):
        paired.paired(records({0: HIT_A}), records({1: HIT_A}), resamples=10, confidence_level=0.95, seed=0)
    other = records({0: HIT_A})
    other[0]["gold"] = [[0, 0, 5, 5]]
    with pytest.raises(ValueError, match="gold boxes"):
        paired.paired(records({0: HIT_A}), other, resamples=10, confidence_level=0.95, seed=0)

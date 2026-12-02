from collections import Counter

import pytest

from medimg.data.balance import balance, dataset_quota


def _rows(dataset, stripped, lesions, negatives):
    return [
        {"image": f"{dataset}/{i}.png", "dataset": dataset, "skull_stripped": stripped, "box_count": int(i < lesions)}
        for i in range(lesions + negatives)
    ]


def test_quota_caps_the_largest_dataset_at_its_share_of_the_kept_total():
    quota = dataset_quota({"big": 1000, "a": 100, "b": 100}, cap=0.35)
    assert quota == 107  # 107 <= 0.35 * (107 + 200), 108 is not
    assert dataset_quota({"a": 10, "b": 10, "c": 10}, cap=0.35) == 10


def test_lesion_rate_is_equal_with_and_without_skull_and_no_dataset_exceeds_the_cap():
    rows = _rows("big", True, 1000, 500) + _rows("s", True, 200, 50) + _rows("u", False, 300, 400)
    rows += _rows("u2", False, 250, 10)

    kept = balance(rows, negative_fraction=0.2, dataset_cap=0.35)

    cells = Counter((r["skull_stripped"], r["box_count"] > 0) for r in kept)
    for stripped in (True, False):
        assert cells[(stripped, False)] / (cells[(stripped, False)] + cells[(stripped, True)]) == pytest.approx(
            0.2, abs=0.01
        )
    lesions = Counter(r["dataset"] for r in kept if r["box_count"])
    assert max(lesions.values()) <= 0.35 * sum(lesions.values())


def test_a_group_without_enough_negatives_is_refused():
    with pytest.raises(ValueError, match="negatives needed"):
        balance(_rows("a", True, 100, 1) + _rows("b", False, 100, 100), negative_fraction=0.2, dataset_cap=0.6)

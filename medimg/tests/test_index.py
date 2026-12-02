import json
from collections import Counter, defaultdict

from medimg.data.index import assign_splits, freeze_splits


def test_patients_never_cross_splits_and_each_stratum_is_split_70_10_20():
    rows = [
        {"dataset": "a", "patient_id": f"p{i}", "modality": "CT", "case_id": f"c{i}-{scan}"}
        for i in range(40)
        for scan in range(1 + i % 3)
    ]
    rows += [{"dataset": "a", "patient_id": f"m{i}", "modality": "MR", "case_id": f"m{i}"} for i in range(10)]
    rows.append({"dataset": "a", "patient_id": "p0", "modality": "MR", "case_id": "p0-mr"})

    assign_splits(rows)

    splits_of = defaultdict(set)
    for row in rows:
        splits_of[row["patient_id"]].add(row["split"])
    assert all(len(splits) == 1 for splits in splits_of.values())
    by_stratum = Counter((row["split_stratum"], row["split"]) for row in {r["patient_id"]: r for r in rows}.values())
    assert by_stratum[("a/CT", "test")] == 8 and by_stratum[("a/CT", "dev")] == 4
    assert by_stratum[("a/MR", "test")] == 2 and by_stratum[("a/MR", "dev")] == 1
    assert by_stratum[("a/CT+MR", "train")] == 1


def test_frozen_patients_keep_their_split_when_patients_are_added(tmp_path):
    split_file = tmp_path / "splits.json"
    first = [{"dataset": "a", "patient_id": f"p{i}", "modality": "MR"} for i in range(20)]
    freeze_splits(first, split_file)
    before = {r["patient_id"]: r["split"] for r in first}

    grown = [{"dataset": "a", "patient_id": f"p{i}", "modality": "MR"} for i in range(60)]
    freeze_splits(grown, split_file)

    assert {r["patient_id"]: r["split"] for r in grown[:20]} == before
    assert len(json.loads(split_file.read_text())) == 60

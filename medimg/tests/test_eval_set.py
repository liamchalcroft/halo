"""Eval sets and the frozen contract, standard library only: ``python -m pytest medimg/tests/test_eval_set.py -q``."""

import json
import pathlib

import pytest

from medimg.eval import contract, eval_set

TERMS = contract.load()
DEV = contract.read_ids(TERMS["splits"]["dev_patients"])
TEST = contract.read_ids(TERMS["splits"]["test_patients"])
FROZEN_SETTINGS = {
    "mode": "tools",
    "sandbox": "confined",
    "seeds": [0, 1, 2],
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "max_turns": 8,
    "limit": 0,
}


def manifest(tmp_path: pathlib.Path, entries: list[dict]) -> tuple[pathlib.Path, pathlib.Path]:
    slices = tmp_path / "slices"
    for entry in entries:
        (slices / entry["image"]).parent.mkdir(parents=True, exist_ok=True)
        (slices / entry["image"]).write_bytes(b"png")
    path = tmp_path / "manifest.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in entries))
    return path, slices


def entry(image: str, patient: str, split: str = "dev", boxes=()) -> dict:
    return {"image": image, "patient_id": patient, "split": split, "sequence": "T2", "boxes": list(boxes)}


def test_a_built_set_carries_its_split_images_and_prompts_and_refuses_edited_rows(tmp_path):
    path, slices = manifest(
        tmp_path, [entry("a/dev/x.png", DEV[0], boxes=[[1, 2, 3, 4]]), entry("a/train/y.png", "q", "train")]
    )
    eval_set.build_brain_v3b(path, slices, "dev", None, tmp_path / "set")
    meta, rows = eval_set.load(tmp_path / "set")
    assert meta["rows"] == 1 and meta["name"] == "brain_v3b-dev"
    (row,) = rows
    assert row["prompt"] == "A T2 brain MRI slice. Find every focal lesion and give its bounding box."
    assert pathlib.Path(row["path"]).read_bytes() == b"png" and row["gold"] == [[1, 2, 3, 4]]
    (tmp_path / "set" / eval_set.ROWS).write_text(json.dumps({**row, "gold": []}) + "\n")
    with pytest.raises(SystemExit, match="sha256"):
        eval_set.load(tmp_path / "set")


def test_a_nova_set_never_shows_the_caption(tmp_path):
    root = tmp_path / "nova"
    (root / "hf").mkdir(parents=True)
    (root / "hf" / "c1.png").write_bytes(b"png")
    path = tmp_path / "m.jsonl"
    path.write_text(json.dumps({"image": "hf/c1.png", "case_id": "case1", "boxes": [], "caption": "T2 FLAIR"}) + "\n")
    eval_set.build_nova(path, root, tmp_path / "set")
    _, (row,) = eval_set.load(tmp_path / "set")
    assert row["prompt"] == eval_set.NOVA_PROMPT and row["case"] == "case1"


def rows_of(cases: list[str], images: list[str] | None = None) -> list[dict]:
    images = images or [f"images/x{i}.png" for i in range(len(cases))]
    return [{"case": case, "image": image} for case, image in zip(cases, images, strict=True)]


def test_the_frozen_dev_images_are_dev_and_any_other_dev_subset_deviates():
    frozen = contract.read_ids(TERMS["splits"]["dev_images"])
    assert len(frozen) == 300
    assert eval_set.split_kind(TERMS, rows_of([DEV[0]] * 300, [f"images/{i}" for i in frozen])) == ("dev", [])
    kind, found = eval_set.split_kind(TERMS, rows_of([DEV[0], DEV[1]]))
    assert kind == "dev" and found


def test_test_patients_make_a_test_set_and_may_not_mix_with_others():
    assert eval_set.split_kind(TERMS, rows_of(TEST[:2])) == ("test", [])
    with pytest.raises(SystemExit, match="mixes"):
        eval_set.split_kind(TERMS, rows_of([TEST[0], DEV[0]]))
    assert eval_set.split_kind(TERMS, rows_of(["case0001"])) == ("external", [])


def test_the_splits_share_no_patient():
    assert not set(DEV) & set(TEST)


def test_a_limit_draws_the_same_subset_whatever_the_row_order():
    rows = rows_of([f"p{i}" for i in range(10)])
    a = eval_set.subset(rows, 4)
    assert len(a) == 4 and a == eval_set.subset(list(reversed(rows)), 4)
    assert a != eval_set.subset(rows, 4, seed=1) and eval_set.subset(rows, 0) == rows


def test_the_committed_contract_is_frozen_and_every_departure_is_named():
    assert contract.deviations(TERMS, FROZEN_SETTINGS) == []
    assert contract.deviations(TERMS, {**FROZEN_SETTINGS, "mode": "no_tools", "max_turns": 1}) == []
    assert contract.deviations(TERMS, {**FROZEN_SETTINGS, "sandbox": "bubblewrap"}) == []
    assert contract.deviations(TERMS, {**FROZEN_SETTINGS, "mode": "no_tools", "max_turns": 1, "sandbox": "x"}) == []
    found = contract.deviations(
        TERMS, {**FROZEN_SETTINGS, "seeds": [0], "temperature": 1.0, "limit": 5, "sandbox": "local"}
    )
    assert [f.split(":")[0] for f in found] == ["seeds", "temperature", "limit", "sandbox"]
    with pytest.raises(SystemExit, match="--exploratory"):
        contract.require_frozen(TERMS, found, exploratory=False)
    contract.require_frozen(TERMS, found, exploratory=True)
    assert contract.record(TERMS, found, True)["label"] == "exploratory"
    assert contract.record(TERMS, [], False)["sha256"] == contract.sha256(contract.PATH)


def test_a_changed_pinned_file_is_a_deviation(tmp_path, monkeypatch):
    for relative in TERMS["pins"]:
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_bytes((contract.REPO / relative).read_bytes())
    monkeypatch.setattr(contract, "REPO", tmp_path)
    assert contract.deviations(TERMS, FROZEN_SETTINGS) == []
    with (tmp_path / "medimg/eval/nova_scorer.py").open("a") as f:
        f.write("\n")
    assert [f.split(":")[0] for f in contract.deviations(TERMS, FROZEN_SETTINGS)] == ["medimg/eval/nova_scorer.py"]

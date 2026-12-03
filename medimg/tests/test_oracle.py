"""The scripted oracle: its inspection boxes earn the environment's evidence credit, its outlines come from printed
components, and its episodes, played through the student's environment on synthetic slices, pass the teacher's
acceptance checks with the lesion found; the build stage mixes them with a teacher export under the lesion-free cap."""

import json
import os
import re

import numpy as np
import pytest
from PIL import Image

from medimg.credentials import is_credential
from medimg.env import rewards
from medimg.tests.brains import synthetic_brain
from medimg.warmstart import episodes, oracle, selection, stages
from medimg.warmstart.run_options import STUDENT_CONFIG

from .test_warmstart import WORDS

LESION = (150, 200, 180, 230)
SECOND = (300, 160, 316, 180)


@pytest.fixture(autouse=True)
def _no_credentials(monkeypatch):
    for name in [name for name in os.environ if is_credential(name)]:
        monkeypatch.delenv(name)


@pytest.fixture(scope="module")
def protocol():
    return episodes.load_protocol(stages.REPO / STUDENT_CONFIG)


@pytest.fixture(scope="module")
def env(protocol):
    with pytest.MonkeyPatch.context() as patch:
        for name in [name for name in os.environ if is_credential(name)]:
            patch.delenv(name)
        built = oracle.build_oracle_environment(protocol)
    yield built
    built.close()


def write_slice(tmp_path, name: str, lesions: tuple) -> str:
    path = tmp_path / f"{name}.png"
    Image.fromarray(synthetic_brain(lesions=lesions)).save(path)
    return str(path)


def training_row(image: str, lesions: tuple, index: int = 0) -> dict:
    boxes = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in lesions]
    return {
        "prompt": "A T2 brain MRI slice. Find every focal lesion and give its bounding box.",
        "image": image,
        "boxes": boxes,
        "case_id": f"case{index}",
        "dataset": "synthetic",
        "box_count": len(boxes),
        "size_bin": "m" if boxes else None,
        "skull_stripped": False,
        "patient_id": f"p{index}",
        "split": "train",
    }


def criteria(protocol) -> selection.Criteria:
    return selection.Criteria(protocol.max_turn_tokens, protocol.max_think_tokens, protocol.max_episode_tokens)


@pytest.mark.parametrize("seed", range(6))
def test_inspection_boxes_cover_the_lesion_within_twice_its_extent(seed):
    rng = np.random.default_rng(seed)
    for gold in [(0, 0, 9, 7), (470, 400, 480, 480), (100, 120, 300, 260), LESION]:
        box = oracle.inspection_box(gold, rng)
        assert box[0] <= gold[0] and box[1] <= gold[1] and box[2] >= gold[2] and box[3] >= gold[3]
        assert rewards.supported_gold(np.array([gold], float), np.array([box], float)).all()


def test_an_outline_joins_the_pieces_inside_the_lesion_when_their_union_fits_it_better():
    gold = (100, 100, 140, 140)
    pieces = [(100, 100, 118, 140), (122, 100, 140, 140), (300, 300, 340, 340)]
    assert oracle.outline(pieces, gold) == ((100, 100, 140, 140), pieces[:2])
    whole = [(101, 101, 139, 139), (130, 130, 170, 170)]
    assert oracle.outline(whole, gold) == ((101, 101, 139, 139), [(101, 101, 139, 139)])
    assert oracle.outline([], gold) is None
    assert oracle.outline([(300, 300, 340, 340)], gold) is None


MANY = tuple((60 + 50 * i, 150 + 20 * (i % 2), 80 + 50 * i, 170 + 20 * (i % 2)) for i in range(7))


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("lesions", [(LESION,), (LESION, SECOND), (), MANY], ids=["one", "two", "none", "seven"])
def test_an_oracle_episode_passes_the_acceptance_checks_and_finds_every_lesion(tmp_path, env, protocol, seed, lesions):
    row = training_row(write_slice(tmp_path, "slice", lesions), lesions)
    record = oracle.play_row(env, protocol, row, seed)
    assert selection.rejections(record, criteria(protocol), WORDS, "raw") == {}
    metrics = record["info"]["localiser_metrics"]
    answer = rewards.parse_answer(record["final_response"])
    assert 1 <= record["oracle"]["tool_turns"] < protocol.environment.max_turns
    if not lesions:
        assert metrics["r_out"] == 1.0 and len(answer.boxes) == 0
        return
    assert metrics["recall30"] == 1.0 and metrics["fp30"] == 0.0 and metrics["r_evidence"] == 1.0
    gold = np.array(lesions, float)
    assert (rewards.box_iou(answer.boxes, gold).max(axis=0) >= 0.5).all()


def test_the_think_text_quotes_what_the_tools_printed(tmp_path, env, protocol):
    row = training_row(write_slice(tmp_path, "slice", (LESION,)), (LESION,))
    record = oracle.play_row(env, protocol, row, 3)
    outputs = " ".join(m["content"] for m in record["messages"] if m["role"] == "tool")
    zs = [float(z) for z in re.findall(r"'z_vs_head': (-?\d+\.\d+)", outputs)]
    thinks = " ".join(m.get("reasoning_content") or "" for m in record["messages"] if m["role"] == "assistant")
    assert zs and all(f"{z:.2f}" in thinks + record["final_response"] for z in zs)


def test_build_mixes_oracle_and_teacher_rows_under_the_lesion_free_cap(tmp_path, monkeypatch):
    lesion_rows = [training_row(write_slice(tmp_path, f"l{i}", (LESION,)), (LESION,), i) for i in range(6)]
    negative_rows = [training_row(write_slice(tmp_path, f"n{i}", ()), (), 10 + i) for i in range(6)]
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    teacher_meta = [
        {"stratum": "t/l/single/skull", "image": lesion_rows[0]["image"], "n": 0},
        {"stratum": "t/none/neg/skull", "image": negative_rows[0]["image"], "n": 1},
    ]
    (teacher / "sft.jsonl").write_text(
        "".join(json.dumps({"prompt": [], "tools": [], "n": i}) + "\n" for i in range(2))
    )
    (teacher / "sft_meta.jsonl").write_text("".join(json.dumps(meta) + "\n" for meta in teacher_meta))
    monkeypatch.setattr(stages, "OUT", tmp_path)
    monkeypatch.setattr(stages, "training_rows", lambda: lesion_rows + negative_rows)
    monkeypatch.setattr(stages, "student_tokenizer", lambda protocol: ("words", WORDS))
    stats = oracle.build("mix", "teacher", 0, 2, 0, 0.25, 0.5, 1.0, commit=lambda: None)
    rows = stages.read_jsonl(tmp_path / "mix" / "sft.jsonl")
    metas = stages.read_jsonl(tmp_path / "mix" / "sft_meta.jsonl")
    assert len(rows) == len(metas) == stats["rows"] == 9
    # 7 lesion rows (6 oracle, 1 teacher) allow floor(0.25 * 7 / 0.75) = 2 lesion-free rows, one of them the teacher's.
    assert stats["rows_by_source_and_lesions"] == {
        "oracle/neg": 1,
        "oracle/single": 6,
        "teacher/neg": 1,
        "teacher/single": 1,
    }
    for row, meta in zip(rows, metas, strict=True):
        if meta["source"] == "teacher":
            assert row["n"] == meta["n"]
        else:
            assert row["prompt"][1]["content"][0]["image"] == meta["image"] and meta["think"] == oracle.ORACLE_THINK
    assert stats["oracle"]["episodes"] == 12 and stats["oracle"]["accepted"] == 12
    teacher_meta.append({"stratum": "t/none/neg/skull", "image": "/data/brain_v3b/slices/x/dev/y.png", "n": 2})
    (teacher / "sft.jsonl").write_text(
        "".join(json.dumps({"prompt": [], "tools": [], "n": i}) + "\n" for i in range(3))
    )
    (teacher / "sft_meta.jsonl").write_text("".join(json.dumps(meta) + "\n" for meta in teacher_meta))
    with pytest.raises(ValueError, match="off the train split"):
        oracle.build("mix2", "teacher", 0, 2, 0, 0.25, 0.5, 1.0, commit=lambda: None)


def test_rows_off_the_train_split_are_refused(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.jsonl"
    dataset = tmp_path / "train.jsonl"
    manifest.write_text(json.dumps({"image": "a/dev/x.png", "split": "dev"}) + "\n")
    dataset.write_text(json.dumps({"image": stages.SLICES + "a/dev/x.png"}) + "\n")
    monkeypatch.setattr(stages, "MANIFEST", manifest)
    monkeypatch.setattr(stages, "DATASET", dataset)
    with pytest.raises(ValueError, match="train split only"):
        stages.training_rows()

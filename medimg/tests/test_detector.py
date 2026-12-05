"""The detector baseline's data and record plumbing (medimg.eval.detector): training targets from gold boxes, the
slice it reads, the mirrored training sample and the prediction records the pinned scorer reads.
``python -m pytest medimg/tests/test_detector.py -q`` from the repository root (needs torch and torchvision)."""

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")

import torch
from PIL import Image

from medimg.env.rewards import MAX_ANSWER_BOXES
from medimg.eval import detector, records


def test_training_targets_are_corner_boxes_without_the_degenerate_ones():
    assert detector.target_boxes([[10, 20, 5, 8], [0, 0, 0, 4], [3, 3, 7, 0]]) == [[10, 20, 15, 28]]


def test_a_record_keeps_the_highest_scoring_boxes_up_to_the_answer_cap_clipped_to_the_frame():
    row = {"image": "a.png", "case": "p", "gold": [[0, 0, 10, 10]]}
    boxes = [[i, i, i + 10.0, i + 10.0] for i in range(12)] + [[-3.0, 470.0, 20.0, 490.0]]
    scores = [0.1 + 0.01 * i for i in range(12)] + [0.99]
    record = detector.prediction_record(row, boxes, scores)
    assert len(record["predictions"]) == MAX_ANSWER_BOXES
    assert record["predictions"][0] == {"box": [0.0, 470.0, 20.0, 480.0], "confidence": 0.99}
    confidences = [p["confidence"] for p in record["predictions"]]
    assert confidences == sorted(confidences, reverse=True) and min(confidences) == pytest.approx(0.13)
    assert (record["seed"], record["lesion"], record["parsed"], record["gold"]) == (0, True, True, row["gold"])


def test_a_slice_is_read_as_three_identical_channels_in_unit_range_and_other_sizes_are_refused(tmp_path):
    pixels = np.arange(480 * 480, dtype=np.uint32).reshape(480, 480) % 256
    Image.fromarray(pixels.astype(np.uint8), mode="L").save(tmp_path / "s.png")
    picture = detector.load_slice(str(tmp_path / "s.png"))
    assert picture.shape == (3, 480, 480) and picture.dtype == torch.float32
    assert torch.equal(picture[0], picture[2]) and picture[0, 0, 255] == 1.0 and picture[0, 0, 0] == 0.0
    Image.new("L", (256, 256)).save(tmp_path / "small.png")
    with pytest.raises(ValueError, match="not the 480 x 480 frame"):
        detector.load_slice(str(tmp_path / "small.png"))


def test_a_mirrored_sample_moves_its_boxes_with_the_pixels():
    picture = torch.zeros(3, 480, 480)
    picture[:, 100:120, 30:50] = 1.0
    flipped, boxes = detector.flip(picture, torch.tensor([[30.0, 100.0, 50.0, 120.0]]))
    x1, y1, x2, y2 = boxes[0].int().tolist()
    assert (x1, y1, x2, y2) == (430, 100, 450, 120)
    assert flipped[0, y1:y2, x1:x2].min() == 1.0 and flipped.sum() == picture.sum()


def test_map30_reads_records_with_the_pinned_scorer():
    row = {"image": "a", "case": "p", "gold": [[10, 10, 20, 20]]}
    hit = detector.prediction_record(row, [[10.0, 10.0, 30.0, 30.0]], [0.9])
    miss = detector.prediction_record(row, [[200.0, 200.0, 220.0, 220.0]], [0.9])
    assert detector.map30([hit]) == 1.0 and detector.map30([miss]) == 0.0


def test_the_summary_versions_are_plain_strings_that_unpickle_without_torch():
    versions = detector.library_versions()
    assert {type(v) for v in versions.values()} == {str}
    assert versions["torch"] == torch.__version__


def test_detector_records_carry_every_field_the_eval_aggregation_reads():
    rows = [
        detector.prediction_record(
            {"image": "a", "case": "p", "gold": [[10, 10, 20, 20]]}, [[10.0, 10.0, 30.0, 30.0]], [0.9]
        ),
        detector.prediction_record({"image": "b", "case": "p", "gold": []}, [], []),
    ]
    split = records.split_metrics(rows, {}, resamples=10)
    assert split["metrics"]["map30"]["value"] == 1.0
    assert (split["episodes"]["parse_rate"], split["episodes"]["mean_tool_calls"]) == (1.0, 0.0)

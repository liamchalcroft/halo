"""The eval's exploratory prompt variants (medimg.eval.prompt_variants): the prompts they build, how a reply in Gemma's
box convention is read back into frame pixels, and the record an episode in that convention gives.
``python -m pytest medimg/tests/test_prompt_variants.py -q`` from the repository root, in the Halo image."""

import json

import pytest

pytest.importorskip("halo.environments.environment_base", reason="needs the Halo image")

from medimg.env.environment import DIRECT_SYSTEM_PROMPT, SYSTEM_PROMPT
from medimg.env.rewards import FRAME_SIZE, parse_answer
from medimg.eval import prompt_variants, records


def reply(boxes: list[list], confidence: float = 0.7) -> str:
    payload = {"boxes": [{"box": box, "confidence": confidence} for box in boxes], "search_complete": True}
    return f"Two areas.\n```json\n{json.dumps(payload)}\n```"


@pytest.mark.parametrize("base", [SYSTEM_PROMPT, DIRECT_SYSTEM_PROMPT])
def test_the_contract_settings_leave_the_contract_prompt_byte_for_byte(base):
    assert prompt_variants.system_prompt(base, "pixel_xy", scope_instruction=False) is base


def test_the_gemma_prompt_changes_only_the_box_sentence_and_the_answer_schema():
    prompt = prompt_variants.system_prompt(DIRECT_SYSTEM_PROMPT, "gemma_yx1000", scope_instruction=False)
    assert "coordinates are pixels in that frame" not in prompt and "[x1, y1, x2, y2]" not in prompt
    assert prompt.count("[y_min, x_min, y_max, x_max]") == 2
    assert "normalized to a 1000 x 1000 grid over the image, origin at the top-left" in prompt
    restored = prompt
    for old, new in prompt_variants.GEMMA_PROMPT_EDITS:
        restored = restored.replace(new, old)
    assert restored == DIRECT_SYSTEM_PROMPT


def test_the_scope_instruction_is_one_paragraph_after_the_contract_prompt():
    prompt = prompt_variants.system_prompt(SYSTEM_PROMPT, "pixel_xy", scope_instruction=True)
    assert prompt == SYSTEM_PROMPT + "\n\n" + prompt_variants.SCOPE_INSTRUCTION


def test_a_gemma_box_is_read_y_first_on_the_1000_grid_and_scaled_to_frame_pixels():
    text = reply([[100, 200, 300, 400], [0, 0, 1000, 1000]])
    answer = parse_answer(prompt_variants.frame_answer(text, "gemma_yx1000", FRAME_SIZE))
    assert answer.boxes.tolist() == [[96.0, 48.0, 192.0, 144.0], [0.0, 0.0, 480.0, 480.0]]
    assert answer.confidences.tolist() == [0.7, 0.7]
    assert parse_answer(text) is None  # the same reply read as frame pixels leaves the frame


def test_a_gemma_box_off_the_grid_or_malformed_still_fails_the_parser():
    for boxes in ([[100, 200, 1100, 400]], [[300, 200, 100, 400]], [[True, 0, 10, 10]], [[1, 2, 3]]):
        assert parse_answer(prompt_variants.frame_answer(reply(boxes), "gemma_yx1000", FRAME_SIZE)) is None
    assert prompt_variants.frame_answer("no block", "gemma_yx1000", FRAME_SIZE) == "no block"
    assert prompt_variants.frame_answer("```json\n{oops\n```", "gemma_yx1000", FRAME_SIZE) == "```json\n{oops\n```"


def test_the_pixel_convention_reads_a_reply_as_written():
    text = reply([[100, 200, 300, 400]])
    assert prompt_variants.frame_answer(text, "pixel_xy", FRAME_SIZE) is text


def test_an_episode_record_scores_the_converted_boxes_and_keeps_the_raw_reply():
    text = reply([[100, 200, 600, 700]])
    sample = {
        "stats": {"generations": 1},
        "trajectory": {"messages": [], "info": {"completed": True, "final_response": text}},
    }
    row = {"image": "a", "case": "p", "gold": [[90, 50, 100, 90]]}
    gemma = records.episode_record(row, 0, sample, "gemma_yx1000")
    assert gemma["predictions"] == [{"box": [96.0, 48.0, 336.0, 288.0], "confidence": 0.7}] and gemma["parsed"]
    assert gemma["final_response"] == text
    strict = records.episode_record(row, 0, sample)
    assert (strict["parsed"], strict["predictions"]) == (False, [])

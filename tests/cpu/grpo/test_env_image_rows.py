#!/usr/bin/env python
"""An image run's training rows: each assistant turn trains on the engine's own prompt ids, whose image-token runs must
equal what the trainer's processor makes of the same image bytes, with the pixels that fill them; a turn the engine
returned no ids for drops its episode rather than training a render. The batch carries the pixels by patch in row
order, which TRL's buffer split and the per-chunk scorer cut per row, and the M-RoPE token types that place the image
on the processor's positions through left padding."""

import types

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import Qwen2VLImageProcessor
from trl.trainer.utils import (
    shuffle_sequence_dict,
    split_pixel_values_by_grid,
    split_tensor_dict,
    unsplit_pixel_values_by_grid,
)

from halo.data.vlm_render import decode_image, encode_grid_image
from halo.distributed.parallelism_config import ParallelismConfig
from halo.environments.episodes.episode_keys import EPISODE_INVALID_KEY, TASK_IMAGES_KEY
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.trainers.grpo.environmental.environmental_rules import reject_unsupported_image_settings
from halo.trainers.grpo.environmental.step_batch import BatchBuildFence
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.environmental.trajectory_tokenize import TurnRow, build_task_vision, image_token_runs
from halo.trainers.grpo.logprob_scoring import grid_image_rows
from tests.common.env_grpo_batch import engine_view_env
from tests.common.tiny_models import TINY_QWEN3_5_COMPOSITE_FAMILY, tiny_family_model
from tests.common.tiny_processors import tiny_processor

QUESTION = "Describe the image ."
ANSWER = "A square of noise ."


def _image(width: int, height: int, seed: int = 0) -> Image.Image:
    return Image.fromarray((np.random.RandomState(seed).rand(height, width, 3) * 255).astype("uint8"))


@pytest.fixture(scope="module")
def processor():
    return tiny_processor("qwen3_5_moe")


@pytest.fixture(scope="module")
def wide_processor():
    """The tiny processor with pixel bounds wide enough that an image keeps its aspect ratio."""
    wide = tiny_processor("qwen3_5_moe")
    wide.image_processor = Qwen2VLImageProcessor(patch_size=16, merge_size=2, min_pixels=32**2, max_pixels=128**2)
    return wide


@pytest.fixture(scope="module")
def uri(processor) -> str:
    return encode_grid_image(_image(56, 56), processor.image_processor)


def _engine_ids(processor, uri: str) -> tuple[list[int], list[int], dict[str, torch.Tensor]]:
    """``(prompt ids, sampled ids, the processor's batch)``: the engine's expansion of the conversation, cut after the
    assistant role marker where the generation prompt ends."""
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]},
        {"role": "assistant", "content": [{"type": "text", "text": ANSWER}]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False)
    batch = processor(text=[text], images=[decode_image(uri)], return_tensors="pt")
    ids = batch["input_ids"][0].tolist()
    cut = ids.index(processor.tokenizer.convert_tokens_to_ids("assistant")) + 1
    return ids[:cut], ids[cut:], batch


def _never_rendered(*_args, **_kwargs):
    raise AssertionError("an image row rendered its prompt instead of taking the engine's ids")


def _host(processor):
    host = object.__new__(DistributedAsyncEnvironmentalGRPOTrainer)
    host._vision_processor = processor
    host._rollout_routing_replay = False
    host._rollout_backend = "vllm"
    host._batch_errors = BatchBuildFence()
    host._warned_once = set()
    host.async_config = types.SimpleNamespace(
        rollout_chat_template_kwargs={},
        max_train_row_tokens=None,
        train_on_sampled_tokens=True,
        score_centering_top_k=None,
    )
    host._rollout_env = engine_view_env()
    host._rows_over_cap = 0
    host._context_limit = lambda: 10_000
    host._tokenizer = processor.tokenizer
    host.pad_token_id = processor.tokenizer.pad_token_id
    host.eos_token_id = processor.tokenizer.eos_token_id
    host._is_correction = False
    host._render_messages_to_ids = _never_rendered
    return host


def _result(uri: str, *turns: Message) -> RolloutResult:
    return RolloutResult(prompt=QUESTION, trajectory=Trajectory(messages=[Message.user(QUESTION, (uri,)), *turns]))


def _turn(prompt_ids, completion_ids, **fields) -> Message:
    return Message.assistant(ANSWER, token_ids=list(completion_ids), prompt_token_ids=prompt_ids, **fields)


def test_the_encoded_image_is_one_the_processor_resizes_no_further(wide_processor):
    for width, height in ((40, 90), (90, 40), (56, 56)):
        image = _image(width, height)
        uri = encode_grid_image(image, wide_processor.image_processor)
        grid = wide_processor.image_processor(images=[image], return_tensors="pt")["image_grid_thw"]
        (_, rows, columns) = grid[0].tolist()
        assert decode_image(uri).size == (columns * 16, rows * 16)
        assert torch.equal(build_task_vision(wide_processor, (uri,)).image_grid_thw, grid)


def test_portrait_and_landscape_images_expand_to_their_own_grids(wide_processor):
    portrait = build_task_vision(wide_processor, (encode_grid_image(_image(40, 90), wide_processor.image_processor),))
    landscape = build_task_vision(wide_processor, (encode_grid_image(_image(90, 40), wide_processor.image_processor),))
    assert portrait.image_grid_thw.tolist() == [[1, 6, 2]] and landscape.image_grid_thw.tolist() == [[1, 2, 6]]
    assert portrait.placeholder_runs == landscape.placeholder_runs == [3]


def test_one_image_and_the_same_image_twice(processor, uri):
    once = build_task_vision(processor, (uri,))
    twice = build_task_vision(processor, (uri, uri))
    assert once.image_grid_thw.tolist() == [[1, 4, 4]] and once.placeholder_runs == [4]
    assert twice.placeholder_runs == [4, 4]
    assert torch.equal(twice.pixel_values, torch.cat([once.pixel_values, once.pixel_values]))


def test_image_token_runs_are_read_in_order():
    assert image_token_runs([1, 9, 9, 2, 9, 3, 9, 9, 9], 9) == [2, 1, 3]
    assert image_token_runs([9, 9], 9) == [2] and image_token_runs([1, 2], 9) == []


def test_an_image_turn_trains_the_engine_ids_with_the_pixels_its_placeholders_expand_to(processor, uri):
    prompt, sampled, batch = _engine_ids(processor, uri)
    host = _host(processor)
    (row,) = host._tokenize_trajectory_turns(_result(uri, _turn(prompt, sampled)))
    assert host._batch_errors.reason is None, host._batch_errors.reason
    assert row.prompt_ids.tolist() == prompt and row.completion_ids.tolist() == sampled
    assert torch.equal(row.pixel_values, batch["pixel_values"])
    assert torch.equal(row.image_grid_thw, batch["image_grid_thw"])


@pytest.mark.parametrize("edit", ["one_short", "split", "none", "two_images"])
def test_a_prompt_whose_image_runs_disagree_with_the_processor_is_recorded_on_the_fence(processor, uri, edit):
    prompt, sampled, _ = _engine_ids(processor, uri)
    image_token = processor.image_token_id
    first = prompt.index(image_token)
    edited = {
        "one_short": prompt[:first] + prompt[first + 1 :],
        "split": prompt[: first + 2] + [processor.tokenizer.eos_token_id] + prompt[first + 2 :],
        "none": [token for token in prompt if token != image_token],
        "two_images": prompt + [image_token] * 4,
    }[edit]
    host = _host(processor)
    host._tokenize_trajectory_turns(_result(uri, _turn(edited, sampled)))
    assert host._batch_errors.reason is not None and "image-token runs" in host._batch_errors.reason


def test_a_turn_that_sampled_a_placeholder_drops_the_episode(processor, uri):
    prompt, sampled, _ = _engine_ids(processor, uri)
    result = _result(uri, _turn(prompt, [*sampled, processor.image_token_id]))
    host = _host(processor)
    (row,) = host._tokenize_trajectory_turns(result)
    assert result.trajectory.info[EPISODE_INVALID_KEY] and row.pixel_values is None and not row.loss_mask.any()


def test_a_turn_without_sampled_ids_drops_an_image_episode_instead_of_rendering_it(processor, uri):
    prompt, _, _ = _engine_ids(processor, uri)
    result = _result(uri, Message.assistant(ANSWER, token_ids=None, prompt_token_ids=prompt))
    (row,) = _host(processor)._tokenize_trajectory_turns(result)
    assert result.trajectory.info[EPISODE_INVALID_KEY] and not row.loss_mask.any()


def test_a_turn_without_engine_prompt_ids_drops_the_episode_unless_it_only_takes_a_penalty(processor, uri):
    prompt, sampled, _ = _engine_ids(processor, uri)
    trainable = _result(uri, _turn(None, sampled))
    (row,) = _host(processor)._tokenize_trajectory_turns(trainable)
    assert trainable.trajectory.info[EPISODE_INVALID_KEY] and not row.loss_mask.any()

    cut = _result(uri, _turn(None, sampled, truncated=True), Message.user("go on"), _turn(prompt, sampled))
    (kept,) = _host(processor)._tokenize_trajectory_turns(cut)
    assert EPISODE_INVALID_KEY not in cut.trajectory.info and kept.pixel_values is not None


def test_a_later_observation_leaves_an_earlier_turns_row_unchanged(processor, uri):
    """Each turn is its own row over the prompt the engine served it, so what the environment answered later never
    reaches an earlier action's tokens."""
    prompt, sampled, _ = _engine_ids(processor, uri)

    def rows(observation: str) -> list[TurnRow]:
        later = [*prompt, *sampled, *processor.tokenizer(observation)["input_ids"]]
        result = _result(uri, _turn(prompt, sampled), Message.user(observation), _turn(later, sampled))
        return _host(processor)._tokenize_trajectory_turns(result)

    first, second = rows("A square ."), rows("Describe noise of the square .")
    assert torch.equal(first[0].prompt_ids, second[0].prompt_ids)
    assert torch.equal(first[0].completion_ids, second[0].completion_ids)
    assert not torch.equal(first[1].prompt_ids, second[1].prompt_ids)


def _bool_row(prompt: list[int], completion: list[int], marker: float | None, grid: list[int] | None) -> TurnRow:
    """A row whose pixels, when it has an image, all hold ``marker``."""
    pixels = grid_tensor = None
    if grid is not None:
        grid_tensor = torch.tensor([grid])
        pixels = torch.full((int(grid_tensor.prod()), 6), marker)
    return TurnRow(
        torch.tensor(prompt),
        torch.tensor(completion),
        torch.ones(len(completion), dtype=torch.bool),
        None,
        None,
        pixel_values=pixels,
        image_grid_thw=grid_tensor,
    )


def test_the_batch_carries_each_rows_pixels_through_trls_buffer_split(processor):
    image = processor.image_token_id
    rows = [
        _bool_row([3, image, image, 4], [5], 1.0, [1, 2, 4]),
        _bool_row([1], [1], None, None),
        _bool_row([3, image, 4], [5, 6], 2.0, [1, 2, 2]),
        _bool_row([3, 4, 4], [5], None, None),
    ]
    step = _host(processor)._stack_rows(rows, torch.device("cpu"))
    vision = step.vision
    assert vision["num_images"] == [1, 0, 1, 0]
    assert vision["image_grid_thw"].tolist() == [[1, 2, 4], [1, 2, 2]] and vision["pixel_values"].shape == (12, 6)
    assert torch.equal(vision["mm_token_type_ids"], (step.prompt_completion_ids == image).long())

    markers = torch.tensor([1.0, 0.0, 2.0, 0.0])
    batch = {"prompt_ids": step.prompt_ids, "marker": markers, **vision}
    torch.manual_seed(3)
    for chunk in split_tensor_dict(shuffle_sequence_dict(split_pixel_values_by_grid(batch)), 2):
        chunk = unsplit_pixel_values_by_grid(chunk)
        for start in range(2):
            images = grid_image_rows(chunk, start, start + 1)
            marker = float(chunk["marker"][start])
            assert ("pixel_values" in images) == (marker != 0.0)
            if marker:
                assert bool((images["pixel_values"] == marker).all())
                assert int(images["image_grid_thw"].prod()) == images["pixel_values"].size(0)
                ids = chunk["prompt_ids"][start]
                assert int((images["mm_token_type_ids"][0][: ids.numel()] == 1).sum()) == int((ids == image).sum())


def test_a_text_run_builds_no_image_inputs(processor):
    host = _host(processor)
    host._vision_processor = None
    assert host._stack_rows([_bool_row([3, 4], [5], None, None)], torch.device("cpu")).vision is None


def test_each_scoring_chunk_takes_its_own_images_and_one_holding_none_takes_none():
    host = object.__new__(DistributedAsyncEnvironmentalGRPOTrainer)
    calls = []

    def full_logits(model, ids, mask, keep, compute_entropy=False, **images):
        calls.append(images)
        return torch.zeros(ids.size(0), keep), torch.ones(ids.size(0), keep) if compute_entropy else None, None

    host._full_logits_logps = full_logits
    vision = {
        "num_images": [0, 1, 0, 0, 1],
        "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 4]]),
        "pixel_values": torch.cat([torch.full((4, 6), 1.0), torch.full((8, 6), 2.0)]),
        "mm_token_type_ids": torch.zeros(5, 3, dtype=torch.long),
    }
    logps, entropies, _ = host._grid_image_logps(None, torch.zeros(5, 3), torch.ones(5, 3), 2, 2, True, vision)
    assert logps.shape == (5, 2) and entropies.shape == (5, 2)
    assert [sorted(call) for call in calls] == [
        ["image_grid_thw", "mm_token_type_ids", "num_images", "pixel_values"],
        ["mm_token_type_ids"],
        ["image_grid_thw", "mm_token_type_ids", "num_images", "pixel_values"],
    ]
    assert bool((calls[0]["pixel_values"] == 1.0).all()) and calls[0]["num_images"] == [0, 1]
    assert bool((calls[2]["pixel_values"] == 2.0).all()) and calls[2]["num_images"] == [1]


@torch.no_grad()
def test_the_left_padded_batch_places_the_image_where_the_processor_does(processor, uri):
    """Through the dense Qwen3.5 composite: M-RoPE positions and logits of the image row match the processor's
    unpadded batch, and blank pixels move them, so the image reached the forward."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_QWEN3_5_COMPOSITE_FAMILY, processor.tokenizer).eval()
    model.config.image_token_id = processor.image_token_id
    prompt, sampled, batch = _engine_ids(processor, uri)
    host = _host(processor)
    (row,) = host._tokenize_trajectory_turns(_result(uri, _turn(prompt, sampled)))
    row = row._replace(loss_mask=row.loss_mask.bool())
    longer_text = processor.tokenizer(" ".join(["noise"] * (len(prompt) + 3)))["input_ids"]
    step = host._stack_rows([row, _bool_row(longer_text, [1], None, None)], torch.device("cpu"))
    images = {key: value for key, value in step.vision.items() if key != "num_images"}
    attended = step.attention_mask[0].bool()
    assert not attended.all(), "premise: the image row is left-padded"

    expected_positions, _ = model.model.get_rope_index(
        batch["input_ids"], batch["mm_token_type_ids"], batch["image_grid_thw"], attention_mask=batch["attention_mask"]
    )
    positions, _ = model.model.get_rope_index(
        step.prompt_completion_ids,
        images["mm_token_type_ids"],
        images["image_grid_thw"],
        attention_mask=step.attention_mask,
    )
    assert torch.equal(positions[:, 0, attended], expected_positions[:, 0])
    assert not torch.equal(expected_positions[0, 0], torch.arange(expected_positions.size(-1)))

    expected = model(**batch, use_cache=False).logits[0]
    logits = model(
        input_ids=step.prompt_completion_ids, attention_mask=step.attention_mask, use_cache=False, **images
    ).logits[0, attended]
    torch.testing.assert_close(logits, expected, atol=1e-4, rtol=1e-4)
    blank = images | {"pixel_values": torch.zeros_like(images["pixel_values"])}
    blanked = model(input_ids=step.prompt_completion_ids, attention_mask=step.attention_mask, use_cache=False, **blank)
    assert not torch.allclose(blanked.logits[0, attended][-len(sampled) :], expected[-len(sampled) :])


@pytest.mark.parametrize("count", [0, 2])
def test_a_row_without_exactly_one_image_is_recorded_on_the_fence(processor, count):
    host = _host(processor)
    context = {TASK_IMAGES_KEY: [_image(56, 56)] * count}
    host._stamp_task_image(context)
    assert host._batch_errors.reason is not None and f"{count} images" in host._batch_errors.reason
    assert context[TASK_IMAGES_KEY] == ()


def test_a_rows_one_image_reaches_the_episode_as_a_grid_sized_data_uri(processor):
    host = _host(processor)
    context = {TASK_IMAGES_KEY: _image(56, 56)}
    host._stamp_task_image(context)
    (uri,) = context[TASK_IMAGES_KEY]
    assert host._batch_errors.reason is None and decode_image(uri).size == (64, 64)


def test_an_image_run_never_deals_rows_by_length(processor):
    host = object.__new__(DistributedAsyncEnvironmentalGRPOTrainer)
    host._vision_processor = processor
    host.args = types.SimpleNamespace()
    assert "pixels" in host._length_order_blocker()


def _image_config(**overrides) -> types.SimpleNamespace:
    fields = {
        "rollout_backend": "vllm",
        "train_on_sampled_tokens": True,
        "packed_microbatch_tokens": None,
        "length_ordered_microbatches": None,
        "routing_replay": "none",
        "isr_engine_reference": False,
    }
    return types.SimpleNamespace(**fields | overrides)


_TAKES_IMAGES = types.SimpleNamespace(TAKES_IMAGES=True)


def test_a_supported_image_run_passes():
    reject_unsupported_image_settings(_TAKES_IMAGES, _image_config(), ParallelismConfig(), tower_frozen=True)


@pytest.mark.parametrize(
    ("env", "config", "parallelism", "frozen", "reason"),
    [
        (types.SimpleNamespace(TAKES_IMAGES=False), {}, {}, True, "does not declare TAKES_IMAGES"),
        (_TAKES_IMAGES, {"rollout_backend": "sglang"}, {}, True, "rollout_backend: 'sglang'"),
        (_TAKES_IMAGES, {"train_on_sampled_tokens": False}, {}, True, "train_on_sampled_tokens: false"),
        (_TAKES_IMAGES, {}, {}, False, "freeze_vision_tower"),
        (_TAKES_IMAGES, {"packed_microbatch_tokens": 4096}, {}, True, "packed_microbatch_tokens"),
        (_TAKES_IMAGES, {"length_ordered_microbatches": True}, {}, True, "length_ordered_microbatches"),
        (_TAKES_IMAGES, {"routing_replay": "recompute"}, {}, True, "routing_replay: 'recompute'"),
        (_TAKES_IMAGES, {"isr_engine_reference": True}, {}, True, "isr_engine_reference"),
        (_TAKES_IMAGES, {}, {"tp_size": 2}, True, "tensor_parallel_size=2"),
        (_TAKES_IMAGES, {}, {"expert_tp_size": 2}, True, "expert_tensor_parallel_size=2"),
        (_TAKES_IMAGES, {}, {"cp_size": 2}, True, "context_parallel_size=2"),
    ],
)
def test_each_unsupported_image_setting_is_refused(env, config, parallelism, frozen, reason):
    layout = types.SimpleNamespace(**{"tp_size": 1, "expert_tp_size": 1, "cp_size": 1} | parallelism)
    with pytest.raises(ValueError, match=reason.replace("(", r"\(").replace(")", r"\)")):
        reject_unsupported_image_settings(env, _image_config(**config), layout, tower_frozen=frozen)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

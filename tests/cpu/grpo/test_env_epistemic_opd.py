#!/usr/bin/env python
"""The epistemically-gated OPD term of environmental GRPO: the per-turn hints an environment writes, spliced into each
turn's engine prompt at the end of its last observation; the teacher rows the batch carries, whose image runs and
M-RoPE positions are the student's up to the hint; the term on the rows the hint gates, with the student's pixels; and
its refusals. At beta 0 the step trains exactly what the gate-off step does, and with the importance weight taken from
the loss forward it trains what the no-grad pass's weight trains."""

import inspect
import math
import types
from collections import defaultdict

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import Qwen3Config, Qwen3ForCausalLM
from trl.trainer.utils import split_pixel_values_by_grid, split_tensor_dict, unsplit_pixel_values_by_grid

from halo.configs.distillation import SDPGArguments
from halo.configs.grpo_environmental import EPISTEMIC_HINTS_KEY, EpistemicSDPGArguments
from halo.data.vlm_render import encode_grid_image
from halo.environments.episodes.episode_keys import EPISODE_INVALID_KEY
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.trainers.distillation.divergences import pooled_token_mean, reverse_kl_loss
from halo.trainers.distillation.opd_term import beta_warmup_decay
from halo.trainers.grpo.environmental.loss.loss_forward_weights import LossForwardImportanceMixin
from halo.trainers.grpo.environmental.step_batch import (
    EPISTEMIC_GATE_KEY,
    EPISTEMIC_GATED_TOKENS_KEY,
    GATED_ROWS_FRAC_KEY,
    TEACHER_MM_TOKEN_TYPE_IDS_KEY,
    BatchBuildFence,
)
from halo.trainers.grpo.environmental.trainer import (
    EPISTEMIC_OPD_KL_KEY,
    DistributedAsyncEnvironmentalGRPOTrainer,
    reject_unsupported_epistemic_term,
)
from halo.trainers.grpo.environmental.trajectory_tokenize import (
    HINTED_TURNS_FRAC_KEY,
    TurnRow,
    build_task_vision,
    image_token_runs,
    single_trajectory_row,
)
from halo.trainers.grpo.loss_forward_seam import LossForwardSeam
from halo.trainers.grpo.objective.logratio import LOGRATIO_MEAN_KEY, compute_is_ratio
from halo.trainers.grpo.objective.loss_inputs import (
    IMPORTANCE_RATIO_KEY,
    IS_CORRECTED_MASK_KEY,
    IS_SAMPLING_LOGPS_KEY,
    NEGATIVE_ONLY_ROWS_KEY,
)
from halo.trainers.metrics.world_metrics import WorldMetrics
from tests.common.env_grpo_batch import batch_host, build, engine_view_env, episode, row
from tests.common.models import QWEN3_5_2B, TINY_QWEN3_CONFIG
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_QWEN3_5_COMPOSITE_FAMILY, tiny_family_model
from tests.common.tiny_processors import tiny_processor
from tests.common.tokenizers import load_cached_tokenizer
from tests.common.world_metrics import flushed_metrics

Trainer = DistributedAsyncEnvironmentalGRPOTrainer
VISION_TEMPLATE = REPO_ROOT / "jinja-templates/qwen3/qwen3.5-reasoning-effort-vision.jinja"
HINT = "Your inspections so far confirm a lesion at [150, 200, 180, 230]."
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Run Python.",
            "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
        },
    }
]
_GRAD_ACCUM = 2


# --- Config and refusals ---


def test_the_term_knobs_are_refused_with_the_gate_off():
    with pytest.raises(ValueError, match="epistemic_gate_mode: off"):
        EpistemicSDPGArguments(sdpg_beta_base=1.0)
    with pytest.raises(ValueError, match="epistemic_gate_mode: off"):
        EpistemicSDPGArguments(sdpg_beta_decay_shape="linear")
    EpistemicSDPGArguments(epistemic_gate_mode="evidence", sdpg_beta_base=1.0, sdpg_beta_decay_shape="linear")


@pytest.mark.parametrize(
    "fields",
    [
        {"epistemic_gate_mode": "sometimes"},
        {"epistemic_gate_mode": "evidence", "sdpg_beta_base": -0.1},
        {"epistemic_gate_mode": "evidence", "sdpg_beta_base": math.nan},
        {"epistemic_gate_mode": "evidence", "sdpg_beta_decay_fraction": 1.5},
        {"epistemic_gate_mode": "evidence", "sdpg_beta_decay_shape": "step"},
        {"epistemic_gate_mode": "evidence", "sdpg_loss": "l2"},
    ],
)
def test_malformed_term_knobs_are_refused(fields):
    with pytest.raises(ValueError):
        EpistemicSDPGArguments(**fields)


def _parallelism(**sizes) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        **{"ep_size": 1, "tp_size": 1, "expert_tp_size": 1, "cp_size": 1, "pp_size": 1} | sizes
    )


def _rollout_config(**fields) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        **{"epistemic_gate_mode": "evidence", "train_on_sampled_tokens": True, "packed_microbatch_tokens": None}
        | fields
    )


@pytest.mark.parametrize(
    ("config", "parallelism", "named"),
    [
        ({}, {"ep_size": 2}, "expert_parallel_size=2"),
        ({}, {"tp_size": 2}, "tensor_parallel_size=2"),
        ({}, {"expert_tp_size": 2}, "expert_tensor_parallel_size=2"),
        ({}, {"cp_size": 2}, "context_parallel_size=2"),
        ({}, {"pp_size": 2}, "pipeline_parallel_size=2"),
        ({"packed_microbatch_tokens": 4096}, {}, "packed_microbatch_tokens"),
        ({"train_on_sampled_tokens": False}, {}, "train_on_sampled_tokens: false"),
    ],
)
def test_the_term_is_refused_where_it_was_not_verified(config, parallelism, named):
    with pytest.raises(ValueError, match=named):
        reject_unsupported_epistemic_term(_rollout_config(**config), _parallelism(**parallelism))


def test_plain_data_parallelism_and_the_gate_off_pass():
    reject_unsupported_epistemic_term(_rollout_config(), _parallelism())
    reject_unsupported_epistemic_term(
        _rollout_config(epistemic_gate_mode="off", packed_microbatch_tokens=1), _parallelism(ep_size=2)
    )


@pytest.mark.parametrize(
    ("step", "shape", "expected"),
    [
        (0, "cosine", 0.5),
        (80, "cosine", 0.5),
        (85, "linear", 0.375),
        (85, "cosine", 0.25 * (1 + math.cos(math.pi / 4))),
        (90, "cosine", 0.25),
        (100, "cosine", 0.0),
    ],
)
def test_beta_is_constant_then_decays_over_the_last_fifth(step, shape, expected):
    assert beta_warmup_decay(step, 100, 0.5, 0, 20, shape=shape) == pytest.approx(expected)
    host = object.__new__(Trainer)
    host.async_config = types.SimpleNamespace(
        sdpg_beta_base=0.5, sdpg_beta_decay_fraction=0.2, sdpg_beta_decay_shape=shape
    )
    host.state = types.SimpleNamespace(global_step=step, max_steps=100)
    assert host._opd_beta() == pytest.approx(expected)


# --- Hints per turn ---


def _hint_host(mode: str, *, training: bool = True) -> Trainer:
    host = object.__new__(Trainer)
    host.model = types.SimpleNamespace(training=training)
    host._epistemic_gate_mode = mode
    host._batch_errors = BatchBuildFence()
    return host


def _hinted_result(hints: dict | None, *, assistant_turns: int = 3, valid: bool = True) -> RolloutResult:
    messages = [Message.user("p")]
    for _ in range(assistant_turns):
        messages += [Message.assistant("a"), Message.user("o")]
    trajectory = Trajectory(messages=messages[:-1])
    if hints is not None:
        trajectory.info[EPISTEMIC_HINTS_KEY] = hints
    if not valid:
        trajectory.info[EPISODE_INVALID_KEY] = True
    return RolloutResult(prompt="p", trajectory=trajectory)


def test_the_active_modes_hints_are_read_and_the_gate_off_reads_none():
    hints = {"evidence": [None, HINT, None], "all_turns": [None, "x", "y"]}
    assert _hint_host("evidence")._turn_hints(_hinted_result(hints)) == [None, HINT, None]
    assert _hint_host("all_turns")._turn_hints(_hinted_result(hints)) == [None, "x", "y"]
    host = _hint_host("off")
    assert host._turn_hints(_hinted_result(None)) is None and host._batch_errors.reason is None


@pytest.mark.parametrize(
    "hints", [None, {"all_turns": [None, "x", "y"]}, {"evidence": [None, HINT]}], ids=["none", "other-mode", "short"]
)
def test_a_valid_episode_without_one_hint_per_turn_is_recorded_on_the_fence(hints):
    host = _hint_host("evidence")
    assert host._turn_hints(_hinted_result(hints)) is None
    assert "one hint (or None) per assistant turn" in host._batch_errors.reason


def test_an_eval_round_reads_no_hints_and_fails_nothing():
    host = _hint_host("evidence", training=False)
    assert host._turn_hints(_hinted_result(None)) is None and host._batch_errors.reason is None


def test_an_invalid_episode_without_hints_trains_no_term_and_fails_nothing():
    host = _hint_host("evidence")
    assert host._turn_hints(_hinted_result(None, valid=False)) is None and host._batch_errors.reason is None


# --- The splice, on Qwen3.5's own template ---


@pytest.fixture(scope="module")
def qwen_tokenizer():
    tokenizer = load_cached_tokenizer(QWEN3_5_2B)
    tokenizer.chat_template = VISION_TEMPLATE.read_text()
    return tokenizer


def _splice_host(tokenizer, **template_kwargs) -> Trainer:
    host = object.__new__(Trainer)
    host.processing_class = host._tokenizer = tokenizer
    host._batch_errors = BatchBuildFence()
    host.async_config = types.SimpleNamespace(rollout_chat_template_kwargs=template_kwargs)
    host._tools_schema = TOOLS
    return host


def _engine_prompt(tokenizer, image_tokens: int = 6, **template_kwargs) -> list[int]:
    """A second turn's prompt as the engine serves it: the image turn, a tool call and its output, the generation
    prompt, with the image placeholder expanded to ``image_tokens`` tokens."""
    messages = [
        {"role": "system", "content": "Read the slice."},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Find the lesions."}]},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "python", "arguments": {"code": "print(1)"}}}],
        },
        {"role": "tool", "content": "{'mean': 0.4}", "tool_call_id": "c0", "name": "python"},
    ]
    text = tokenizer.apply_chat_template(
        messages, tools=TOOLS, tokenize=False, add_generation_prompt=True, **template_kwargs
    )
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    first = ids.index(pad)
    return ids[:first] + [pad] * image_tokens + ids[first + 1 :]


@pytest.mark.parametrize("thinking", [True, False], ids=["thinking", "no-thinking"])
def test_the_hint_closes_the_last_observation_ahead_of_its_end_and_the_assistant_header(qwen_tokenizer, thinking):
    kwargs = {} if thinking else {"enable_thinking": False}
    host = _splice_host(qwen_tokenizer, **kwargs)
    header = "<|im_end|>\n<|im_start|>assistant\n" + ("<think>\n" if thinking else "<think>\n\n</think>\n\n")
    assert qwen_tokenizer.decode(host._generation_prompt_ids) == header

    prompt = _engine_prompt(qwen_tokenizer, **kwargs)
    teacher = host._hinted_prompt_ids(torch.tensor(prompt), HINT).tolist()
    assert host._batch_errors.reason is None, host._batch_errors.reason
    im_end = qwen_tokenizer.convert_tokens_to_ids("<|im_end|>")
    cut = len(prompt) - 1 - prompt[::-1].index(im_end)
    hint_ids = qwen_tokenizer("\n" + HINT, add_special_tokens=False)["input_ids"]
    assert teacher == prompt[:cut] + hint_ids + prompt[cut:]
    assert f"</tool_response>\n{HINT}<|im_end|>\n<|im_start|>assistant" in qwen_tokenizer.decode(teacher)
    image = qwen_tokenizer.convert_tokens_to_ids("<|image_pad|>")
    assert [i for i, t in enumerate(teacher) if t == image] == [i for i, t in enumerate(prompt) if t == image]
    assert image_token_runs(teacher, image) == image_token_runs(prompt, image) == [6]


def test_a_prompt_that_does_not_end_on_the_generation_prompt_gets_no_hint(qwen_tokenizer):
    host = _splice_host(qwen_tokenizer)
    prompt = _engine_prompt(qwen_tokenizer)
    assert host._hinted_prompt_ids(torch.tensor(prompt[:-1]), HINT) is None
    assert "generation prompt" in host._batch_errors.reason


# --- Rows, the teacher's inputs and its forward, on a tiny Qwen3.5 ---


@pytest.fixture(scope="module")
def processor():
    return tiny_processor("qwen3_5_moe")


@pytest.fixture(scope="module")
def uri(processor) -> str:
    image = Image.fromarray((np.random.RandomState(0).rand(56, 56, 3) * 255).astype("uint8"))
    return encode_grid_image(image, processor.image_processor)


def _tiny_engine_ids(processor) -> tuple[list[int], list[int]]:
    """(prompt, sampled): the tiny template's render cut after the assistant role word."""
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe the image ."}]},
        {"role": "assistant", "content": [{"type": "text", "text": "A square of noise ."}]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False)
    image = Image.fromarray((np.random.RandomState(0).rand(56, 56, 3) * 255).astype("uint8"))
    ids = processor(text=[text], images=[image], return_tensors="pt")["input_ids"][0].tolist()
    cut = ids.index(processor.tokenizer.convert_tokens_to_ids("assistant")) + 1
    return ids[:cut], ids[cut:]


def _tiny_host(processor, mode: str = "evidence") -> Trainer:
    """A trainer stand-in whose tokenizing, stacking and loss are real; the tiny template's generation prompt is the
    user turn's end marker and the assistant role word."""
    tokenizer = processor.tokenizer
    host = object.__new__(Trainer)
    host.model = types.SimpleNamespace(training=True)
    host._vision_processor = processor
    host._SCORED_BATCHES_CARRY_IMAGES = True
    host._epistemic_gate_mode = mode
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
    host._tokenizer = tokenizer
    host.pad_token_id = tokenizer.pad_token_id
    host.eos_token_id = tokenizer.eos_token_id
    host._is_correction = False
    host._generation_prompt_ids = [
        tokenizer.convert_tokens_to_ids("<eos>"),
        tokenizer.convert_tokens_to_ids("assistant"),
    ]
    return host


def test_each_turns_row_takes_its_own_hint_counting_turns_that_made_no_row(processor, uri):
    """Hints align with every assistant turn: a zero-token turn makes no row but still owns its hint slot."""
    prompt, sampled = _tiny_engine_ids(processor)
    turns = [
        Message.assistant("a", token_ids=sampled, prompt_token_ids=prompt),
        Message.assistant("b", token_ids=[], prompt_token_ids=prompt),
        Message.assistant("c", token_ids=sampled, prompt_token_ids=prompt),
    ]
    messages = [Message.user("Describe the image .", (uri,))]
    for turn in turns:
        messages += [turn, Message.user("go on")]
    trajectory = Trajectory(messages=messages[:-1])
    trajectory.info[EPISTEMIC_HINTS_KEY] = {"evidence": [None, "A square", "noise ."], "all_turns": [None, "x", "x"]}
    host = _tiny_host(processor)
    first, last = host._tokenize_trajectory_turns(RolloutResult(prompt="p", trajectory=trajectory))
    assert host._batch_errors.reason is None, host._batch_errors.reason
    assert first.teacher_prompt_ids is None
    hint = processor.tokenizer("\nnoise .", add_special_tokens=False)["input_ids"]
    assert last.teacher_prompt_ids.tolist() == prompt[:-2] + hint + prompt[-2:]
    assert last.pixel_values is not None and torch.equal(last.prompt_ids, torch.tensor(prompt))


def _image_rows(processor, uri) -> list[TurnRow]:
    """Two image rows of different prompt lengths, the first hinted, so left padding moves every position."""
    prompt, sampled = _tiny_engine_ids(processor)
    vision = build_task_vision(processor, (uri,))
    host = _tiny_host(processor)
    words = processor.tokenizer("Describe", add_special_tokens=False)["input_ids"]
    rows = []
    for extra, hint in ((0, "noise . A square"), (3, None)):
        ids = torch.tensor(prompt[:1] + words * extra + prompt[1:])
        rows.append(
            TurnRow(
                ids,
                torch.tensor(sampled),
                torch.ones(len(sampled), dtype=torch.bool),
                None,
                None,
                pixel_values=vision.pixel_values,
                image_grid_thw=vision.image_grid_thw,
                teacher_prompt_ids=None if hint is None else host._hinted_prompt_ids(ids, hint),
            )
        )
    return rows


def test_the_teacher_rows_keep_the_students_image_runs_and_gate_only_hinted_rows(processor, uri):
    host = _tiny_host(processor)
    rows = _image_rows(processor, uri)
    step = host._stack_rows(rows, torch.device("cpu"))
    teacher = host._stack_teacher_rows(rows, step)
    assert teacher[EPISTEMIC_GATE_KEY].tolist() == [True, False]
    teacher_ids = torch.cat([teacher["teacher_prompt_ids"], step.completion_ids], dim=1)
    teacher_mask = torch.cat([teacher["teacher_prompt_mask"], step.completion_mask], dim=1)
    image = processor.image_token_id
    assert torch.equal(teacher[TEACHER_MM_TOKEN_TYPE_IDS_KEY], (teacher_ids == image).long())
    for r, turn_row in enumerate(rows):
        student = step.prompt_completion_ids[r][torch.cat([step.prompt_mask, step.completion_mask], 1)[r]].tolist()
        hinted = teacher_ids[r][teacher_mask[r]].tolist()
        assert image_token_runs(hinted, image) == image_token_runs(student, image)
        assert [i for i, t in enumerate(hinted) if t == image] == [i for i, t in enumerate(student) if t == image]
        expected = (
            student
            if turn_row.teacher_prompt_ids is None
            else turn_row.teacher_prompt_ids.tolist() + turn_row.completion_ids.tolist()
        )
        assert hinted == expected


def _tiny_vlm(processor):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_QWEN3_5_COMPOSITE_FAMILY, processor.tokenizer)
    model.config.image_token_id = processor.image_token_id
    if hasattr(model, "image_token_id"):
        model.image_token_id = processor.image_token_id
    return model.float().train()


def test_the_teachers_m_rope_positions_are_the_students_shifted_past_the_hint(processor, uri):
    """Image tokens keep their 3D positions, every text position after the hint moves by its length, in all three
    sections; left padding shifts a whole row alike, so positions are read from each row's first real token."""
    host = _tiny_host(processor)
    rows = _image_rows(processor, uri)
    step = host._stack_rows(rows, torch.device("cpu"))
    teacher = host._stack_teacher_rows(rows, step)
    model = _tiny_vlm(processor)
    student_mask = torch.cat([step.prompt_mask, step.completion_mask], 1).long()
    teacher_ids = torch.cat([teacher["teacher_prompt_ids"], step.completion_ids], dim=1)
    teacher_mask = torch.cat([teacher["teacher_prompt_mask"], step.completion_mask], 1).long()
    student_pos, _ = model.model.get_rope_index(
        step.prompt_completion_ids, step.vision["mm_token_type_ids"], step.vision["image_grid_thw"], student_mask
    )
    teacher_pos, _ = model.model.get_rope_index(
        teacher_ids, teacher[TEACHER_MM_TOKEN_TYPE_IDS_KEY], step.vision["image_grid_thw"], teacher_mask
    )

    def real(positions: torch.Tensor, mask: torch.Tensor, r: int) -> torch.Tensor:
        kept = positions[:, r, mask[r].bool()]
        return kept - kept[:, :1]

    hinted = rows[0]
    hint_len = len(hinted.teacher_prompt_ids) - len(hinted.prompt_ids)
    cut = len(hinted.prompt_ids) - 2
    assert hinted.prompt_ids.tolist().index(processor.image_token_id) < cut, "the image precedes the splice"
    student, taught = real(student_pos, student_mask, 0), real(teacher_pos, teacher_mask, 0)
    assert taught.size(1) == student.size(1) + hint_len
    assert torch.equal(taught[:, :cut], student[:, :cut]), (
        "the image and the text before the hint keep their positions"
    )
    assert torch.equal(taught[:, cut + hint_len :], student[:, cut:] + hint_len)
    assert torch.equal(real(teacher_pos, teacher_mask, 1), real(student_pos, student_mask, 1))


def _loss_host(model, processor, mode: str, beta: float, *, chunked: bool = True) -> Trainer:
    host = _tiny_host(processor, mode) if processor is not None else object.__new__(Trainer)
    host._epistemic_gate_mode = mode
    host.model = model
    host.async_config = types.SimpleNamespace(
        sdpg_beta_base=beta, sdpg_beta_decay_fraction=0.2, sdpg_beta_decay_shape="cosine", score_centering_top_k=None
    )
    if mode != "off":
        host._adopt_opd_term(SDPGArguments(sdpg_beta_base=beta))
        host._epistemic_metrics = WorldMetrics()
    host.state = types.SimpleNamespace(global_step=3, max_steps=100)
    host.args = types.SimpleNamespace(
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        steps_per_generation=_GRAD_ACCUM,
        report_to=[],
        delta=None,
        use_bias_correction_kl=False,
    )
    host.accelerator = types.SimpleNamespace(
        unwrap_model=lambda module: module,
        is_main_process=False,
        num_processes=1,
        gather=lambda tensor: tensor,
        reduce=lambda tensor, reduction: tensor,
    )
    host._use_chunked_grpo_logprobs = chunked
    host.model_kwarg_keys = inspect.signature(model.forward).parameters.keys()
    host.temperature = 1.0
    host._entropy_bonus_enabled = host.aux_loss_enabled = host.use_vllm = False
    host.top_entropy_quantile, host.off_policy_mask_threshold = 1.0, None
    host.importance_sampling_level, host.loss_type, host.beta = "token", "dapo", 0.0
    host.epsilon_low = host.epsilon_high = 0.2
    host.current_gradient_accumulation_steps = _GRAD_ACCUM
    host._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    return host


def _image_inputs(processor, uri) -> dict:
    host = _tiny_host(processor)
    rows = _image_rows(processor, uri)
    step = host._stack_rows(rows, torch.device("cpu"))
    return {
        "prompt_ids": step.prompt_ids,
        "prompt_mask": step.prompt_mask,
        "completion_ids": step.completion_ids,
        "completion_mask": step.completion_mask,
        "tool_mask": step.tool_mask,
        "advantages": torch.tensor([0.5, -0.5]),
        "num_items_in_batch": step.tool_mask.sum(),
        **step.vision,
        **host._stack_teacher_rows(rows, step),
        EPISTEMIC_GATED_TOKENS_KEY: step.tool_mask[0].sum(),
    }


def _step(host, model, inputs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    loss = host._compute_loss(model, dict(inputs))
    loss.backward()
    return loss.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def _completion_logits(model, prefix_ids, prefix_mask, inputs, mm_token_type_ids):
    keep = inputs["completion_ids"].size(1)
    logits = model(
        input_ids=torch.cat([prefix_ids, inputs["completion_ids"]], 1),
        attention_mask=torch.cat([prefix_mask, inputs["completion_mask"]], 1),
        pixel_values=inputs["pixel_values"],
        image_grid_thw=inputs["image_grid_thw"],
        mm_token_type_ids=mm_token_type_ids,
        use_cache=False,
    ).logits
    return logits[:, -keep - 1 : -1]


def test_at_beta_zero_the_step_trains_exactly_the_gate_off_step(processor, uri):
    """The teacher runs and its divergence is logged, yet loss and every gradient are bitwise the gate-off step's."""
    model = _tiny_vlm(processor)
    inputs = _image_inputs(processor, uri)
    off_loss, off_grads = _step(_loss_host(model, processor, "off", 0.0), model, inputs)
    on = _loss_host(model, processor, "evidence", 0.0)
    on_loss, on_grads = _step(on, model, inputs)
    assert torch.equal(on_loss, off_loss)
    assert on_grads.keys() == off_grads.keys() and off_grads
    for name, grad in off_grads.items():
        assert torch.equal(on_grads[name], grad), name
    logged = on._epistemic_metrics.flush()
    assert logged[EPISTEMIC_OPD_KL_KEY] > 0, "the teacher must run for the parity to mean anything"


def test_the_term_distills_the_gated_rows_toward_the_teacher_reading_the_hint_and_the_pixels(processor, uri):
    model = _tiny_vlm(processor)
    towers = []
    model.model.visual.register_forward_hook(lambda module, args, output: towers.append(torch.is_grad_enabled()))
    inputs = _image_inputs(processor, uri)
    host = _loss_host(model, processor, "evidence", 0.5)
    loss = host._compute_loss(model, dict(inputs))
    assert towers == [True, False], "the student's forward and then the teacher's each read the image"
    grpo = _loss_host(model, processor, "off", 0.0)._compute_loss(model, dict(inputs))
    with torch.no_grad():
        student = _completion_logits(
            model, inputs["prompt_ids"], inputs["prompt_mask"], inputs, inputs["mm_token_type_ids"]
        )
        model.eval()
        teacher = _completion_logits(
            model,
            inputs["teacher_prompt_ids"],
            inputs["teacher_prompt_mask"],
            inputs,
            inputs[TEACHER_MM_TOKEN_TYPE_IDS_KEY],
        )
        model.train()
    gate = (inputs["completion_mask"] & inputs["tool_mask"]).float() * torch.tensor([[1.0], [0.0]])
    per_token = reverse_kl_loss(student, teacher, 1.0).sum(-1)
    opd = pooled_token_mean(per_token, gate)
    beta = host._opd_beta()
    assert beta == 0.5 and opd > 0
    # One process, a round as long as the accumulation: the round's gated tokens are the whole normalizer.
    expected = grpo.detach() + beta * (per_token * gate).sum() / inputs[EPISTEMIC_GATED_TOKENS_KEY]
    torch.testing.assert_close(loss.detach(), expected, atol=1e-6, rtol=1e-5)
    assert host._metrics["train"]["epistemic/beta"] == [0.5]
    assert host._epistemic_metrics.flush()[EPISTEMIC_OPD_KL_KEY] == pytest.approx(opd.item(), rel=1e-5)


def test_a_micro_batch_of_imageless_rows_hands_the_teacher_no_empty_pixels(processor, uri):
    """TRL's per-row pixel split leaves a micro-batch of dummy rows an empty ``pixel_values``, which the student's
    scorer drops; the teacher must drop it too, as a vision tower takes no empty batch."""
    host = _tiny_host(processor)
    image_row = _image_rows(processor, uri)[0]
    (inert,) = single_trajectory_row(host._masked_trajectory_tensors())
    rows = [image_row, inert._replace(loss_mask=inert.loss_mask.bool())]
    step = host._stack_rows(rows, torch.device("cpu"))
    batch = {
        "prompt_ids": step.prompt_ids,
        "prompt_mask": step.prompt_mask,
        "completion_ids": step.completion_ids,
        "completion_mask": step.completion_mask,
        "tool_mask": step.tool_mask,
        "advantages": torch.tensor([0.5, 0.0]),
        **step.vision,
        **host._stack_teacher_rows(rows, step),
    }
    batch[EPISTEMIC_GATED_TOKENS_KEY] = step.tool_mask[0].sum()
    _, dummy = (unsplit_pixel_values_by_grid(b) for b in split_tensor_dict(split_pixel_values_by_grid(batch), 2))
    assert dummy["pixel_values"].shape[0] == 0 and dummy["num_images"] == [0]
    dummy["num_items_in_batch"] = torch.tensor(1)
    model = _tiny_vlm(processor)
    towers = []
    model.model.visual.register_forward_hook(lambda module, args, output: towers.append(1))
    loss = _loss_host(model, processor, "evidence", 0.5)._compute_loss(model, dummy)
    assert torch.isfinite(loss) and not towers


def test_a_train_batch_without_the_teacher_rows_raises_instead_of_training_plain_grpo(processor, uri):
    model = _tiny_vlm(processor)
    inputs = {k: v for k, v in _image_inputs(processor, uri).items() if k != EPISTEMIC_GATE_KEY}
    with pytest.raises(RuntimeError, match="would train plain GRPO"):
        _loss_host(model, processor, "evidence", 0.5)._compute_loss(model, inputs)


def _term_of(per_token: torch.Tensor, gate_rows: list[bool], round_gated_tokens: int, *, processes: int = 1):
    """The epistemic term one micro-batch adds over a stubbed base loss of 0, for ``per_token`` divergences."""
    host = _loss_host(torch.nn.Linear(1, 1), None, "evidence", 0.5)
    host.accelerator.num_processes = processes
    host._loss_with_opd_term = lambda model, inputs, gate, prefix, vision, base_loss: (torch.tensor(0.0), per_token)
    mask = torch.ones_like(per_token, dtype=torch.bool)
    inputs = {
        "completion_mask": mask,
        "tool_mask": mask,
        "teacher_prompt_ids": torch.zeros(per_token.size(0), 1, dtype=torch.long),
        "teacher_prompt_mask": torch.ones(per_token.size(0), 1, dtype=torch.bool),
        EPISTEMIC_GATE_KEY: torch.tensor(gate_rows),
        EPISTEMIC_GATED_TOKENS_KEY: torch.tensor(round_gated_tokens),
    }
    return host._compute_loss(host.model, inputs)


def test_every_gated_token_of_the_round_weighs_alike_whatever_its_rows_length():
    """A 3-token answer turn and a 60-token tool turn in separate micro-batches: each token's divergence enters the
    step with the same weight, beta over the round's gated tokens."""
    short = torch.ones(1, 3, requires_grad=True)
    long = torch.ones(1, 60, requires_grad=True)
    (_term_of(short, [True], 63) + _term_of(long, [True], 63)).backward()
    assert torch.allclose(short.grad, torch.full_like(short, 0.5 / 63))
    assert torch.allclose(long.grad, torch.full_like(long, 0.5 / 63))


@pytest.mark.parametrize("gated_rows", [1, 3, 4])
def test_the_gated_share_does_not_scale_the_term(gated_rows):
    """A round of four one-row micro-batches whose gated tokens all diverge by 2.0: the step's term is beta * 2.0
    however many rows the hint gates, so evidence and all_turns train at one effective beta."""
    gates = [row < gated_rows for row in range(4)]
    total = sum(_term_of(torch.full((1, 10), 2.0), [gate], 10 * gated_rows) for gate in gates)
    assert total.item() == pytest.approx(0.5 * 2.0)


def test_the_term_divides_by_the_worlds_gated_tokens_per_rank():
    """The gradient reduce averages over the ranks, so each rank's share is scaled up by their count, as TRL's DAPO."""
    one = _term_of(torch.full((1, 10), 2.0), [True], 40)
    four = _term_of(torch.full((1, 10), 2.0), [True], 40, processes=4)
    assert four.item() == pytest.approx(4 * one.item()) and one.item() == pytest.approx(0.5 * 2.0 * 10 / 40)


def test_a_round_with_no_gated_token_adds_nothing():
    assert _term_of(torch.full((1, 5), 2.0), [False], 1).item() == 0.0


@pytest.mark.parametrize("chunked", [False, True], ids=["full-logits", "chunked"])
def test_text_rows_take_the_term_on_either_scorer(chunked):
    """A text-only environment's rows: the teacher runs on hidden states under the chunked scorer, on logits off it."""
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="eager")).train()
    prompt_ids = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])
    teacher_ids = torch.tensor([[0, 0, 1, 2, 3, 9, 9], [4, 5, 6, 7, 9, 9, 9]])
    inputs = {
        "prompt_ids": prompt_ids,
        "prompt_mask": torch.ones_like(prompt_ids, dtype=torch.bool),
        "teacher_prompt_ids": teacher_ids,
        "teacher_prompt_mask": torch.tensor([[0, 1, 1, 1, 1, 1, 1], [1] * 7], dtype=torch.bool),
        "completion_ids": torch.tensor([[10, 11, 12], [13, 14, 0]]),
        "completion_mask": torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool),
        "tool_mask": torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool),
        "advantages": torch.tensor([0.5, -0.5]),
        "num_items_in_batch": torch.tensor(5),
        EPISTEMIC_GATE_KEY: torch.tensor([True, True]),
        EPISTEMIC_GATED_TOKENS_KEY: torch.tensor(5),
    }
    host = _loss_host(model, None, "evidence", 0.5, chunked=chunked)
    loss = host._compute_loss(model, dict(inputs))
    grpo = _loss_host(model, None, "off", 0.0, chunked=chunked)._compute_loss(model, dict(inputs))
    with torch.no_grad():
        student = host._completion_logits(
            model, prompt_ids, inputs["prompt_mask"], inputs["completion_ids"], inputs["completion_mask"]
        )
        teacher = host._completion_logits(
            model.eval(),
            teacher_ids,
            inputs["teacher_prompt_mask"],
            inputs["completion_ids"],
            inputs["completion_mask"],
        )
        model.train()
    opd = (reverse_kl_loss(student, teacher, 1.0).sum(-1) * inputs["tool_mask"]).sum() / 5
    torch.testing.assert_close(loss.detach(), grpo.detach() + 0.5 * opd, atol=1e-5, rtol=1e-4)


# --- The importance weight from the loss forward, beside the term ---

_IS_CLIP = 3.0


def _weighted_host(model, processor, *, fused: bool) -> Trainer:
    """:func:`_loss_host` at beta 0.5 under the IS correction, one row per micro-batch, its weight from the no-grad
    pass or, ``fused``, from the loss forward."""
    host = _loss_host(model, processor, "evidence", 0.5)
    host.args.per_device_train_batch_size = 1
    host.use_vllm = host.vllm_importance_sampling_correction = host._is_correction = True
    host.vllm_importance_sampling_clip_max = _IS_CLIP
    host.use_liger_kernel = False
    host._routing_injector = None
    host._skips_logprob_pass = fused
    host._loss_forward_metrics = WorldMetrics() if fused else None
    return host


def _weighted_round(model, processor, uri) -> tuple[dict, dict, torch.Tensor]:
    """``(pass round, fused round, log-ratio)``: the weight the no-grad recompute builds against perturbed sampling
    log-probs, and the sampling-side inputs the loss forward builds it from."""
    inputs = _image_inputs(processor, uri)
    ids = torch.cat([inputs["prompt_ids"], inputs["completion_ids"]], 1)
    mask = torch.cat([inputs["prompt_mask"], inputs["completion_mask"]], 1)
    vision = {
        k: inputs[k] for k in ("pixel_values", "image_grid_thw", "num_images", "mm_token_type_ids") if k in inputs
    }
    host = _weighted_host(model, processor, fused=False)
    with torch.no_grad():
        recompute = host._get_per_token_logps_and_entropies(
            model, ids, mask, inputs["completion_ids"].size(1), compute_entropy=False, **vision
        )[0]
    noise = torch.randn(recompute.shape, generator=torch.Generator().manual_seed(11)) * 0.9
    sampling = (recompute - noise).clamp(max=-1e-3)
    rows = ids.size(0)
    ratio, logps_diff, corrected = compute_is_ratio(
        recompute, sampling, inputs["completion_mask"].bool(), torch.ones(rows, dtype=torch.bool), _IS_CLIP
    )
    assert (ratio[corrected] - 1).abs().max() > 0.5, "a weight near 1 compares nothing"
    in_pass = inputs | {IMPORTANCE_RATIO_KEY: ratio}
    fused = inputs | {
        IS_SAMPLING_LOGPS_KEY: sampling,
        IS_CORRECTED_MASK_KEY: corrected,
        NEGATIVE_ONLY_ROWS_KEY: torch.zeros(rows, dtype=torch.bool),
    }
    return in_pass, fused, logps_diff


def _train_round(host, model, batch: dict) -> tuple[float, dict[str, torch.Tensor]]:
    """The round as one-row micro-batches through the trainer's own ``compute_loss``, TRL's per-row pixel split
    included: ``(summed loss, parameter gradients)``."""
    model.zero_grad(set_to_none=True)
    total = 0.0
    for chunk in split_tensor_dict(split_pixel_values_by_grid(batch), batch["advantages"].size(0)):
        loss = Trainer.compute_loss(host, model, unsplit_pixel_values_by_grid(chunk))
        loss.backward()
        total += loss.item()
    return total, {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def _assert_rounds_match(got: tuple[float, dict], want: tuple[float, dict]) -> None:
    assert got[0] == pytest.approx(want[0], rel=1e-5, abs=1e-7)
    assert got[1].keys() == want[1].keys() and want[1]
    for name, grad in want[1].items():
        torch.testing.assert_close(got[1][name], grad, rtol=1e-4, atol=1e-7, msg=name)


def test_the_loss_forward_weight_trains_the_pass_weights_step_beside_the_term_on_image_rows(
    processor, uri, monkeypatch
):
    """The seam fires once per micro-batch though the no-grad teacher forwards after the student, and the step's
    loss, gradients, divergence and log-ratio are the pass's."""
    firings = []
    verify = LossForwardSeam.verify
    monkeypatch.setattr(LossForwardSeam, "verify", lambda seam: (firings.append(seam.fired), verify(seam))[1])
    model = _tiny_vlm(processor)
    in_pass, fused, logps_diff = _weighted_round(model, processor, uri)
    pass_host = _weighted_host(model, processor, fused=False)
    want = _train_round(pass_host, model, in_pass)
    assert abs(want[0]) > 1e-4 and not firings
    unweighted = _train_round(
        _weighted_host(model, processor, fused=False),
        model,
        in_pass | {IMPORTANCE_RATIO_KEY: torch.ones_like(in_pass[IMPORTANCE_RATIO_KEY])},
    )
    with pytest.raises(AssertionError):
        _assert_rounds_match(unweighted, want)

    towers = []
    model.model.visual.register_forward_hook(lambda module, args, output: towers.append(torch.is_grad_enabled()))
    host = _weighted_host(model, processor, fused=True)
    got = _train_round(host, model, fused)
    assert towers == [True, False] * 2, "each micro-batch's student and then its no-grad teacher read the image"
    assert firings == [1, 1]
    assert host._loss_forward_seam is None
    _assert_rounds_match(got, want)

    divergence = host._epistemic_metrics.flush()[EPISTEMIC_OPD_KL_KEY]
    assert divergence > 0
    assert divergence == pytest.approx(pass_host._epistemic_metrics.flush()[EPISTEMIC_OPD_KL_KEY], rel=1e-5)
    host._flush_loss_forward_metrics()
    counted = fused[IS_CORRECTED_MASK_KEY] & (fused["completion_mask"] & fused["tool_mask"]).bool()
    logged = (logps_diff * counted).sum() / counted.sum()
    assert host._metrics["train"][LOGRATIO_MEAN_KEY] == [pytest.approx(logged.item(), rel=1e-4, abs=1e-6)]


def test_a_teacher_scored_as_the_loss_forward_is_would_raise_as_a_second_firing(processor, uri, monkeypatch):
    """Negative control: a teacher forward through the grad-enabled scorer with entropy would be counted, and the
    seam raises rather than weigh the loss by whichever forward fired first."""
    completion_logits = Trainer._completion_logits

    def scored_teacher(self, model, prefix_ids, prefix_mask, completion_ids, completion_mask, **vision):
        with torch.enable_grad():
            self._get_per_token_logps_and_entropies(
                model,
                torch.cat([prefix_ids, completion_ids], 1),
                torch.cat([prefix_mask, completion_mask], 1),
                completion_ids.size(1),
                compute_entropy=True,
                num_images=[1] * prefix_ids.size(0),
                **vision,
            )
        return completion_logits(self, model, prefix_ids, prefix_mask, completion_ids, completion_mask, **vision)

    monkeypatch.setattr(Trainer, "_completion_logits", scored_teacher)
    model = _tiny_vlm(processor)
    _, fused, _ = _weighted_round(model, processor, uri)
    with pytest.raises(RuntimeError, match="scored 2 time"):
        _train_round(_weighted_host(model, processor, fused=True), model, fused)


def test_a_fused_micro_batch_left_without_its_weight_raises_instead_of_training_unweighted(
    processor, uri, monkeypatch
):
    monkeypatch.setattr(LossForwardImportanceMixin, "_weigh_from_loss_forward", lambda self, seam, logps: None)
    model = _tiny_vlm(processor)
    _, fused, _ = _weighted_round(model, processor, uri)
    with pytest.raises(KeyError, match=IMPORTANCE_RATIO_KEY):
        _train_round(_weighted_host(model, processor, fused=True), model, fused)


# --- The step's batch ---


def test_a_train_batch_carries_the_teacher_rows_and_logs_the_gated_share():
    rows = [
        row([7, 8]),
        row([7, 9])._replace(teacher_prompt_ids=torch.tensor([5, 6, 6])),
        row([7, 9], loss_mask=[0, 0])._replace(teacher_prompt_ids=torch.tensor([5, 6])),
        row([8, 8]),
    ]
    host = batch_host(rows, torch.zeros(4, 2), training=True)
    host._epistemic_gate_mode = "evidence"
    batch = build(host, [episode(1.0), episode(0.0), episode(1.0), episode(0.0)])
    assert batch[EPISTEMIC_GATE_KEY].tolist() == [False, True, True, False]
    # Left-padded with the pad id 0; a row without a hint reads its own prompt.
    assert batch["teacher_prompt_ids"].tolist() == [[0, 0, 5], [5, 6, 6], [0, 5, 6], [0, 0, 5]]
    assert batch["teacher_prompt_mask"].tolist() == [[0, 0, 1], [1, 1, 1], [0, 1, 1], [0, 0, 1]]
    assert batch[EPISTEMIC_GATED_TOKENS_KEY].item() == 2, "the gated row's trained tokens, the untrained one's none"
    # The third row trains no token, so it leaves both sides of the share.
    assert flushed_metrics(host)[GATED_ROWS_FRAC_KEY] == [pytest.approx(1 / 3)]


@pytest.mark.parametrize(("mode", "training"), [("off", True), ("evidence", False)], ids=["gate-off", "eval"])
def test_no_teacher_rows_ride_a_gate_off_or_eval_batch(mode, training):
    rows = [row([7, 8])._replace(teacher_prompt_ids=torch.tensor([5, 6])), row([7, 9])]
    host = batch_host(rows, torch.zeros(2, 2), training=training)
    host._epistemic_gate_mode = mode
    batch = build(host, [episode(1.0), episode(0.0)])
    assert not {EPISTEMIC_GATE_KEY, "teacher_prompt_ids", "teacher_prompt_mask"} & batch.keys()


def test_every_modes_hinted_share_is_logged_on_valid_episodes():
    host = _tiny_host(tiny_processor("qwen3_5_moe"))
    host._world_metrics = WorldMetrics()
    host._metrics = {"train": defaultdict(list)}
    results = [
        _hinted_result({"evidence": [None, HINT, None], "all_turns": [None, "x", "x"]}),
        _hinted_result({"evidence": [None, None, None], "all_turns": [None, "x", "x"]}),
        _hinted_result(None, valid=False),
    ]
    host._record_hinted_turns(results)
    logged = host._world_metrics.flush()
    assert logged[HINTED_TURNS_FRAC_KEY.format(mode="evidence")] == pytest.approx(1 / 6)
    assert logged[HINTED_TURNS_FRAC_KEY.format(mode="all_turns")] == pytest.approx(4 / 6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

#!/usr/bin/env python
"""Environmental GRPO image rows against a live vLLM server on Qwen3.5: a turn sampled on an image, built into its
training row by the trainer's own path (the engine's prompt ids, the placeholder fence, the processor's pixels, the
M-RoPE token types), scores within the bf16 kernel gap of the engine's own log-probs on the same weights. The same row
with blank pixels, and with another image of the same grid, must leave that gap, or the pixels never reached the
forward.

Prerequisites (the server owns a GPU the trainer does not, serves the row's checkpoint and the vision template, and
samples with no speculative decoding):
    VLLM_MODEL=Qwen/Qwen3.5-2B VLLM_CUDA_DEVICES=7 VLLM_TOOL_CALLING_FLAGS= \\
        VLLM_CHAT_TEMPLATE=/jinja-templates/qwen3/qwen3.5-reasoning-effort-vision.jinja \\
        docker compose -f docker-compose.vllm.yml up -d vllm-server
    VLLM_SERVER_URL=http://localhost:8000 CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 \\
        tests/gpu/trainers/grpo/test_env_grpo_vlm_e2e.py
"""

import types

import numpy as np
import requests
import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor

from halo.data.vlm_render import encode_grid_image
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import env_str
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollout_config import IDENTITY_SAMPLER, VLLM_BACKEND, RolloutConfig
from halo.environments.rollouts.engine_wire import build_payload, turn_from_chat_completion
from halo.environments.rollouts.episode_loop import RolloutResult
from halo.model_loading.parallel.loader import load_distributed_model
from halo.trainers.grpo.environmental.step_batch import BatchBuildFence
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.environmental.trajectory_tokenize import build_task_vision
from tests.common.env_grpo_batch import engine_view_env
from tests.common.harness import gpu_test_main
from tests.common.models import QWEN3_5_2B
from tests.common.rank_log import log

VLLM_SERVER_URL = env_str("VLLM_SERVER_URL") or "http://localhost:8000"
MODEL_NAME = env_str("HALO_TEST_ENV_GRPO_VLM_MODEL", QWEN3_5_2B)
QUESTION = "Describe this image in detail: the shapes, their colours and where they sit."
SAMPLES = 4
MAX_TOKENS = 96
# The same-weights gate on the sampled tokens' log-probs, in nats.
MAE_MAX = 0.05
SIGNED_MEAN_MAX = 0.02
P99_MAX = 0.3


def _scene(seed: int) -> Image.Image:
    """A 448x448 scene of coloured shapes on a gradient: two seeds give two images of one patch grid."""
    rng = np.random.RandomState(seed)
    ramp = np.linspace(0, 255, 448, dtype=np.float32)
    canvas = np.stack([np.add.outer(ramp, ramp) / 2, np.tile(ramp, (448, 1)), np.tile(ramp[:, None], (1, 448))], -1)
    image = Image.fromarray(canvas.astype("uint8"))
    draw = ImageDraw.Draw(image)
    for _ in range(6):
        x, y = rng.randint(0, 360, size=2)
        size = int(rng.randint(40, 88))
        colour = tuple(int(c) for c in rng.randint(0, 256, size=3))
        shape = draw.ellipse if rng.rand() < 0.5 else draw.rectangle
        shape((x, y, x + size, y + size), fill=colour)
    return image


def _served_model_id() -> str:
    return requests.get(f"{VLLM_SERVER_URL}/v1/models", timeout=60).json()["data"][0]["id"]


def _sample_turn(model_id: str, uri: str) -> Message:
    """One turn sampled on the image through the rollout wire, under the identity sampler, its captures attached."""
    config = RolloutConfig(
        backend=VLLM_BACKEND,
        max_tokens=MAX_TOKENS,
        capture_token_ids=True,
        model_name=model_id,
        chat_template_kwargs={"enable_thinking": False},
        **IDENTITY_SAMPLER,
    )
    payload = build_payload([Message.user(QUESTION, (uri,)).to_dict()], config)
    response = requests.post(f"{VLLM_SERVER_URL}/v1/chat/completions", json=payload, timeout=300)
    response.raise_for_status()
    turn = turn_from_chat_completion(response.json(), config)
    assert turn.token_ids and turn.prompt_token_ids, "the server returned no ids (--return-tokens-as-token-ids)"
    assert len(turn.token_logprobs or []) == len(turn.token_ids), "the server returned no log-prob per sampled id"
    return Message.assistant(
        turn.text,
        token_ids=turn.token_ids,
        token_logprobs=turn.token_logprobs,
        prompt_token_ids=turn.prompt_token_ids,
    )


def _row_host(processor) -> DistributedAsyncEnvironmentalGRPOTrainer:
    """The trainer's tokenize and stack methods over the run state they read."""
    host = object.__new__(DistributedAsyncEnvironmentalGRPOTrainer)
    host._vision_processor = processor
    host._rollout_routing_replay = False
    host._rollout_backend = VLLM_BACKEND
    host._batch_errors = BatchBuildFence()
    host._warned_once = set()
    host.async_config = types.SimpleNamespace(
        rollout_chat_template_kwargs={}, max_train_row_tokens=None, score_centering_top_k=None
    )
    host._rollout_env = engine_view_env()
    host._rows_over_cap = 0
    host._context_limit = lambda: 32_768
    host._tokenizer = processor.tokenizer
    host.pad_token_id = processor.tokenizer.pad_token_id
    host.eos_token_id = processor.tokenizer.eos_token_id
    host._is_correction = True
    return host


@torch.no_grad()
def _trainer_logprobs(model, step, images: dict) -> torch.Tensor:
    width = step.logits_to_keep
    logits = model(
        input_ids=step.prompt_completion_ids, attention_mask=step.attention_mask, use_cache=False, **images
    ).logits[:, -width - 1 : -1]
    logps = logits.float().log_softmax(-1).gather(-1, step.completion_ids.unsqueeze(-1)).squeeze(-1)
    return logps[step.completion_mask.bool()]


def _gap(trainer: torch.Tensor, engine: torch.Tensor) -> dict[str, float]:
    diff = trainer - engine
    return {
        "mae": diff.abs().mean().item(),
        "signed_mean": diff.mean().item(),
        "p99": diff.abs().quantile(0.99).item(),
    }


def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    model_id = _served_model_id()
    log(f"server {VLLM_SERVER_URL} serves {model_id}; trainer loads {MODEL_NAME}")
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model, _ = load_distributed_model(
        MODEL_NAME, ParallelismConfig(), dtype=torch.bfloat16, trust_remote_code=False, attn_implementation="sdpa"
    )
    model.eval()

    uri, other_uri = (encode_grid_image(_scene(seed), processor.image_processor) for seed in (0, 1))
    other = build_task_vision(processor, (other_uri,))
    host = _row_host(processor)
    rows = []
    for _ in range(SAMPLES):
        turn = _sample_turn(model_id, uri)
        result = RolloutResult(prompt=QUESTION, trajectory=Trajectory(messages=[Message.user(QUESTION, (uri,)), turn]))
        (row,) = host._tokenize_trajectory_turns(result)
        rows.append(
            row._replace(
                prompt_ids=row.prompt_ids.to(ctx.device),
                completion_ids=row.completion_ids.to(ctx.device),
                loss_mask=row.loss_mask.to(ctx.device, torch.bool),
                sampling_logps=row.sampling_logps.to(ctx.device),
            )
        )
    checks["placeholder_runs_match_the_engine"] = host._batch_errors.reason is None
    checks["every_row_carries_pixels"] = all(row.pixel_values is not None for row in rows)
    if not (checks["placeholder_runs_match_the_engine"] and checks["every_row_carries_pixels"]):
        log(f"  FAIL: {host._batch_errors.reason}")
        return {"checks": checks, "metrics": metrics}
    checks["the_two_scenes_share_a_grid"] = torch.equal(other.image_grid_thw, rows[0].image_grid_thw)

    step = host._stack_rows(rows, ctx.device)
    images = {key: value for key, value in step.vision.items() if key != "num_images"}
    engine = step.sampling_logps[step.completion_mask.bool()]
    gap = _gap(_trainer_logprobs(model, step, images), engine)
    metrics.update({f"gap/{name}": value for name, value in gap.items()})
    metrics["tokens"] = float(engine.numel())
    checks["mae_within_gate"] = gap["mae"] <= MAE_MAX
    checks["signed_mean_within_gate"] = abs(gap["signed_mean"]) <= SIGNED_MEAN_MAX
    checks["p99_within_gate"] = gap["p99"] <= P99_MAX
    log(f"  same weights, {engine.numel()} tokens: {gap}")

    controls = {
        "blank": images | {"pixel_values": torch.zeros_like(images["pixel_values"])},
        "swapped": images | {"pixel_values": other.pixel_values.repeat(SAMPLES, 1).to(images["pixel_values"])},
    }
    for name, control in controls.items():
        moved = _gap(_trainer_logprobs(model, step, control), engine)
        metrics.update({f"{name}/{stat}": value for stat, value in moved.items()})
        checks[f"{name}_pixels_leave_the_gate"] = moved["mae"] > MAE_MAX and moved["mae"] > 2 * gap["mae"]
        log(f"  {name} pixels: {moved}")
    return {"checks": checks, "metrics": metrics}


main = gpu_test_main(exact_world_size=1, prefix="env_grpo_vlm_e2e")(run)

if __name__ == "__main__":
    raise SystemExit(main())

"""Warm-start LoRA SFT of the brain localiser on Modal: medimg/warmstart/sft_qwen3.5-4b-lora.yaml over a
generate_trajectories.py export (halo-runs:/warmstart/<id>/sft.jsonl), then the merged checkpoint GRPO starts from.

One container: Halo's Hopper training image with Halo's vLLM image layered in as a separate environment (the recipe of
medimg/rl/modal_grpo.py, so both share cached layers), running medimg.warmstart.sft_run (SFT, adapter merge, serve
check). Everything lands on Volume halo-runs at /runs/sft/<run_name>/. medimg/warmstart/hf_sft.py runs the same on
Hugging Face Jobs.

Smoke (20 optimizer steps, accumulation 4, render dump written locally):
    modal run medimg/warmstart/modal_sft.py --dataset-id ws-1 --smoke \
        --render-out ../notes/sft-render-check.txt
Full run on the final export (epochs, accumulation and LR as the YAML states; extra scalar overrides pass through):
    modal run medimg/warmstart/modal_sft.py --dataset-id <id> --timeout-min 120
wandb logs when the Modal secret wandb-secret exists (project halo-brain-localiser); --no-wandb turns it off.
"""

import json
import logging
import os
import pathlib
import tempfile

import modal

from medimg.vllm_server import VENV, VLLM_IMAGE, VSITE
from medimg.warmstart.sft_run import SMOKE_OVERRIDES, resolve_run_name, run_sft

logger = logging.getLogger("modal_sft")

HALO = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path("/workspace")
TRAIN_IMAGE = os.environ.get("HALO_TRAIN_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
RUNS = "/runs"

DOCKERFILE = f"""
FROM {VLLM_IMAGE} AS vllm
FROM {TRAIN_IMAGE}
RUN python3 -m venv --without-pip {VENV}
COPY --from=vllm /usr/local/lib/python3.12/dist-packages {VSITE}
COPY --from=vllm /usr/local/cuda-13.0 /usr/local/cuda-13.0
COPY --from=vllm /opt/vllm_patches /opt/vllm_patches
COPY --from=vllm /opt/nccl_compat /opt/nccl_compat
COPY --from=vllm /opt/halo /opt/halo
COPY --from=vllm /opt/gpt_oss_reasoning_parser.py /opt/gpt_oss_text_tool_parser.py /opt/
RUN sed -i 's#/usr/local/lib/python3.12/dist-packages#{VSITE}#g' {VSITE}/*.pth \\
    && cd / && rm -rf /workspace && mkdir -p /workspace \\
    && PIP_BREAK_SYSTEM_PACKAGES=1 python -m pip install modal==1.7.0
"""


def _dockerfile_path() -> str:
    path = pathlib.Path(tempfile.gettempdir()) / "halo_modal_env_grpo.Dockerfile"
    if modal.is_local():
        path.write_text(DOCKERFILE)
    return str(path)


image = (
    modal.Image.from_dockerfile(_dockerfile_path())
    .entrypoint([])
    # fla-core 0.6 refuses the gated chunk_bwd_dqkwg backward (Qwen3.5 GatedDeltaNet) on Hopper under the image's
    # Triton (< 3.7.1, fla #640) unless TileLang is importable. --no-deps keeps NGC's torch.
    .run_commands(
        "PIP_BREAK_SYSTEM_PACKAGES=1 python -m pip install --no-deps tilelang==0.1.16 "
        "'apache-tvm-ffi>=0.1.11,<0.1.13' 'z3-solver>=4.13.0,<4.15.5' ml-dtypes cloudpickle psutil"
    )
    .env(
        {
            "HF_HOME": "/cache/hf",
            "HF_DATASETS_CACHE": "/cache/hf/datasets",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "PYTHONPATH": "/workspace",
            "HALO_DATA_ROOT": f"{RUNS}/scratch",
            "TMPDIR": "/tmp",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(
        HALO,
        "/workspace",
        copy=False,
        ignore=[".git", "**/__pycache__", "**/*.pyc", "agent-docs", "human-docs", "out*", "checkpoints", "wandb"],
    )
)

app = modal.App("halo-warmstart-sft")
hf_cache = modal.Volume.from_name("halo-spike-cache", create_if_missing=True)
runs = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
data = modal.Volume.from_name("halo-brain-data", create_if_missing=True).read_only()


@app.function(
    image=image,
    gpu="H100",
    volumes={"/cache": hf_cache, RUNS: runs, "/data": data},
    secrets=[modal.Secret.from_name("hf-token")],
    memory=96 * 1024,
    timeout=60 * 60,
)
def sft(run_name: str, dataset_id: str, gpus: int, overrides: str, wandb: bool, serve_check: bool) -> dict:
    logging.basicConfig(level=logging.INFO, format="[launcher] %(message)s")
    (pathlib.Path(RUNS) / "scratch").mkdir(parents=True, exist_ok=True)
    return run_sft(run_name, dataset_id, gpus, overrides, wandb, serve_check, runs.commit)


@app.local_entrypoint()
def main(
    dataset_id: str,
    smoke: bool = False,
    run_name: str = "",
    gpu: str = "H100",
    gpus: int = 1,
    timeout_min: int = 60,
    overrides: str = "",
    no_wandb: bool = False,
    no_serve_check: bool = False,
    render_out: str = "",
):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_name = resolve_run_name(run_name, dataset_id, smoke)
    overrides = f"{SMOKE_OVERRIDES} {overrides}" if smoke else overrides
    secrets = [modal.Secret.from_name("hf-token")]
    wandb = not no_wandb and "wandb-secret" in {s.name for s in modal.Secret.objects.list()}
    if wandb:
        secrets.append(modal.Secret.from_name("wandb-secret"))
    fn = sft.with_options(gpu=f"{gpu}:{gpus}", timeout=timeout_min * 60, secrets=secrets)
    result = fn.remote(run_name, dataset_id, gpus, overrides, wandb, not no_serve_check)
    if render_out:
        pathlib.Path(render_out).write_text(
            "\n\n".join(
                result.get(f"render_{name}") or f"=== no {name} dump was written" for name in ("first", "think")
            )
        )
    logger.info(json.dumps({k: v for k, v in result.items() if not k.startswith("render_")}, indent=1))
    if result.get("trainer_returncode") or result.get("merge_returncode"):
        raise SystemExit(1)

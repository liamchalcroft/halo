"""Environmental (async multi-turn) GRPO of the brain localiser on Modal: one container, trainer on GPUs 0..N-2, vLLM
rollout server on the last GPU, weight sync over a loopback NCCL group (the docker-compose.vllm.yml topology, minus
Docker).

The image is Halo's training image with Halo's vLLM image layered in as a separate Python environment
(/opt/vllm-venv: the vLLM image's whole dist-packages, so its build-time source edits, NCCL pin and sitecustomize
patches all come along). The two stacks never share an interpreter, as in the compose file. Before vLLM boots, the
config's sandbox backend runs one cell, so a sandbox that cannot start fails the job before any GPU work.

The run directory lands on Volume halo-runs at /runs/<run_name>: config.yaml (the config with report_to and run_name
set, which takes no CLI override), trainer.log, vllm.log, result.json and output/. The model is the config's model_name_or_path unless --model names another; wandb logs when the Modal secret
wandb-secret exists (project halo-brain-localiser) unless --no-wandb. --secrets adds Modal secrets to the trainer's
environment only (a whitecircle reward term's WHITECIRCLE_API_KEY). Tool cells run in a Modal Sandbox that holds none
(sandbox_backend: modal) or confined on the container (sandbox_backend: local with sandbox_options.drop_privileges):
the volumes mount under MOUNTS_ROOT and reach /runs, /data and /cache through root-only directories of symlinks, and
the host is locked as on an HF job, so no cell reaches the inputs, the checkout or a credential:
    modal run medimg/rl/modal_grpo.py \
        --config examples/grpo/environmental/medimg/qwen3.5-4b-brain-localiser-regate.yaml --steps 20 \
        --run-name regate-qwen3.5-4b-brain-localiser-20st --timeout-min 70
"""

import json
import logging
import os
import pathlib
import subprocess
import tempfile

import modal

from medimg.env.host_lockdown import MOUNTS_ROOT, expose_mount, lock_host_for_cells
from medimg.rl.colocated import TILELANG_INSTALL, VLLM_ARGS, WANDB_PROJECT, run_colocated, server_env
from medimg.vllm_server import CHAT_TEMPLATE, VENV, VLLM_IMAGE, VSITE

logger = logging.getLogger("modal_grpo")

HALO = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path("/workspace")
# halo:blackwell-1.3.0 for B200 (HALO_TRAIN_IMAGE=... modal run ...); the TileLang layer below matters on Hopper only.
TRAIN_IMAGE = os.environ.get("HALO_TRAIN_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
RUNS = "/runs"

# Both images are Ubuntu 24.04 with Python 3.12.3 at /usr and every package in /usr/local/lib/python3.12/dist-packages.
# A venv over the same interpreter, holding the vLLM image's dist-packages, keeps the trainer's packages off vLLM's
# sys.path; .pth files that name the old absolute path are rewritten. /workspace is emptied so the mounted checkout is
# the only Halo source on the trainer's path.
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


# Modal refuses a build step after a copy=False add_local_dir, so a launcher that adds layers adds them here and then
# mounts the checkout with mount_checkout.
base_image = (
    modal.Image.from_dockerfile(_dockerfile_path())
    .entrypoint([])
    .run_commands(TILELANG_INSTALL)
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
)


def mount_checkout(layers: modal.Image) -> modal.Image:
    """``layers`` with this checkout at /workspace, added at container start; no build step may follow it."""
    return layers.add_local_dir(
        HALO,
        "/workspace",
        copy=False,
        ignore=[".git", "**/__pycache__", "**/*.pyc", "agent-docs", "human-docs", "out*", "checkpoints", "wandb"],
    )


image = mount_checkout(base_image)

app = modal.App("halo-env-grpo")
hf_cache = modal.Volume.from_name("halo-spike-cache", create_if_missing=True)
runs = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
# Image-task datasets (e.g. /data/brain_v3b/...), read-only.
data = modal.Volume.from_name("halo-brain-data", create_if_missing=True).read_only()
# Each volume at MOUNTS_ROOT/<name>, reached at /<name>.
MOUNTS = {"cache": hf_cache, "runs": runs, "data": data}


@app.function(image=image, timeout=10 * 60, cpu=2)
def check_image() -> None:
    """CPU-only: both stacks import, each from its own site-packages, and the vLLM side carries Halo's patches."""
    probe = (
        "import sys, torch, vllm, transformers; "
        "print(sys.executable, sys.prefix); print('torch', torch.__version__, torch.__file__); "
        "print('vllm', vllm.__version__, vllm.__file__); print('transformers', transformers.__version__); "
        "import os; print('patches', os.environ.get('VLLM_HALO_PATCHES')); "
        "print([p for p in sys.path if 'dist-packages' in p or 'site-packages' in p])"
    )
    subprocess.run([f"{VENV}/bin/python", "-c", probe], env=server_env(""), check=True)
    subprocess.run(
        [
            "python",
            "-c",
            "import torch, transformers, halo, sys; print(torch.__version__, transformers.__version__, halo.__file__)",
        ],
        check=True,
        cwd="/workspace",
    )


@app.function(
    image=image,
    gpu="H100:2",
    volumes={f"{MOUNTS_ROOT}/{name}": volume for name, volume in MOUNTS.items()},
    secrets=[modal.Secret.from_name("hf-token")],
    timeout=60 * 60,
)
def train(
    run_name: str,
    model: str,
    config: str,
    steps: int,
    gpus: int,
    entry: str,
    overrides: str,
    vllm_args: str,
    max_model_len: int,
    chat_template: str,
    extra_env: dict,
    wandb: bool,
) -> dict:
    logging.basicConfig(level=logging.INFO, format="[launcher] %(message)s")
    for path in ("runs/scratch", f"runs/{run_name}", "cache/hf"):
        pathlib.Path(MOUNTS_ROOT, path).mkdir(parents=True, exist_ok=True)
    for name in MOUNTS:
        expose_mount(f"{MOUNTS_ROOT}/{name}", f"/{name}")
    lock_host_for_cells()
    try:
        return run_colocated(
            pathlib.Path(RUNS) / run_name,
            model=model,
            config=config,
            steps=steps,
            gpus=gpus,
            entry=entry,
            overrides=overrides,
            vllm_args=vllm_args,
            max_model_len=max_model_len,
            chat_template=chat_template,
            extra_env=extra_env,
            wandb=wandb,
        )
    finally:
        runs.commit()


@app.local_entrypoint()
def main(
    config: str,
    run_name: str,
    steps: int = 20,
    model: str = "",
    gpu: str = "H100",
    gpus: int = 2,
    timeout_min: int = 60,
    entry: str = "medimg.env.train",
    overrides: str = "",
    vllm_args: str = VLLM_ARGS,
    max_model_len: int = 16384,
    chat_template: str = CHAT_TEMPLATE,
    extra_env: str = "",
    secrets: str = "",
    no_wandb: bool = False,
):
    if gpus < 2:
        raise SystemExit("--gpus must be at least 2: the last GPU serves rollouts, the rest train")
    env = dict(kv.split("=", 1) for kv in extra_env.split(",") if kv)
    names = ["hf-token", *(name for name in secrets.split(",") if name)]
    wandb = not no_wandb and "wandb-secret" in {s.name for s in modal.Secret.objects.list()}
    if wandb:
        names.append("wandb-secret")
        env = {"WANDB_PROJECT": WANDB_PROJECT, "WANDB_NAME": run_name, **env}
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    secret_objects = [modal.Secret.from_name(name) for name in names]
    fn = train.with_options(gpu=f"{gpu}:{gpus}", timeout=timeout_min * 60, secrets=secret_objects)
    result = fn.remote(
        run_name, model, config, steps, gpus, entry, overrides, vllm_args, max_model_len, chat_template, env, wandb
    )
    logger.info(json.dumps(result, indent=1))
    if result.get("trainer_returncode") != 0:
        raise SystemExit(1)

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
environment only (a whitecircle reward term's WHITECIRCLE_API_KEY); tool cells run in a Modal Sandbox that holds none:
    modal run medimg/rl/modal_grpo.py \
        --config examples/grpo/environmental/medimg/qwen3.5-4b-brain-localiser-regate.yaml --steps 20 \
        --run-name regate-qwen3.5-4b-brain-localiser-20st --timeout-min 70
"""

import json
import logging
import os
import pathlib
import shlex
import signal
import subprocess
import tempfile
import time
import urllib.request

import modal

logger = logging.getLogger("modal_grpo")

HALO = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path("/workspace")
CHAT_TEMPLATE = "jinja-templates/qwen3/qwen3.5-reasoning-effort-vision.jinja"
VLLM_ARGS = '--limit-mm-per-prompt \'{"image":1,"video":0}\' --enable-auto-tool-choice --tool-call-parser qwen3_xml'
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
# halo:blackwell-1.3.0 for B200 (HALO_TRAIN_IMAGE=... modal run ...); the TileLang layer below matters on Hopper only.
TRAIN_IMAGE = os.environ.get("HALO_TRAIN_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
VENV = "/opt/vllm-venv"
VSITE = f"{VENV}/lib/python3.12/site-packages"
RUNS = "/runs"
WANDB_PROJECT = "halo-brain-localiser"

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

# The served model's prompt log-probs before and after training: their mean absolute shift shows the pushed weights
# reached the engine.
PROBE_TEXT = (
    "Question: A train leaves at 9:40 and arrives at 13:05. How long is the journey in minutes?\n"
    "Answer: From 9:40 to 13:05 is 3 hours and 25 minutes, which is 205 minutes."
)

# Builds the config's sandbox the way BrainLocaliserEnvironment does and runs one cell on it.
SANDBOX_PROBE = """
import sys, yaml
from halo.environments.sandbox.factory import build_sandbox
from medimg.env.environment import resolve_sandbox_options
kwargs = yaml.safe_load(open(sys.argv[1])).get("environment_kwargs") or {}
backend = kwargs.get("sandbox_backend")
sandbox = build_sandbox(backend=backend, **resolve_sandbox_options(backend, kwargs.get("sandbox_options")))
result = sandbox.run("import numpy, scipy.ndimage; print(numpy.__version__, scipy.__version__)")
sandbox.close()
print("[sandbox]", type(sandbox).__name__, repr(result)[:300])
sys.exit(0 if result.ok else 1)
"""


def _dockerfile_path() -> str:
    path = pathlib.Path(tempfile.gettempdir()) / "halo_modal_env_grpo.Dockerfile"
    if modal.is_local():
        path.write_text(DOCKERFILE)
    return str(path)


image = (
    modal.Image.from_dockerfile(_dockerfile_path())
    .entrypoint([])
    # fla-core 0.6 refuses the gated chunk_bwd_dqkwg backward (Qwen3.5/3.6 GatedDeltaNet) on Hopper under the image's
    # Triton (< 3.7.1, fla #640) unless TileLang is importable, which it then dispatches to. --no-deps keeps NGC's torch.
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

app = modal.App("halo-env-grpo")
hf_cache = modal.Volume.from_name("halo-spike-cache", create_if_missing=True)
runs = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
# Image-task datasets (e.g. /data/brain_v3b/...), read-only.
data = modal.Volume.from_name("halo-brain-data", create_if_missing=True).read_only()

# The no-fabric NCCL recipe from docker-compose.vllm.yml, pinned to loopback: both halves live in this container.
NCCL_ENV = {
    "NCCL_DEBUG": "WARN",
    "NCCL_IB_DISABLE": "1",
    "NCCL_NET": "Socket",
    "NCCL_P2P_LEVEL": "NVL",
    "NCCL_SOCKET_IFNAME": "lo",
}


def _wait_health(url: str, proc: subprocess.Popen, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited with {proc.returncode} before /health answered")
        try:
            urllib.request.urlopen(f"{url}/health", timeout=5)
            return
        except OSError:
            time.sleep(5)
    raise TimeoutError(f"{url}/health did not answer in {timeout_s:.0f}s")


def _served_prompt_logprobs(url: str, model: str) -> list[float]:
    body = {"model": model, "prompt": PROBE_TEXT, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0}
    req = urllib.request.Request(
        f"{url}/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    reply = json.load(urllib.request.urlopen(req, timeout=60))
    rows = reply["choices"][0]["prompt_logprobs"][1:]
    # prompt_logprobs=0 returns only each prompt token's own entry.
    return [next(iter(row.values()))["logprob"] for row in rows]


def _tee(cmd: str, log: pathlib.Path, prefix: str, env: dict, cwd: str = "/workspace") -> subprocess.Popen:
    return subprocess.Popen(
        ["bash", "-o", "pipefail", "-c", f"{cmd} 2>&1 | tee {log} | sed -u 's/^/[{prefix}] /'"],
        env=env,
        cwd=cwd,
        start_new_session=True,
    )


def _server_env(gpu: str) -> dict:
    """vLLM's clean environment: none of the NGC trainer image's LD_LIBRARY_PATH, Triton or CUDA 13.2 settings."""
    return {
        "PATH": f"{VENV}/bin:/usr/local/cuda-13.0/bin:/usr/local/nvidia/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "LD_LIBRARY_PATH": "/usr/local/nvidia/lib64:/usr/local/nvidia/lib:/usr/local/cuda-13.0/lib64",
        "CUDA_HOME": "/usr/local/cuda-13.0",
        "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
        "PYTHONHASHSEED": "0",
        "HOME": "/root",
        "HF_HOME": "/cache/hf",
        "HF_TOKEN": os.environ.get("HF_TOKEN", ""),
        "CUDA_VISIBLE_DEVICES": gpu,
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
        "VLLM_NCCL_SO_PATH": f"{VSITE}/nvidia/nccl/lib/libnccl.so.2",
        **NCCL_ENV,
    }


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
    subprocess.run([f"{VENV}/bin/python", "-c", probe], env=_server_env(""), check=True)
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
    volumes={"/cache": hf_cache, RUNS: runs, "/data": data},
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
    import yaml  # noqa: PLC0415  in the training image only, not in the launching host's environment

    logging.basicConfig(level=logging.INFO, format="[launcher] %(message)s")
    out = pathlib.Path(RUNS) / run_name
    out.mkdir(parents=True, exist_ok=True)
    (pathlib.Path(RUNS) / "scratch").mkdir(exist_ok=True)
    subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"], check=True)
    # report_to takes no CLI override, so the run trains on a copy of the config that sets it.
    cfg = yaml.safe_load(pathlib.Path("/workspace", config).read_text())
    cfg["report_to"] = "wandb" if wandb else "none"
    cfg["run_name"] = run_name
    config = str(out / "config.yaml")
    pathlib.Path(config).write_text(yaml.safe_dump(cfg, sort_keys=False))
    model = model or cfg["model_name_or_path"]
    subprocess.run(["python", "-c", SANDBOX_PROBE, config], cwd="/workspace", timeout=600, check=True)

    trainer_gpus = ",".join(str(i) for i in range(gpus - 1))
    server_gpu = str(gpus - 1)

    server_env = {
        **_server_env(server_gpu),
        **{k: v for k, v in extra_env.items() if k.startswith(("NCCL_", "VLLM_"))},
    }
    server_cmd = (
        f"{VENV}/bin/python -c 'import sys; from vllm.entrypoints.cli.main import main; "
        f'sys.argv = ["vllm", *sys.argv[1:]]; main()\' serve {shlex.quote(model)} '
        f"--host 127.0.0.1 --port 8000 --tensor-parallel-size 1 --gpu-memory-utilization 0.85 --dtype auto "
        f'--max-model-len {max_model_len} --weight-transfer-config \'{{"backend": "nccl"}}\' --moe-backend triton '
        f"--return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching "
        f"--reasoning-parser qwen3 --chat-template /workspace/{chat_template} {vllm_args}"
    )
    logger.info("server: %s", server_cmd)
    server = _tee(server_cmd, out / "vllm.log", "vllm", server_env, cwd="/tmp")
    url = "http://127.0.0.1:8000"
    result: dict = {"run_dir": str(out), "model": model}
    try:
        _wait_health(url, server, 900)
        before = _served_prompt_logprobs(url, model)
        logger.info("served probe before training: mean logprob %.5f", sum(before) / len(before))

        trainer_env = {
            **os.environ,
            **NCCL_ENV,
            "CUDA_VISIBLE_DEVICES": trainer_gpus,
            "DIST_NCCL_TIMEOUT_MINUTES": "60",
            "HALO_WEIGHT_SYNC_PARITY_PROBE": "raise",
            **extra_env,
        }
        train_cmd = (
            f"torchrun --nproc_per_node={gpus - 1} -m {entry} {shlex.quote(config)} "
            f"--model_name_or_path={shlex.quote(model)} --max_steps={steps} --output_dir={out}/output {overrides}"
        )
        logger.info("trainer: %s", train_cmd)
        rc = _tee(train_cmd, out / "trainer.log", "trainer", trainer_env).wait()
        result["trainer_returncode"] = rc

        after = _served_prompt_logprobs(url, model)
        gap = sum(abs(a - b) for a, b in zip(before, after, strict=True)) / len(before)
        result["served_probe"] = {
            "tokens": len(before),
            "mean_logprob_before": sum(before) / len(before),
            "mean_logprob_after": sum(after) / len(after),
            "mean_abs_shift": gap,
        }
        logger.info("served probe: %s", json.dumps(result["served_probe"]))
    finally:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
        (out / "result.json").write_text(json.dumps(result, indent=1))
        runs.commit()
    return result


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
    max_model_len: int = 12288,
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

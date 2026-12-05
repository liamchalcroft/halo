"""Halo's vLLM image as a server process beside the trainer image: its own Python environment (/opt/vllm-venv, laid out
by modal_grpo.py's Dockerfile or medimg.hf_jobs), its clean environment, the student's serve command and the process
helpers every launcher uses. Standard library only: the launching host has no Halo environment."""

import os
import pathlib
import signal
import subprocess
import time
import urllib.request

CHAT_TEMPLATE = "jinja-templates/qwen3/qwen3.5-reasoning-effort-vision.jinja"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
VENV = "/opt/vllm-venv"
VSITE = f"{VENV}/lib/python3.12/site-packages"
URL = "http://127.0.0.1:8000"


def tee(cmd: str, log: pathlib.Path, prefix: str, env: dict, cwd: str = "/workspace") -> subprocess.Popen:
    """``cmd`` in a new process group, its output written to ``log`` and echoed with a ``[prefix]`` tag."""
    return subprocess.Popen(
        ["bash", "-o", "pipefail", "-c", f"{cmd} 2>&1 | tee {log} | sed -u 's/^/[{prefix}] /'"],
        env=env,
        cwd=cwd,
        start_new_session=True,
    )


def stop(proc: subprocess.Popen) -> None:
    """SIGTERM to the process group of a :func:`tee` process, SIGKILL after 60 s."""
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)


def wait_health(url: str, proc: subprocess.Popen, timeout_s: float) -> None:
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


def server_env(gpu: str = "0") -> dict:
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
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    }


def serve_command(model: str, served_name: str, max_model_len: int = 8192, native_template: bool = False) -> str:
    """The GRPO rollout server's sampling flags and chat template on 127.0.0.1:8000, serving ``model`` (a Hub id or a
    checkpoint directory) as ``served_name``, without the weight-sync flags. ``native_template`` serves a model outside
    the Qwen3.5 family on its own chat template, with no reasoning or tool-call parser."""
    parsers = f"--reasoning-parser qwen3 --chat-template /workspace/{CHAT_TEMPLATE} "
    tools = " --enable-auto-tool-choice --tool-call-parser qwen3_xml"
    return (
        f"{VENV}/bin/python -c 'import sys; from vllm.entrypoints.cli.main import main; "
        f'sys.argv = ["vllm", *sys.argv[1:]]; main()\' serve {model} --served-model-name {served_name} '
        f"--host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.85 --dtype auto --max-model-len {max_model_len} "
        + ("" if native_template else parsers)
        + '--limit-mm-per-prompt \'{"image":1,"video":0}\''
        + ("" if native_template else tools)
    )

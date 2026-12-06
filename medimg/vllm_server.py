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


def serve_args(
    model: str, served_name: str, max_model_len: int, native_template: bool = False, host: str = "127.0.0.1"
) -> str:
    """``vllm serve``'s arguments for the student: the GRPO rollout server's flags and chat template on port 8000,
    serving ``model`` (a Hub id or a checkpoint directory) as ``served_name``, without the weight-sync flags."""
    parsers = f"--reasoning-parser qwen3 --chat-template /workspace/{CHAT_TEMPLATE} "
    tools = " --enable-auto-tool-choice --tool-call-parser qwen3_xml"
    return (
        f"serve {model} --served-model-name {served_name} "
        f"--host {host} --port 8000 --gpu-memory-utilization 0.85 --dtype auto --max-model-len {max_model_len} "
        + ("" if native_template else parsers)
        + '--limit-mm-per-prompt \'{"image":1,"video":0}\''
        + ("" if native_template else tools)
    )


def serve_command(model: str, served_name: str, max_model_len: int = 8192, native_template: bool = False) -> str:
    """:func:`serve_args` run from the vLLM environment laid out in the trainer image, on 127.0.0.1:8000.
    ``native_template`` serves a model outside the Qwen3.5 family on its own chat template, with no reasoning or
    tool-call parser."""
    return (
        f"{VENV}/bin/python -c 'import sys; from vllm.entrypoints.cli.main import main; "
        f'sys.argv = ["vllm", *sys.argv[1:]]; main()\' '
        + serve_args(model, served_name, max_model_len, native_template)
    )


def docker_serve_line(model: str, served_name: str, max_model_len: int, api_key: bool, checkout: str = "$PWD") -> str:
    """The same server as :func:`serve_command`, started in the public vLLM image itself rather than laid out in the
    trainer image: the image's own vLLM, patches and environment, the checkout mounted read-only at /workspace for
    the chat template. It listens on all of the container's interfaces and is published on the host's loopback port
    8000 only. With ``api_key`` the container takes VLLM_API_KEY from the caller's environment by name (vLLM's
    environment form of --api-key), so the value never appears on a command line. ``model`` may pin a Hub revision as
    ``repo@revision``."""
    repo, _, revision = model.partition("@")
    env = {k: v for k, v in server_env().items() if k.startswith(("VLLM_", "PYTHONPATH", "PYTHONHASHSEED"))}
    flags = " ".join(f"-e {k}={v}" for k, v in env.items()) + (" -e VLLM_API_KEY" if api_key else "")
    args = serve_args(repo, served_name, max_model_len, host="0.0.0.0") + (
        f" --revision {revision}" if revision else ""
    )
    return (
        f"docker run --rm --gpus all --ipc=host -p 127.0.0.1:8000:8000 -v {checkout}:/workspace:ro {flags} "
        f"--entrypoint python3 {VLLM_IMAGE} -c 'import sys; from vllm.entrypoints.cli.main import main; "
        f'sys.argv = ["vllm", *sys.argv[1:]]; main()\' ' + args
    )

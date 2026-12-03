"""Environmental GRPO on one host: trainer on GPUs 0..N-2, Halo's vLLM server on the last GPU from its own Python
environment (/opt/vllm-venv, the vLLM image's dist-packages), weight sync over a loopback NCCL group. The Modal and HF
Jobs launchers each provide the host (both stacks, the checkout at /workspace, the model and data) and call
``run_colocated``. Imports only the standard library at module level: the launching host has no Halo environment.
"""

import json
import logging
import os
import pathlib
import shlex
import subprocess
import urllib.request

from medimg import vllm_server
from medimg.vllm_server import VENV, VSITE, stop, tee, wait_health

logger = logging.getLogger(__name__)

VLLM_ARGS = '--limit-mm-per-prompt \'{"image":1,"video":0}\' --enable-auto-tool-choice --tool-call-parser qwen3_xml'
WANDB_PROJECT = "halo-brain-localiser"
# fla-core 0.6 refuses the gated chunk_bwd_dqkwg backward (Qwen3.5/3.6 GatedDeltaNet) on Hopper under the image's
# Triton (< 3.7.1, fla #640) unless TileLang is importable, which it then dispatches to. --no-deps keeps NGC's torch.
TILELANG_INSTALL = (
    "PIP_BREAK_SYSTEM_PACKAGES=1 python -m pip install --no-deps tilelang==0.1.16 "
    "'apache-tvm-ffi>=0.1.11,<0.1.13' 'z3-solver>=4.13.0,<4.15.5' ml-dtypes cloudpickle psutil"
)

# The served model's prompt log-probs before and after training: their mean absolute shift shows the pushed weights
# reached the engine.
PROBE_TEXT = (
    "Question: A train leaves at 9:40 and arrives at 13:05. How long is the journey in minutes?\n"
    "Answer: From 9:40 to 13:05 is 3 hours and 25 minutes, which is 205 minutes."
)

# What a cell can reach: its environment's names, and whether /proc/1/environ, /runs (the gold boxes) and a socket open.
PROBE_CELL = """
import os, socket, numpy, scipy.ndimage
def attempt(action):
    try:
        action()
        return "open"
    except OSError as error:
        return type(error).__name__
print({"env": sorted(os.environ), "numpy": numpy.__version__, "proc1": attempt(lambda: open("/proc/1/environ").read()),
       "runs": attempt(lambda: os.listdir("/runs")), "socket": attempt(socket.socket)})
"""
# Builds the config's sandbox as BrainLocaliserEnvironment does and runs PROBE_CELL (argv[2]) on it. It fails on a
# credential's name in the cell's environment, and for a confined cell on anything PROBE_CELL finds open.
SANDBOX_PROBE = """
import ast, sys, yaml
from medimg.credentials import is_credential
from medimg.env.confined_sandbox import ConfinedCellSandbox
from medimg.env.environment import build_cell_sandbox
kwargs = yaml.safe_load(open(sys.argv[1])).get("environment_kwargs") or {}
sandbox = build_cell_sandbox(kwargs.get("sandbox_backend"), kwargs.get("sandbox_url"), kwargs.get("sandbox_options"))
result = sandbox.run(sys.argv[2])
sandbox.close()
print("[sandbox]", type(sandbox).__name__, repr(result)[:600])
found = ast.literal_eval(result.stdout.strip()) if result.ok else {}
leaks = [name for name in found.get("env", []) if is_credential(name)]
if isinstance(sandbox, ConfinedCellSandbox):
    leaks += [key for key in ("proc1", "runs", "socket") if found[key] == "open"]
print("[sandbox] reachable:", leaks or "nothing")
sys.exit(1 if not result.ok or leaks else 0)
"""

# The no-fabric NCCL recipe from docker-compose.vllm.yml, pinned to loopback: both halves live in this container.
NCCL_ENV = {
    "NCCL_DEBUG": "WARN",
    "NCCL_IB_DISABLE": "1",
    "NCCL_NET": "Socket",
    "NCCL_P2P_LEVEL": "NVL",
    "NCCL_SOCKET_IFNAME": "lo",
}


def _served_prompt_logprobs(url: str, model: str) -> list[float]:
    body = {"model": model, "prompt": PROBE_TEXT, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0}
    req = urllib.request.Request(
        f"{url}/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    reply = json.load(urllib.request.urlopen(req, timeout=60))
    rows = reply["choices"][0]["prompt_logprobs"][1:]
    # prompt_logprobs=0 returns only each prompt token's own entry.
    return [next(iter(row.values()))["logprob"] for row in rows]


def server_env(gpu: str) -> dict:
    """The served engine's environment with weight sync over the loopback NCCL group."""
    return {
        **vllm_server.server_env(gpu),
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_NCCL_SO_PATH": f"{VSITE}/nvidia/nccl/lib/libnccl.so.2",
        **NCCL_ENV,
    }


def run_colocated(
    out: pathlib.Path,
    *,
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
    """Train ``config`` (relative to /workspace) into run directory ``out``: config.yaml (the config with report_to and
    run_name set, which take no CLI override), trainer.log, vllm.log, result.json and output/. Returns the result."""
    import yaml  # noqa: PLC0415  in the training image only, not in the launching host's environment

    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"], check=True)
    cfg = yaml.safe_load(pathlib.Path("/workspace", config).read_text())
    cfg["report_to"] = "wandb" if wandb else "none"
    cfg["run_name"] = out.name
    config = str(out / "config.yaml")
    pathlib.Path(config).write_text(yaml.safe_dump(cfg, sort_keys=False))
    model = model or cfg["model_name_or_path"]
    subprocess.run(["python", "-c", SANDBOX_PROBE, config, PROBE_CELL], cwd="/workspace", timeout=600, check=True)

    trainer_gpus = ",".join(str(i) for i in range(gpus - 1))
    server_gpu = str(gpus - 1)

    env = {
        **server_env(server_gpu),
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
    server = tee(server_cmd, out / "vllm.log", "vllm", env, cwd="/tmp")
    url = vllm_server.URL
    result: dict = {"run_dir": str(out), "model": model}
    try:
        wait_health(url, server, 900)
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
        rc = tee(train_cmd, out / "trainer.log", "trainer", trainer_env).wait()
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
        stop(server)
        (out / "result.json").write_text(json.dumps(result, indent=1))
    return result

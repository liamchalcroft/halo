"""Warm-start LoRA SFT of the brain localiser on Modal: medimg/warmstart/sft_qwen3.5-4b-lora.yaml over a
generate_trajectories.py export (halo-runs:/warmstart/<id>/sft.jsonl), then the merged checkpoint GRPO starts from.

One container: Halo's Hopper training image with Halo's vLLM image layered in as a separate environment (the recipe of
spikes/modal_env_grpo.py, so both share cached layers). Stages, all on the same GPUs:
  1. SFT (scripts/training/sft.py) on the repo config, its dataset and output_dir rewritten to this run. The collator
     is wrapped to dump the first rendered training row, and the first carrying a non-empty think block, with their
     loss masks (render/*.txt).
  2. merge_peft_adapters.py folds the last checkpoint's adapter into the base: GRPO boots vLLM from
     model_name_or_path and syncs full weights (vLLM loads no adapter), so the RL run starts from merged/.
  3. The merged checkpoint is served by vLLM under the GRPO server flags and answers one image + tools prompt.
Everything lands on Volume halo-runs at /runs/sft/<run_name>/ (config.yaml, trainer.log, output/checkpoint-N,
merged/, vllm.log, result.json).

Smoke (20 optimizer steps, accumulation 4, render dump written locally):
    modal run medimg/warmstart/modal_sft.py --dataset-id ws-1 --smoke \
        --render-out ../notes/sft-render-check.txt
Full run on the final export (epochs, accumulation and LR as the YAML states; extra scalar overrides pass through):
    modal run medimg/warmstart/modal_sft.py --dataset-id <id> --timeout-min 120
wandb logs when the Modal secret wandb-secret exists (project halo-brain-localiser); --no-wandb turns it off.
"""

import base64
import json
import logging
import os
import pathlib
import signal
import subprocess
import tempfile
import time
import urllib.request

import modal

logger = logging.getLogger("modal_sft")

HALO = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path("/workspace")
CONFIG = "medimg/warmstart/sft_qwen3.5-4b-lora.yaml"
CHAT_TEMPLATE = "jinja-templates/qwen3/qwen3.5-reasoning-effort-vision.jinja"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
TRAIN_IMAGE = os.environ.get("HALO_TRAIN_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
VENV = "/opt/vllm-venv"
VSITE = f"{VENV}/lib/python3.12/site-packages"
RUNS = "/runs"
WANDB_PROJECT = "halo-brain-localiser"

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

# Runs sft.py with the VLM collator wrapped: the first batch it builds, and the first whose text holds a non-empty
# think block, are written once (O_EXCL, so dataloader workers race safely) with their loss masks.
SFT_ENTRY = r"""
import os, re, runpy, sys

from halo.data.collators import vlm

RENDER_DIR = os.environ["SFT_RENDER_DIR"]
IGNORE = -100
_collate = vlm.VLMDataCollator.__call__


def _render(tokenizer, batch, title):
    ids = batch["input_ids"][0].tolist()
    labels = batch["labels"][0].tolist()
    spans, start = [], 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or (labels[i] != IGNORE) != (labels[start] != IGNORE):
            spans.append((labels[start] != IGNORE, ids[start:i]))
            start = i
    text = "".join(
        ("⟦" + tokenizer.decode(chunk) + "⟧") if trained else tokenizer.decode(chunk) for trained, chunk in spans
    )
    text = re.sub(r"(?:<\|image_pad\|>)+", lambda m: f"<|image_pad|>x{len(m.group(0)) // 13}", text)
    trained = sum(label != IGNORE for label in labels)
    grid = batch.get("image_grid_thw")
    head = (
        f"=== {title}\n"
        f"tokens {len(ids)} | in loss {trained} ({sum(t for t, _ in spans)} spans) | "
        f"image_grid_thw {grid.tolist() if grid is not None else None}\n"
        "Text inside ⟦...⟧ is in the loss (labels != -100); everything else is masked.\n\n"
    )
    return head + text + "\n"


def _write_once(name, body):
    try:
        fd = os.open(os.path.join(RENDER_DIR, name), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError:
        return
    with os.fdopen(fd, "w") as f:
        f.write(body)


def _dumping_collate(self, examples):
    batch = _collate(self, examples)
    if os.environ.get("RANK", "0") == "0":
        decoded = self.tokenizer.decode(batch["input_ids"][0])
        _write_once("first.txt", _render(self.tokenizer, batch, "first rendered training row"))
        if re.search(r"<think>\n(?!\n</think>)", decoded):
            _write_once("think.txt", _render(self.tokenizer, batch, "first row with a non-empty think block"))
    return batch


vlm.VLMDataCollator.__call__ = _dumping_collate
sys.argv = ["scripts/training/sft.py", *sys.argv[1:]]
runpy.run_path("scripts/training/sft.py", run_name="__main__")
"""


def tee(cmd: str, log: pathlib.Path, prefix: str, env: dict, cwd: str = "/workspace"):
    return subprocess.Popen(
        ["bash", "-o", "pipefail", "-c", f"{cmd} 2>&1 | tee {log} | sed -u 's/^/[{prefix}] /'"],
        env=env,
        cwd=cwd,
        start_new_session=True,
    )


def server_env() -> dict:
    """vLLM's clean environment: none of the NGC trainer image's LD_LIBRARY_PATH, Triton or CUDA 13.2 settings."""
    return {
        "PATH": f"{VENV}/bin:/usr/local/cuda-13.0/bin:/usr/local/nvidia/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "LD_LIBRARY_PATH": "/usr/local/nvidia/lib64:/usr/local/nvidia/lib:/usr/local/cuda-13.0/lib64",
        "CUDA_HOME": "/usr/local/cuda-13.0",
        "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
        "PYTHONHASHSEED": "0",
        "HOME": "/root",
        "HF_HOME": "/cache/hf",
        "CUDA_VISIBLE_DEVICES": "0",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    }


def vllm_serve_command(model: str, served_name: str, max_model_len: int = 8192) -> str:
    """The GRPO rollout server's flags (see spikes/modal_env_grpo.py) on 127.0.0.1:8000, serving ``model`` (a Hub id or
    a checkpoint directory) as ``served_name``."""
    return (
        f"{VENV}/bin/python -c 'import sys; from vllm.entrypoints.cli.main import main; "
        f'sys.argv = ["vllm", *sys.argv[1:]]; main()\' serve {model} --served-model-name {served_name} '
        f"--host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.85 --dtype auto --max-model-len {max_model_len} "
        f"--reasoning-parser qwen3 --chat-template /workspace/{CHAT_TEMPLATE} "
        f'--limit-mm-per-prompt \'{{"image":1,"video":0}}\' --enable-auto-tool-choice --tool-call-parser qwen3_xml'
    )


def wait_health(url: str, proc, timeout_s: float) -> None:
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


def stop(proc) -> None:
    """SIGTERM to the process group of a :func:`tee` process, SIGKILL after 60 s."""
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)


def _image_prompt(url: str, model: str, row: dict) -> dict:
    """The row's system turn, its slice as a data URL with the user text, and its tools, as the RL rollout sends them."""
    system, user = row["prompt"][0], row["prompt"][1]
    image_path = next(part["image"] for part in user["content"] if part["type"] == "image")
    text = next(part["text"] for part in user["content"] if part["type"] == "text")
    data_url = "data:image/png;base64," + base64.b64encode(pathlib.Path(image_path).read_bytes()).decode()
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system["content"]},
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": data_url}}, {"type": "text", "text": text}],
            },
        ],
        "tools": row["tools"],
        "tool_choice": "auto",
        "max_tokens": 1024,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    reply = json.load(urllib.request.urlopen(req, timeout=300))
    message = reply["choices"][0]["message"]
    return {
        "image": image_path,
        "finish_reason": reply["choices"][0]["finish_reason"],
        "prompt_tokens": reply["usage"]["prompt_tokens"],
        "completion_tokens": reply["usage"]["completion_tokens"],
        "reasoning": message.get("reasoning_content") or message.get("reasoning"),
        "content": message.get("content"),
        "tool_calls": message.get("tool_calls"),
    }


def _loss_curve(checkpoint: pathlib.Path) -> dict:
    history = json.loads((checkpoint / "trainer_state.json").read_text())["log_history"]
    train = [(h["step"], h["loss"]) for h in history if "loss" in h]
    evals = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]
    k = max(1, len(train) // 4)
    return {
        "train_loss": train,
        "eval_loss": evals,
        "first_quarter_mean": sum(loss for _, loss in train[:k]) / k,
        "last_quarter_mean": sum(loss for _, loss in train[-k:]) / k,
    }


@app.function(
    image=image,
    gpu="H100",
    volumes={"/cache": hf_cache, RUNS: runs, "/data": data},
    secrets=[modal.Secret.from_name("hf-token")],
    memory=96 * 1024,
    timeout=60 * 60,
)
def sft(run_name: str, dataset_id: str, gpus: int, overrides: str, wandb: bool, serve_check: bool) -> dict:
    import yaml  # noqa: PLC0415 (in the image, not on the launching host)

    logging.basicConfig(level=logging.INFO, format="[launcher] %(message)s")
    out = pathlib.Path(RUNS) / "sft" / run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "render").mkdir(exist_ok=True)
    (pathlib.Path(RUNS) / "scratch").mkdir(exist_ok=True)
    subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"], check=True)
    dataset = pathlib.Path(RUNS) / "warmstart" / dataset_id / "sft.jsonl"

    cfg = yaml.safe_load((HALO / CONFIG).read_text())
    cfg["dataset"] = [str(dataset)]
    cfg["output_dir"] = str(out / "output")
    cfg["report_to"] = "wandb" if wandb else "none"
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / "sft_entry.py").write_text(SFT_ENTRY)

    result: dict = {"run_dir": str(out), "dataset": str(dataset), "rows": sum(1 for _ in dataset.open())}
    env = {
        **os.environ,
        "SFT_RENDER_DIR": str(out / "render"),
        "WANDB_PROJECT": WANDB_PROJECT,
        "WANDB_NAME": run_name,
    }
    t0 = time.monotonic()
    train_cmd = f"torchrun --nproc_per_node={gpus} {out / 'sft_entry.py'} {out / 'config.yaml'} {overrides}"
    logger.info("trainer: %s", train_cmd)
    rc = tee(train_cmd, out / "trainer.log", "trainer", env).wait()
    result["trainer_returncode"] = rc
    result["train_wall_s"] = round(time.monotonic() - t0)
    for name in ("first", "think"):
        dump = out / "render" / f"{name}.txt"
        result[f"render_{name}"] = dump.read_text() if dump.exists() else None
    runs.commit()
    if rc != 0:
        return result

    checkpoint = max((out / "output").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    result["checkpoint"] = str(checkpoint)
    result["adapter_files"] = sorted(p.name for p in checkpoint.iterdir())
    result["loss"] = _loss_curve(checkpoint)

    t0 = time.monotonic()
    merged = out / "merged"
    merge_cmd = (
        f"python scripts/after_training/merge_peft_adapters.py --adapter_dir {checkpoint} --output_dir {merged}"
    )
    logger.info("merge: %s", merge_cmd)
    rc = tee(merge_cmd, out / "merge.log", "merge", dict(os.environ)).wait()
    result["merge_returncode"] = rc
    result["merge_wall_s"] = round(time.monotonic() - t0)
    runs.commit()
    if rc != 0 or not serve_check:
        return result
    result["merged_files"] = sorted(p.name for p in merged.iterdir())

    server_cmd = vllm_serve_command(str(merged), run_name)
    logger.info("server: %s", server_cmd)
    server = tee(server_cmd, out / "vllm.log", "vllm", server_env(), cwd="/tmp")
    try:
        wait_health("http://127.0.0.1:8000", server, 900)
        row = json.loads(dataset.open().readline())
        result["serve_check"] = _image_prompt("http://127.0.0.1:8000", run_name, row)
        logger.info("serve check: %s", json.dumps(result["serve_check"])[:2000])
    finally:
        stop(server)
        (out / "result.json").write_text(json.dumps(result, indent=1))
        runs.commit()
    return result


SMOKE_OVERRIDES = (
    "--max_steps=20 --gradient_accumulation_steps=4 --save_strategy=steps --save_steps=20 "
    "--eval_strategy=steps --eval_steps=10"
)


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
    stage = "sftsmoke" if smoke else "sft"
    run_name = run_name or f"brainloc-{stage}-{dataset_id}-qwen3.5-4b"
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

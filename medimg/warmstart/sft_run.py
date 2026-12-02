"""One warm-start LoRA SFT run on a host that holds both stacks (the trainer image with /opt/vllm-venv), the checkout at
/workspace, the export under /runs and its images under /data, as the Modal and HF Jobs launchers provide it. Standard
library only at module level: the launching host imports it without a Halo environment."""

import base64
import json
import logging
import os
import pathlib
import subprocess
import time
import urllib.request
from collections.abc import Callable

from medimg import vllm_server
from medimg.rl.colocated import WANDB_PROJECT
from medimg.warmstart.run_options import SFT_CONFIG

logger = logging.getLogger(__name__)

HALO = pathlib.Path(__file__).resolve().parents[2]
EXPORTS = pathlib.Path("/runs/warmstart")
SFT_RUNS = pathlib.Path("/runs/sft")
SMOKE_OVERRIDES = (
    "--max_steps=20 --gradient_accumulation_steps=4 --save_strategy=steps --save_steps=20 "
    "--eval_strategy=steps --eval_steps=10"
)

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


def resolve_run_name(run_name: str, dataset_id: str, smoke: bool) -> str:
    return run_name or f"brainloc-{'sftsmoke' if smoke else 'sft'}-{dataset_id}-qwen3.5-4b"


def export_path(dataset_id: str) -> pathlib.Path:
    return EXPORTS / dataset_id / "sft.jsonl"


def row_images(row: dict) -> list[str]:
    """The image paths of an export row's messages."""
    return [
        part["image"]
        for message in row["prompt"]
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image"
    ]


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


def run_sft(
    run_name: str,
    dataset_id: str,
    gpus: int,
    overrides: str,
    wandb: bool,
    serve_check: bool,
    commit: Callable[[], None],
) -> dict:
    """Into /runs/sft/<run_name>/: SFT on the repo config over the export (scripts/training/sft.py, its collator wrapped
    to dump the first rendered row and the first with a non-empty think block, with their loss masks, to render/); the
    last checkpoint's adapter merged into the base (merged/: GRPO boots vLLM from it and syncs full weights, and vLLM
    loads no adapter); then the merged model served under the GRPO server flags on one image + tools prompt. Calls
    ``commit`` after each stage and returns the result (result.json), which carries each stage's return code; a stage
    that fails ends the run there."""
    import yaml  # noqa: PLC0415  in the training image only, not in the launching host's environment

    out = SFT_RUNS / run_name
    (out / "render").mkdir(parents=True, exist_ok=True)
    subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"], check=True)
    dataset = export_path(dataset_id)

    cfg = yaml.safe_load((HALO / SFT_CONFIG).read_text())
    cfg["dataset"] = [str(dataset)]
    cfg["output_dir"] = str(out / "output")
    cfg["report_to"] = "wandb" if wandb else "none"
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / "sft_entry.py").write_text(SFT_ENTRY)

    result: dict = {"run_dir": str(out), "dataset": str(dataset), "rows": sum(1 for _ in dataset.open())}
    try:
        _train_merge_serve(out, run_name, dataset, gpus, overrides, serve_check, commit, result)
    finally:
        (out / "result.json").write_text(json.dumps(result, indent=1))
        commit()
    return result


def _train_merge_serve(
    out: pathlib.Path,
    run_name: str,
    dataset: pathlib.Path,
    gpus: int,
    overrides: str,
    serve_check: bool,
    commit: Callable[[], None],
    result: dict,
) -> None:
    env = {**os.environ, "SFT_RENDER_DIR": str(out / "render"), "WANDB_PROJECT": WANDB_PROJECT, "WANDB_NAME": run_name}
    t0 = time.monotonic()
    train_cmd = f"torchrun --nproc_per_node={gpus} {out / 'sft_entry.py'} {out / 'config.yaml'} {overrides}"
    logger.info("trainer: %s", train_cmd)
    rc = vllm_server.tee(train_cmd, out / "trainer.log", "trainer", env).wait()
    result["trainer_returncode"] = rc
    result["train_wall_s"] = round(time.monotonic() - t0)
    for name in ("first", "think"):
        dump = out / "render" / f"{name}.txt"
        result[f"render_{name}"] = dump.read_text() if dump.exists() else None
    commit()
    if rc != 0:
        return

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
    rc = vllm_server.tee(merge_cmd, out / "merge.log", "merge", dict(os.environ)).wait()
    result["merge_returncode"] = rc
    result["merge_wall_s"] = round(time.monotonic() - t0)
    commit()
    if rc != 0 or not serve_check:
        return
    result["merged_files"] = sorted(p.name for p in merged.iterdir())

    server_cmd = vllm_server.serve_command(str(merged), run_name)
    logger.info("server: %s", server_cmd)
    server = vllm_server.tee(server_cmd, out / "vllm.log", "vllm", vllm_server.server_env(), cwd="/tmp")
    try:
        vllm_server.wait_health(vllm_server.URL, server, 900)
        row = json.loads(dataset.open().readline())
        result["serve_check"] = _image_prompt(vllm_server.URL, run_name, row)
        logger.info("serve check: %s", json.dumps(result["serve_check"])[:2000])
    finally:
        vllm_server.stop(server)

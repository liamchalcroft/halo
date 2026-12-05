"""medimg.eval.api_eval on Modal: the training image, CPU only, NEBIUS_API_KEY from the Modal secret
nebius-tokenfactory (the key never touches this host), no volume. The predictions and metrics come back to <out>:
    modal run medimg/eval/modal_api_eval.py --model nvidia/Nemotron-3.5-Super-VL --out <dir> --max-usd 9 \\
        [--limit 16] [--seeds 0,1,2]"""

import logging
import pathlib
import subprocess

import modal

logger = logging.getLogger(__name__)

HALO = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path("/workspace")
OUTPUTS = ("nova.predictions.jsonl", "nova.metrics.json")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace"})
    .add_local_dir(
        HALO,
        "/workspace",
        ignore=[".git", ".venv", "**/__pycache__", "**/.*_cache", "agent-docs", "human-docs", "checkpoints"],
    )
)
app = modal.App("halo-api-eval")


@app.function(image=image, cpu=2, timeout=3 * 60 * 60, secrets=[modal.Secret.from_name("nebius-tokenfactory")])
def evaluate(options: list[str]) -> dict[str, str]:
    out = pathlib.Path("/tmp/api-eval")
    subprocess.run(["python", "-m", "medimg.eval.api_eval", "--out", str(out), *options], cwd="/workspace", check=True)
    return {name: (out / name).read_text() for name in OUTPUTS}


@app.local_entrypoint()
def main(model: str, out: str, max_usd: float, seeds: str = "0,1,2", limit: int = 0, concurrency: int = 16):
    logging.basicConfig(level=logging.INFO, format="[api-eval] %(message)s")
    options = ["--model", model, "--max-usd", str(max_usd), "--seeds", seeds, "--concurrency", str(concurrency)]
    if limit:
        options += ["--limit", str(limit)]
    out_dir = pathlib.Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in evaluate.remote(options).items():
        (out_dir / name).write_text(text)
    logger.info("wrote %s to %s", ", ".join(OUTPUTS), out_dir)

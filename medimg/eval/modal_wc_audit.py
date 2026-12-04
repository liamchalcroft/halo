"""The White Circle audit (medimg.eval.wc_audit) on Modal: the training image, CPU only, WHITECIRCLE_API_KEY from the
Modal secret whitecircle-halo (the key never touches this host) and halo-runs mounted read-only at /runs. Runs are
audited one after another, never in parallel, as the project's event limit is shared; each run's result comes back to
this host as ``<out>/<run_id>.<view>.s<seeds>.<environment>.json``, and ``<out>/wc-audit.md`` is rebuilt from every
result there:
    modal run medimg/eval/modal_wc_audit.py --runs c2-sft-tools,c3-off40-tools --environment-id <id> \\
        --out <dir> [--seeds 0] [--view full] [--limit 5] [--images images/a.png,images/b.png]"""

import json
import logging
import pathlib
import subprocess

import modal

logger = logging.getLogger(__name__)

HALO = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path("/workspace")
REPORT = "wc-audit.md"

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
app = modal.App("halo-wc-audit")
runs_volume = modal.Volume.from_name("halo-runs").with_mount_options(read_only=True)


@app.function(
    image=image,
    cpu=2,
    timeout=4 * 60 * 60,
    secrets=[modal.Secret.from_name("whitecircle-halo")],
    volumes={"/runs": runs_volume},
)
def audit(run_id: str, options: list[str]) -> dict:
    output = "/tmp/wc-audit.json"
    cmd = ["python", "-m", "medimg.eval.wc_audit", "--run-id", run_id, "--output", output, *options]
    subprocess.run(cmd, cwd="/workspace", check=True)
    return json.loads(pathlib.Path(output).read_text())


@app.local_entrypoint()
def main(
    runs: str,
    environment_id: str,
    out: str,
    seeds: str = "0",
    view: str = "full",
    limit: int = 0,
    images: str = "",
    events_per_second: int = 5,
    concurrency: int = 8,
):
    logging.basicConfig(level=logging.INFO, format="[wc-audit] %(message)s")
    out_dir = pathlib.Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_list = seeds.split(",")
    options = ["--environment-id", environment_id, "--view", view, "--seeds", *seed_list]
    options += ["--events-per-second", str(events_per_second), "--concurrency", str(concurrency)]
    if limit:
        options += ["--limit", str(limit)]
    picked = images.split(",") if images else []
    if picked:
        options += ["--images", *picked]
    suffix = f"{view}.s{''.join(seed_list)}.{environment_id[:8]}" + (f".first{limit}" if limit else "")
    suffix += f".pick{len(picked)}" if picked else ""
    for run_id in runs.split(","):
        result = audit.remote(run_id, options)
        (out_dir / f"{run_id}.{suffix}.json").write_text(json.dumps(result, indent=1) + "\n")
        sections = [json.loads(path.read_text())["markdown"] for path in sorted(out_dir.glob("*.json"))]
        (out_dir / REPORT).write_text("# White Circle audit of saved eval transcripts\n\n" + "\n".join(sections))
        summary = result["summary"]
        logger.info(
            "%s: %d/%d scored, invalid %.1f%%, any-policy rate %s, %.0f s",
            run_id,
            summary["scored"],
            summary["episodes"],
            100 * summary["invalid_share"],
            summary["any_policy"]["rate"],
            result["seconds"],
        )

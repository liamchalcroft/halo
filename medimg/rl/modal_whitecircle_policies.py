"""Halo's White Circle policy tool (``halo run create-whitecircle-policies``) on Modal: the training image, CPU only,
with WHITECIRCLE_API_KEY from the Modal secret whitecircle-halo, so the key never touches this host:
    modal run medimg/rl/modal_whitecircle_policies.py --environment-id <id> \\
        --policies examples/grpo/environmental/medimg/whitecircle-policies.json [--dry-run]
It prints the rewards block, or with --dry-run what a run would reuse, replace and create."""

import pathlib
import subprocess

import modal

HALO = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path("/workspace")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace"})
    .add_local_dir(HALO, "/workspace", ignore=[".git", "**/__pycache__", "agent-docs", "human-docs", "checkpoints"])
)
app = modal.App("halo-whitecircle-policies")


@app.function(image=image, cpu=1, timeout=10 * 60, secrets=[modal.Secret.from_name("whitecircle-halo")])
def create(environment_id: str, policies: str, region: str, dry_run: bool) -> None:
    cmd = ["python", "scripts/before_training/create_whitecircle_policies.py", "--environment-id", environment_id]
    cmd += ["--policies", policies, "--region", region, *(["--dry-run"] if dry_run else [])]
    subprocess.run(cmd, cwd="/workspace", check=True)


@app.local_entrypoint()
def main(environment_id: str, policies: str, region: str = "us", dry_run: bool = False):
    create.remote(environment_id, policies, region, dry_run)

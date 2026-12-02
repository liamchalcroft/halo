"""Modal app for the verified-trajectory warm start (medimg.warmstart.stages): teacher episodes on a stratified sample of
brain_v3b train slices, then deterministic selection and the SFT-VLM export, all under halo-runs:/warmstart/<run_id>/.
medimg/warmstart/hf_teacher.py runs the same stages on a Hugging Face Jobs CPU flavor.

    modal run medimg/warmstart/generate_trajectories.py --run-id <id> --images 128 --attempts 3 --budget-usd 40
    modal run medimg/warmstart/generate_trajectories.py --run-id <id> --dry-run --images 4 --attempts 2
    modal run medimg/warmstart/generate_trajectories.py --run-id <id> --stage select --min-outcome 0.6 --think empty
    modal run medimg/warmstart/generate_trajectories.py --run-id <top-up> --stage generate --images 60 --attempts 5 \
        --only-strata '*/s/*/*,*/*/multi/*,mslesseg/*/*/*' --exclude-images-from <earlier-run>
    modal run medimg/warmstart/generate_trajectories.py --run-id <merged> --stage select --from-runs <run>,<top-up>
    modal run medimg/warmstart/generate_trajectories.py --run-id <id> --stage generate --backend tokenfactory \
        --model zai-org/GLM-5.3-Flash --images 40 --attempts 1 --budget-usd 2 --reasoning-effort ''
    modal run medimg/warmstart/generate_trajectories.py --run-id <id> --stage generate --backend openrouter \
        --model qwen/qwen3.5-122b-a10b --images 40 --attempts 1 --budget-usd 1 --reasoning-effort ''
    modal run medimg/warmstart/generate_trajectories.py --run-id <id> --stage select --think raw
    modal run medimg/warmstart/generate_trajectories.py --stage test
"""

import json
import logging
import subprocess
from pathlib import Path

import modal

from medimg.warmstart.run_options import STUDENT_CONFIG, generate_params, select_params, validate_options

logger = logging.getLogger(__name__)

# The checkout's halo and medimg ahead of the image's installed Halo; the container imports this file from ROOT.
ROOT = Path("/root")
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else ROOT
# The student's training image, which the teacher loop runs on.
STUDENT_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# The secret holding each backend's API key; only the generate function that calls the API mounts it.
SECRETS = {"openai": "openai-halo", "tokenfactory": "nebius-tokenfactory", "openrouter": "openrouter"}

app = modal.App("halo-warmstart")
data = modal.Volume.from_name("halo-brain-data")
runs = modal.Volume.from_name("halo-runs")
ignore = ["**/__pycache__", "**/*.pyc"]
image = (
    modal.Image.from_registry(STUDENT_IMAGE)
    .entrypoint([])
    # The image ships its own Halo checkout at /workspace, ahead of ROOT on the path.
    .run_commands("rm -rf /workspace && mkdir -p /workspace")
    .env({"PYTHONPATH": str(ROOT)})
    .add_local_dir(REPO / "halo", f"{ROOT}/halo", ignore=ignore)
    .add_local_dir(REPO / "medimg", f"{ROOT}/medimg", ignore=ignore)
    .add_local_file(REPO / STUDENT_CONFIG, f"{ROOT}/{STUDENT_CONFIG}")
    .add_local_dir(REPO / "jinja-templates", f"{ROOT}/jinja-templates")
)
with image.imports():
    from medimg.warmstart import stages

worker = {"image": image, "volumes": {"/data": data, "/runs": runs}, "cpu": 4.0, "memory": 8192}


@app.function(**worker, timeout=8 * 3600)
def generate(params: dict) -> dict:
    """medimg.warmstart.stages.generate with halo-runs committed as it goes."""
    return stages.generate(**params, commit=runs.commit, fetch_images=lambda images: None)


@app.function(**worker, timeout=1800)
def select(params: dict) -> dict:
    """medimg.warmstart.stages.select over halo-runs as it stands."""
    runs.reload()
    return stages.select(**params, commit=runs.commit)


@app.function(**worker, timeout=1800)
def test_in_image() -> int:
    """pytest over the in-image tests in the student's image, where Halo imports and Modal sandboxes can be created."""
    return subprocess.run(["python", "-m", "pytest", "-q", "-rs", *stages.IN_IMAGE_TESTS], cwd=ROOT).returncode


@app.local_entrypoint()
def main(
    run_id: str = "",
    stage: str = "all",
    backend: str = "openai",
    dry_run: bool = False,
    images: int = 128,
    attempts: int = 3,
    model: str = "",
    budget_usd: float = 40.0,
    concurrency: int = 8,
    max_output_tokens: int = 16000,
    reasoning_effort: str = "medium",
    power: float = 0.5,
    seed: int = 0,
    max_episodes: int = 0,
    min_outcome: float = 0.5,
    negative_min_outcome: float = 1.0,
    per_image_cap: int = 2,
    stratum_cap_factor: float = 1.5,
    think: str = "summary",
    only_strata: str = "",
    exclude_images_from: str = "",
    from_runs: str = "",
    lesion_free_fraction: float = 0.22,
    lesion_free_share: float = -1.0,
) -> None:
    validate_options(stage=stage, backend=backend, think=think, lesion_free_fraction=lesion_free_fraction)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if stage == "test":
        raise SystemExit(test_in_image.remote())
    if not run_id:
        raise SystemExit("--run-id is required: outputs land under halo-runs:/warmstart/<run-id>/")
    if stage in ("all", "generate"):
        runner = generate if dry_run else generate.with_options(secrets=[modal.Secret.from_name(SECRETS[backend])])
        params = generate_params(
            run_id=run_id,
            backend=backend,
            dry_run=dry_run,
            images=images,
            attempts=attempts,
            model=model,
            budget_usd=budget_usd,
            concurrency=concurrency,
            max_output_tokens=max_output_tokens,
            reasoning_effort=reasoning_effort,
            power=power,
            seed=seed,
            max_episodes=max_episodes,
            only_strata=only_strata,
            exclude_images_from=exclude_images_from,
            lesion_free_share=lesion_free_share,
        )
        logger.info(json.dumps(runner.remote(params), indent=1, default=str))
    if stage in ("all", "select"):
        params = select_params(
            run_id=run_id,
            from_runs=from_runs,
            min_outcome=min_outcome,
            negative_min_outcome=negative_min_outcome,
            per_image_cap=per_image_cap,
            stratum_cap_factor=stratum_cap_factor,
            think=think,
            lesion_free_fraction=lesion_free_fraction,
        )
        stats = select.remote(params)
        logger.info(json.dumps({k: v for k, v in stats.items() if k != "strata"}, indent=1))

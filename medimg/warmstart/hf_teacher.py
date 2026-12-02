"""The verified-trajectory warm start (medimg.warmstart.stages, as generate_trajectories.py runs it on Modal) on a
Hugging Face Jobs CPU flavor through medimg.hf_jobs. The teacher's API key reaches the job as an HF secret and stays in
the job's process: tool cells run in Modal Sandboxes that hold no secret. The training rows, the sampled images and
any earlier runs the request names come from the Modal volumes; /runs/warmstart/<run-id>/ goes back to halo-runs every
few episodes, so a stopped run resumes where its last upload ended. --fake-teacher plays the scripted teacher (no key);
--dry-run prints the job and submits nothing.
    python3 -m medimg.warmstart.hf_teacher --run-id <id> --stage generate --backend tokenfactory \
        --model zai-org/GLM-5.3-Flash --images 40 --attempts 1 --budget-usd 2 --reasoning-effort '' --dry-run
    python3 -m medimg.warmstart.hf_teacher --run-id <id> --stage select --think raw
    python3 -m medimg.warmstart.hf_teacher --stage test
"""

import argparse
import json
import logging
import os
import subprocess

from medimg import hf_jobs
from medimg.warmstart.run_options import API_KEYS, STAGES, generate_params, select_params, validate_options

logger = logging.getLogger(__name__)


def run_job() -> None:
    from medimg.warmstart import stages  # noqa: PLC0415  in the training image only

    spec = hf_jobs.start_job(None)
    if spec["stage"] == "test":
        tests = ["python", "-m", "pytest", "-q", "-rs", *stages.IN_IMAGE_TESTS]
        raise SystemExit(subprocess.run(tests, cwd="/workspace").returncode)
    if spec["stage"] in ("all", "generate"):
        params = spec["generate"]
        hf_jobs.fetch(str(stages.DATASET))
        hf_jobs.fetch(str(stages.MANIFEST))
        for run in params["exclude_images_from"]:
            hf_jobs.fetch(str(stages.OUT / run / "plan.json"))
        out = str(stages.OUT / params["run_id"])
        if hf_jobs.volume_exists(out):
            hf_jobs.fetch(out)
        summary = stages.generate(**params, commit=lambda: hf_jobs.upload(out), fetch_images=hf_jobs.fetch_image_dirs)
        logger.info(json.dumps(summary, indent=1, default=str))
    if spec["stage"] in ("all", "select"):
        params = spec["select"]
        for run in params["run_ids"]:
            if not (stages.OUT / run).exists():
                hf_jobs.fetch(str(stages.OUT / run))
        out = str(stages.OUT / params["output_id"])
        stats = stages.select(**params, commit=lambda: hf_jobs.upload(out))
        logger.info(json.dumps({k: v for k, v in stats.items() if k != "strata"}, indent=1))


def submit(args: argparse.Namespace) -> None:
    validate_options(
        stage=args.stage, backend=args.backend, think=args.think, lesion_free_fraction=args.lesion_free_fraction
    )
    spec: dict = {"stage": args.stage}
    secrets: list[str] = []
    if args.stage in ("all", "generate"):
        spec["generate"] = generate_params(
            run_id=args.run_id,
            backend=args.backend,
            dry_run=args.fake_teacher,
            images=args.images,
            attempts=args.attempts,
            model=args.model,
            budget_usd=args.budget_usd,
            concurrency=args.concurrency,
            max_output_tokens=args.max_output_tokens,
            reasoning_effort=args.reasoning_effort,
            power=args.power,
            seed=args.seed,
            max_episodes=args.max_episodes,
            only_strata=args.only_strata,
            exclude_images_from=args.exclude_images_from,
            lesion_free_share=args.lesion_free_share,
        )
        if not args.fake_teacher:
            key = API_KEYS[args.backend]
            if key not in os.environ and not args.dry_run:
                raise SystemExit(f"{key} is not set: the job reads the {args.backend} teacher's key from it")
            secrets.append(key)
    if args.stage in ("all", "select"):
        spec["select"] = select_params(
            run_id=args.run_id,
            from_runs=args.from_runs,
            min_outcome=args.min_outcome,
            negative_min_outcome=args.negative_min_outcome,
            per_image_cap=args.per_image_cap,
            stratum_cap_factor=args.stratum_cap_factor,
            think=args.think,
            lesion_free_fraction=args.lesion_free_fraction,
        )
    hf_jobs.submit(
        name=f"warmstart-{args.stage}-{args.run_id or 'tests'}",
        module="medimg.warmstart.hf_teacher",
        spec=spec,
        flavor=args.flavor,
        timeout=args.timeout,
        secrets=secrets,
        dry_run=args.dry_run,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--in-job", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-id", default="", help="outputs land under halo-runs:/warmstart/<run-id>/")
    parser.add_argument("--stage", default="all", choices=STAGES)
    parser.add_argument("--backend", default="openai", choices=tuple(API_KEYS))
    parser.add_argument("--fake-teacher", action="store_true", help="the scripted teacher: no API key, no spend")
    parser.add_argument("--images", type=int, default=128)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--model", default="")
    parser.add_argument("--budget-usd", type=float, default=40.0)
    parser.add_argument("--concurrency", type=int, default=8, help="episodes at once, each thread with one sandbox")
    parser.add_argument("--max-output-tokens", type=int, default=16000)
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--power", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--only-strata", default="")
    parser.add_argument("--exclude-images-from", default="")
    parser.add_argument("--lesion-free-share", type=float, default=-1.0)
    parser.add_argument("--min-outcome", type=float, default=0.5)
    parser.add_argument("--negative-min-outcome", type=float, default=1.0)
    parser.add_argument("--per-image-cap", type=int, default=2)
    parser.add_argument("--stratum-cap-factor", type=float, default=1.5)
    parser.add_argument("--think", default="summary")
    parser.add_argument("--from-runs", default="")
    parser.add_argument("--lesion-free-fraction", type=float, default=0.22)
    parser.add_argument("--flavor", default="cpu-upgrade")
    parser.add_argument("--timeout", default="8h", help="HF Jobs timeout (e.g. 90m, 3h)")
    parser.add_argument("--dry-run", action="store_true", help="print the job spec and commands, submit nothing")
    args = parser.parse_args()
    if args.in_job:
        run_job()
    elif args.stage != "test" and not args.run_id:
        parser.error("--run-id is required: outputs land under halo-runs:/warmstart/<run-id>/")
    else:
        submit(args)


if __name__ == "__main__":
    main()

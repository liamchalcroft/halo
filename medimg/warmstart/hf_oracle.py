"""The scripted-oracle warm-start export (medimg.warmstart.oracle.build) on a Hugging Face Jobs CPU flavor through
medimg.hf_jobs: the training rows, their slices and the teacher export come from the Modal volumes, every cell runs in
the job's own worker processes (the oracle's code, never a model's), and /runs/warmstart/<output-id>/ goes back to
halo-runs. Standard library only: the launching host has no Halo environment.
    python3 -m medimg.warmstart.hf_oracle --output-id ws-oracle-smoke --limit 64 --dry-run
    python3 -m medimg.warmstart.hf_oracle --output-id ws-oracle-mix-1
"""

import argparse
import json
import logging

from medimg import hf_jobs

logger = logging.getLogger(__name__)

TEACHER_EXPORT = "ws-tf-merged-1"


def run_job() -> None:
    from medimg.warmstart import oracle, stages  # noqa: PLC0415  in the training image only

    spec = hf_jobs.start_job(None)
    for path in (stages.DATASET, stages.MANIFEST):
        hf_jobs.fetch(str(path))
    for name in ("sft.jsonl", "sft_meta.jsonl"):
        hf_jobs.fetch(str(stages.OUT / spec["teacher_export"] / name))
    fetched = hf_jobs.fetch_image_dirs(row["image"] for row in stages.training_rows())
    logger.info("fetched %d image directories", fetched)
    out = str(stages.OUT / spec["output_id"])
    stats = oracle.build(**spec, commit=lambda: hf_jobs.upload(out))
    logger.info(json.dumps({k: v for k, v in stats.items() if k not in ("oracle", "rows_by_stratum")}, indent=1))


def submit(args: argparse.Namespace) -> None:
    if not 0 <= args.lesion_free_fraction < 1:
        raise SystemExit("--lesion-free-fraction must be in [0, 1)")
    if hf_jobs.volume_exists(f"/runs/warmstart/{args.output_id}") and not args.dry_run:
        raise SystemExit(f"halo-runs:/warmstart/{args.output_id} exists: pick another --output-id")
    hf_jobs.submit(
        name=f"warmstart-oracle-{args.output_id}",
        module="medimg.warmstart.hf_oracle",
        spec={
            "output_id": args.output_id,
            "teacher_export": args.teacher_export,
            "seed": args.seed,
            "workers": args.workers,
            "limit": args.limit,
            "lesion_free_fraction": args.lesion_free_fraction,
            "min_outcome": args.min_outcome,
            "negative_min_outcome": args.negative_min_outcome,
        },
        flavor=args.flavor,
        timeout=args.timeout,
        dry_run=args.dry_run,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--in-job", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output-id", default="", help="the export lands under halo-runs:/warmstart/<output-id>/")
    parser.add_argument("--teacher-export", default=TEACHER_EXPORT, help="the teacher export mixed in")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8, help="worker processes playing episodes")
    parser.add_argument("--limit", type=int, default=0, help="a stratified sample of this many slices (0: all)")
    parser.add_argument("--lesion-free-fraction", type=float, default=0.22)
    parser.add_argument("--min-outcome", type=float, default=0.5)
    parser.add_argument("--negative-min-outcome", type=float, default=1.0)
    parser.add_argument("--flavor", default="cpu-upgrade")
    parser.add_argument("--timeout", default="2h", help="HF Jobs timeout (e.g. 90m, 3h)")
    parser.add_argument("--dry-run", action="store_true", help="print the job spec and commands, submit nothing")
    args = parser.parse_args()
    if args.in_job:
        run_job()
    elif not args.output_id:
        parser.error("--output-id is required")
    else:
        submit(args)


if __name__ == "__main__":
    main()

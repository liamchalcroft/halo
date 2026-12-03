"""The causal-credit probe (medimg.eval.causal_probe) on one Hugging Face Jobs GPU, several eval runs in one job: each
run's config and predictions, its eval set and the model come from the Modal volumes, and each run's Delta_t record
and server log land at /runs/probes/causal-delta/<run_id>.json and .vllm.log on halo-runs. Standard library only.

    python3 -m medimg.eval.hf_causal_probe --probe c3-off40-tools /runs/<run>/merged \
        --probe c3-evi40-tools /runs/<run>/merged --episodes 32 --flavor h200 --timeout 45m [--dry-run]
"""

import argparse
import logging

from medimg import hf_jobs
from medimg.eval import eval_run

logger = logging.getLogger(__name__)


def submit(args: argparse.Namespace) -> None:
    """Refuses a repeated run id, and outside a dry run an eval run or volume model no Modal volume holds."""
    probes = [{"run_id": run_id, "model": model} for run_id, model in args.probe]
    if len({probe["run_id"] for probe in probes}) != len(probes):
        raise SystemExit("every --probe needs its own run id")
    if args.episodes < 1:
        raise SystemExit(f"--episodes must be positive, got {args.episodes}")
    wanted = [f"{eval_run.OUT_ROOT}/{probe['run_id']}/config.json" for probe in probes]
    wanted += [probe["model"] for probe in probes if hf_jobs.on_volume(probe["model"])]
    missing = [path for path in wanted if not hf_jobs.volume_exists(path)]
    if missing and not args.dry_run:
        raise SystemExit(f"no Modal volume holds {', '.join(missing)}")
    if missing:
        logger.warning("not on the volumes yet, so a real submit would refuse: %s", ", ".join(missing))
    hf_jobs.submit(
        name=f"causal-probe-{'+'.join(probe['run_id'] for probe in probes)}"[:80],
        module="medimg.eval.causal_probe",
        spec={"probes": probes, "episodes": args.episodes, "commit": hf_jobs.checkout_commit()},
        flavor=args.flavor,
        timeout=args.timeout,
        dry_run=args.dry_run,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--probe",
        nargs=2,
        action="append",
        required=True,
        metavar=("RUN_ID", "MODEL"),
        help="an eval run under /runs/eval and the model that played it (repeatable)",
    )
    parser.add_argument("--episodes", type=int, default=32, help="episodes scored per run")
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", default="45m", help="HF Jobs timeout (e.g. 45m, 1h)")
    parser.add_argument("--dry-run", action="store_true", help="print the job spec and commands, submit nothing")
    submit(parser.parse_args())


if __name__ == "__main__":
    main()

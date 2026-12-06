"""The per-token causal-credit probe (medimg.eval.span_probe) on one Hugging Face Jobs GPU, several eval runs in one
job, each with a JSON list of the [image, seed] episodes to score; each run's record and server log land at
/runs/probes/span-delta/<run_id>.json and .vllm.log on halo-runs. Standard library only.

    python3 -m medimg.eval.hf_span_probe --probe c4-c1-tools /runs/<run>/merged keys.json --flavor h200 [--dry-run]
"""

import argparse
import json
import logging
import pathlib

from medimg import hf_jobs
from medimg.eval import eval_run

logger = logging.getLogger(__name__)


def submit(args: argparse.Namespace) -> None:
    """Refuses a repeated run id or an empty key list, and outside a dry run an eval run or volume model no Modal
    volume holds."""
    probes = [
        {"run_id": run_id, "model": model, "keys": json.loads(pathlib.Path(keys).read_text())}
        for run_id, model, keys in args.probe
    ]
    if len({probe["run_id"] for probe in probes}) != len(probes):
        raise SystemExit("every --probe needs its own run id")
    if any(not probe["keys"] for probe in probes):
        raise SystemExit("every --probe needs at least one [image, seed] key")
    wanted = [f"{eval_run.OUT_ROOT}/{probe['run_id']}/config.json" for probe in probes]
    wanted += [probe["model"] for probe in probes if hf_jobs.on_volume(probe["model"])]
    missing = [path for path in wanted if not hf_jobs.volume_exists(path)]
    if missing and not args.dry_run:
        raise SystemExit(f"no Modal volume holds {', '.join(missing)}")
    if missing:
        logger.warning("not on the volumes yet, so a real submit would refuse: %s", ", ".join(missing))
    hf_jobs.submit(
        name=f"span-probe-{'+'.join(probe['run_id'] for probe in probes)}"[:80],
        module="medimg.eval.span_probe",
        spec={"probes": probes, "commit": hf_jobs.checkout_commit()},
        flavor=args.flavor,
        timeout=args.timeout,
        dry_run=args.dry_run,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--probe",
        nargs=3,
        action="append",
        required=True,
        metavar=("RUN_ID", "MODEL", "KEYS_JSON"),
        help="an eval run under /runs/eval, the model that played it and a JSON list of [image, seed] (repeatable)",
    )
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", default="60m", help="HF Jobs timeout (e.g. 45m, 1h)")
    parser.add_argument("--dry-run", action="store_true", help="print the job spec and commands, submit nothing")
    submit(parser.parse_args())


if __name__ == "__main__":
    main()

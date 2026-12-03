"""The localiser eval (medimg.eval.eval_run) on one Hugging Face Jobs GPU, several runs in one job. The job's root
process holds the Modal token, fetches inputs under /runs or /data from the Modal volumes (hub ids are left to the eval,
which reads public repos without a token), and uploads each run's outputs back to halo-runs. Each eval runs as an
unprivileged user under an environment without credentials, so neither it nor its tool cells can read the root
process's environment or files.

    python3 -m medimg.eval.hf_eval --eval-set /runs/eval-sets/brain_v3b-dev-300 \
        --run base-tools Qwen/Qwen3.5-4B tools --run base-direct Qwen/Qwen3.5-4B no_tools \
        --run sft-tools /runs/sft/<run>/merged tools [--dry-run]
"""

import argparse
import concurrent.futures
import json
import logging
import os
import pathlib
import subprocess
import sys

from medimg import credentials, hf_jobs
from medimg.eval import contract, eval_run

logger = logging.getLogger(__name__)

EVAL_USER = "halo-eval"
EVAL_UID = 2000
EVAL_HOME = f"/home/{EVAL_USER}"
MODES = {"tools": [], "no_tools": ["--no-tools"]}


def _on_volume(reference: str) -> bool:
    return reference.startswith(tuple(f"{root}/" for root in hf_jobs.VOLUMES))


def _eval_argv(spec: dict, run: dict) -> list[str]:
    return [
        sys.executable,
        "-m",
        "medimg.eval.eval_run",
        "--model",
        run["model"],
        "--eval-set",
        spec["eval_set"],
        "--run-id",
        run["run_id"],
        "--out-root",
        eval_run.OUT_ROOT,
        *MODES[run["mode"]],
        *spec["args"],
    ]


def run_job() -> None:
    spec = hf_jobs.start_job("medimg.eval.eval_run")
    out_root = pathlib.Path(eval_run.OUT_ROOT)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        vllm_env = pool.submit(hf_jobs.install_vllm_env)
        for reference in sorted({spec["eval_set"], *(run["model"] for run in spec["runs"])}):
            if _on_volume(reference):
                logger.info("fetching %s", reference)
                hf_jobs.fetch(reference)
        if spec["final"]:
            for run in spec["runs"]:
                seal = eval_run.seal_path(out_root, run["model"])
                if hf_jobs.volume_exists(str(seal)):
                    hf_jobs.fetch(str(seal))
        vllm_env.result()
    subprocess.run(
        ["useradd", "--uid", str(EVAL_UID), "--create-home", "--home-dir", EVAL_HOME, EVAL_USER], check=True
    )
    for directory in (pathlib.Path(os.environ["HF_HOME"]).parent, out_root):
        directory.mkdir(parents=True, exist_ok=True)
        subprocess.run(["chown", "-R", f"{EVAL_UID}:{EVAL_UID}", str(directory)], check=True)
    env = {
        **credentials.without_credentials(os.environ),
        "HOME": EVAL_HOME,
        "USER": EVAL_USER,
        "HALO_EVAL_COMMIT": spec["commit"],
    }
    env.pop(hf_jobs.SPEC_ENV)
    logger.info("this process holds %s; the eval gets none of them", ", ".join(credentials.held(os.environ)))
    codes = {}
    for run in spec["runs"]:
        argv = _eval_argv(spec, run)
        logger.info("as %s: %s", EVAL_USER, " ".join(argv))
        setpriv = ["setpriv", f"--reuid={EVAL_UID}", f"--regid={EVAL_UID}", "--clear-groups", "--"]
        codes[run["run_id"]] = subprocess.run([*setpriv, *argv], env=env, cwd="/workspace").returncode
        if (out_root / run["run_id"]).exists():
            hf_jobs.upload(str(out_root / run["run_id"]))
        seal = eval_run.seal_path(out_root, run["model"])
        if spec["final"] and seal.exists():
            hf_jobs.upload(str(seal))
    logger.info("exit codes: %s", json.dumps(codes))
    if any(codes.values()):
        sys.exit(1)


def _commit() -> str:
    """The commit the shipped tree is: ``HALO_EVAL_COMMIT`` when it was exported from one, else HEAD (``+dirty`` when
    tracked files differ from it)."""
    if os.environ.get("HALO_EVAL_COMMIT"):
        return os.environ["HALO_EVAL_COMMIT"]
    git = ["git", "-C", str(hf_jobs.HALO)]
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run([*git, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True)
    return head + ("+dirty" if dirty.stdout.strip() else "")


def submit(args: argparse.Namespace) -> None:
    runs = [{"run_id": run_id, "model": model, "mode": mode} for run_id, model, mode in args.run]
    if len({run["run_id"] for run in runs}) != len(runs):
        raise SystemExit("every --run needs its own run id")
    unknown = sorted({run["mode"] for run in runs} - set(MODES))
    if unknown:
        raise SystemExit(f"unknown mode {unknown}: one of {sorted(MODES)}")
    if (args.limit or args.seeds) and not args.exploratory:
        raise SystemExit("--limit and --seeds leave the contract: pass --exploratory to label the runs so")
    terms = contract.load()
    if not args.exploratory:
        for mode in sorted({run["mode"] for run in runs}):
            settings = {
                **{k: terms["sampling"][k] for k in ("temperature", "top_p", "top_k")},
                "seeds": list(terms["sampling"]["seeds"]),
                "mode": mode,
                "max_turns": terms["modes"][mode]["max_turns"],
                "limit": 0,
            }
            contract.require_frozen(terms, contract.deviations(terms, settings), exploratory=False)
    for reference in {args.eval_set, *(run["model"] for run in runs)}:
        if _on_volume(reference) and not hf_jobs.volume_exists(reference):
            raise SystemExit(f"no Modal volume holds {reference}")
    for run in runs:
        if hf_jobs.volume_exists(f"{eval_run.OUT_ROOT}/{run['run_id']}"):
            raise SystemExit(f"halo-runs:/eval/{run['run_id']} exists: pick another run id")
        if args.final and hf_jobs.volume_exists(
            str(eval_run.seal_path(pathlib.Path(eval_run.OUT_ROOT), run["model"]))
        ):
            raise SystemExit(f"{run['model']} already had its final test run")
    passed = [f"--concurrency={args.concurrency}", f"--sandbox={args.sandbox}"]
    passed += ["--final"] * args.final + ["--exploratory"] * args.exploratory
    passed += [f"--limit={args.limit}"] * bool(args.limit) + [f"--seeds={args.seeds}"] * bool(args.seeds)
    spec = {"runs": runs, "eval_set": args.eval_set, "args": passed, "final": args.final, "commit": _commit()}
    hf_jobs.submit(
        name=f"eval-{'+'.join(run['run_id'] for run in runs)}"[:80],
        module="medimg.eval.hf_eval",
        spec=spec,
        flavor=args.flavor,
        timeout=args.timeout,
        dry_run=args.dry_run,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--in-job", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--run",
        nargs=3,
        action="append",
        metavar=("RUN_ID", "MODEL", "MODE"),
        help="one eval: its run id, a Hub id or a /runs checkpoint, and tools or no_tools (repeatable)",
    )
    parser.add_argument("--eval-set", help="an eval-set directory under /runs or /data, or a public Hub dataset id")
    parser.add_argument("--concurrency", type=int, default=eval_run.CONCURRENCY, help="concurrent episodes per seed")
    parser.add_argument("--sandbox", choices=eval_run.SANDBOXES, default="local")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--exploratory", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="exploratory only")
    parser.add_argument("--seeds", default="", help="exploratory only")
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", default="3h", help="HF Jobs timeout (e.g. 90m, 3h)")
    parser.add_argument("--dry-run", action="store_true", help="print the job spec and commands, submit nothing")
    args = parser.parse_args()
    if args.in_job:
        run_job()
    elif not (args.run and args.eval_set):
        parser.error("--run and --eval-set are required")
    else:
        submit(args)


if __name__ == "__main__":
    main()

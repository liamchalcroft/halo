"""The localiser eval (medimg.eval.eval_run) on one Hugging Face Jobs GPU, several runs in one job. The job's root
process holds the Modal token: it fetches inputs under /runs or /data from the Modal volumes (hub ids are left to the
eval, which reads public repos without a token), closes the host to every uid but root, claims a final run's seal, and
uploads what each run wrote. Each eval runs under an environment without credentials, its tool cells as unprivileged
uids that can read neither root's processes nor the inputs, outputs or caches.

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
import shutil
import stat
import subprocess
import sys
from collections.abc import Callable

from medimg import credentials, hf_jobs
from medimg.env.host_lockdown import lock_host_for_cells
from medimg.eval import contract, eval_run, prompt_variants

logger = logging.getLogger(__name__)

MODES = {"tools": [], "no_tools": ["--no-tools"]}
# Where an eval writes; only the regular files under it reach eval_run.OUT_ROOT and the volume.
STAGING = "/runs/eval-staging"


def _eval_argv(spec: dict, run: dict, seal: pathlib.Path | None) -> list[str]:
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
        STAGING,
        *MODES[run["mode"]],
        *spec["args"],
        *([f"--seal-claimed={seal}"] if seal else []),
    ]


def publish(staging: pathlib.Path, dest: pathlib.Path) -> list[str]:
    """Copy the regular files under ``staging`` to the same places under ``dest``, opening each without following a
    link, so nothing an eval leaves there (a symlink, a device, a fifo) makes this process read or upload another file.
    Returns what it skipped."""
    skipped = []
    dest.mkdir(parents=True, exist_ok=True)
    for top, dirs, files in os.walk(staging):
        for name in [*dirs, *files]:
            source = pathlib.Path(top, name)
            relative = source.relative_to(staging)
            if stat.S_ISDIR(os.lstat(source).st_mode):
                (dest / relative).mkdir(exist_ok=True)
                continue
            try:
                fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except OSError:
                skipped.append(str(relative))
                continue
            with os.fdopen(fd, "rb") as src:
                if not stat.S_ISREG(os.fstat(src.fileno()).st_mode):
                    skipped.append(str(relative))
                    continue
                with open(dest / relative, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    if skipped:
        logger.warning("left out of %s what is not a regular file: %s", dest, ", ".join(skipped))
    return skipped


def play(spec: dict, run: dict, env: dict[str, str], upload: Callable[[str], None]) -> int:
    """One eval: root claims a final run's seal and hands it to ``upload`` before any episode, so the claim is spent
    whatever the eval's outcome; the run's regular files go from staging to eval_run.OUT_ROOT, then to ``upload``.
    Returns the eval's exit code."""
    out_root = pathlib.Path(eval_run.OUT_ROOT)
    seal = eval_run.seal(out_root, run["model"], run["run_id"]) if spec["final"] else None
    if seal:
        upload(str(seal))
    argv = _eval_argv(spec, run, seal)
    logger.info("eval: %s", " ".join(argv))
    code = subprocess.run(argv, env=env, cwd="/workspace").returncode
    staged = pathlib.Path(STAGING, run["run_id"])
    if staged.is_dir() and not staged.is_symlink():
        publish(staged, out_root / run["run_id"])
        upload(str(out_root / run["run_id"]))
    return code


def run_job() -> None:
    spec = hf_jobs.start_job("medimg.eval.eval_run")
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        vllm_env = pool.submit(hf_jobs.install_vllm_env)
        for reference in sorted({spec["eval_set"], *(run["model"] for run in spec["runs"])}):
            if hf_jobs.on_volume(reference):
                logger.info("fetching %s", reference)
                hf_jobs.fetch(reference)
        if spec["final"]:
            for run in spec["runs"]:
                seal = eval_run.seal_path(pathlib.Path(eval_run.OUT_ROOT), run["model"])
                if hf_jobs.volume_exists(str(seal)):
                    hf_jobs.fetch(str(seal))
        vllm_env.result()
    lock_host_for_cells()
    env = {**credentials.without_credentials(os.environ), "HALO_EVAL_COMMIT": spec["commit"]}
    env.pop(hf_jobs.SPEC_ENV)
    logger.info("this process holds %s; the eval gets none of them", ", ".join(credentials.held(os.environ)))
    codes = {run["run_id"]: play(spec, run, env, hf_jobs.upload) for run in spec["runs"]}
    logger.info("exit codes: %s", json.dumps(codes))
    if any(codes.values()):
        sys.exit(1)


def build_spec(args: argparse.Namespace) -> dict:
    """The runs' spec from :func:`add_eval_arguments`' options; refuses a run off the frozen contract (unless
    exploratory), a run id the volume already holds, and a final run of a model that already had one."""
    if not (args.run and args.eval_set):
        raise SystemExit("--run and --eval-set are required")
    runs = [{"run_id": run_id, "model": model, "mode": mode} for run_id, model, mode in args.run]
    if len({run["run_id"] for run in runs}) != len(runs):
        raise SystemExit("every --run needs its own run id")
    if args.final and len({run["model"] for run in runs}) != len(runs):
        raise SystemExit("a model gets one final test run: name each model in one --run")
    unknown = sorted({run["mode"] for run in runs} - set(MODES))
    if unknown:
        raise SystemExit(f"unknown mode {unknown}: one of {sorted(MODES)}")
    sampler = {"temperature": args.temperature, "top-p": args.top_p, "top-k": args.top_k}
    off_contract = args.limit or args.seeds or any(v is not None for v in sampler.values())
    off_contract = off_contract or args.tool_observations != "real"
    off_contract = off_contract or args.native_template or args.box_convention != "pixel_xy" or args.scope_instruction
    if off_contract and not args.exploratory:
        raise SystemExit(
            "--limit, --seeds, --temperature, --top-p, --top-k, --tool-observations, --native-template, "
            "--box-convention and --scope-instruction leave the contract: pass --exploratory to label the runs so"
        )
    if args.tool_observations != "real" and any(run["mode"] == "no_tools" for run in runs):
        raise SystemExit(
            f"--tool-observations {args.tool_observations} replaces tool outputs: run every --run in tools"
        )
    if (args.native_template or args.box_convention != "pixel_xy") and any(run["mode"] == "tools" for run in runs):
        raise SystemExit("--native-template and --box-convention serve the no-tools arm: run every --run in no_tools")
    terms = contract.load()
    if not args.exploratory:
        for mode in sorted({run["mode"] for run in runs}):
            settings = {
                "sandbox": args.sandbox,
                **{k: terms["sampling"][k] for k in ("temperature", "top_p", "top_k")},
                "seeds": list(terms["sampling"]["seeds"]),
                "mode": mode,
                "max_turns": terms["modes"][mode]["max_turns"],
                "limit": 0,
            }
            contract.require_frozen(terms, contract.deviations(terms, settings), exploratory=False)
    for reference in {args.eval_set, *(run["model"] for run in runs)}:
        if hf_jobs.on_volume(reference) and not hf_jobs.volume_exists(reference):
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
    passed += [f"--{name}={value}" for name, value in sampler.items() if value is not None]
    passed += [f"--tool-observations={args.tool_observations}"] * (args.tool_observations != "real")
    passed += ["--native-template"] * args.native_template + ["--scope-instruction"] * args.scope_instruction
    passed += [f"--box-convention={args.box_convention}"] * (args.box_convention != "pixel_xy")
    return {
        "runs": runs,
        "eval_set": args.eval_set,
        "args": passed,
        "final": args.final,
        "commit": hf_jobs.checkout_commit(),
    }


def submit(args: argparse.Namespace) -> None:
    spec = build_spec(args)
    hf_jobs.submit(
        name=f"eval-{'+'.join(run['run_id'] for run in spec['runs'])}"[:80],
        module="medimg.eval.hf_eval",
        spec=spec,
        flavor=args.flavor,
        timeout=args.timeout,
        dry_run=args.dry_run,
    )


def add_eval_arguments(parser: argparse.ArgumentParser) -> None:
    """The options every eval launcher takes: the runs, the eval set and the contract's deviations."""
    parser.add_argument(
        "--run",
        nargs=3,
        action="append",
        metavar=("RUN_ID", "MODEL", "MODE"),
        help="one eval: its run id, a Hub id or a /runs checkpoint, and tools or no_tools (repeatable)",
    )
    parser.add_argument("--eval-set", help="an eval-set directory under /runs or /data, or a public Hub dataset id")
    parser.add_argument("--concurrency", type=int, default=eval_run.CONCURRENCY, help="concurrent episodes per seed")
    parser.add_argument("--sandbox", choices=eval_run.SANDBOXES, default="confined")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--exploratory", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="exploratory only")
    parser.add_argument("--seeds", default="", help="exploratory only")
    parser.add_argument("--temperature", type=float, help="exploratory only (default: the contract's)")
    parser.add_argument("--top-p", type=float, help="exploratory only (default: the contract's)")
    parser.add_argument("--top-k", type=int, help="exploratory only (default: the contract's)")
    parser.add_argument(
        "--tool-observations", choices=eval_run.TOOL_OBSERVATIONS, default="real", help="exploratory unless real"
    )
    parser.add_argument("--native-template", action="store_true", help="exploratory, no_tools runs only")
    parser.add_argument(
        "--box-convention",
        choices=prompt_variants.BOX_CONVENTIONS,
        default="pixel_xy",
        help="exploratory unless pixel_xy",
    )
    parser.add_argument("--scope-instruction", action="store_true", help="exploratory")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--in-job", action="store_true", help=argparse.SUPPRESS)
    add_eval_arguments(parser)
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", default="3h", help="HF Jobs timeout (e.g. 90m, 3h)")
    parser.add_argument("--dry-run", action="store_true", help="print the job spec and commands, submit nothing")
    args = parser.parse_args()
    if args.in_job:
        run_job()
    else:
        submit(args)


if __name__ == "__main__":
    main()

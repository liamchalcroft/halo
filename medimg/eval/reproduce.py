"""One command that scores a model on the localiser's held-out sets under the frozen contract (medimg/eval/contract.toml)
on one GPU with no credential: the model and eval set come from the Hub without a token, vLLM serves locally, tool cells
run confined, and medimg.eval.eval_run's metrics (and medimg.eval.paired's difference from an earlier run) land in
--out. Run it as root in the Halo image, from the checkout at /workspace:

    python3 -m medimg.eval.reproduce --model <hub id[@revision] or dir> --split test|nova --out <dir> \\
        [--no-tools [--native-template]] [--seeds 0,1,2] [--limit N] [--paired-with <an earlier run's --out>]
"""

import argparse
import json
import logging
import os
import pathlib
import subprocess
import sys

from medimg.env.host_lockdown import lock_host_for_cells
from medimg.eval import contract, eval_set, paired

logger = logging.getLogger(__name__)

# The brain_v3b test split's eval set (312 held-out patients, 1171 slices), pinned to the revision every reported test
# number used.
TEST_SET = "liamchalcroft/brainloc-brain-v3b-test@3f26396660c46bd0c0f5fb67a2c8dac959e46ebf"
NOVA_SET_DIR = "nova-eval-set"


def run_id(split: str, no_tools: bool) -> str:
    return f"{split}-{'no_tools' if no_tools else 'tools'}"


def eval_argv(args: argparse.Namespace, eval_set_ref: str) -> list[str]:
    """medimg.eval.eval_run's command for ``args``: the test split as the model's --final run, NOVA as an external set,
    and any seed list or subset off the contract labelled exploratory; refuses a test run off the contract."""
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    off_contract = seeds != contract.load()["sampling"]["seeds"] or bool(args.limit) or args.native_template
    if args.split == "test" and off_contract:
        raise SystemExit(
            "the test split runs whole, on the contract's seeds and serving: pass --limit, --seeds or "
            "--native-template with --split nova"
        )
    argv = [
        sys.executable,
        "-m",
        "medimg.eval.eval_run",
        "--model",
        args.model,
        "--eval-set",
        eval_set_ref,
        "--run-id",
        run_id(args.split, args.no_tools),
        "--out-root",
        str(args.out),
    ]
    argv += ["--no-tools"] * args.no_tools + ["--native-template"] * args.native_template
    argv += ["--final"] * (args.split == "test")
    if off_contract:
        argv += ["--exploratory", f"--seeds={','.join(map(str, seeds))}", f"--limit={args.limit}"]
    return argv


def _commit() -> str:
    found = subprocess.run(["git", "rev-parse", "HEAD"], cwd=contract.REPO, capture_output=True, text=True)
    return found.stdout.strip() if found.returncode == 0 else os.environ.get("HALO_EVAL_COMMIT", "unknown")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[reproduce] %(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, help="a public Hub model id (repo[@revision]) or a local directory")
    parser.add_argument("--split", choices=("test", "nova"), required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True, help="a directory only root may read (under /tmp)")
    parser.add_argument("--no-tools", action="store_true", help="one turn, no tool schema: the direct-grounding arm")
    parser.add_argument("--seeds", default=",".join(map(str, contract.load()["sampling"]["seeds"])))
    parser.add_argument("--limit", type=int, default=0, help="a seeded subset of NOVA's slices (exploratory)")
    parser.add_argument(
        "--native-template",
        action="store_true",
        help="with --no-tools: a model outside the Qwen3.5 family on its own chat template (exploratory)",
    )
    parser.add_argument("--eval-set", help="the test eval set's Hub id or a local copy (default: the published one)")
    parser.add_argument("--paired-with", type=pathlib.Path, help="an earlier run's --out on the same split and mode")
    args = parser.parse_args()
    if pathlib.Path("/workspace") != contract.REPO:
        raise SystemExit(f"the checkout is at {contract.REPO}: the contract's server command reads it at /workspace")
    if os.geteuid() != 0:
        raise SystemExit("run as root: tool cells run as unprivileged uids that root launches and locks out")
    lock_host_for_cells()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.split == "nova":
        nova = args.out / NOVA_SET_DIR
        if not nova.is_dir():
            eval_set.build_nova_hub(nova)
        reference = str(nova)
    else:
        reference = args.eval_set or TEST_SET
    argv = eval_argv(args, reference)
    logger.info("eval: %s", " ".join(argv))
    code = subprocess.run(argv, env={**os.environ, "HALO_EVAL_COMMIT": _commit()}, cwd=contract.REPO).returncode
    run = args.out / run_id(args.split, args.no_tools)
    if code == 0 and args.paired_with:
        (predictions,) = run.glob("*.predictions.jsonl")
        result = paired.compare(args.paired_with / run.name / predictions.name, predictions)
        (run / "paired.json").write_text(json.dumps(result, indent=1) + "\n")
        m = result["metrics"]["map30"]
        logger.info(
            "mAP30 this run - %s: %+.4f [%+.4f, %+.4f]", args.paired_with, m["difference"], m["low"], m["high"]
        )
    logger.info("metrics: %s", ", ".join(map(str, sorted(run.glob("*.metrics.json")))))
    sys.exit(code)


if __name__ == "__main__":
    main()

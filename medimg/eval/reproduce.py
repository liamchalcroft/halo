"""One command that scores a model on the localiser's held-out sets under the frozen contract (medimg/eval/contract.toml)
on one GPU with no credential: the model and eval set come from the Hub without a token, tool cells run confined, and
medimg.eval.eval_run's metrics (and medimg.eval.paired's difference from an earlier run) land in --out. Run it as root
in the Halo image, from the checkout at /workspace:

    python3 -m medimg.eval.reproduce --model <hub id[@revision] or dir> --split test|nova|fresh --out <dir> \\
        [--no-tools [--native-template]] [--seeds 0,1,2] [--limit N] [--paired-with <an earlier run's --out>] \\
        [--vllm-url http://host:8000]

vLLM runs inside this process's image unless --vllm-url (or $VLLM_SERVER_URL) names a server already started from the
public vLLM image with the line ``--print-server-command --model <same model>`` prints; with $VLLM_API_KEY set, the
line passes it to the server by name and the eval sends it. On the test split any seed list is a rerun of the contract
run (seeds recorded); every other term of the contract holds. ``fresh`` scores the external set medimg.data.fresh_items
wrote (--eval-set), as NOVA is scored.
"""

import argparse
import json
import logging
import os
import pathlib
import subprocess
import sys

from medimg import credentials, vllm_server
from medimg.env.host_lockdown import lock_host_for_cells
from medimg.eval import contract, eval_run, eval_set, paired

logger = logging.getLogger(__name__)

# The brain_v3b test split's eval set without the 27 patients also in training under a second MSD case id (285 patients,
# 1063 slices). The sealed runs scored the earlier revision with them (312 patients, 1171 slices, @3f263966); their
# reported test numbers are rescored on this one.
TEST_SET = "liamchalcroft/brainloc-brain-v3b-test@35808ef94fba8a13ef46bb1d5288c67bf6da8963"
NOVA_SET_DIR = "nova-eval-set"
API_KEY = "VLLM_API_KEY"


def run_id(split: str, no_tools: bool, seeds: list[int] | None = None) -> str:
    """The run's directory under --out; a test rerun on other seeds than the contract's names them, so one --out
    holds a judge's seed-by-seed runs side by side."""
    name = f"{split}-{'no_tools' if no_tools else 'tools'}"
    return name if seeds is None else f"{name}-seeds{'_'.join(map(str, seeds))}"


def api_key_path(out: pathlib.Path) -> pathlib.Path:
    """Where the server's API key waits, root-only, for eval_run, which starts with no credential in its environment."""
    return pathlib.Path(out) / credentials.API_KEY_FILE


def _seeds(args: argparse.Namespace) -> list[int]:
    return [int(s) for s in args.seeds.split(",") if s.strip()]


def _rerun_seeds(args: argparse.Namespace) -> list[int] | None:
    seeds = _seeds(args)
    return seeds if args.split == "test" and seeds != contract.load()["sampling"]["seeds"] else None


def eval_argv(args: argparse.Namespace, eval_set_ref: str) -> list[str]:
    """medimg.eval.eval_run's command for ``args``: the test split as the model's --final run (on any seeds, recorded),
    NOVA or a fresh set as an external set with any seed list or subset off the contract labelled exploratory; refuses
    a test run that is otherwise off the contract."""
    seeds = _seeds(args)
    if args.split == "test" and (args.limit or args.native_template):
        raise SystemExit(
            "the test split runs whole, on the contract's serving: pass --limit or --native-template with --split nova"
        )
    off_contract = args.split != "test" and (
        seeds != contract.load()["sampling"]["seeds"] or bool(args.limit) or args.native_template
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
        run_id(args.split, args.no_tools, _rerun_seeds(args)),
        "--out-root",
        str(args.out),
    ]
    argv += ["--no-tools"] * args.no_tools + ["--native-template"] * args.native_template
    argv += ["--final"] * (args.split == "test")
    argv += [f"--seeds={','.join(map(str, seeds))}"] * (_rerun_seeds(args) is not None)
    argv += [f"--server-url={args.vllm_url}"] * bool(args.vllm_url)
    argv += [f"--server-api-key-file={api_key_path(args.out)}"] * bool(args.vllm_url and os.environ.get(API_KEY))
    if off_contract:
        argv += ["--exploratory", f"--seeds={','.join(map(str, seeds))}", f"--limit={args.limit}"]
    return argv


def server_line(model: str) -> str:
    """The contract's vLLM server for ``model`` (served as eval_run's ``student``), started from the public vLLM image
    with this checkout mounted for the chat template; run it from the checkout's root."""
    return vllm_server.docker_serve_line(
        model, eval_run.SERVED_NAME, contract.load()["budgets"]["max_model_len"], api_key=bool(os.environ.get(API_KEY))
    )


def _commit() -> str:
    found = subprocess.run(["git", "rev-parse", "HEAD"], cwd=contract.REPO, capture_output=True, text=True)
    return found.stdout.strip() if found.returncode == 0 else os.environ.get("HALO_EVAL_COMMIT", "unknown")


def run_eval(args: argparse.Namespace, argv: list[str]) -> int:
    """eval_run's exit code for ``argv``; the API key, when the run has one, waits in its root-only file only while
    eval_run runs and is deleted whatever happens."""
    key = api_key_path(args.out)
    try:
        if args.vllm_url and os.environ.get(API_KEY):
            with os.fdopen(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
                f.write(os.environ[API_KEY])
        return subprocess.run(argv, env={**os.environ, "HALO_EVAL_COMMIT": _commit()}, cwd=contract.REPO).returncode
    finally:
        key.unlink(missing_ok=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[reproduce] %(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, help="a public Hub model id (repo[@revision]) or a local directory")
    parser.add_argument("--split", choices=("test", "nova", "fresh"))
    parser.add_argument("--out", type=pathlib.Path, help="a directory only root may read (under /tmp)")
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
    parser.add_argument(
        "--vllm-url",
        default=os.environ.get("VLLM_SERVER_URL") or None,
        help="a vLLM server already serving --model from the --print-server-command line (default: $VLLM_SERVER_URL; "
        "unset: vLLM runs in this image)",
    )
    parser.add_argument(
        "--print-server-command",
        action="store_true",
        help="print the docker line that serves --model as the contract's vLLM server on port 8000, and exit",
    )
    args = parser.parse_args()
    if args.print_server_command:
        sys.stdout.write(server_line(args.model) + "\n")
        return
    if args.split is None or args.out is None:
        parser.error("--split and --out are required")
    if args.split == "fresh" and not args.eval_set:
        parser.error("--split fresh scores the set medimg.data.fresh_items wrote: pass its directory as --eval-set")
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
    code = run_eval(args, argv)
    run = args.out / run_id(args.split, args.no_tools, _rerun_seeds(args))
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

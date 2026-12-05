"""The capability screen (medimg.eval.capability_screen) on Modal, one GPU container per model: halo-runs mounted
read-only, the benchmarks and a Hub model downloaded without a token to the container's own disk, nothing written to
any volume. The launcher writes each run's records, summary and server log under --out and compares every model with
the first (the paired differences are each later model less the first):
    modal run medimg/eval/modal_capability_screen.py \\
        --model base=Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --model ft=/runs/<run>/merged \\
        --out <local dir> [--limit 5] [--gpu H200]
"""

import argparse
import json
import logging
import pathlib

import modal

from medimg.env.host_lockdown import MOUNTS_ROOT
from medimg.eval import capability_screen
from medimg.rl.modal_grpo import base_image, mount_checkout, runs

logger = logging.getLogger(__name__)

LM_EVAL = "lm-eval[ifeval]==0.4.13"
# lm-eval's IFEval checkers, installed without moving any package the image already holds, and the NLTK sentence
# tokenizer they load at import.
image = mount_checkout(
    base_image.run_commands(
        "python -m pip list --format=freeze > /tmp/image-packages.txt",
        f"PIP_BREAK_SYSTEM_PACKAGES=1 python -m pip install --constraint /tmp/image-packages.txt '{LM_EVAL}'",
        "python -c \"import nltk; nltk.download('punkt_tab')\"",
    )
)
app = modal.App("halo-capability-screen")
OUT = "/tmp/capability-screen"

with image.imports():
    import os

    from medimg.env.host_lockdown import expose_mount


@app.function(
    image=image, volumes={f"{MOUNTS_ROOT}/runs": runs.read_only()}, timeout=3 * 3600, single_use_containers=True
)
def screen(model: str, run_id: str, limit: int, seed: int) -> dict:
    """One model's screen on this container; returns its records, summary and server log."""
    logging.basicConfig(level=logging.INFO, format="[screen] %(asctime)s %(message)s", force=True)
    expose_mount(f"{MOUNTS_ROOT}/runs", "/runs")
    pathlib.Path(os.environ["HF_HOME"]).mkdir(parents=True, exist_ok=True)
    records, summary = capability_screen.run(model, run_id, pathlib.Path(OUT), limit, seed)
    return {"records": records, "summary": summary, "vllm_log": pathlib.Path(OUT, f"{run_id}.vllm.log").read_text()}


@app.local_entrypoint()
def main(*arglist: str) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="NAME=MODEL",
        help="a run name and a public Hub model id (repo[@revision]) or a /runs directory; the first is the reference",
    )
    parser.add_argument("--out", type=pathlib.Path, required=True, help="a local directory for the results")
    parser.add_argument("--limit", type=int, default=0, help="the first N items of each benchmark (a smoke run)")
    parser.add_argument("--seed", type=int, default=capability_screen.SEED, help="the item sample's seed")
    parser.add_argument("--gpu", default="H200")
    args = parser.parse_args(arglist)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    models = dict(spec.split("=", 1) for spec in args.model)
    if len(models) != len(args.model):
        parser.error("every --model needs its own name")
    taken = [path for name in models for path in args.out.glob(f"{name}.*")]
    if taken:
        parser.error(f"{args.out} already holds {', '.join(map(str, taken))}: pick another --out or other names")
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(model, name, args.limit, args.seed) for name, model in models.items()]
    results = dict(zip(models, screen.with_options(gpu=args.gpu).starmap(jobs), strict=True))
    for name, result in results.items():
        with (args.out / f"{name}.jsonl").open("w") as f:
            f.writelines(json.dumps(record) + "\n" for record in result["records"])
        (args.out / f"{name}.summary.json").write_text(json.dumps(result["summary"], indent=1) + "\n")
        (args.out / f"{name}.vllm.log").write_text(result["vllm_log"])
        logger.info("%s: valid %s, %ss", name, result["summary"]["valid"], result["summary"]["wall_s"])
    reference, *others = models
    comparisons = {}
    for name in others:
        comparison = capability_screen.compare(results[reference]["records"], results[name]["records"])
        comparisons[f"{name}-{reference}"] = comparison
        summaries = (results[reference]["summary"]["metrics"], results[name]["summary"]["metrics"])
        logger.info("\n%s", capability_screen.format_table((reference, name), summaries, comparison))
    (args.out / "comparison.json").write_text(json.dumps(comparisons, indent=1) + "\n")
    if not all(result["summary"]["valid"] for result in results.values()):
        raise SystemExit("a run had request errors: its errored items count as wrong (see the records' error field)")

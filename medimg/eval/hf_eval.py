"""The brain localiser's eval (medimg.eval.eval_run, as run_eval.py runs it on Modal) on one Hugging Face Jobs GPU
through medimg.hf_jobs: the model (a Hub id or a /runs checkpoint), the split manifests and their images come from the
Modal volumes, tool cells run in Modal Sandboxes, and /runs/eval/<run-id>/ goes back to halo-runs at the same path.
The default l4x1 (24 GB, 8 vCPUs) is the cheapest flavor that holds the 4B model at a 16384-token context beside the
seed processes; a10g-small has the same GPU memory but 4 vCPUs and 15 GB of RAM.
    python3 -m medimg.eval.hf_eval --model /runs/sft/<run>/merged --split nova --run-id <id> --dry-run
"""

import argparse
import concurrent.futures
import json
import logging

from medimg import hf_jobs
from medimg.eval import eval_run

logger = logging.getLogger(__name__)


def run_job() -> None:
    run = eval_run.EvalRun.from_spec(hf_jobs.start_job("vllm.entrypoints"))
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        vllm_env = pool.submit(hf_jobs.install_vllm_env)
        if run.model.startswith("/runs/"):
            hf_jobs.fetch(run.model)
        for split in run.splits:
            hf_jobs.fetch(eval_run.MANIFESTS[split])
        rows = eval_run.split_rows(run)
        images = (f"{eval_run.DATA_ROOT}/{row['image']}" for split_rows in rows.values() for row in split_rows)
        logger.info("fetched %d image directories", hf_jobs.fetch_image_dirs(images))
        vllm_env.result()
    try:
        summary = eval_run.evaluate(run, rows, commit=lambda: None)
    finally:
        hf_jobs.upload(str(run.out))
    logger.info(json.dumps(summary, indent=1))


def submit(args: argparse.Namespace) -> None:
    run = eval_run.build_run(
        model=args.model,
        run_id=args.run_id,
        split=args.split,
        seeds=args.seeds,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        limit=args.limit,
        max_turns=args.max_turns,
        concurrency=args.concurrency,
        training_config=args.training_config,
        max_model_len=args.max_model_len,
        sample_seed=args.sample_seed,
        sandbox_cells=args.sandbox_cells,
        sandbox_cpu=args.sandbox_cpu,
    )
    if args.flavor.startswith("cpu"):
        raise SystemExit(f"--flavor {args.flavor} has no GPU to serve the model on")
    if not (hf_jobs.HALO / run.training_config).is_file():
        raise SystemExit(f"{run.training_config} is not a file under {hf_jobs.HALO}")
    if run.model.startswith("/runs/") and not hf_jobs.volume_exists(run.model):
        raise SystemExit(f"halo-runs holds no {run.model.removeprefix('/runs')}")
    if hf_jobs.volume_exists(str(run.out)):
        raise SystemExit(f"halo-runs:/eval/{run.run_id} exists: pick another --run-id")
    hf_jobs.submit(
        name=f"eval-{run.run_id}",
        module="medimg.eval.hf_eval",
        spec=run.to_spec(),
        flavor=args.flavor,
        timeout=args.timeout,
        secrets=["HF_TOKEN"],
        dry_run=args.dry_run,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--in-job", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", help="a Hub id or a checkpoint under /runs (halo-runs)")
    parser.add_argument("--run-id", help="outputs land under halo-runs:/eval/<run-id>/")
    parser.add_argument("--split", default="brain_val,nova", help=f"comma list of {sorted(eval_run.MANIFESTS)}")
    parser.add_argument("--limit", type=int, default=0, help="images per split (0: all)")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=32, help="concurrent episodes per seed")
    parser.add_argument("--training-config", default=eval_run.TRAINING_CONFIG)
    parser.add_argument("--max-model-len", type=int, default=eval_run.MAX_MODEL_LEN)
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--sandbox-cells", type=int, default=eval_run.SANDBOX_CELLS, help="cell slots per seed")
    parser.add_argument("--sandbox-cpu", type=float, default=eval_run.SANDBOX_CPU, help="sandbox cores per seed")
    parser.add_argument("--flavor", default="l4x1")
    parser.add_argument("--timeout", default="3h", help="HF Jobs timeout (e.g. 90m, 3h)")
    parser.add_argument("--dry-run", action="store_true", help="print the job spec and commands, submit nothing")
    args = parser.parse_args()
    if args.in_job:
        run_job()
    elif not (args.model and args.run_id):
        parser.error("--model and --run-id are required")
    else:
        submit(args)


if __name__ == "__main__":
    main()

"""Warm-start LoRA SFT of the brain localiser on Hugging Face Jobs: modal_sft.py's run (medimg.warmstart.sft_run) on
one HF GPU through medimg.hf_jobs. The export and its images come from the Modal volumes, and /runs/sft/<run_name>/
(output/checkpoint-N, merged/, logs, result.json) goes back to halo-runs at the same path. Hopper only: the training
image's FlashAttention is built for SM90, so the default flavor is h200.
    python3 -m medimg.warmstart.hf_sft --dataset-id <id> --dry-run
    python3 -m medimg.warmstart.hf_sft --dataset-id <id> --smoke --timeout 1h
"""

import argparse
import concurrent.futures
import json
import logging

from medimg import hf_jobs
from medimg.rl.colocated import TILELANG_INSTALL
from medimg.warmstart import sft_run

logger = logging.getLogger(__name__)


def run_job() -> None:
    spec = hf_jobs.start_job("torchrun")
    dataset = hf_jobs.fetch(str(sft_run.export_path(spec["dataset_id"])))
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        vllm_env = pool.submit(hf_jobs.install_vllm_env) if spec["serve_check"] else None
        rows = [json.loads(line) for line in dataset.read_text().splitlines() if line.strip()]
        fetched = hf_jobs.fetch_image_dirs(image for row in rows for image in sft_run.row_images(row))
        logger.info("fetched %s (%d rows) and %d image directories", dataset, len(rows), fetched)
        if vllm_env is not None:
            vllm_env.result()
    out = sft_run.SFT_RUNS / spec["run_name"]
    try:
        result = sft_run.run_sft(
            spec["run_name"],
            spec["dataset_id"],
            spec["gpus"],
            spec["overrides"],
            spec["wandb"],
            spec["serve_check"],
            commit=lambda: None,
        )
    finally:
        hf_jobs.upload(str(out))
    logger.info(json.dumps({k: v for k, v in result.items() if not k.startswith("render_")}, indent=1))
    if result.get("trainer_returncode") or result.get("merge_returncode"):
        raise SystemExit(1)


def submit(args: argparse.Namespace) -> None:
    run_name = sft_run.resolve_run_name(args.run_name, args.dataset_id, args.smoke)
    gpus = hf_jobs.gpu_count(args.flavor)
    export = str(sft_run.export_path(args.dataset_id))
    if not hf_jobs.volume_exists(export):
        raise SystemExit(f"halo-runs holds no {export.removeprefix('/runs')}: check --dataset-id")
    if hf_jobs.volume_exists(str(sft_run.SFT_RUNS / run_name)):
        raise SystemExit(f"halo-runs:/sft/{run_name} exists: pick another --run-name")
    wandb_key = "" if args.no_wandb else hf_jobs.wandb_key()
    hf_jobs.submit(
        name=run_name,
        module="medimg.warmstart.hf_sft",
        spec={
            "run_name": run_name,
            "dataset_id": args.dataset_id,
            "gpus": gpus,
            "overrides": f"{sft_run.SMOKE_OVERRIDES} {args.overrides}" if args.smoke else args.overrides,
            "wandb": bool(wandb_key),
            "serve_check": not args.no_serve_check,
        },
        flavor=args.flavor,
        timeout=args.timeout,
        secrets=["HF_TOKEN", *(["WANDB_API_KEY"] if wandb_key else [])],
        env={"WANDB_API_KEY": wandb_key} if wandb_key else None,
        setup=[TILELANG_INSTALL],
        dry_run=args.dry_run,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--in-job", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--dataset-id", help="the export under halo-runs:/warmstart/<id>/sft.jsonl")
    parser.add_argument("--smoke", action="store_true", help="20 optimizer steps at accumulation 4")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--flavor", default="h200", help="every GPU of the flavor trains (torchrun)")
    parser.add_argument("--timeout", default="2h", help="HF Jobs timeout (e.g. 90m, 3h)")
    parser.add_argument("--overrides", default="", help="scalar config overrides for sft.py (--key=value ...)")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--no-serve-check", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the job spec and commands, submit nothing")
    args = parser.parse_args()
    if args.in_job:
        run_job()
    elif not args.dataset_id:
        parser.error("--dataset-id is required")
    else:
        if not args.flavor.startswith("h200"):
            parser.error(f"--flavor {args.flavor}: the training image's FlashAttention needs Hopper (h200*)")
        submit(args)


if __name__ == "__main__":
    main()

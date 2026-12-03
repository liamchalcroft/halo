"""Environmental GRPO of the brain localiser on Hugging Face Jobs: modal_grpo.py's one-host topology (medimg/rl/colocated.py)
on an HF flavor through medimg.hf_jobs, with Modal kept for storage (and for tool cells on sandbox_backend: modal).

The job pulls the vLLM image's paths into /opt/vllm-venv at start, so no image is built or pushed. The model, dataset
and images come from the Modal volumes and the run directory is uploaded to halo-runs:/<run_name> when training ends;
the trainer is stopped early enough before --timeout to leave time for that upload. Once the inputs are fetched, the
inputs, caches, checkout and world-writable directories are closed to every uid but root, so cells confined by
sandbox_options.drop_privileges reach neither the gold boxes nor a credential. --secrets forwards local
environment variables (WHITECIRCLE_API_KEY for arm C); wandb logs when WANDB_API_KEY or a netrc entry for api.wandb.ai
is present.
    python3 -m medimg.rl.hf_jobs_grpo --config examples/grpo/environmental/medimg/qwen3.5-4b-brain-localiser-armA.yaml \
        --run-name armA-s2-qwen3.5-4b-brain-localiser --steps 100 --overrides="--seed=2" --timeout 3h --dry-run
"""

import argparse
import concurrent.futures
import json
import logging
import os
import pathlib

from medimg import hf_jobs
from medimg.env.host_lockdown import lock_host_for_cells
from medimg.rl.colocated import TILELANG_INSTALL, VLLM_ARGS, WANDB_PROJECT, run_colocated
from medimg.vllm_server import CHAT_TEMPLATE

logger = logging.getLogger(__name__)


# ---- In the job ----


def _fetch_inputs(cfg: dict, model: str) -> None:
    """The model and dataset files the config names under /runs, then every image directory the dataset rows name under
    /data."""
    datasets = cfg["dataset"] if isinstance(cfg["dataset"], list) else [cfg["dataset"]]
    on_runs = [p for p in (model, *datasets) if isinstance(p, str) and p.startswith("/runs/")]
    for path in on_runs:
        hf_jobs.fetch(path)
    images: list[str] = []
    field = cfg.get("images_field", "image")
    for path in on_runs:
        if path.endswith(".jsonl"):
            for line in pathlib.Path(path).read_text().splitlines():
                row_images = json.loads(line).get(field) or []
                images.extend([row_images] if isinstance(row_images, str) else row_images)
    logger.info("fetched %s and %d image directories", ", ".join(on_runs), hf_jobs.fetch_image_dirs(images))


def run_job() -> None:
    import yaml  # noqa: PLC0415  in the training image only, not in the launching host's environment

    spec = hf_jobs.start_job("torchrun")
    cfg = yaml.safe_load(pathlib.Path("/workspace", spec["config"]).read_text())
    model = spec["model"] or cfg["model_name_or_path"]
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        vllm_env = pool.submit(hf_jobs.install_vllm_env)
        _fetch_inputs(cfg, model)
        vllm_env.result()
    lock_host_for_cells()
    out = pathlib.Path("/runs", spec["run_name"])
    # The trainer inherits this process's environment; the vLLM server's is built clean (vllm_server.server_env).
    os.environ.update(hf_jobs.modal_secret_env(spec["modal_secret_env"]))
    try:
        result = run_colocated(
            out,
            model=model,
            config=spec["config"],
            steps=spec["steps"],
            gpus=spec["gpus"],
            entry=spec["entry"],
            overrides=spec["overrides"],
            vllm_args=spec["vllm_args"],
            max_model_len=spec["max_model_len"],
            chat_template=spec["chat_template"],
            extra_env=spec["extra_env"],
            wandb=spec["wandb"],
        )
    finally:
        hf_jobs.upload(str(out))
    logger.info(json.dumps(result, indent=1))
    if result.get("trainer_returncode") != 0:
        raise SystemExit(1)


# ---- On the launching host ----


def _modal_secret_env(arg: str) -> dict[str, list[str]]:
    """``secret=VAR+VAR,secret=VAR`` as ``{secret: [VAR, ...]}``."""
    pairs = [item.split("=", 1) for item in arg.split(",") if item]
    if any(len(pair) != 2 or not pair[1] for pair in pairs):
        raise SystemExit(f"--modal-secret-env {arg!r}: expected secret=VAR[+VAR],...")
    return {secret: variables.split("+") for secret, variables in pairs}


def submit(args: argparse.Namespace) -> None:
    if args.gpus < 2:
        raise SystemExit("--gpus must be at least 2: the last GPU serves rollouts, the rest train")
    if hf_jobs.gpu_count(args.flavor) < args.gpus:
        raise SystemExit(
            f"--flavor {args.flavor} has {hf_jobs.gpu_count(args.flavor)} GPU(s); --gpus {args.gpus} needs more"
        )
    if args.flavor.startswith("rtx-pro-6000") and "hopper" in hf_jobs.TRAIN_IMAGE:
        raise SystemExit(
            "RTX PRO 6000 is Blackwell: set HALO_TRAIN_IMAGE=public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
        )
    if hf_jobs.seconds(args.timeout) <= hf_jobs.PULL_ALLOWANCE_S + hf_jobs.UPLOAD_ALLOWANCE_S + 30 * 60:
        raise SystemExit(f"--timeout {args.timeout} leaves under 30 min to train after the pull and upload allowances")
    if not (hf_jobs.HALO / args.config).is_file():
        raise SystemExit(f"{args.config} is not a file under {hf_jobs.HALO}")
    if hf_jobs.volume_exists(f"/runs/{args.run_name}"):
        raise SystemExit(f"halo-runs:/{args.run_name} exists: pick another --run-name")

    extra_env = dict(kv.split("=", 1) for kv in args.extra_env.split(",") if kv)
    secrets = ["HF_TOKEN", *(s for s in args.secrets.split(",") if s)]
    wandb_key = "" if args.no_wandb else hf_jobs.wandb_key()
    if wandb_key:
        secrets.append("WANDB_API_KEY")
        extra_env = {"WANDB_PROJECT": WANDB_PROJECT, "WANDB_NAME": args.run_name, **extra_env}
    spec = {
        "run_name": args.run_name,
        "model": args.model,
        "config": args.config,
        "steps": args.steps,
        "gpus": args.gpus,
        "entry": args.entry,
        "overrides": args.overrides,
        "vllm_args": args.vllm_args,
        "max_model_len": args.max_model_len,
        "chat_template": args.chat_template,
        "extra_env": extra_env,
        "wandb": bool(wandb_key),
        "modal_secret_env": _modal_secret_env(args.modal_secret_env),
    }
    hf_jobs.submit(
        name=args.run_name,
        module="medimg.rl.hf_jobs_grpo",
        spec=spec,
        flavor=args.flavor,
        timeout=args.timeout,
        secrets=secrets,
        env={"WANDB_API_KEY": wandb_key} if wandb_key else None,
        setup=[TILELANG_INSTALL],
        dry_run=args.dry_run,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--in-job", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--config")
    parser.add_argument("--run-name")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--model", default="")
    parser.add_argument("--flavor", default="h200x2")
    parser.add_argument("--gpus", type=int, default=2, help="GPUs used: the first gpus-1 train, the last serves")
    parser.add_argument("--timeout", default="3h", help="HF Jobs timeout (e.g. 90m, 3h)")
    parser.add_argument("--entry", default="medimg.env.train")
    parser.add_argument("--overrides", default="")
    parser.add_argument("--vllm-args", default=VLLM_ARGS)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--chat-template", default=CHAT_TEMPLATE)
    parser.add_argument("--extra-env", default="", help="KEY=VALUE,... for the trainer (NCCL_/VLLM_ ones reach vLLM)")
    parser.add_argument("--secrets", default="", help="comma-separated local environment variables to forward")
    parser.add_argument(
        "--modal-secret-env",
        default="",
        help="secret=VAR[+VAR],...: variables the job reads from Modal secrets for the trainer, e.g. "
        "whitecircle-halo=WHITECIRCLE_API_KEY (arm C without the key on this host)",
    )
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the job spec and commands, submit nothing")
    args = parser.parse_args()
    if args.in_job:
        run_job()
    elif not (args.config and args.run_name):
        parser.error("--config and --run-name are required")
    else:
        submit(args)


if __name__ == "__main__":
    main()

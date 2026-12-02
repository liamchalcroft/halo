"""Environmental GRPO of the brain localiser on Hugging Face Jobs: modal_grpo.py's one-host topology (medimg/rl/colocated.py)
on an HF flavor, with Modal kept for storage and tool cells.

The job runs Halo's training image straight from ECR Public and pulls the vLLM image's paths into /opt/vllm-venv at
start (medimg/rl/oci_layers.py: the same files modal_grpo.py's Dockerfile copies), so no image is built or pushed. The
checkout travels as a tarball on Volume halo-runs (/hf-jobs/<run_name>/src.tar.gz); the model, dataset and images come
from Volumes halo-runs and halo-brain-data through the Modal CLI, tool cells run in Modal Sandboxes (the job holds the
local Modal token as HF secrets) and the run directory is uploaded to halo-runs:/<run_name> when training ends. The
trainer is stopped early enough before --timeout to leave time for that upload. --secrets forwards local environment
variables (WHITECIRCLE_API_KEY for arm C); wandb logs when WANDB_API_KEY or a netrc entry for api.wandb.ai is present.
    python3 -m medimg.rl.hf_jobs_grpo --config examples/grpo/environmental/medimg/qwen3.5-4b-brain-localiser-armA.yaml \
        --run-name armA-s2-qwen3.5-4b-brain-localiser --steps 100 --overrides="--seed=2" --timeout 3h --dry-run
"""

import argparse
import concurrent.futures
import fnmatch
import json
import logging
import netrc
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import tomllib

from medimg.rl.colocated import (
    CHAT_TEMPLATE,
    TILELANG_INSTALL,
    VENV,
    VLLM_ARGS,
    VLLM_IMAGE,
    VSITE,
    WANDB_PROJECT,
    run_colocated,
)
from medimg.rl.oci_layers import pull_paths

logger = logging.getLogger(__name__)

HALO = pathlib.Path(__file__).resolve().parents[2]
HF_CLI = ("uvx", "--from", "huggingface_hub==2.5.0", "hf")
# halo:blackwell-1.3.0 for the RTX PRO 6000 flavors (HALO_TRAIN_IMAGE=...); the TileLang install matters on Hopper only.
TRAIN_IMAGE = os.environ.get("HALO_TRAIN_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
RUNS_VOLUME = "halo-runs"
DATA_VOLUME = "halo-brain-data"
SPEC_ENV = "HALO_HF_JOB_SPEC"
IGNORE = (".git", "__pycache__", "*.pyc", "agent-docs", "human-docs", "out*", "checkpoints", "wandb")
# What modal_grpo.py's Dockerfile copies out of the vLLM image, relative to its root.
VLLM_PATHS = (
    "usr/local/lib/python3.12/dist-packages",
    "usr/local/cuda-13.0",
    "opt/vllm_patches",
    "opt/nccl_compat",
    "opt/halo",
    "opt/gpt_oss_reasoning_parser.py",
    "opt/gpt_oss_text_tool_parser.py",
)
# HF_JOB_TIMEOUT counts from the attempt's start, image pull included; the trainer is stopped this long before it ends
# so result.json and the run directory still reach the volume.
PULL_ALLOWANCE_S = 10 * 60
UPLOAD_ALLOWANCE_S = 15 * 60
# Modal rate-limits volume listings per workspace; a directory of thousands of slices lists in many calls.
VOLUME_GET_ATTEMPTS = 6


# ---- In the job ----


def _merge(src: pathlib.Path, dst: pathlib.Path) -> None:
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
    elif src.is_dir():
        shutil.copytree(src, dst, symlinks=True, dirs_exist_ok=True)
    else:
        os.replace(src, dst)


def _install_vllm_env() -> None:
    """/opt/vllm-venv and the vLLM image's CUDA 13.0, patches and parsers, as modal_grpo.py's Dockerfile lays them out."""
    stage = pathlib.Path("/opt/vllm-image")
    pull_paths(VLLM_IMAGE, stage, VLLM_PATHS)
    subprocess.run(["python3", "-m", "venv", "--without-pip", VENV], check=True)
    shutil.rmtree(VSITE)
    (stage / VLLM_PATHS[0]).rename(VSITE)
    for rel in VLLM_PATHS[1:]:
        _merge(stage / rel, pathlib.Path("/", rel))
    for pth in pathlib.Path(VSITE).glob("*.pth"):
        pth.write_text(pth.read_text().replace(f"/{VLLM_PATHS[0]}", VSITE))
    shutil.rmtree(stage)


def _modal_get(volume: str, remote: str, local: pathlib.Path) -> None:
    """Download volume path ``remote`` to ``local``; a directory lands at ``local`` whole."""
    local.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(VOLUME_GET_ATTEMPTS):
        result = subprocess.run(
            ["modal", "volume", "get", "--force", volume, remote, str(local.parent)], capture_output=True, text=True
        )
        if result.returncode == 0:
            break
        if "rate limit" not in result.stderr.lower() or attempt == VOLUME_GET_ATTEMPTS - 1:
            raise subprocess.CalledProcessError(result.returncode, result.args, result.stdout, result.stderr)
        logger.warning("modal volume get %s %s hit the rate limit; retrying in %ds", volume, remote, 15 * 2**attempt)
        time.sleep(15 * 2**attempt)
    if not local.exists():
        raise FileNotFoundError(f"modal volume get {volume} {remote} wrote nothing at {local}")


def _fetch_inputs(cfg: dict, model: str) -> None:
    """The model and dataset files the config names under /runs, then every image directory the dataset rows name under
    /data, from the volumes modal_grpo.py mounts at those paths."""
    datasets = cfg["dataset"] if isinstance(cfg["dataset"], list) else [cfg["dataset"]]
    on_runs = [p for p in (model, *datasets) if isinstance(p, str) and p.startswith("/runs/")]
    for path in on_runs:
        _modal_get(RUNS_VOLUME, path.removeprefix("/runs"), pathlib.Path(path))
    image_dirs: set[str] = set()
    field = cfg.get("images_field", "image")
    for path in on_runs:
        if path.endswith(".jsonl"):
            for line in pathlib.Path(path).read_text().splitlines():
                images = json.loads(line).get(field) or []
                for image in [images] if isinstance(images, str) else images:
                    if image.startswith("/data/"):
                        image_dirs.add(str(pathlib.PurePosixPath(image).parent))
    for directory in sorted(image_dirs):
        _modal_get(DATA_VOLUME, directory.removeprefix("/data"), pathlib.Path(directory))
    logger.info("fetched %s and %d image directories", ", ".join(on_runs), len(image_dirs))


def _stop_trainer() -> None:
    logger.warning("stopping the trainer to leave %ds for the upload before the job's timeout", UPLOAD_ALLOWANCE_S)
    subprocess.run(["pkill", "-TERM", "-f", "torchrun"], check=False)


def run_job() -> None:
    import yaml  # noqa: PLC0415  in the training image only, not in the launching host's environment

    logging.basicConfig(level=logging.INFO, format="[launcher] %(message)s")
    spec = json.loads(os.environ[SPEC_ENV])
    watchdog = threading.Timer(
        int(os.environ["HF_JOB_TIMEOUT"]) - PULL_ALLOWANCE_S - UPLOAD_ALLOWANCE_S, _stop_trainer
    )
    watchdog.daemon = True
    watchdog.start()
    cfg = yaml.safe_load(pathlib.Path("/workspace", spec["config"]).read_text())
    model = spec["model"] or cfg["model_name_or_path"]
    pathlib.Path("/runs/scratch").mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        vllm_env = pool.submit(_install_vllm_env)
        _fetch_inputs(cfg, model)
        vllm_env.result()
    out = pathlib.Path("/runs", spec["run_name"])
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
        subprocess.run(["modal", "volume", "put", RUNS_VOLUME, str(out), f"/{spec['run_name']}"], check=True)
    logger.info(json.dumps(result, indent=1))
    if result.get("trainer_returncode") != 0:
        raise SystemExit(1)


# ---- On the launching host ----


def _bootstrap(run_name: str) -> str:
    """The job's command: the trainer-side installs modal_grpo.py's image makes, then this checkout at /workspace."""
    return "\n".join(
        [
            "set -euo pipefail",
            "PIP_BREAK_SYSTEM_PACKAGES=1 python -m pip install -q modal==1.7.0",
            TILELANG_INSTALL,
            "cd / && rm -rf /workspace && mkdir -p /workspace",
            f"modal volume get {RUNS_VOLUME} /hf-jobs/{run_name}/src.tar.gz /tmp",
            "tar -xzf /tmp/src.tar.gz -C /workspace",
            "cd /workspace && exec python -m medimg.rl.hf_jobs_grpo --in-job",
        ]
    )


def _pack_checkout(dest: pathlib.Path) -> pathlib.Path:
    """The checkout as modal_grpo.py's add_local_dir ships it, minus the same ignore patterns."""

    def keep(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = pathlib.PurePosixPath(info.name).parts
        if any(fnmatch.fnmatch(part, pat) for part in parts for pat in ("__pycache__", "*.pyc")):
            return None
        return None if parts and any(fnmatch.fnmatch(parts[0], pat) for pat in IGNORE) else info

    path = dest / "src.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        tar.add(HALO, arcname=".", filter=keep)
    return path


def _modal_token() -> dict[str, str]:
    if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
        return {k: os.environ[k] for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")}
    profiles = list(tomllib.loads(pathlib.Path("~/.modal.toml").expanduser().read_text()).values())
    profile = next((p for p in profiles if p.get("active")), profiles[0])
    return {"MODAL_TOKEN_ID": profile["token_id"], "MODAL_TOKEN_SECRET": profile["token_secret"]}


def _wandb_key() -> str:
    if os.environ.get("WANDB_API_KEY"):
        return os.environ["WANDB_API_KEY"]
    try:
        entry = netrc.netrc().authenticators("api.wandb.ai")
    except FileNotFoundError:
        return ""
    return entry[2] if entry else ""


def _gpu_count(flavor: str) -> int:
    match = re.search(r"x(\d+)$", flavor)
    return int(match.group(1)) if match else 1


def _seconds(timeout: str) -> float:
    """An HF Jobs timeout (a number with an optional s, m, h or d unit) in seconds."""
    unit = timeout[-1] if timeout[-1] in "smhd" else "s"
    return float(timeout.rstrip("smhd")) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]


def submit(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.gpus < 2:
        raise SystemExit("--gpus must be at least 2: the last GPU serves rollouts, the rest train")
    if _gpu_count(args.flavor) < args.gpus:
        raise SystemExit(f"--flavor {args.flavor} has {_gpu_count(args.flavor)} GPU(s); --gpus {args.gpus} needs more")
    if args.flavor.startswith("rtx-pro-6000") and "hopper" in TRAIN_IMAGE:
        raise SystemExit(
            "RTX PRO 6000 is Blackwell: set HALO_TRAIN_IMAGE=public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
        )
    if _seconds(args.timeout) <= PULL_ALLOWANCE_S + UPLOAD_ALLOWANCE_S + 30 * 60:
        raise SystemExit(f"--timeout {args.timeout} leaves under 30 min to train after the pull and upload allowances")
    if not (HALO / args.config).is_file():
        raise SystemExit(f"{args.config} is not a file under {HALO}")
    listing = subprocess.run(["modal", "volume", "ls", RUNS_VOLUME, f"/{args.run_name}"], capture_output=True)
    if listing.returncode == 0:
        raise SystemExit(f"{RUNS_VOLUME}:/{args.run_name} exists: pick another --run-name")

    extra_env = dict(kv.split("=", 1) for kv in args.extra_env.split(",") if kv)
    child_env = {**os.environ, **_modal_token()}
    secrets = ["HF_TOKEN", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", *(s for s in args.secrets.split(",") if s)]
    wandb_key = "" if args.no_wandb else _wandb_key()
    if wandb_key:
        child_env["WANDB_API_KEY"] = wandb_key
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
    }
    env = {
        "HF_HOME": "/cache/hf",
        "HF_DATASETS_CACHE": "/cache/hf/datasets",
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
        "PYTHONPATH": "/workspace",
        "HALO_DATA_ROOT": "/runs/scratch",
        "TMPDIR": "/tmp",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        SPEC_ENV: json.dumps(spec, separators=(",", ":")),
    }
    hf_cmd = [
        *HF_CLI,
        "jobs",
        "run",
        "--dry-run" if args.dry_run else "--detach",
        "--name",
        re.sub(r"[^A-Za-z0-9_-]", "-", args.run_name),
        "--flavor",
        args.flavor,
        "--timeout",
        args.timeout,
        *(f for k, v in env.items() for f in ("-e", f"{k}={v}")),
        *(f for name in secrets for f in ("-s", name)),
        TRAIN_IMAGE,
        "--",
        "bash",
        "-c",
        _bootstrap(args.run_name),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tarball = _pack_checkout(pathlib.Path(tmp))
        put_cmd = ["modal", "volume", "put", RUNS_VOLUME, str(tarball), f"/hf-jobs/{args.run_name}/src.tar.gz"]
        logger.info("checkout: %s (%.1f MB)", tarball.name, tarball.stat().st_size / 1e6)
        logger.info("spec: %s", json.dumps(spec, indent=1))
        logger.info("%s\n%s", "[dry run] would run:" if args.dry_run else "running:", shlex.join(put_cmd))
        if not args.dry_run:
            subprocess.run(put_cmd, check=True)
        logger.info("%s", shlex.join(hf_cmd))
        subprocess.run(hf_cmd, env=child_env, check=True)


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
    parser.add_argument("--max-model-len", type=int, default=12288)
    parser.add_argument("--chat-template", default=CHAT_TEMPLATE)
    parser.add_argument("--extra-env", default="", help="KEY=VALUE,... for the trainer (NCCL_/VLLM_ ones reach vLLM)")
    parser.add_argument("--secrets", default="", help="comma-separated local environment variables to forward")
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

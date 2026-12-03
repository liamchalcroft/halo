"""Medimg stages as Hugging Face Jobs, with Modal kept for storage. A job runs Halo's training image
straight from ECR Public; the checkout travels as a tarball on Volume halo-runs (/hf-jobs/<name>/src.tar.gz); inputs
come from Volumes halo-runs and halo-brain-data through the Modal CLI at the paths Modal mounts them on (/runs, /data),
with the local Modal token passed as HF secrets; outputs go back to halo-runs. Each stage's module runs itself with
``--in-job`` and reads its spec from HALO_HF_JOB_SPEC. Standard library only: the launching host has no Halo environment.
"""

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
from collections.abc import Iterable

from medimg.rl.oci_layers import pull_paths
from medimg.vllm_server import VENV, VLLM_IMAGE, VSITE

logger = logging.getLogger(__name__)

HALO = pathlib.Path(__file__).resolve().parents[1]
HF_CLI = ("uvx", "--from", "huggingface_hub==2.5.0", "hf")
# halo:blackwell-1.3.0 for the RTX PRO 6000 flavors (HALO_TRAIN_IMAGE=...); the TileLang install matters on Hopper only.
TRAIN_IMAGE = os.environ.get("HALO_TRAIN_IMAGE", "public.ecr.aws/whitecircle/halo:hopper-1.3.0")
# Each local mount root and the Modal volume behind it.
VOLUMES = {"/runs": "halo-runs", "/data": "halo-brain-data"}
SPEC_ENV = "HALO_HF_JOB_SPEC"
MODAL_SECRETS = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")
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
# HF_JOB_TIMEOUT counts from the attempt's start, image pull included; a job's main process is stopped this long before
# it ends so its outputs still reach the volume.
PULL_ALLOWANCE_S = 10 * 60
UPLOAD_ALLOWANCE_S = 15 * 60
# Modal rate-limits volume listings per workspace; a directory of thousands of slices lists in many calls.
VOLUME_ATTEMPTS = 6
# What a confined tool cell (another uid) must neither read nor write: the inputs (gold boxes included), the caches, the
# checkout, root's home, and the image's world-writable directories. Root's processes are unaffected.
CELL_DENIED_DIRS = (
    "/runs",
    "/data",
    "/cache",
    "/workspace",
    "/root",
    "/tmp",
    "/var/tmp",
    "/dev/shm",
    "/dev/mqueue",
    "/run/lock",
    "/run/screen",
)
JOB_ENV = {
    "HF_HOME": "/cache/hf",
    "HF_DATASETS_CACHE": "/cache/hf/datasets",
    "HF_HUB_ENABLE_HF_TRANSFER": "0",
    "PYTHONPATH": "/workspace",
    "HALO_DATA_ROOT": "/runs/scratch",
    "TMPDIR": "/tmp",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}


def _volume_of(path: str) -> tuple[str, str]:
    """``(volume, path on it)`` for a local path under one of :data:`VOLUMES`."""
    for root, volume in VOLUMES.items():
        if path.startswith(f"{root}/"):
            return volume, path.removeprefix(root)
    raise ValueError(f"{path} is under none of {sorted(VOLUMES)}, so no Modal volume holds it")


def _modal_volume(args: list[str]) -> subprocess.CompletedProcess:
    """``modal volume <args>``, retried with backoff while Modal reports a rate limit."""
    for attempt in range(VOLUME_ATTEMPTS):
        result = subprocess.run(["modal", "volume", *args], capture_output=True, text=True)
        if result.returncode == 0 or "rate limit" not in result.stderr.lower() or attempt == VOLUME_ATTEMPTS - 1:
            break
        logger.warning("modal volume %s hit the rate limit; retrying in %ds", shlex.join(args), 15 * 2**attempt)
        time.sleep(15 * 2**attempt)
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, result.args, result.stdout, result.stderr)
    return result


# ---- In the job ----


def fetch(path: str) -> pathlib.Path:
    """Download the file or directory a Modal container would see at ``path`` (under /runs or /data) to that path."""
    volume, remote = _volume_of(path)
    local = pathlib.Path(path)
    local.parent.mkdir(parents=True, exist_ok=True)
    _modal_volume(["get", "--force", volume, remote, str(local.parent)])
    if not local.exists():
        raise FileNotFoundError(f"modal volume get {volume} {remote} wrote nothing at {local}")
    return local


def fetch_image_dirs(images: Iterable[str]) -> int:
    """Fetch the directory of every /data image path in ``images``, one at a time; returns how many."""
    directories = sorted({str(pathlib.PurePosixPath(image).parent) for image in images if image.startswith("/data/")})
    for directory in directories:
        fetch(directory)
    return len(directories)


def upload(path: str) -> None:
    """Put the local file or directory ``path`` (under /runs) at the same path on halo-runs, replacing what is there."""
    volume, remote = _volume_of(path)
    _modal_volume(["put", "--force", volume, path, remote])


def volume_exists(path: str) -> bool:
    """Whether the volume behind ``path`` holds it."""
    volume, remote = _volume_of(path)
    return subprocess.run(["modal", "volume", "ls", volume, remote], capture_output=True).returncode == 0


def _merge(src: pathlib.Path, dst: pathlib.Path) -> None:
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
    elif src.is_dir():
        shutil.copytree(src, dst, symlinks=True, dirs_exist_ok=True)
    else:
        os.replace(src, dst)


def install_vllm_env() -> None:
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


def start_job(stop_pattern: str | None) -> dict:
    """The job's spec, after setting up logging, /runs/scratch and, unless ``stop_pattern`` is None, a watchdog that
    SIGTERMs the processes matching it early enough before HF_JOB_TIMEOUT to leave the upload its allowance."""
    logging.basicConfig(level=logging.INFO, format="[launcher] %(asctime)s %(message)s", force=True)
    pathlib.Path("/runs/scratch").mkdir(parents=True, exist_ok=True)
    spec = json.loads(os.environ[SPEC_ENV])
    if stop_pattern is None:
        return spec

    def stop() -> None:
        logger.warning(
            "stopping %r to leave %ds for the upload before the job's timeout", stop_pattern, UPLOAD_ALLOWANCE_S
        )
        subprocess.run(["pkill", "-TERM", "-f", stop_pattern], check=False)

    watchdog = threading.Timer(int(os.environ["HF_JOB_TIMEOUT"]) - PULL_ALLOWANCE_S - UPLOAD_ALLOWANCE_S, stop)
    watchdog.daemon = True
    watchdog.start()
    return spec


def lock_host_for_cells(paths: tuple[str, ...] = CELL_DENIED_DIRS) -> None:
    """Make each directory of ``paths`` root's alone (0700), creating it if missing so what the job writes there later
    is covered too, for tool cells confined to another uid (``sandbox_options.drop_privileges``)."""
    for path in paths:
        os.makedirs(path, exist_ok=True)
        os.chmod(path, 0o700)
    logger.info("closed %s to every uid but root", ", ".join(paths))


def modal_secret_env(secrets: dict[str, list[str]]) -> dict[str, str]:
    """The named variables of each Modal secret (``{secret: [variable, ...]}``), read by a throwaway Modal function
    and returned to this process only: nothing is printed or written. Raises if a secret lacks a named variable."""
    if not secrets:
        return {}
    import modal  # noqa: PLC0415  installed by the job's bootstrap, not on the launching host

    def read(wanted: list[str]) -> dict[str, str]:
        missing = [v for v in wanted if v not in os.environ]
        if missing:
            raise KeyError(f"the Modal secrets lack {', '.join(missing)}")
        return {v: os.environ[v] for v in wanted}

    app = modal.App("halo-hf-job-secrets")
    fn = app.function(
        image=modal.Image.debian_slim(python_version="3.12"),
        secrets=[modal.Secret.from_name(name) for name in secrets],
        serialized=True,
    )(read)
    with app.run():
        values = fn.remote([v for variables in secrets.values() for v in variables])
    logger.info("read %s from Modal secrets %s", ", ".join(sorted(values)), ", ".join(secrets))
    return values


# ---- On the launching host ----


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


def modal_token() -> dict[str, str]:
    if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
        return {k: os.environ[k] for k in MODAL_SECRETS}
    profiles = list(tomllib.loads(pathlib.Path("~/.modal.toml").expanduser().read_text()).values())
    profile = next((p for p in profiles if p.get("active")), profiles[0])
    return {"MODAL_TOKEN_ID": profile["token_id"], "MODAL_TOKEN_SECRET": profile["token_secret"]}


def wandb_key() -> str:
    if os.environ.get("WANDB_API_KEY"):
        return os.environ["WANDB_API_KEY"]
    try:
        entry = netrc.netrc().authenticators("api.wandb.ai")
    except FileNotFoundError:
        return ""
    return entry[2] if entry else ""


def gpu_count(flavor: str) -> int:
    match = re.search(r"x(\d+)$", flavor)
    return int(match.group(1)) if match else 1


def seconds(timeout: str) -> float:
    """An HF Jobs timeout (a number with an optional s, m, h or d unit) in seconds."""
    unit = timeout[-1] if timeout[-1] in "smhd" else "s"
    return float(timeout.rstrip("smhd")) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]


def _bootstrap(name: str, module: str, setup: Iterable[str]) -> str:
    """The job's command: Modal's CLI, ``setup``, then this checkout at /workspace running ``module --in-job``."""
    return "\n".join(
        [
            "set -euo pipefail",
            "PIP_BREAK_SYSTEM_PACKAGES=1 python -m pip install -q modal==1.7.0",
            *setup,
            "cd / && rm -rf /workspace && mkdir -p /workspace",
            f"modal volume get {VOLUMES['/runs']} /hf-jobs/{name}/src.tar.gz /tmp",
            "tar -xzf /tmp/src.tar.gz -C /workspace",
            f"cd /workspace && exec python -m {module} --in-job",
        ]
    )


def submit(
    *,
    name: str,
    module: str,
    spec: dict,
    flavor: str,
    timeout: str,
    secrets: Iterable[str] = (),
    env: dict[str, str] | None = None,
    setup: Iterable[str] = (),
    image: str = TRAIN_IMAGE,
    dry_run: bool = False,
) -> None:
    """Ship the checkout to halo-runs and start ``module`` as an HF Job holding ``spec``. ``secrets`` name local
    environment variables the job gets as HF secrets, beside the Modal token; ``env`` holds their values when they are
    not in this process's environment. A dry run prints the spec and both commands and has ``hf jobs run`` print the
    resolved job, submitting nothing."""
    if seconds(timeout) <= PULL_ALLOWANCE_S + UPLOAD_ALLOWANCE_S:
        raise SystemExit(f"--timeout {timeout} leaves no time after the pull and upload allowances")
    job_name = re.sub(r"[^A-Za-z0-9_-]", "-", name)
    child_env = {**os.environ, **modal_token(), **(env or {})}
    job_env = {**JOB_ENV, SPEC_ENV: json.dumps(spec, separators=(",", ":"))}
    hf_cmd = [
        *HF_CLI,
        "jobs",
        "run",
        "--dry-run" if dry_run else "--detach",
        "--name",
        job_name,
        "--flavor",
        flavor,
        "--timeout",
        timeout,
        *(f for k, v in job_env.items() for f in ("-e", f"{k}={v}")),
        *(f for secret in (*MODAL_SECRETS, *secrets) for f in ("-s", secret)),
        image,
        "--",
        "bash",
        "-c",
        _bootstrap(job_name, module, setup),
    ]
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    with tempfile.TemporaryDirectory() as tmp:
        tarball = _pack_checkout(pathlib.Path(tmp))
        put_cmd = [
            "modal",
            "volume",
            "put",
            "--force",
            VOLUMES["/runs"],
            str(tarball),
            f"/hf-jobs/{job_name}/src.tar.gz",
        ]
        logger.info("checkout: %s (%.1f MB)", tarball.name, tarball.stat().st_size / 1e6)
        logger.info("spec: %s", json.dumps(spec, indent=1))
        logger.info("%s\n%s", "[dry run] would run:" if dry_run else "running:", shlex.join(put_cmd))
        if not dry_run:
            subprocess.run(put_cmd, check=True)
        logger.info("%s", shlex.join(hf_cmd))
        subprocess.run(hf_cmd, env=child_env, check=True)

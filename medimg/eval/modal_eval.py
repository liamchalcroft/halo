"""The localiser eval (medimg.eval.eval_run) on Modal, one GPU container per run, under the same contract checks as
medimg.eval.hf_eval and with the same boundary: the eval reads halo-runs and halo-brain-data read-only and writes only
the container's own disk (its outputs, a final run's seal, staging, caches), and the launcher uploads what play
publishes, the seal before the eval and the run's directory after it, never overwriting a file on the volume, so a
second claim of a model's final run stops before its first episode:
    modal run medimg/eval/modal_eval.py --eval-set /runs/eval-sets/brain_v3b-dev-300 \\
        --run s2-tools /runs/<run>/merged tools --run s2-direct /runs/<run>/merged no_tools [--gpu H200] \\
        [--max-containers 8]
"""

import argparse
import json
import logging

import modal

from medimg.env.host_lockdown import MOUNTS_ROOT
from medimg.eval import hf_eval
from medimg.rl.modal_grpo import MOUNTS, image, runs

logger = logging.getLogger(__name__)

app = modal.App("halo-eval")
VOLUMES = {f"{MOUNTS_ROOT}/runs": runs.read_only(), f"{MOUNTS_ROOT}/data": MOUNTS["data"]}

with image.imports():
    import os
    import pathlib
    import shutil

    from medimg import credentials
    from medimg.env.host_lockdown import expose_mount, lock_host_for_cells
    from medimg.eval import eval_run


def _upload(path: str) -> None:
    """Put ``path`` (a file or directory under /runs on this container) at the same place on halo-runs; raises when
    the volume already holds a file there."""
    local = pathlib.Path(path)
    remote = f"/{local.relative_to('/runs')}"
    with runs.batch_upload() as batch:
        if local.is_dir():
            batch.put_directory(str(local), remote)
        else:
            batch.put_file(str(local), remote)


# One run per container: each sets up /runs and /data and locks the host for its own cells.
@app.function(image=image, volumes=VOLUMES, timeout=4 * 3600, single_use_containers=True)
def evaluate(spec: dict, run: dict) -> int:
    """One run of ``spec`` on this container; returns the eval's exit code."""
    logging.basicConfig(level=logging.INFO, format="[launcher] %(asctime)s %(message)s", force=True)
    for name in ("runs", "data"):
        expose_mount(f"{MOUNTS_ROOT}/{name}", f"/{name}")
    # The volume's own eval/ and scratch/ give way to directories on this container's disk.
    for path in (eval_run.OUT_ROOT, os.environ["HALO_DATA_ROOT"]):
        if os.path.islink(path):
            os.unlink(path)
        os.mkdir(path)
    out_root = pathlib.Path(eval_run.OUT_ROOT)
    if spec["final"]:
        claimed = eval_run.seal_path(pathlib.Path(MOUNTS_ROOT, "runs", "eval"), run["model"])
        if claimed.exists():
            local = eval_run.seal_path(out_root, run["model"])
            local.parent.mkdir(parents=True)
            shutil.copyfile(claimed, local)
    for path in (hf_eval.STAGING, os.environ["HF_HOME"]):
        pathlib.Path(path).mkdir(parents=True)
    lock_host_for_cells()
    env = {**credentials.without_credentials(os.environ), "HALO_EVAL_COMMIT": spec["commit"]}
    logger.info("this process holds %s; the eval gets none of them", ", ".join(credentials.held(os.environ)))
    return hf_eval.play(spec, run, env, _upload)


@app.local_entrypoint()
def main(*arglist: str) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    hf_eval.add_eval_arguments(parser)
    parser.add_argument("--gpu", default="H200")
    parser.add_argument("--max-containers", type=int, default=8, help="GPU containers at once")
    args = parser.parse_args(arglist)
    if args.sandbox == "local":
        raise SystemExit("--sandbox local runs cells as root beside the launcher's Modal identity: use confined")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    spec = hf_eval.build_spec(args)
    logger.info("spec: %s", json.dumps(spec))
    # A run that raises fails alone: the others keep their containers, whose seals are already claimed.
    outcomes = evaluate.with_options(gpu=args.gpu, max_containers=args.max_containers).starmap(
        [(spec, run) for run in spec["runs"]], return_exceptions=True, wrap_returned_exceptions=False
    )
    codes = {}
    for run, outcome in zip(spec["runs"], outcomes, strict=True):
        if isinstance(outcome, BaseException):
            logger.error("%s raised: %r", run["run_id"], outcome)
            outcome = 1
        codes[run["run_id"]] = outcome
    logger.info("exit codes: %s", json.dumps(codes))
    if any(codes.values()):
        raise SystemExit(1)

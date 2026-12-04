"""The localiser eval (medimg.eval.eval_run) on Modal, one GPU container per run, under the same contract checks as
medimg.eval.hf_eval: modal_grpo's image and volume layout, the host locked as for training, the eval under an
environment without credentials (the container holds none), staging on the container's disk and each run's regular
files published to halo-runs:/eval/<run_id>, a final run's seal claimed there before its eval starts:
    modal run medimg/eval/modal_eval.py --eval-set /runs/eval-sets/brain_v3b-dev-300 \\
        --run s2-tools /runs/<run>/merged tools --run s2-direct /runs/<run>/merged no_tools [--gpu H100]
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

with image.imports():
    import os
    import pathlib

    from medimg import credentials
    from medimg.env.host_lockdown import expose_mount, lock_host_for_cells


@app.function(
    image=image, volumes={f"{MOUNTS_ROOT}/{name}": volume for name, volume in MOUNTS.items()}, timeout=4 * 3600
)
def evaluate(spec: dict, run: dict) -> int:
    """One run of ``spec`` on this container; returns the eval's exit code."""
    logging.basicConfig(level=logging.INFO, format="[launcher] %(asctime)s %(message)s", force=True)
    for path in ("runs/scratch", "runs/eval", "cache/hf"):
        pathlib.Path(MOUNTS_ROOT, path).mkdir(parents=True, exist_ok=True)
    for name in MOUNTS:
        expose_mount(f"{MOUNTS_ROOT}/{name}", f"/{name}")
    # /runs is the container's own directory of links, so staging made in it stays off the volume.
    pathlib.Path(hf_eval.STAGING).mkdir()
    lock_host_for_cells()
    env = {**credentials.without_credentials(os.environ), "HALO_EVAL_COMMIT": spec["commit"]}
    logger.info("this process holds %s; the eval gets none of them", ", ".join(credentials.held(os.environ)))
    try:
        return hf_eval.play(spec, run, env, lambda _: None)
    finally:
        runs.commit()


@app.local_entrypoint()
def main(*arglist: str) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    hf_eval.add_eval_arguments(parser)
    parser.add_argument("--gpu", default="H100")
    args = parser.parse_args(arglist)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    spec = hf_eval.build_spec(args)
    logger.info("spec: %s", json.dumps(spec))
    codes = dict(
        zip(
            (run["run_id"] for run in spec["runs"]),
            evaluate.with_options(gpu=args.gpu).starmap([(spec, run) for run in spec["runs"]]),
            strict=True,
        )
    )
    logger.info("exit codes: %s", json.dumps(codes))
    if any(codes.values()):
        raise SystemExit(1)

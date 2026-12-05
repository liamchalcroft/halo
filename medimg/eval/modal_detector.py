"""The detector baseline (medimg.eval.detector) on one Modal GPU: trains on halo-runs' brain_v3b train rows (slices on
halo-brain-data), chooses its epoch on brain_v3b dev-300 and predicts each named eval set once with that epoch, writing
under halo-runs:/detector-baseline/<name>/ (refused when it exists):

    modal run medimg/eval/modal_detector.py --name <run> --eval-set test=/runs/eval-sets/brain_v3b-test \\
        --eval-set nova=/runs/eval-sets/nova [--gpu L40S]
"""

import argparse
import json
import logging
import pathlib

import modal

from medimg.env.host_lockdown import MOUNTS_ROOT
from medimg.rl.modal_grpo import MOUNTS, image, runs

logger = logging.getLogger(__name__)

app = modal.App("halo-detector-baseline")
OUT_ROOT = "/runs/detector-baseline"
TRAIN_ROWS = "/runs/datasets/brain_v3b_localiser_train.jsonl"
DEV_SET = "/runs/eval-sets/brain_v3b-dev-300"

with image.imports():
    from medimg.eval import detector


@app.function(image=image, volumes={"/runs": runs, f"{MOUNTS_ROOT}/data": MOUNTS["data"]}, timeout=4 * 3600)
def train(name: str, eval_sets: dict[str, str]) -> dict:
    logging.basicConfig(level=logging.INFO, format="[detector] %(asctime)s %(message)s", force=True)
    # The train rows name their slices under /data, where halo-brain-data is reached.
    pathlib.Path("/data").symlink_to(f"{MOUNTS_ROOT}/data")
    out = pathlib.Path(OUT_ROOT, name)
    out.mkdir(parents=True, exist_ok=False)
    sets = {set_name: pathlib.Path(directory) for set_name, directory in eval_sets.items()}
    summary = detector.train_and_predict(out, pathlib.Path(TRAIN_ROWS), pathlib.Path(DEV_SET), sets)
    runs.commit()
    return summary


@app.local_entrypoint()
def main(*arglist: str) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--eval-set", action="append", default=[], help="NAME=/runs/eval-sets/<dir> (repeatable)")
    parser.add_argument("--gpu", default="L40S")
    args = parser.parse_args(arglist)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    eval_sets = dict(spec.split("=", 1) for spec in args.eval_set)
    summary = train.with_options(gpu=args.gpu, cpu=8, memory=32768).remote(args.name, eval_sets)
    logger.info("%s", json.dumps(summary, indent=1))

"""An eval set (medimg.eval.eval_set) built on Modal from halo-brain-data and put on halo-runs at /eval-sets/<name>,
never over a set already there: the container reads both volumes read-only, builds on its own disk and uploads the set:
    modal run medimg/eval/modal_eval_set.py --name brain_v3b-test brain_v3b --manifest /data/brain_v3b/manifest.jsonl \\
        --slices /data/brain_v3b/slices --split test
    modal run medimg/eval/modal_eval_set.py --name nova nova --manifest /data/nova/manifest.jsonl --root /data/nova
"""

import argparse
import json
import logging

import modal

from medimg import hf_jobs
from medimg.env.host_lockdown import MOUNTS_ROOT
from medimg.rl.modal_grpo import MOUNTS, image, runs

logger = logging.getLogger(__name__)

app = modal.App("halo-eval-set")
SETS = "/eval-sets"

with image.imports():
    import pathlib
    import subprocess
    import sys

    from medimg.env.host_lockdown import expose_mount
    from medimg.eval import eval_set


@app.function(
    image=image, volumes={f"{MOUNTS_ROOT}/runs": runs.read_only(), f"{MOUNTS_ROOT}/data": MOUNTS["data"]}, timeout=3600
)
def build(name: str, argv: list[str]) -> dict:
    """The set's metadata once it is on halo-runs; raises when the built set is not named ``name`` or the volume
    already holds a file of it."""
    for mount in ("runs", "data"):
        expose_mount(f"{MOUNTS_ROOT}/{mount}", f"/{mount}")
    out = pathlib.Path("/tmp/eval-sets", name)
    subprocess.run(
        [sys.executable, "-m", "medimg.eval.eval_set", *argv, "--out", str(out)], cwd="/workspace", check=True
    )
    meta = json.loads((out / eval_set.META).read_text())
    if meta["name"] != name:
        raise SystemExit(f"the set built is named {meta['name']!r}, not {name!r}")
    with runs.batch_upload() as batch:
        batch.put_directory(str(out), f"{SETS}/{name}")
    return meta


@app.local_entrypoint()
def main(*arglist: str) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--name", required=True, help="the set's name, which eval_set derives from its arguments")
    args, argv = parser.parse_known_args(arglist)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if hf_jobs.volume_exists(f"/runs{SETS}/{args.name}"):
        raise SystemExit(f"halo-runs:{SETS}/{args.name} exists")
    logger.info("%s", json.dumps(build.remote(args.name, argv), indent=1))

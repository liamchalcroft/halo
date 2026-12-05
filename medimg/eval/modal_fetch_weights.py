"""Copy a gated Hub model at a pinned revision onto halo-runs under /external-models/<name>, on a CPU container that
holds the hf-token secret, so a localiser eval (medimg.eval.modal_eval) can serve it from that directory with no
credential in reach. Refuses a directory the volume already holds:

    modal run medimg/eval/modal_fetch_weights.py --repo google/medgemma-2-E4B-it --revision <sha> --name medgemma-2-e4b
"""

import json
import logging
import pathlib

import modal

from medimg.rl.modal_grpo import image, runs

logger = logging.getLogger(__name__)

app = modal.App("halo-fetch-weights")
ROOT = "/runs/external-models"

with image.imports():
    from huggingface_hub import snapshot_download


@app.function(
    image=image, volumes={"/runs": runs}, secrets=[modal.Secret.from_name("hf-token")], cpu=4, timeout=3 * 3600
)
def fetch(repo: str, revision: str, name: str) -> dict:
    """The fetched directory and its files' sizes; raises when ``ROOT/name`` exists."""
    dest = pathlib.Path(ROOT, name)
    dest.mkdir(parents=True, exist_ok=False)
    snapshot_download(repo, revision=revision, local_dir=dest)
    files = {str(p.relative_to(dest)): p.stat().st_size for p in sorted(dest.rglob("*")) if p.is_file()}
    record = {"repo": repo, "revision": revision, "files": files}
    (dest / "fetched.json").write_text(json.dumps(record, indent=1) + "\n")
    runs.commit()
    return {"dir": str(dest), "bytes": sum(files.values()), "files": len(files)}


@app.local_entrypoint()
def main(repo: str, revision: str, name: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("%s", json.dumps(fetch.remote(repo, revision, name)))

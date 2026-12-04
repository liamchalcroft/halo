"""A uniform weight soup of merged checkpoints that share one base and architecture, on Modal CPU against the halo-runs
volume. Fresh LoRAs on one merged base give W_i = W_base + B_i A_i, so the mean of the merged weights is
W_base + mean_i(B_i A_i), the mean of the adapters' deltas. Accumulates in float32 and stores each tensor in its source
dtype; every non-weight file but the source adapter config is copied from the first model.

    modal run medimg/rl/modal_soup.py --models /runs/<a>/merged,/runs/<b>/merged --out /runs/<soup>/merged
"""

import json
import logging
import pathlib
import shutil

import modal

logger = logging.getLogger(__name__)
VOLUME = modal.Volume.from_name("halo-runs")
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.6.0", "safetensors==0.5.3", "numpy==2.2.4", extra_index_url="https://download.pytorch.org/whl/cpu"
)
app = modal.App("halo-soup")

with image.imports():
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file


@app.function(image=image, volumes={"/runs": VOLUME}, cpu=4, memory=32768, timeout=3600)
def soup(models: list[str], out: str) -> dict:
    sources = [pathlib.Path(model) for model in models]
    target = pathlib.Path(out)
    if target.exists() and any(target.iterdir()):
        raise SystemExit(f"{target} holds files: a soup never overwrites")
    indexes = [json.loads((source / "model.safetensors.index.json").read_text()) for source in sources]
    weight_map = indexes[0]["weight_map"]
    if any(index["weight_map"] != weight_map for index in indexes[1:]):
        raise SystemExit("the models' shard layouts differ, so they do not share an architecture")
    target.mkdir(parents=True, exist_ok=True)
    changed = 0
    for shard in sorted(set(weight_map.values())):
        handles = [safe_open(str(source / shard), "pt") for source in sources]
        tensors = {}
        for name in handles[0].keys():  # noqa: SIM118 (a safe_open handle is not a mapping)
            parts = [handle.get_tensor(name) for handle in handles]
            if any(part.shape != parts[0].shape or part.dtype != parts[0].dtype for part in parts[1:]):
                raise SystemExit(f"{name} differs in shape or dtype across the models")
            if parts[0].is_floating_point():
                mean = torch.stack([part.float() for part in parts]).mean(0).to(parts[0].dtype)
                changed += int(any(not torch.equal(part, parts[0]) for part in parts[1:]))
            else:
                mean = parts[0]
            tensors[name] = mean.contiguous()
        save_file(tensors, str(target / shard), metadata={"format": "pt"})
    for item in sources[0].iterdir():
        if item.suffix != ".safetensors" and item.name != "original_adapter_config":
            (shutil.copytree if item.is_dir() else shutil.copy2)(item, target / item.name)
    record = {"models": models, "weights": [1 / len(models)] * len(models), "tensors_that_differ": changed}
    (target / "soup.json").write_text(json.dumps(record, indent=2))
    VOLUME.commit()
    return record


@app.local_entrypoint()
def main(models: str, out: str):
    logging.basicConfig(level=logging.INFO)
    logger.info(json.dumps(soup.remote(models.split(","), out), indent=2))

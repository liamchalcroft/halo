"""The Forger's slice source: clean IXI slices from the training split only, each with the HD-BET brain mask cut into
its frame. Dev and test patients never reach the Forger, so its renders cannot leak them into training."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

FORGER_DATASET = "ixi"
FORGER_SPLIT = "train"


@dataclass(frozen=True)
class ForgerSlice:
    """A clean slice: the uint8 ``image``, its ``brain_mask``, its ``sequence`` (T1 or T2) and its manifest ``name``
    (the image path under the slice set)."""

    image: np.ndarray
    brain_mask: np.ndarray
    sequence: str
    name: str


def read_forger_slice(row: dict, root: Path) -> ForgerSlice:
    """The slice a ``build_brain`` IXI listing row names, read from ``root`` (the slice set: ``slices/`` and
    ``brain_masks/`` beside each other). Raises ValueError for a row from another dataset or split, by its recorded
    fields or by the split directory its image path names, and FileNotFoundError when its brain mask was never cut."""
    path = Path(row["image"])
    recorded = (row["dataset"], row["split"])
    if recorded != (FORGER_DATASET, FORGER_SPLIT) or path.parts[:2] != recorded:
        raise ValueError(
            f"{row['image']} is recorded as {'/'.join(recorded)}: the Forger renders only "
            f"{FORGER_DATASET}/{FORGER_SPLIT} slices, so no dev or test patient reaches training"
        )
    image = np.asarray(Image.open(root / "slices" / path))
    brain_mask = np.asarray(Image.open(root / "brain_masks" / path)) > 127
    return ForgerSlice(image, brain_mask, row["sequence"], row["image"])

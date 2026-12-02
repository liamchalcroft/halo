"""Apply a brain mask (HD-BET's, written on the image's voxel grid) to a volume, keeping its affine and header."""

from pathlib import Path

import nibabel as nib
import numpy as np


def apply_brain_mask(image_path: Path, mask_path: Path, out_path: Path) -> dict:
    """Write the image as float32 with everything outside the mask zeroed; return the brain volume in mL and
    how far the mask's affine is from the image's. Raises ValueError when the mask's grid differs in shape."""
    image = nib.load(image_path)
    mask = nib.load(mask_path)
    if mask.shape != image.shape:
        raise ValueError(f"mask {mask_path} shape {mask.shape} differs from image shape {image.shape}")
    brain = np.asanyarray(mask.dataobj) > 0
    stripped = nib.Nifti1Image(np.where(brain, image.get_fdata(dtype=np.float32), 0), image.affine, image.header)
    stripped.set_data_dtype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(stripped, out_path)
    return {
        "brain_ml": round(float(brain.sum() * abs(np.linalg.det(image.affine[:3, :3])) / 1000), 1),
        "mask_affine_max_abs_diff": round(float(np.abs(mask.affine - image.affine).max()), 4),
    }

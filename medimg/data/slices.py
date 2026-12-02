"""Cut a 2D slice and its labels out of a NIfTI volume with the slice's world geometry, and render it as a PNG.

World directions are nibabel's RAS+ (+x patient right, +y anterior, +z superior), read from the affine.
"""

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

AFFINE_ATOL_MM = 1e-3
# Label files stored as scaled integers (scl_slope 1/65535, scl_inter 0.5) read back within ~1e-5 of integers.
LABEL_INTEGER_ATOL = 1e-3
CT_ABDOMEN_WINDOW = (400.0, 40.0)
PLANES = ("sagittal", "coronal", "axial")
AXIS_LETTERS = (("L", "R"), ("P", "A"), ("I", "S"))
# Radiological display: (image-down, image-right) per plane; the patient's left sits on the image's right.
DISPLAY_DIRECTIONS = {
    "axial": (np.array([0.0, -1.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
    "coronal": (np.array([0.0, 0.0, -1.0]), np.array([-1.0, 0.0, 0.0])),
    "sagittal": (np.array([0.0, 0.0, -1.0]), np.array([0.0, -1.0, 0.0])),
}


@dataclass(frozen=True)
class Slice:
    """A 2D cut through voxel `axis` at `index`; image row r, column c is voxel `voxel_index(r, c)`."""

    image: np.ndarray
    label: np.ndarray | None
    axis: int
    index: int
    voxel_axes: tuple[int, int]
    flipped: tuple[bool, bool]
    row_spacing_mm: float
    col_spacing_mm: float
    pixel_area_mm2: float
    down: np.ndarray
    right: np.ndarray
    normal: np.ndarray
    plane: str
    obliquity_deg: float

    def voxel_index(self, row: int, col: int) -> tuple[int, int, int]:
        index = [0, 0, 0]
        index[self.axis] = self.index
        for pixel, size, axis, flip in zip((row, col), self.image.shape, self.voxel_axes, self.flipped, strict=True):
            index[axis] = size - 1 - pixel if flip else pixel
        return tuple(index)

    @property
    def orientation(self) -> str:
        return (
            f"{self.plane} slice, voxel axis {self.axis} index {self.index}, "
            f"{self.obliquity_deg:.1f} deg from the true {self.plane} plane; "
            f"image down = {_nearest_letter(self.down)}, image right = {_nearest_letter(self.right)}"
        )


def _nearest_letter(direction: np.ndarray) -> str:
    axis = int(np.argmax(np.abs(direction)))
    return AXIS_LETTERS[axis][int(direction[axis] > 0)]


def load_volume(path: Path) -> nib.Nifti1Image:
    """Load a NIfTI as 3D, dropping trailing length-1 axes (SOOP stores DWI as X x Y x Z x 1)."""
    image = nib.funcs.squeeze_image(nib.load(path))
    if image.ndim != 3:
        raise ValueError(f"{path} has shape {image.shape}, not a 3D volume")
    return image


def integer_labels(values: np.ndarray, source: Path) -> np.ndarray:
    """Round label values to int64. A mask holding zero and one other value is binary whatever its scaling
    (ARC stores some as uint8 with scl_slope 1/58); otherwise raises ValueError if any value lies further than
    LABEL_INTEGER_ATOL from an integer."""
    rounded = np.rint(values)
    if np.allclose(rounded, values, rtol=0.0, atol=LABEL_INTEGER_ATOL):
        return rounded.astype(np.int64)
    distinct = np.unique(values)
    if len(distinct) == 2 and distinct[0] == 0:
        return (values != 0).astype(np.int64)
    raise ValueError(f"label file {source} holds non-integer values")


def get_slice(image_path: Path, label_path: Path | None, axis: int, index: int, display: bool = True) -> Slice:
    """Cut voxel `axis` at `index` from the image and, if given, the label volume.

    With `display`, the slice is transposed and flipped into radiological display orientation for its
    nearest anatomical plane; otherwise rows and columns follow the remaining voxel axes in order.
    Raises IndexError for an index outside the volume and ValueError when the label volume's shape or
    affine differs from the image's.
    """
    image = load_volume(image_path)
    if not 0 <= index < image.shape[axis]:
        raise IndexError(f"slice index {index} outside 0..{image.shape[axis] - 1} on voxel axis {axis}")
    cut = tuple(index if a == axis else slice(None) for a in range(3))
    pixels = np.asarray(image.dataobj[cut], dtype=np.float32)
    labels = None
    if label_path is not None:
        label = load_volume(label_path)
        if label.shape != image.shape or not np.allclose(label.affine, image.affine, atol=AFFINE_ATOL_MM):
            raise ValueError(f"label volume {label_path} does not share the image's shape and affine")
        labels = integer_labels(np.asarray(label.dataobj[cut]), label_path)

    columns = image.affine[:3, :3]
    normal = columns[:, axis] / np.linalg.norm(columns[:, axis])
    world_axis = int(np.argmax(np.abs(normal)))
    plane = PLANES[world_axis]
    rows_axis, cols_axis = (a for a in range(3) if a != axis)
    flipped = (False, False)
    if display:
        target_down, target_right = DISPLAY_DIRECTIONS[plane]
        if abs(columns[:, cols_axis] @ target_down) > abs(columns[:, rows_axis] @ target_down):
            rows_axis, cols_axis = cols_axis, rows_axis
            pixels = pixels.T
            labels = None if labels is None else labels.T
        flipped = (bool(columns[:, rows_axis] @ target_down < 0), bool(columns[:, cols_axis] @ target_right < 0))
        pixels = _flip(pixels, flipped)
        labels = None if labels is None else _flip(labels, flipped)
    down = columns[:, rows_axis] / np.linalg.norm(columns[:, rows_axis]) * (-1 if flipped[0] else 1)
    right = columns[:, cols_axis] / np.linalg.norm(columns[:, cols_axis]) * (-1 if flipped[1] else 1)
    return Slice(
        image=np.ascontiguousarray(pixels),
        label=None if labels is None else np.ascontiguousarray(labels),
        axis=axis,
        index=index,
        voxel_axes=(rows_axis, cols_axis),
        flipped=flipped,
        row_spacing_mm=float(np.linalg.norm(columns[:, rows_axis])),
        col_spacing_mm=float(np.linalg.norm(columns[:, cols_axis])),
        pixel_area_mm2=float(np.linalg.norm(np.cross(columns[:, rows_axis], columns[:, cols_axis]))),
        down=down,
        right=right,
        normal=normal,
        plane=plane,
        obliquity_deg=float(np.degrees(np.arccos(min(1.0, abs(normal[world_axis]))))),
    )


def _flip(array: np.ndarray, flipped: tuple[bool, bool]) -> np.ndarray:
    return array[:: -1 if flipped[0] else 1, :: -1 if flipped[1] else 1]


def window_ct(
    image: np.ndarray, width: float = CT_ABDOMEN_WINDOW[0], level: float = CT_ABDOMEN_WINDOW[1]
) -> np.ndarray:
    """Map Hounsfield units through a width/level window to uint8."""
    low = level - width / 2
    return np.rint(np.clip((image - low) / width, 0.0, 1.0) * 255).astype(np.uint8)


def window_percentile(image: np.ndarray, lower: float = 0.5, upper: float = 99.5) -> np.ndarray:
    """Map the image's own [lower, upper] percentile range to uint8; a constant image maps to zeros."""
    low, high = np.percentile(image, [lower, upper])
    scale = high - low or 1.0
    return np.rint(np.clip((image - low) / scale, 0.0, 1.0) * 255).astype(np.uint8)


def render_png(cut: Slice, modality: str, path: Path) -> None:
    """Write the slice as an 8-bit PNG: abdomen window for CT, percentile window for MR."""
    window = {"CT": window_ct, "MR": window_percentile}[modality]
    Image.fromarray(window(cut.image)).save(path)

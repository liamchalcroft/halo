"""Bounding boxes of the labelled regions of a 2D mask, in pixel indices and in-plane millimetres."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class Box:
    """Pixel bounds are inclusive indices; mm bounds run from the top-left corner of pixel (0, 0) to pixel edges."""

    label: int
    row_min: int
    col_min: int
    row_max: int
    col_max: int
    area_px: int
    top_mm: float
    left_mm: float
    bottom_mm: float
    right_mm: float

    @property
    def height_mm(self) -> float:
        return self.bottom_mm - self.top_mm

    @property
    def width_mm(self) -> float:
        return self.right_mm - self.left_mm


def bounding_boxes(
    mask: np.ndarray,
    row_spacing_mm: float,
    col_spacing_mm: float,
    merge_by_label: bool = False,
    connectivity: int = 2,
) -> list[Box]:
    """Return one box per connected component of each nonzero label value, sorted by label then position.

    `connectivity` 1 joins edge neighbours only, 2 also diagonal ones. With `merge_by_label` every label
    value gets a single box around all of its pixels.
    """
    structure = ndimage.generate_binary_structure(2, connectivity)
    boxes = []
    for value in np.unique(mask[mask != 0]):
        region = mask == value
        components = region.astype(np.int32) if merge_by_label else ndimage.label(region, structure)[0]
        areas = np.bincount(components.ravel())
        for component, bounds in enumerate(ndimage.find_objects(components), start=1):
            rows, cols = bounds
            boxes.append(
                Box(
                    label=int(value),
                    row_min=rows.start,
                    col_min=cols.start,
                    row_max=rows.stop - 1,
                    col_max=cols.stop - 1,
                    area_px=int(areas[component]),
                    top_mm=rows.start * row_spacing_mm,
                    left_mm=cols.start * col_spacing_mm,
                    bottom_mm=rows.stop * row_spacing_mm,
                    right_mm=cols.stop * col_spacing_mm,
                )
            )
    return sorted(boxes, key=lambda b: (b.label, b.row_min, b.col_min))

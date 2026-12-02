import numpy as np
import pytest

from medimg.data.boxes import bounding_boxes


def _mask():
    mask = np.zeros((12, 12), dtype=np.uint8)
    mask[1:3, 1:4] = 1
    mask[8:11, 6:8] = 1
    mask[5, 9] = 2
    mask[6, 10] = 2
    return mask


def test_components_get_pixel_and_mm_boxes():
    boxes = bounding_boxes(_mask(), row_spacing_mm=0.5, col_spacing_mm=2.0)

    assert [(b.label, b.row_min, b.col_min, b.row_max, b.col_max, b.area_px) for b in boxes] == [
        (1, 1, 1, 2, 3, 6),
        (1, 8, 6, 10, 7, 6),
        (2, 5, 9, 6, 10, 2),
    ]
    first = boxes[0]
    assert (first.top_mm, first.left_mm, first.bottom_mm, first.right_mm) == pytest.approx((0.5, 2.0, 1.5, 8.0))
    assert (first.height_mm, first.width_mm) == pytest.approx((1.0, 6.0))


def test_edge_connectivity_splits_diagonal_neighbours():
    boxes = bounding_boxes(_mask(), 1.0, 1.0, connectivity=1)
    assert [(b.label, b.row_min, b.col_min, b.area_px) for b in boxes if b.label == 2] == [(2, 5, 9, 1), (2, 6, 10, 1)]


def test_merge_by_label_boxes_all_pixels_of_a_value():
    boxes = bounding_boxes(_mask(), 1.0, 1.0, merge_by_label=True)
    assert [(b.label, b.row_min, b.col_min, b.row_max, b.col_max, b.area_px) for b in boxes] == [
        (1, 1, 1, 10, 7, 12),
        (2, 5, 9, 6, 10, 2),
    ]

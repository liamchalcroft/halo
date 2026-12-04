import json
import math

import nibabel as nib
import numpy as np
from PIL import Image

from medimg.data.lesion_slices import (
    CROP_MARGIN,
    OUTPUT_SIZE,
    brain_mask_slice,
    choose_slices,
    extract_volume,
    lesion_groups,
    size_bin,
)


def _row(label_path):
    return {
        "dataset": "toy",
        "case_id": "c1_T2",
        "patient_id": "c1",
        "split": "train",
        "sequence": "T2",
        "image_path": "img.nii.gz",
        "label_path": label_path,
        "label_names": {"1": "lesion"},
        "licence": "CC-BY-4.0",
    }


def test_lesion_box_lands_where_the_lesion_is_in_the_foreground_crop(tmp_path):
    # 100 x 50 voxels of 1 x 2 mm; the foreground is the 80 x 80 mm square x 10..90, y 10..90 mm.
    affine = np.diag([1.0, 2.0, 3.0, 1.0])
    image = np.zeros((100, 50, 6), dtype=np.float32)
    image[10:90, 5:45] = 100.0
    label = np.zeros(image.shape, dtype=np.uint8)
    label[40:50, 20:25, 3] = 1  # x 40..50 mm, y 40..50 mm
    label[60, 30, 3] = 1  # a 2 mm^2 speck, under the minimum area
    nib.save(nib.Nifti1Image(image, affine), tmp_path / "img.nii.gz")
    nib.save(nib.Nifti1Image(label, affine), tmp_path / "lab.nii.gz")

    rows = extract_volume(tmp_path, _row("lab.nii.gz"), tmp_path / "out")

    lesion = [r for r in rows if r["slice_index"] == 3]
    assert len(lesion) == 1 and lesion[0]["kind"] == "lesion" and lesion[0]["box_count"] == 1
    # Radiological axial display flips x (image right = patient left) and y (image down = posterior), so the
    # lesion's display edges sit at 100 - 50 = 50 mm from the slice's top-left, the crop's at 10 - margin.
    side = 80 * (1 + 2 * CROP_MARGIN)
    origin, pixel = 10 - 80 * CROP_MARGIN, side / OUTPUT_SIZE
    expected = [math.floor((50 - origin) / pixel), math.ceil((60 - origin) / pixel)]
    x, y, w, h = lesion[0]["boxes"][0]
    assert [x, x + w] == expected and [y, y + h] == expected
    assert lesion[0]["boxes_per_label"] == [{"label": "lesion", "box": [x, y, w, h]}]
    assert lesion[0]["pixel_mm"] == round(pixel, 5)
    assert lesion[0]["crop"] == {"top_mm": round(origin, 4), "left_mm": round(origin, 4)}
    assert all(r["box_count"] == 0 for r in rows if r["kind"] == "lesion_free")
    png = np.asarray(Image.open(tmp_path / "out" / lesion[0]["image"]))
    assert png.shape == (OUTPUT_SIZE, OUTPUT_SIZE) and png[y + h // 2, x + w // 2] == 255
    json.dumps(rows)


def test_brain_mask_lands_on_the_brain_of_its_slice_and_leaves_the_eyes_out(tmp_path):
    # 1 mm voxels; brain x 20..70, y 20..80 mm, two bright eyes in front of it at x 75..90 mm, outside the mask.
    affine = np.diag([1.0, 1.0, 3.0, 1.0])
    image = np.zeros((100, 100, 4), dtype=np.float32)
    image[20:70, 20:80] = 100.0
    image[75:90, 30:45] = image[75:90, 55:70] = 100.0
    brain = np.zeros(image.shape, dtype=np.uint8)
    brain[20:70, 20:80] = 1
    label = np.zeros(image.shape, dtype=np.uint8)
    label[40:50, 40:50, 2] = 1
    for name, volume in (("img", image), ("brain", brain), ("lab", label)):
        nib.save(nib.Nifti1Image(volume, affine), tmp_path / f"{name}.nii.gz")
    (row,) = [r for r in extract_volume(tmp_path, _row("lab.nii.gz"), tmp_path / "out") if r["slice_index"] == 2]

    mask = brain_mask_slice(tmp_path / "brain.nii.gz", row)

    # Radiological display flips both axes: brain columns 30..80 mm, rows 20..80; eyes columns 10..25.
    def pixel(mm, origin):
        return int((mm - origin) / row["pixel_mm"])

    top, left = row["crop"]["top_mm"], row["crop"]["left_mm"]
    png = np.asarray(Image.open(tmp_path / "out" / row["image"]))
    assert mask.shape == (OUTPUT_SIZE, OUTPUT_SIZE)
    assert mask[pixel(21, top) : pixel(79, top), pixel(31, left) : pixel(79, left)].all()
    for row_mm in (62, 37):
        eye = pixel(row_mm, top), pixel(17, left)
        assert png[eye] == 255 and not mask[eye]
    assert abs(mask.sum() * row["pixel_mm"] ** 2 / (50 * 60) - 1) < 0.02


def test_components_closer_than_the_gap_share_one_box_over_their_own_pixels():
    label = np.zeros((60, 60), dtype=np.uint8)
    label[10:14, 10:14] = 1
    label[10:14, 17:21] = 1  # 3 mm gap: merged with the first
    label[30:34, 10:14] = 1  # 16 mm below: its own box
    label[50, 50] = 1  # 1 mm^2 alone: dropped

    boxes = lesion_groups(label, 1.0, 1.0, foreground_px=3600, gap_mm=5.0)

    assert [(b.row_min, b.col_min, b.row_max, b.col_max, b.area_px) for b in boxes] == [
        (10, 10, 13, 20, 32),
        (30, 10, 33, 13, 16),
    ]


def test_groups_below_a_tenth_of_a_percent_of_the_foreground_are_dropped():
    label = np.zeros((60, 60), dtype=np.uint8)
    label[10:13, 10:13] = 1  # 9 mm^2: kept against 3600 px of foreground, dropped against 10000
    assert len(lesion_groups(label, 1.0, 1.0, foreground_px=3600, gap_mm=5.0)) == 1
    assert lesion_groups(label, 1.0, 1.0, foreground_px=10000, gap_mm=5.0) == []


def test_size_bins_use_lower_edges():
    assert [size_bin(f) for f in (0.0, 0.0099, 0.01, 0.05, 0.5)] == ["xs", "xs", "s", "m", "l"]


def test_crop_keeps_a_lesion_outside_the_bright_foreground(tmp_path):
    affine = np.diag([1.0, 1.0, 3.0, 1.0])
    image = np.zeros((100, 100, 4), dtype=np.float32)
    image[40:60, 40:60] = 100.0
    label = np.zeros(image.shape, dtype=np.uint8)
    label[5:15, 5:15, 2] = 1  # dark lesion well outside the bright square
    nib.save(nib.Nifti1Image(image, affine), tmp_path / "img.nii.gz")
    nib.save(nib.Nifti1Image(label, affine), tmp_path / "lab.nii.gz")

    rows = extract_volume(tmp_path, _row("lab.nii.gz"), tmp_path / "out")

    ((x, y, w, h),) = next(r["boxes"] for r in rows if r["slice_index"] == 2)
    assert w > 0 and h > 0 and x + w <= OUTPUT_SIZE and y + h <= OUTPUT_SIZE


def test_key_slices_are_the_largest_lesion_extents_at_least_three_slices_apart():
    affine = np.diag([1.0, 1.0, 5.0, 1.0])
    image = np.zeros((100, 100, 12), dtype=np.float32)
    image[10:90, 10:90] = 100.0
    label = np.zeros(image.shape, dtype=np.uint8)
    for index, side in ((2, 12), (5, 30), (6, 34), (9, 20)):
        label[30 : 30 + side, 30 : 30 + side, index] = 1
    label[20:22, 20:22, 10] = 1  # 4 mm^2: under the minimum area, never a key slice

    chosen = choose_slices(image, label, affine, threshold=10.0, gap_mm=5.0, seed=0)

    assert [i for i, kind in chosen if kind == "lesion"] == [6, 9]
    assert [kind for _, kind in chosen].count("lesion_free") == 1


def test_wider_gap_merges_scattered_lesions_into_one_box():
    label = np.zeros((60, 60), dtype=np.uint8)
    label[10:14, 10:14] = 1
    label[10:14, 24:28] = 1  # 10 mm apart
    assert len(lesion_groups(label, 1.0, 1.0, foreground_px=3600, gap_mm=5.0)) == 2
    assert len(lesion_groups(label, 1.0, 1.0, foreground_px=3600, gap_mm=12.0)) == 1

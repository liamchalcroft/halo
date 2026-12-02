import nibabel as nib
import numpy as np
import pytest
from PIL import Image

from medimg.data.slices import get_slice, integer_labels, load_volume, render_png, window_ct


def _save(tmp_path, name, data, affine, header_zooms=None):
    image = nib.Nifti1Image(data, affine)
    if header_zooms is not None:
        image.header.set_zooms(header_zooms)
    path = tmp_path / name
    nib.save(image, path)
    return path


def test_axial_slice_of_las_volume_reads_spacing_and_orientation_from_affine(tmp_path):
    affine = np.diag([-0.7, 0.8, 2.5, 1.0])
    data = np.zeros((20, 30, 8), dtype=np.int16)
    data[3, 25, 4] = 1000
    path = _save(tmp_path, "las.nii.gz", data, affine, header_zooms=(9.0, 9.0, 9.0))

    cut = get_slice(path, None, axis=2, index=4)

    assert nib.load(path).header.get_zooms() == (9.0, 9.0, 9.0)
    assert nib.aff2axcodes(nib.load(path).affine) == ("L", "A", "S")
    assert cut.plane == "axial" and cut.obliquity_deg == pytest.approx(0.0)
    assert cut.voxel_axes == (1, 0) and cut.flipped == (True, False)
    assert (cut.row_spacing_mm, cut.col_spacing_mm) == pytest.approx((0.8, 0.7))
    np.testing.assert_allclose(cut.down, [0, -1, 0])
    np.testing.assert_allclose(cut.right, [-1, 0, 0])
    assert cut.orientation.endswith("image down = P, image right = L")
    row, col = np.argwhere(cut.image == 1000)[0]
    assert cut.voxel_index(row, col) == (3, 25, 4)


def test_oblique_coronal_stack_keeps_spacing_and_reports_obliquity(tmp_path):
    angle = np.radians(10.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    affine = np.eye(4)
    affine[:3, :3] = rotation @ np.diag([1.2, 3.0, 1.2])
    path = _save(tmp_path, "cor.nii.gz", np.zeros((16, 6, 16), dtype=np.int16), affine)

    cut = get_slice(path, None, axis=1, index=2)

    assert cut.plane == "coronal" and cut.obliquity_deg == pytest.approx(10.0)
    assert (cut.row_spacing_mm, cut.col_spacing_mm) == pytest.approx((1.2, 1.2))
    assert cut.orientation.endswith("image down = I, image right = L")


def test_label_area_in_mm2_and_render(tmp_path):
    affine = np.diag([0.5, 0.8, 3.0, 1.0])
    image = np.full((40, 40, 5), 40, dtype=np.int16)
    label = np.zeros((40, 40, 5), dtype=np.uint8)
    label[10:20, 5:11, 2] = 3
    image_path = _save(tmp_path, "img.nii.gz", image, affine)
    label_path = _save(tmp_path, "lab.nii.gz", label, affine)

    cut = get_slice(image_path, label_path, axis=2, index=2)

    assert (cut.label == 3).sum() * cut.pixel_area_mm2 == pytest.approx(10 * 6 * 0.5 * 0.8)
    render_png(cut, "CT", tmp_path / "slice.png")
    assert np.all(np.asarray(Image.open(tmp_path / "slice.png")) == 128)


def test_label_with_different_affine_is_refused(tmp_path):
    data = np.zeros((4, 4, 4), dtype=np.int16)
    image_path = _save(tmp_path, "img.nii.gz", data, np.eye(4))
    label_path = _save(tmp_path, "lab.nii.gz", data.astype(np.uint8), np.diag([-1.0, 1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="shape and affine"):
        get_slice(image_path, label_path, axis=2, index=0)


def test_window_ct_maps_abdomen_window_edges():
    np.testing.assert_array_equal(window_ct(np.array([-1000.0, -160.0, 240.0, 3000.0])), [0, 0, 255, 255])


def test_scaled_integer_labels_round_and_fractional_labels_are_refused(tmp_path):
    raw = np.array([-32768, 32767, -32768], dtype=np.int16)
    scaled = raw * (1 / 65535) + 0.5000076293945312
    np.testing.assert_array_equal(integer_labels(scaled, tmp_path), [0, 1, 0])
    with pytest.raises(ValueError, match="non-integer"):
        integer_labels(np.array([0.0, 0.4, 0.8]), tmp_path)


def test_binary_mask_with_a_fractional_scale_reads_as_zero_and_one(tmp_path):
    np.testing.assert_array_equal(integer_labels(np.array([0.0, 1 / 58, 0.0]), tmp_path), [0, 1, 0])
    with pytest.raises(ValueError, match="non-integer"):
        integer_labels(np.array([0.0, 0.3, 0.6]), tmp_path)


def test_trailing_singleton_axis_is_dropped(tmp_path):
    path = _save(tmp_path, "dwi.nii.gz", np.zeros((4, 5, 6, 1), dtype=np.int16), np.eye(4))
    assert load_volume(path).shape == (4, 5, 6)
    with pytest.raises(ValueError, match="not a 3D volume"):
        load_volume(_save(tmp_path, "4d.nii.gz", np.zeros((4, 5, 6, 2), dtype=np.int16), np.eye(4)))

import numpy as np
import pytest
from PIL import Image

from medimg.env.forger_slices import read_forger_slice


def _row(image: str, dataset: str = "ixi", split: str = "train") -> dict:
    return {"image": image, "dataset": dataset, "split": split, "sequence": "T2", "case_id": "IXI002-Guys-0828-T2"}


def _write(root, image: str, with_mask: bool = True) -> np.ndarray:
    pixels = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)
    mask = np.zeros((64, 64), np.uint8)
    mask[16:48, 8:56] = 255
    for folder, array in (("slices", pixels), ("brain_masks", mask))[: 2 if with_mask else 1]:
        (root / folder / image).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(root / folder / image)
    return pixels


def test_a_train_slice_is_read_with_its_brain_mask(tmp_path):
    pixels = _write(tmp_path, "ixi/train/IXI002-Guys-0828-T2_z060.png")
    forger_slice = read_forger_slice(_row("ixi/train/IXI002-Guys-0828-T2_z060.png"), tmp_path)
    assert np.array_equal(forger_slice.image, pixels)
    assert forger_slice.brain_mask.sum() == 32 * 48 and forger_slice.brain_mask[16:48, 8:56].all()
    assert forger_slice.sequence == "T2"


@pytest.mark.parametrize(
    ("image", "dataset", "split"),
    [
        ("ixi/dev/IXI002-Guys-0828-T2_z060.png", "ixi", "dev"),
        ("ixi/test/IXI002-Guys-0828-T2_z060.png", "ixi", "test"),
        ("ixi/dev/IXI002-Guys-0828-T2_z060.png", "ixi", "train"),
        ("ixi/train/IXI002-Guys-0828-T2_z060.png", "ixi", "dev"),
        ("soop/train/sub-1_T2w_z060.png", "soop", "train"),
    ],
)
def test_anything_but_an_ixi_train_slice_is_refused(tmp_path, image, dataset, split):
    _write(tmp_path, image)
    with pytest.raises(ValueError, match="renders only ixi/train"):
        read_forger_slice(_row(image, dataset, split), tmp_path)


def test_a_slice_without_its_brain_mask_is_refused(tmp_path):
    _write(tmp_path, "ixi/train/IXI002-Guys-0828-T2_z060.png", with_mask=False)
    with pytest.raises(FileNotFoundError):
        read_forger_slice(_row("ixi/train/IXI002-Guys-0828-T2_z060.png"), tmp_path)

import io
import json
import tarfile

import nibabel as nib
import numpy as np
import pytest

from medimg.data import brain_download, fresh_items
from medimg.eval import contract

TERMS = contract.load()


def slice_row(image: str, dataset: str, boxes: int, patient: str = "sub-9001") -> dict:
    return {
        "image": image,
        "dataset": dataset,
        "patient_id": patient,
        "sequence": "DWI",
        "box_count": boxes,
        "boxes": [[10, 10, 5, 5]] * boxes,
    }


def test_every_dev_and_test_patient_is_excluded():
    excluded = fresh_items.brain_v3b_patients()
    names = {p.split("/", 1)[1] for p in excluded}
    for split in ("dev_patients", "test_patients"):
        assert set(contract.read_ids(TERMS["splits"][split])) <= names


def test_selection_holds_the_negative_fraction_and_takes_half_of_it_from_ixi():
    rows = [slice_row(f"soop/fresh/l{i}.png", "soop", 1) for i in range(100)]
    rows += [slice_row(f"soop/fresh/f{i}.png", "soop", 0) for i in range(30)]
    rows += [slice_row(f"ixi/fresh/n{i}.png", "ixi", 0) for i in range(30)]
    chosen = fresh_items.select(rows, 100, seed=0)
    assert len(chosen) == 100
    assert sum(not r["box_count"] for r in chosen) == round(100 * fresh_items.NEGATIVE_FRACTION)
    assert sum(r["dataset"] == "ixi" for r in chosen) == round(100 * fresh_items.NEGATIVE_FRACTION) // 2
    assert fresh_items.select(rows, 100, seed=1) != chosen


def test_selection_fills_lesion_free_slices_from_ixi_when_soop_has_none_and_refuses_too_few():
    rows = [slice_row(f"soop/fresh/l{i}.png", "soop", 1) for i in range(40)]
    rows += [slice_row(f"ixi/fresh/n{i}.png", "ixi", 0) for i in range(20)]
    assert sum(r["dataset"] == "ixi" for r in fresh_items.select(rows, 50, seed=0)) == 11
    with pytest.raises(ValueError, match="slices for --n 80"):
        fresh_items.select(rows, 80, seed=0)


def test_a_fresh_set_places_as_external_and_a_test_patient_is_refused(tmp_path):
    slices = tmp_path / "slices"
    manifest = [slice_row("soop/fresh/a.png", "soop", 1), slice_row("ixi/fresh/b.png", "ixi", 0, "IXI999")]
    for row in manifest:
        (slices / row["image"]).parent.mkdir(parents=True, exist_ok=True)
        (slices / row["image"]).write_bytes(b"png")
    meta = fresh_items.write_set(tmp_path / "set", slices, manifest, seed=3)
    assert meta["rows"] == 2 and meta["name"] == "brain-fresh-s3-n2"
    rows = [json.loads(line) for line in (tmp_path / "set" / "rows.jsonl").read_text().splitlines()]
    assert rows[0] == {
        "case": "sub-9001",
        "gold": [[10, 10, 5, 5]],
        "image": "images/soop/fresh/a.png",
        "sequence": "DWI",
    }
    test_patient = contract.read_ids(TERMS["splits"]["test_patients"])[0]
    with pytest.raises(ValueError, match="not external"):
        fresh_items.write_set(tmp_path / "bad", slices, [slice_row("soop/fresh/a.png", "soop", 1, test_patient)], 0)


def test_the_ixi_stream_takes_only_subjects_brain_v3b_never_downloaded(tmp_path, monkeypatch):
    subjects = [f"IXI{i:03d}" for i in range(200)]
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for subject in subjects:
            info = tarfile.TarInfo(f"{subject}-HH-0001-T2.nii.gz")
            info.size = 3
            archive.addfile(info, io.BytesIO(b"nii"))
    buffer.seek(0)
    monkeypatch.setattr(fresh_items.urllib.request, "urlopen", lambda url, timeout: buffer)
    excluded = {"ixi/IXI005"}
    taken = fresh_items.fetch_ixi(tmp_path, "T2", seed=0, excluded=excluded, volumes=10)
    assert len(taken) == 10
    assert not any(brain_download.is_ixi_kept(s) or f"ixi/{s}" in excluded for s in taken)
    assert all(int(fresh_items.rank(0, s), 16) % fresh_items.IXI_TAKE_ONE_IN == 0 for s in taken)
    assert sorted(p.name.split("-")[0] for p in (tmp_path / "ixi" / "T2").iterdir()) == taken


def test_a_soop_subject_is_kept_only_with_a_lesion_and_labelled_with_the_union_of_its_masks(tmp_path, monkeypatch):
    affine = np.eye(4)
    volumes = {}
    for subject, main_voxel in (("sub-1", (1, 1, 1)), ("sub-2", None)):
        folder = f"derivatives/lesion_masks/{subject}/dwi/{subject}_space-TRACE_desc-lesion"
        for kind, voxel in (("", main_voxel), ("Chronic", (3, 3, 3))):
            mask = np.zeros((5, 5, 5), np.uint8)
            if voxel:
                mask[voxel] = 1
            volumes[f"{folder}{kind}_mask.nii.gz"] = mask
        for rec in ("TRACE", "ADC"):
            volumes[f"{subject}/dwi/{subject}_rec-{rec}_dwi.nii.gz"] = np.ones((5, 5, 5), np.float32)
    fetched = []

    def fetch(keys, dest, prefix):
        for key in keys:
            fetched.append(key.removeprefix(prefix))
            (dest / key.removeprefix(prefix)).parent.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(volumes[key.removeprefix(prefix)], affine), dest / key.removeprefix(prefix))

    monkeypatch.setattr(brain_download, "fetch_openneuro", fetch)
    mask_keys = {fresh_items.SOOP + k for k in volumes if k.startswith("derivatives")}
    assert not fresh_items.fetch_soop_subject(tmp_path, "sub-2", mask_keys)
    assert not any("sub-2/dwi/sub-2_rec" in k for k in fetched)
    assert fresh_items.fetch_soop_subject(tmp_path, "sub-1", mask_keys)
    union = tmp_path / "soop/derivatives/lesion_masks/sub-1/dwi/sub-1_space-TRACE_desc-lesionUnion_mask.nii.gz"
    assert sorted(map(tuple, np.argwhere(np.asanyarray(nib.load(union).dataobj)))) == [(1, 1, 1), (3, 3, 3)]
    assert {c.case_id for c in fresh_items.soop_cases(tmp_path)} == {"sub-1_DWI", "sub-1_ADC"}

"""Convert ReMIND pre-operative MR series and their tumour DICOM-SEGs (public NCI IDC bucket) to NIfTI pairs.

ReMIND SEGs are not stored on their referenced series' voxel grid (some are resampled to 0.7 mm or cropped),
so each SEG is resampled into the MR grid through world coordinates, which requires a shared frame of reference.
"""

from pathlib import Path

import highdicom as hd
import nibabel as nib
import numpy as np
import pydicom
from idc_index import IDCClient
from scipy import ndimage

from medimg.data.sources import REMIND_SEQUENCES

PRE_OP_TUMOUR_SEG = "tumor seg - MR ref: "
# A resampled mask whose volume differs from the SEG's by more than this fraction is refused as misaligned.
MAX_VOLUME_CHANGE = 0.2
LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


def remind_sequence(description: str) -> str | None:
    return next((name for key, name in REMIND_SEQUENCES if key in description), None)


def remind_pairs(client: IDCClient) -> list[dict]:
    """Each pre-operative tumour SEG with the one MR series of its study named as its reference, for the
    sequences in REMIND_SEQUENCES; raises if a reference name is missing or ambiguous in its study."""
    index = client.index[client.index["collection_id"] == "remind"]
    segs = index[(index["Modality"] == "SEG") & index["SeriesDescription"].str.startswith(PRE_OP_TUMOUR_SEG)]
    pairs = []
    for seg in segs.itertuples():
        description = seg.SeriesDescription.removeprefix(PRE_OP_TUMOUR_SEG)
        sequence = remind_sequence(description)
        if sequence is None:
            continue
        mr = index[
            (index["StudyInstanceUID"] == seg.StudyInstanceUID)
            & (index["Modality"] == "MR")
            & (index["SeriesDescription"] == description)
        ]
        if len(mr) != 1:
            raise ValueError(f"{seg.PatientID}: {len(mr)} MR series named {description!r} in the SEG's study")
        pairs.append(
            {
                "patient_id": seg.PatientID,
                "sequence": sequence,
                "description": description,
                "seg_uid": seg.SeriesInstanceUID,
                "mr_uid": mr.SeriesInstanceUID.iloc[0],
                "source_doi": seg.source_DOI,
            }
        )
    return pairs


def convert_pair(seg_dir: Path, mr_dir: Path, image_out: Path, label_out: Path) -> dict:
    """Write the MR series and its SEG (union of segments, resampled nearest-neighbour onto the MR grid) as
    RAS NIfTI; raises ValueError on a frame-of-reference mismatch or a volume change over MAX_VOLUME_CHANGE."""
    seg = hd.seg.segread(next(seg_dir.rglob("*.dcm")))
    series = [pydicom.dcmread(p) for p in sorted(mr_dir.rglob("*.dcm"))]
    if seg.FrameOfReferenceUID != series[0].FrameOfReferenceUID:
        raise ValueError(f"{seg_dir.name}: SEG and MR frames of reference differ")
    mr = hd.get_volume_from_series(series)
    tumour = seg.get_volume(combine_segments=True)
    to_seg = np.linalg.inv(tumour.affine) @ mr.affine
    mask = (tumour.array > 0).astype(np.uint8)
    label = ndimage.affine_transform(mask, to_seg[:3, :3], to_seg[:3, 3], output_shape=mr.shape, order=0)
    seg_ml = mask.sum() * abs(np.linalg.det(tumour.affine[:3, :3])) / 1000
    label_ml = label.sum() * abs(np.linalg.det(mr.affine[:3, :3])) / 1000
    if abs(label_ml / seg_ml - 1) > MAX_VOLUME_CHANGE:
        raise ValueError(f"{seg_dir.name}: tumour is {seg_ml:.1f} mL in the SEG but {label_ml:.1f} mL on the MR grid")
    image_out.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(mr.array.astype(np.float32), LPS_TO_RAS @ mr.affine), image_out)
    nib.save(nib.Nifti1Image(label, LPS_TO_RAS @ mr.affine), label_out)
    return {"seg_ml": round(float(seg_ml), 2), "label_ml": round(float(label_ml), 2)}

"""The real-scan datasets: where each one's cases sit under the data root, its label map and its patients."""

import csv
import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

AMOS_LICENCE = "CC-BY-4.0 (Zenodo 7262581; the archive's dataset.json states CC-BY-SA-4.0)"
TOTALSEGMENTATOR_LICENCE = "CC-BY-4.0 (Zenodo 10047263, TotalSegmentator v2.0.1 small subset)"
ISLES22_LICENCE = "CC-BY-4.0 (Zenodo 7960856, ISLES 2022)"
MSD_BRAIN_LICENCE = "CC-BY-SA-4.0 (Medical Segmentation Decathlon Task01_BrainTumour, s3://msd-for-monai)"
MSLESSEG_LICENCE = "CC-BY-4.0 (figshare 10.6084/m9.figshare.27919209, MSLesSeg)"
IXI_LICENCE = "CC-BY-SA-3.0 (IXI, brain-development.org)"
SOOP_LICENCE = "CC0-1.0 (OpenNeuro ds004889, Stroke Outcome Optimization Project)"
ARC_LICENCE = "CC0-1.0 (OpenNeuro ds004884, Aphasia Recovery Cohort)"
REMIND_LICENCE = "CC-BY-4.0 (TCIA ReMIND, doi:10.7937/3rag-d070, via NCI IDC; attribution required)"
# ReMIND series description substring -> sequence, first match wins (FLAIR descriptions also contain "T2").
REMIND_SEQUENCES = (("T1_postcontrast", "T1c"), ("FLAIR", "FLAIR"), ("T2", "T2"))
MSD_BRAIN_SEQUENCES = {"FLAIR": "FLAIR", "T1w": "T1", "t1gd": "T1c", "T2w": "T2"}


@dataclass(frozen=True)
class Case:
    dataset: str
    case_id: str
    patient_id: str
    modality: str
    source_split: str
    image: Path
    label: Path | None
    label_names: dict[int, str]
    licence: str
    sequence: str | None = None


def amos_cases(root: Path) -> list[Case]:
    """AMOS22 labelled-split images on disk; a case without its label file gets `label=None`.

    AMOS case ids are not patients: repeat scans share birth date, sex and site in the release's metadata
    CSV, so the patient id hashes that triple. It may merge distinct patients, never split one.
    """
    base = root / "amos22"
    labels = {int(k): v for k, v in json.loads((base / "dataset.json").read_text())["labels"].items() if k != "0"}
    with (root / "manifests" / "amos_labeled_data_meta_0000_0599.csv").open() as f:
        patients = {
            int(r["amos_id"]): hashlib.sha256(
                f"{r["Patient's Birth Date"]}|{r["Patient's Sex"]}|{r['Site']}".encode()
            ).hexdigest()[:12]
            for r in csv.DictReader(f)
        }
    cases = []
    for split in ("Tr", "Va"):
        for image in sorted((base / f"images{split}").glob("amos_*.nii.gz")):
            number = int(re.fullmatch(r"amos_(\d{4})\.nii\.gz", image.name).group(1))
            label = base / f"labels{split}" / image.name
            cases.append(
                Case(
                    dataset="amos22",
                    case_id=image.name.removesuffix(".nii.gz"),
                    patient_id=f"amos-{patients[number]}",
                    modality="CT" if number < 500 else "MR",
                    source_split=split,
                    image=image.relative_to(root),
                    label=label.relative_to(root) if label.exists() else None,
                    label_names=labels,
                    licence=AMOS_LICENCE,
                )
            )
    return cases


def totalsegmentator_cases(root: Path) -> list[Case]:
    """TotalSegmentator subjects on disk; the per-structure masks are not merged into a label map yet."""
    base = root / "totalsegmentator"
    with (root / "manifests" / "ts_meta.csv").open(encoding="utf-8-sig") as f:
        splits = {r["image_id"]: r["split"] for r in csv.DictReader(f, delimiter=";")}
    return [
        Case(
            dataset="totalsegmentator",
            case_id=image.parent.name,
            patient_id=image.parent.name,
            modality="CT",
            source_split=splits[image.parent.name],
            image=image.relative_to(root),
            label=None,
            label_names={},
            licence=TOTALSEGMENTATOR_LICENCE,
        )
        for image in sorted(base.glob("s*/ct.nii.gz"))
    ]


def isles22_cases(root: Path) -> list[Case]:
    """ISLES 2022 DWI, ADC and FLAIR per scan. The infarct mask is in DWI space and fits ADC too; FLAIR is
    acquired in its own space and gets `label=None`."""
    base = root / "isles22" / "ISLES-2022"
    cases = []
    for mask in sorted(base.glob("derivatives/sub-*/ses-*/*_msk.nii.gz")):
        subject, session = mask.parent.parent.name, mask.parent.name
        stem = mask.name.removesuffix("_msk.nii.gz")
        scan = base / subject / session
        images = {"DWI": scan / "dwi" / f"{stem}_dwi.nii.gz", "ADC": scan / "dwi" / f"{stem}_adc.nii.gz"}
        images["FLAIR"] = scan / "anat" / f"{stem}_FLAIR.nii.gz"
        for sequence, image in images.items():
            cases.append(
                Case(
                    dataset="isles22",
                    case_id=f"{stem}_{sequence}",
                    patient_id=subject,
                    modality="MR",
                    source_split="train",
                    image=image.relative_to(root),
                    label=None if sequence == "FLAIR" else mask.relative_to(root),
                    label_names={1: "infarct"},
                    licence=ISLES22_LICENCE,
                    sequence=sequence,
                )
            )
    return cases


def msd_brain_cases(root: Path) -> list[Case]:
    """MSD Task01 labelled cases, one case per channel of the 4D image, read from the per-channel files
    that `brain_download.split_msd_channels` writes. MSD gives no patient ids, so each case is a patient."""
    base = root / "msd_brain"
    labels = {int(k): v for k, v in json.loads((base / "dataset.json").read_text())["labels"].items() if k != "0"}
    return [
        Case(
            dataset="msd_brain",
            case_id=f"{label.name.removesuffix('.nii.gz')}_{sequence}",
            patient_id=label.name.removesuffix(".nii.gz"),
            modality="MR",
            source_split="Tr",
            image=(base / "channels" / f"{label.name.removesuffix('.nii.gz')}_{sequence}.nii.gz").relative_to(root),
            label=label.relative_to(root),
            label_names=labels,
            licence=MSD_BRAIN_LICENCE,
            sequence=sequence,
        )
        for label in sorted((base / "labelsTr").glob("BRATS_*.nii.gz"))
        for sequence in MSD_BRAIN_SEQUENCES.values()
    ]


def mslesseg_cases(root: Path) -> list[Case]:
    """MSLesSeg FLAIR, T1 and T2 per timepoint, co-registered with the lesion mask (annotated on FLAIR).

    Training patients have timepoint folders `T1`, `T2`, ... (not sequences); test patients have one scan.
    """
    base = root / "mslesseg" / "MSLesSeg Dataset"
    cases = []
    for mask in sorted(base.glob("*/P*/**/*_MASK.nii.gz")):
        split, patient = mask.relative_to(base).parts[:2]
        stem = mask.name.removesuffix("_MASK.nii.gz")
        for sequence in ("FLAIR", "T1", "T2"):
            cases.append(
                Case(
                    dataset="mslesseg",
                    case_id=f"{stem}_{sequence}",
                    patient_id=patient,
                    modality="MR",
                    source_split=split,
                    image=mask.with_name(f"{stem}_{sequence}.nii.gz").relative_to(root),
                    label=mask.relative_to(root),
                    label_names={1: "lesion"},
                    licence=MSLESSEG_LICENCE,
                    sequence=sequence,
                )
            )
    return cases


def ixi_cases(root: Path) -> list[Case]:
    """IXI healthy-subject T1 and T2 volumes on disk; no labels."""
    return [
        Case(
            dataset="ixi",
            case_id=image.name.removesuffix(".nii.gz"),
            patient_id=image.name.split("-")[0],
            modality="MR",
            source_split="all",
            image=image.relative_to(root),
            label=None,
            label_names={},
            licence=IXI_LICENCE,
            sequence=image.parent.name,
        )
        for image in sorted((root / "ixi").glob("T[12]/IXI*-T[12].nii.gz"))
    ]


def soop_cases(root: Path) -> list[Case]:
    """SOOP DWI TRACE and ADC per downloaded subject, labelled with the union of its lesion, acute and chronic
    masks in TRACE space (`brain_download.union_soop_masks`); unstripped."""
    base = root / "soop"
    cases = []
    for mask in sorted(base.glob("derivatives/lesion_masks/sub-*/dwi/*_space-TRACE_desc-lesionUnion_mask.nii.gz")):
        subject = mask.parent.parent.name
        for sequence, rec in (("DWI", "TRACE"), ("ADC", "ADC")):
            cases.append(
                Case(
                    dataset="soop",
                    case_id=f"{subject}_{sequence}",
                    patient_id=subject,
                    modality="MR",
                    source_split="all",
                    image=(base / subject / "dwi" / f"{subject}_rec-{rec}_dwi.nii.gz").relative_to(root),
                    label=mask.relative_to(root),
                    label_names={1: "lesion"},
                    licence=SOOP_LICENCE,
                    sequence=sequence,
                )
            )
    return cases


def arc_cases(root: Path) -> list[Case]:
    """ARC chronic-stroke T2w scans with the lesion mask drawn on them; unstripped."""
    base = root / "arc"
    masks = base / "derivatives" / "lesion_masks"
    return [
        Case(
            dataset="arc",
            case_id=mask.name.removesuffix("_desc-lesion_mask.nii.gz"),
            patient_id=mask.relative_to(masks).parts[0],
            modality="MR",
            source_split="all",
            image=(base / mask.relative_to(masks).parent / mask.name.replace("_desc-lesion_mask", "")).relative_to(
                root
            ),
            label=mask.relative_to(root),
            label_names={1: "lesion"},
            licence=ARC_LICENCE,
            sequence="T2",
        )
        for mask in sorted(masks.glob("sub-*/ses-*/anat/*_T2w_desc-lesion_mask.nii.gz"))
    ]


def remind_cases(root: Path) -> list[Case]:
    """ReMIND pre-operative MR series with the tumour SEG resampled onto them (`remind.convert_pair`); unstripped."""
    base = root / "remind"
    return [
        Case(
            dataset="remind",
            case_id=f"{label.parent.parent.name}_{label.name.removesuffix('_tumour.nii.gz')}",
            patient_id=label.parent.parent.name,
            modality="MR",
            source_split="all",
            image=label.with_name(label.name.replace("_tumour", "")).relative_to(root),
            label=label.relative_to(root),
            label_names={1: "tumour"},
            licence=REMIND_LICENCE,
            sequence=label.parent.name,
        )
        for label in sorted(base.glob("*/*/*_tumour.nii.gz"))
    ]


SOURCES: dict[str, Callable[[Path], list[Case]]] = {
    "amos22": amos_cases,
    "totalsegmentator": totalsegmentator_cases,
    "isles22": isles22_cases,
    "msd_brain": msd_brain_cases,
    "mslesseg": mslesseg_cases,
    "ixi": ixi_cases,
    "soop": soop_cases,
    "arc": arc_cases,
    "remind": remind_cases,
}

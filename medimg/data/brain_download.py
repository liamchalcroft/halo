"""Fetch the public brain MRI datasets into the data-root layout that `sources` reads, and the NOVA eval set."""

import csv
import hashlib
import json
import shutil
import tarfile
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image

from medimg.data.slices import AFFINE_ATOL_MM, integer_labels, load_volume
from medimg.data.sources import MSD_BRAIN_SEQUENCES
from medimg.eval.eval_set import NOVA_REPO

ISLES22_URL = "https://zenodo.org/api/records/7960856/files/ISLES-2022.zip/content"
MSLESSEG_URL = "https://ndownloader.figshare.com/files/52771814"
MSD_BRAIN_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"
IXI_URL = "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-{sequence}.tar"
NOVA_LICENCE = "CC-BY-NC-SA-4.0 (HF c-i-ber/Nova; evaluation only, never train on it)"
NOVA_IMAGES = 906
NOVA_BOXES = 1068
# A subject is kept when its id hashes to 0 mod this, about 145 of IXI's ~580 subjects.
IXI_KEEP_ONE_IN = 4
OPENNEURO_BUCKET = "https://s3.amazonaws.com/openneuro.org"
# SOOP subjects with a non-empty lesion mask kept (lowest id hashes), so stroke does not dominate.
SOOP_PATIENTS = 400


def fetch(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response, dest.open("wb") as f:
        shutil.copyfileobj(response, f, length=1 << 22)
        expected = response.headers.get("Content-Length")
    if expected is not None and dest.stat().st_size != int(expected):
        raise OSError(f"{url}: got {dest.stat().st_size} bytes of {expected}")
    return dest


def _hash_rank(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def list_openneuro(prefix: str) -> list[str]:
    """Every key under `prefix` in the public OpenNeuro bucket (anonymous S3 ListObjectsV2, paginated)."""
    keys, token = [], None
    namespace = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    while True:
        query = {"list-type": "2", "prefix": prefix} | ({"continuation-token": token} if token else {})
        with urllib.request.urlopen(f"{OPENNEURO_BUCKET}?{urllib.parse.urlencode(query)}", timeout=120) as response:
            page = ET.fromstring(response.read())
        keys += [k.text for k in page.iterfind("s3:Contents/s3:Key", namespace)]
        token = page.findtext("s3:NextContinuationToken", namespaces=namespace)
        if not token:
            return keys


def fetch_openneuro(keys: list[str], dest: Path, strip_prefix: str) -> None:
    """Download each key to `dest` / (key without `strip_prefix`), 16 at a time."""
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda k: fetch(f"{OPENNEURO_BUCKET}/{k}", dest / k.removeprefix(strip_prefix)), keys))


def download_soop(root: Path, scratch: Path) -> int:
    """SOOP (ds004889) TRACE and ADC with the lesion mask, for SOOP_PATIENTS subjects whose mask is non-empty."""
    prefix = "ds004889/"
    masks = [
        k
        for k in list_openneuro(f"{prefix}derivatives/lesion_masks/")
        if k.endswith("_space-TRACE_desc-lesion_mask.nii.gz")
    ]
    fetch_openneuro(masks, scratch, prefix)
    lesioned = [k for k in masks if np.asanyarray(nib.load(scratch / k.removeprefix(prefix)).dataobj).any()]
    chosen = sorted(lesioned, key=lambda k: _hash_rank(k.split("/")[3]))[:SOOP_PATIENTS]
    images = [
        f"{prefix}{s}/dwi/{s}_rec-{r}_dwi.nii.gz" for s in (k.split("/")[3] for k in chosen) for r in ("TRACE", "ADC")
    ]
    fetch_openneuro(chosen + images, root / "soop", prefix)
    return len(lesioned)


def union_soop_masks(root: Path) -> dict:
    """Fetch the acute and chronic masks of the downloaded SOOP subjects and write each subject's union of
    desc-lesion, lesionAcute and lesionChronic as a binary desc-lesionUnion mask; return how many have a
    chronic mask. Raises ValueError when a subject's masks differ in grid."""
    prefix = "ds004889/"
    masks = root / "soop" / "derivatives" / "lesion_masks"
    subjects = sorted(p.name for p in masks.glob("sub-*"))
    wanted = {f"_desc-lesion{kind}_mask.nii.gz" for kind in ("Acute", "Chronic")}
    keys = list_openneuro(f"{prefix}derivatives/lesion_masks/")
    fetch_openneuro(
        [k for k in keys if k.split("/")[3] in set(subjects) and k.endswith(tuple(wanted))], root / "soop", prefix
    )
    chronic = 0
    for subject in subjects:
        folder = masks / subject / "dwi"
        parts = [
            load_volume(folder / f"{subject}_space-TRACE_desc-lesion{kind}_mask.nii.gz")
            for kind in ("", "Acute", "Chronic")
            if (folder / f"{subject}_space-TRACE_desc-lesion{kind}_mask.nii.gz").exists()
        ]
        reference = parts[0]
        for part in parts[1:]:
            if part.shape != reference.shape or not np.allclose(part.affine, reference.affine, atol=AFFINE_ATOL_MM):
                raise ValueError(f"{subject}: SOOP lesion masks are on different grids")
        union = np.any([integer_labels(np.asanyarray(m.dataobj), folder) != 0 for m in parts], axis=0)
        nib.save(
            nib.Nifti1Image(union.astype(np.uint8), reference.affine),
            folder / f"{subject}_space-TRACE_desc-lesionUnion_mask.nii.gz",
        )
        chronic += (folder / f"{subject}_space-TRACE_desc-lesionChronic_mask.nii.gz").exists()
    return {"subjects": len(subjects), "with_chronic_mask": chronic}


def download_arc(root: Path) -> int:
    """ARC (ds004884) lesion masks and the native T2w each was drawn on."""
    prefix = "ds004884/"
    masks = [
        k for k in list_openneuro(f"{prefix}derivatives/lesion_masks/") if k.endswith("_T2w_desc-lesion_mask.nii.gz")
    ]
    images = [
        prefix + k.removeprefix(f"{prefix}derivatives/lesion_masks/").replace("_desc-lesion_mask", "") for k in masks
    ]
    fetch_openneuro(masks + images, root / "arc", prefix)
    return len(masks)


def unzip(url: str, scratch: Path, dest: Path) -> None:
    with zipfile.ZipFile(fetch(url, scratch / "download.zip")) as archive:
        archive.extractall(dest, members=[n for n in archive.namelist() if not n.endswith(".DS_Store")])


def download_isles22(root: Path, scratch: Path) -> None:
    unzip(ISLES22_URL, scratch, root / "isles22")


def download_mslesseg(root: Path, scratch: Path) -> None:
    unzip(MSLESSEG_URL, scratch, root / "mslesseg")


def _stream_tar(url: str, keep) -> int:
    """Stream a remote tar once, writing each regular member that `keep(name)` maps to a path; return the count."""
    written = 0
    with urllib.request.urlopen(url, timeout=120) as response, tarfile.open(fileobj=response, mode="r|") as archive:
        for member in archive:
            dest = keep(member.name) if member.isfile() else None
            if dest is None:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as src, dest.open("wb") as f:
                shutil.copyfileobj(src, f, length=1 << 22)
            written += 1
    return written


def download_msd_brain(root: Path) -> int:
    """Labelled training images, labels and dataset.json of Task01; AppleDouble `._*` entries are skipped."""
    base = root / "msd_brain"

    def keep(name: str) -> Path | None:
        parts = Path(name).parts
        if parts[-1].startswith("._"):
            return None
        if parts[-1] == "dataset.json" or (len(parts) == 3 and parts[1] in ("imagesTr", "labelsTr")):
            return base.joinpath(*parts[1:])
        return None

    return _stream_tar(MSD_BRAIN_URL, keep)


def split_msd_channels(root: Path, case: str) -> None:
    """Write each channel of one MSD 4D image as its own 3D volume under `msd_brain/channels`."""
    base = root / "msd_brain"
    modalities = json.loads((base / "dataset.json").read_text())["modality"]
    image = nib.load(base / "imagesTr" / f"{case}.nii.gz")
    data = np.asanyarray(image.dataobj)
    if data.ndim != 4 or data.shape[3] != len(modalities):
        raise ValueError(f"{case}: expected 4D with {len(modalities)} channels, got shape {data.shape}")
    (base / "channels").mkdir(exist_ok=True)
    for channel, name in modalities.items():
        header = image.header.copy()
        header.set_data_shape(data.shape[:3])
        out = nib.Nifti1Image(data[..., int(channel)], image.affine, header)
        nib.save(out, base / "channels" / f"{case}_{MSD_BRAIN_SEQUENCES[name]}.nii.gz")


def is_ixi_kept(subject: str) -> bool:
    return int(hashlib.sha256(subject.encode()).hexdigest(), 16) % IXI_KEEP_ONE_IN == 0


def download_ixi(root: Path, sequence: str) -> int:
    def keep(name: str) -> Path | None:
        name = Path(name).name
        return root / "ixi" / sequence / name if is_ixi_kept(name.split("-")[0]) else None

    return _stream_tar(IXI_URL.format(sequence=sequence), keep)


def download_nova(root: Path) -> dict:
    """Snapshot the NOVA repo under `nova/hf` and write `nova/manifest.jsonl`, one row per image with its
    gold [x, y, w, h] boxes; raises unless the counts match the published 906 images and 1068 boxes."""
    base = root / "nova"
    hf = base / "hf"
    snapshot_download(NOVA_REPO, repo_type="dataset", local_dir=hf)
    boxes = defaultdict(list)
    with (hf / "bboxes_gold.csv").open() as f:
        for r in csv.DictReader(f):
            boxes[r["filename"]].append([float(r[k]) for k in ("x", "y", "width", "height")])
    with (hf / "captions.csv").open() as f:
        captions = {r["filename"]: r["caption"] for r in csv.DictReader(f)}
    with (hf / "case_metadata.csv").open() as f:
        cases = {r["case_id"]: r for r in csv.DictReader(f)}
    images = sorted((hf / "images").glob("case*.png"))
    rows = []
    for path in images:
        size = Image.open(path).size
        case_id = path.stem.split("_")[0]
        rows.append(
            {
                "image": str(path.relative_to(base)),
                "case_id": case_id,
                "width": size[0],
                "height": size[1],
                "boxes": boxes.get(path.name, []),
                "box_count": len(boxes.get(path.name, [])),
                "caption": captions.get(path.name),
                "final_diagnosis": cases[case_id]["final_diagnosis"],
                "licence": NOVA_LICENCE,
            }
        )
    unmatched = set(boxes) - {p.name for p in images}
    total = sum(r["box_count"] for r in rows)
    if len(rows) != NOVA_IMAGES or total != NOVA_BOXES or unmatched:
        raise ValueError(f"NOVA: {len(rows)} images, {total} boxes, boxes for missing images {sorted(unmatched)}")
    with (base / "manifest.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return {
        "images": len(rows),
        "boxes": total,
        "images_without_boxes": sum(r["box_count"] == 0 for r in rows),
        "sizes": sorted({f"{r['width']}x{r['height']}" for r in rows}),
    }

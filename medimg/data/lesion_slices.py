"""Sample axial slices of an indexed volume across lesion-size bins and render them as square PNGs with boxes.

Each slice is percentile-windowed, cropped to a square about its head/brain foreground (plus CROP_MARGIN,
keeping the in-plane aspect ratio in millimetres) and resampled to OUTPUT_SIZE x OUTPUT_SIZE. Boxes are
[x, y, w, h] pixel rectangles in that frame: x right, y down, the outer edges of the lesion pixels rounded
outwards. A slice pixel (r, c) lands at x = ((c + 0.5) * col_spacing_mm - left_mm) / pixel_mm, likewise y.
"""

import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from medimg.data.boxes import Box, bounding_boxes
from medimg.data.slices import Slice, get_slice, integer_labels, load_volume, window_percentile

OUTPUT_SIZE = 480
# Components smaller than this in-plane area are dropped: below ~2.5 mm across, a box is mostly label noise.
MIN_COMPONENT_MM2 = 5.0
# Radiologist-style boxes: lesion components closer than the merge gap share one box, and a merged group
# smaller than max(MIN_COMPONENT_MM2, MIN_GROUP_FRACTION of the foreground area) is dropped. Scattered MS
# lesions are read as clusters, so MSLesSeg merges over a wider gap.
MERGE_GAP_MM = 5.0
MERGE_GAP_MM_BY_DATASET = {"mslesseg": 12.0}
MIN_GROUP_FRACTION = 0.001
# The crop square's side is the foreground box's longer side plus this fraction of it on each side.
CROP_MARGIN = 0.08
# Lower edges of the size bins, on the largest box's area as a fraction of the slice's head/brain area.
SIZE_BINS = {"xs": 0.0, "s": 0.01, "m": 0.04, "l": 0.12}
# Key images: the slices with the largest union of lesion boxes, at least KEY_SLICE_GAP slices apart, among
# slices whose largest box is out of the "xs" size bin.
KEY_SLICES = 2
KEY_SLICE_GAP = 3
LESION_FREE_SLICES = 1
NORMAL_SLICES = 4
# Foreground is the hole-filled region brighter than this fraction of the volume's 99th percentile.
FOREGROUND_FRACTION_OF_P99 = 0.1
# Lesion-free and normal slices come from slices whose foreground is at least this share of the largest,
# lying this many mm below the top of the head: brain, not skull base or neck, in unstripped volumes.
MIN_FOREGROUND_OF_LARGEST = 0.5
DEPTH_BELOW_VERTEX_MM = (15.0, 110.0)


def axial_axis(affine: np.ndarray) -> int:
    columns = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)
    return int(np.argmax(np.abs(columns[2])))


def drop_small_lesions(label: np.ndarray, row_mm: float, col_mm: float) -> np.ndarray:
    """Zero the 8-connected components of the lesion (any nonzero label) smaller than MIN_COMPONENT_MM2."""
    components, _ = ndimage.label(label != 0, ndimage.generate_binary_structure(2, 2))
    small = np.bincount(components.ravel()) * row_mm * col_mm < MIN_COMPONENT_MM2
    small[0] = False
    return np.where(small[components], 0, label)


def lesion_groups(label: np.ndarray, row_mm: float, col_mm: float, foreground_px: int, gap_mm: float) -> list[Box]:
    """One box per group of lesion components lying within `gap_mm` of each other, drawn around the group's
    own lesion pixels; groups below max(MIN_COMPONENT_MM2, MIN_GROUP_FRACTION of the foreground) dropped."""
    lesion = label != 0
    if not lesion.any():
        return []
    near = ndimage.distance_transform_edt(~lesion, sampling=(row_mm, col_mm)) <= gap_mm / 2
    groups = np.where(lesion, ndimage.label(near, ndimage.generate_binary_structure(2, 2))[0], 0)
    min_px = max(MIN_COMPONENT_MM2 / (row_mm * col_mm), MIN_GROUP_FRACTION * foreground_px)
    return [b for b in bounding_boxes(groups, row_mm, col_mm, merge_by_label=True) if b.area_px >= min_px]


def foreground_mask(pixels: np.ndarray, threshold: float) -> np.ndarray:
    """The hole-filled region brighter than `threshold`, without components under 1% of the largest (noise)."""
    components, count = ndimage.label(ndimage.binary_fill_holes(pixels > threshold))
    if count == 0:
        return components.astype(bool)
    areas = np.bincount(components.ravel())
    areas[0] = 0
    return (areas >= 0.01 * areas.max())[components]


def _box_area(box: Box) -> int:
    return (box.row_max - box.row_min + 1) * (box.col_max - box.col_min + 1)


def size_bin(fraction: float) -> str:
    return max((edge, name) for name, edge in SIZE_BINS.items() if fraction >= edge)[1]


def _union_area(boxes: list[Box], shape: tuple[int, int]) -> int:
    covered = np.zeros(shape, dtype=bool)
    for b in boxes:
        covered[b.row_min : b.row_max + 1, b.col_min : b.col_max + 1] = True
    return int(covered.sum())


def foreground_threshold(image: np.ndarray) -> float:
    return FOREGROUND_FRACTION_OF_P99 * float(np.percentile(image[image > 0], 99))


def choose_slices(
    image: np.ndarray, label: np.ndarray | None, affine: np.ndarray, threshold: float, gap_mm: float, seed: int
) -> list[tuple[int, str]]:
    """Pick (index along the axial voxel axis, kind) pairs: the key lesion slices and lesion-free slices; for
    an unlabelled volume, normal slices."""
    axis = axial_axis(affine)
    in_plane = [np.linalg.norm(affine[:3, a]) for a in range(3) if a != axis]
    image = np.moveaxis(image, axis, 0)
    foreground = np.array([foreground_mask(s, threshold).sum() for s in image])
    superior = np.sign(affine[2, axis]) * np.arange(len(foreground)) * np.linalg.norm(affine[:3, axis])
    vertex = superior[foreground >= 0.1 * foreground.max()].max()
    depth = vertex - superior
    big_enough = (foreground >= MIN_FOREGROUND_OF_LARGEST * foreground.max()) & (
        (depth >= DEPTH_BELOW_VERTEX_MM[0]) & (depth <= DEPTH_BELOW_VERTEX_MM[1])
    )
    rng = np.random.default_rng(seed)
    if label is None:
        return [(int(i), "normal") for i in sorted(rng.permutation(np.flatnonzero(big_enough))[:NORMAL_SLICES])]
    label = np.moveaxis(label, axis, 0) != 0
    extent = {}
    for index in np.flatnonzero(label.any(axis=(1, 2)) & (foreground > 0)):
        boxes = lesion_groups(label[index], *in_plane, foreground[index], gap_mm)
        if boxes and size_bin(max(map(_box_area, boxes)) / foreground[index]) != "xs":
            extent[int(index)] = _union_area(boxes, label.shape[1:])
    key = []
    for index in sorted(extent, key=lambda i: (-extent[i], i)):
        if len(key) < KEY_SLICES and all(abs(index - k) >= KEY_SLICE_GAP for k in key):
            key.append(index)
    chosen = [(i, "lesion") for i in key]
    free = np.flatnonzero(big_enough & ~label.any(axis=(1, 2)))
    chosen += [(int(i), "lesion_free") for i in rng.permutation(free)[:LESION_FREE_SLICES]]
    return sorted(chosen)


@dataclass(frozen=True)
class Frame:
    """The output square in display-slice millimetres: its top-left corner and the size of one output pixel."""

    top_mm: float
    left_mm: float
    pixel_mm: float


def crop_frame(cut: Slice, region: np.ndarray) -> Frame:
    rows, cols = np.flatnonzero(region.any(axis=1)), np.flatnonzero(region.any(axis=0))
    top, bottom = rows[0] * cut.row_spacing_mm, (rows[-1] + 1) * cut.row_spacing_mm
    left, right = cols[0] * cut.col_spacing_mm, (cols[-1] + 1) * cut.col_spacing_mm
    side = max(bottom - top, right - left) * (1 + 2 * CROP_MARGIN)
    return Frame((top + bottom - side) / 2, (left + right - side) / 2, side / OUTPUT_SIZE)


def resample(cut: Slice, pixels: np.ndarray, frame: Frame) -> np.ndarray:
    centres = (np.arange(OUTPUT_SIZE) + 0.5) * frame.pixel_mm
    rows = (centres + frame.top_mm) / cut.row_spacing_mm - 0.5
    cols = (centres + frame.left_mm) / cut.col_spacing_mm - 0.5
    grid = np.meshgrid(rows, cols, indexing="ij")
    return ndimage.map_coordinates(pixels.astype(np.float32), grid, order=1, cval=0.0)


def brain_mask_slice(mask_path: Path, row: dict) -> np.ndarray:
    """The brain mask volume at `mask_path`, on the voxel grid of the volume `row` was cut from, cut at the row's slice
    and resampled into its frame: a hole-filled boolean OUTPUT_SIZE square aligned with the row's PNG."""
    cut = get_slice(mask_path, None, row["slice_axis"], row["slice_index"])
    frame = Frame(row["crop"]["top_mm"], row["crop"]["left_mm"], row["pixel_mm"])
    return ndimage.binary_fill_holes(resample(cut, cut.image > 0, frame) >= 0.5)


def save_brain_mask(mask_path: Path, row: dict, out_root: Path) -> None:
    """Write :func:`brain_mask_slice` as a 0/255 PNG at the row's image path under `out_root`."""
    path = out_root / row["image"]
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(brain_mask_slice(mask_path, row).astype(np.uint8) * 255).save(path)


def box_xywh(cut: Slice, frame: Frame, box: Box) -> list[int]:
    x0 = max(0, math.floor((box.col_min * cut.col_spacing_mm - frame.left_mm) / frame.pixel_mm))
    y0 = max(0, math.floor((box.row_min * cut.row_spacing_mm - frame.top_mm) / frame.pixel_mm))
    x1 = min(OUTPUT_SIZE, math.ceil(((box.col_max + 1) * cut.col_spacing_mm - frame.left_mm) / frame.pixel_mm))
    y1 = min(OUTPUT_SIZE, math.ceil(((box.row_max + 1) * cut.row_spacing_mm - frame.top_mm) / frame.pixel_mm))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"box {box} falls outside the output frame {frame}")
    return [x0, y0, x1 - x0, y1 - y0]


def extract_volume(root: Path, row: dict, out_root: Path) -> list[dict]:
    """Render the chosen axial slices of one index row under `out_root` and return their manifest rows."""
    image_path = root / row["image_path"]
    label_path = root / row["label_path"] if row["label_path"] else None
    volume = load_volume(image_path)
    image = np.asarray(volume.dataobj, dtype=np.float32)
    label = integer_labels(np.asarray(load_volume(label_path).dataobj), label_path) if label_path else None
    seed = int(
        hashlib.sha256(f"{row['dataset']}:{row['patient_id']}:{row['label_path']}".encode()).hexdigest()[:8], 16
    )
    axis = axial_axis(volume.affine)
    threshold = foreground_threshold(image)
    gap_mm = MERGE_GAP_MM_BY_DATASET.get(row["dataset"], MERGE_GAP_MM)
    out = []
    for index, kind in choose_slices(image, label, volume.affine, threshold, gap_mm, seed):
        cut = get_slice(image_path, label_path, axis, index)
        sr, sc = cut.row_spacing_mm, cut.col_spacing_mm
        label_slice = np.zeros(cut.image.shape, np.int64) if cut.label is None else cut.label
        foreground = foreground_mask(cut.image, threshold)
        frame = crop_frame(cut, foreground | (label_slice != 0))
        foreground_px = int(foreground.sum())
        groups = lesion_groups(label_slice, sr, sc, foreground_px, gap_mm)
        fine = drop_small_lesions(label_slice, sr, sc)
        largest = max(map(_box_area, groups), default=0) / foreground_px
        relative = Path(row["dataset"]) / row["split"] / f"{row['case_id']}_z{index:03d}.png"
        (out_root / relative).parent.mkdir(parents=True, exist_ok=True)
        pixels = np.rint(resample(cut, window_percentile(cut.image), frame)).clip(0, 255).astype(np.uint8)
        Image.fromarray(pixels).save(out_root / relative)
        out.append(
            {
                "image": str(relative),
                "dataset": row["dataset"],
                "case_id": row["case_id"],
                "patient_id": row["patient_id"],
                "split": row["split"],
                "sequence": row["sequence"],
                "kind": kind,
                "slice_axis": axis,
                "slice_index": index,
                "obliquity_deg": round(cut.obliquity_deg, 2),
                "slice_shape": list(cut.image.shape),
                "row_spacing_mm": round(sr, 5),
                "col_spacing_mm": round(sc, 5),
                "crop": {"top_mm": round(frame.top_mm, 4), "left_mm": round(frame.left_mm, 4)},
                "pixel_mm": round(frame.pixel_mm, 5),
                "boxes": [box_xywh(cut, frame, b) for b in groups],
                "box_count": len(groups),
                "boxes_fine": [box_xywh(cut, frame, b) for b in bounding_boxes((fine != 0).astype(np.uint8), sr, sc)],
                "boxes_per_label": [
                    {"label": row["label_names"][str(b.label)], "box": box_xywh(cut, frame, b)}
                    for b in bounding_boxes(fine, sr, sc, merge_by_label=True)
                ],
                "lesion_area_fraction": round(int((label_slice != 0).sum()) / foreground_px, 5),
                "max_box_area_fraction": round(largest, 5),
                "size_bin": size_bin(largest) if groups else None,
                "background_zero_fraction": round(float((cut.image[~foreground] == 0).mean()), 4),
                "licence": row["licence"],
            }
        )
    return out


def box_stats(boxes_per_image: list[list[list[float]]]) -> dict:
    """Box area as a fraction of the OUTPUT_SIZE frame (quantiles) and the boxes-per-image histogram."""
    areas = np.array([w * h / OUTPUT_SIZE**2 for boxes in boxes_per_image for _, _, w, h in boxes])
    counts = Counter(min(len(boxes), 10) for boxes in boxes_per_image)
    return {
        "images": len(boxes_per_image),
        "boxes": len(areas),
        "box_area_fraction_quantiles": {
            str(q): round(float(np.quantile(areas, q)), 5) for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
        },
        "boxes_per_image": {("10+" if n == 10 else str(n)): c for n, c in sorted(counts.items())},
    }


def background_zero_fraction(rows: list[dict]) -> dict[str, float]:
    """Median share of exactly-zero pixels outside the foreground, per dataset/sequence: near 1 when skull-stripped."""
    by_sequence = {}
    for row in rows:
        by_sequence.setdefault(f"{row['dataset']}/{row['sequence']}", []).append(row["background_zero_fraction"])
    return {k: round(float(np.median(v)), 4) for k, v in sorted(by_sequence.items())}


def summarise(rows: list[dict]) -> dict:
    return {
        "boxes": box_stats([r["boxes"] for r in rows]),
        "boxes_fine": box_stats([r["boxes_fine"] for r in rows]),
        "normals_fraction": round(sum(r["box_count"] == 0 for r in rows) / len(rows), 4),
        "by_dataset_sequence_split": dict(
            sorted(Counter(f"{r['dataset']}/{r['sequence']}/{r['split']}" for r in rows).items())
        ),
        "by_split": dict(sorted(Counter(r["split"] for r in rows).items())),
        "by_kind": dict(sorted(Counter(r["kind"] for r in rows).items())),
        "by_size_bin": dict(sorted(Counter(str(r["size_bin"]) for r in rows).items())),
        "median_background_zero_fraction": background_zero_fraction(rows),
        "patients_by_dataset_split": dict(
            sorted(
                Counter(f"{d}/{s}" for d, s, _ in {(r["dataset"], r["split"], r["patient_id"]) for r in rows}).items()
            )
        ),
    }


def draw_example(out_root: Path, row: dict, path: Path) -> None:
    image = Image.open(out_root / row["image"]).convert("RGB")
    draw = ImageDraw.Draw(image)
    for x, y, w, h in row["boxes_fine"]:
        draw.rectangle([x, y, x + w - 1, y + h - 1], outline=(255, 200, 0), width=1)
    for x, y, w, h in row["boxes"]:
        draw.rectangle([x, y, x + w - 1, y + h - 1], outline=(255, 40, 40), width=2)
    draw.text((6, 6), f"{row['dataset']} {row['sequence']} z{row['slice_index']} {row['kind']}", fill=(0, 255, 0))
    image.save(path)

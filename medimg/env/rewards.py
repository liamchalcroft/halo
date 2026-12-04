"""Reward for single-slice brain lesion localisation: the final answer, box matching, the outcome score with its
confidence calibration and the evidence term, plus the search metrics (head mask and zones, coverage, grounding,
satisfaction of search, per-turn credit).

Boxes are [x1, y1, x2, y2] pixel edges in the 480-pixel display frame: x right, y down, x2 and y2 exclusive.
"""

import base64
import io
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

FRAME_SIZE = 480
MAX_ANSWER_BOXES = 10
# A prediction earns outcome credit only from a gold box it overlaps at least this much.
MATCH_MIN_IOU = 0.1
# Credit falls as gold_area / pred_area once a prediction is this many times larger than its gold box.
OVERSIZE_TOLERANCE = 2.0
# The Brier score's weight against the outcome: R_out_cal = max(0, O - CALIBRATION_WEIGHT * Brier).
CALIBRATION_WEIGHT = 0.15
FOCAL_MAX_FOREGROUND_FRACTION = 0.25
GROUNDING_MIN_OVERLAP = 0.5
GROUNDING_MAX_SCALE = 9.0
GROUNDING_MIN_SIDE = 32
ZONE_COVERED_FRACTION = 0.2
HEMISPHERE_EXAMINED_FRACTION = 0.2
EVIDENCE_MIN_COVER = 0.8
EVIDENCE_MAX_EXTENT = 2.0
LESION_HIT_FRACTION = 0.5
REDUNDANT_IOU = 0.8
DETECTION_IOU = 0.3
SYMMETRIC_MIN_NCC = 0.5
MIN_ZONE_FRACTION = 0.02

_ANSWER_BLOCK = re.compile(r"```json\s*(.*?)```", re.DOTALL)
_SYMMETRIC_ZONES = ("mid", "rim_L", "rim_R", "L_ant", "L_cen", "L_post", "R_ant", "R_cen", "R_post")
_SYMMETRIC_SIDES = (None, "L", "R", "L", "L", "L", "R", "R", "R")


@dataclass(frozen=True)
class Answer:
    boxes: np.ndarray
    confidences: np.ndarray
    search_complete: bool


@dataclass(frozen=True)
class Midline:
    """The reflection line in frame coordinates: a point on it, its unit direction (pointing down the image) and the
    normalised cross-correlation of the panel with its reflection."""

    point: tuple[float, float]
    direction: tuple[float, float]
    score: float


@dataclass(frozen=True)
class Panel:
    bounds: tuple[int, int, int, int]
    midline: Midline | None
    symmetric: bool
    mask_fallback: bool


@dataclass(frozen=True)
class Anatomy:
    """``zones`` labels each pixel with its index into ``zone_names`` (-1 outside every valid zone); ``hemispheres``
    labels each head pixel 0 (image left of the midline) or 1 (right), -1 elsewhere."""

    foreground: np.ndarray
    zones: np.ndarray
    zone_names: tuple[str, ...]
    zone_sides: tuple[str | None, ...]
    panels: tuple[Panel, ...]
    hemispheres: np.ndarray

    @property
    def multipanel(self) -> bool:
        return len(self.panels) > 1

    @property
    def asymmetric(self) -> bool:
        return not any(panel.symmetric for panel in self.panels)

    @property
    def mask_fallback(self) -> bool:
        return any(panel.mask_fallback for panel in self.panels)


@dataclass(frozen=True)
class Inspection:
    """One region a successful tool call read, made in the assistant turn ``turn`` (0-based)."""

    turn: int
    tool: str
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class EpisodeScore:
    outcome: float
    evidence: float
    metrics: dict[str, float] = field(default_factory=dict)


def parse_answer(text: str) -> Answer | None:
    """The last fenced ```json block of ``text`` as an :class:`Answer`, or None unless it is exactly
    ``{"boxes": [{"box": [x1, y1, x2, y2], "confidence": c}, ...], "search_complete": bool}`` with at most
    ``MAX_ANSWER_BOXES`` boxes inside the frame (x1 < x2, y1 < y2) and confidences in [0, 1]."""
    blocks = _ANSWER_BLOCK.findall(text)
    if not blocks:
        return None
    try:
        payload = json.loads(blocks[-1])
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or set(payload) != {"boxes", "search_complete"}:
        return None
    items, complete = payload["boxes"], payload["search_complete"]
    if not isinstance(complete, bool) or not isinstance(items, list) or len(items) > MAX_ANSWER_BOXES:
        return None
    boxes, confidences = [], []
    for item in items:
        if not isinstance(item, dict) or set(item) != {"box", "confidence"}:
            return None
        box, confidence = item["box"], item["confidence"]
        if not isinstance(box, list) or len(box) != 4 or not all(map(_is_number, box)):
            return None
        if not _is_number(confidence) or not 0 <= confidence <= 1:
            return None
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= FRAME_SIZE and 0 <= y1 < y2 <= FRAME_SIZE):
            return None
        boxes.append(box)
        confidences.append(confidence)
    return Answer(np.array(boxes, float).reshape(-1, 4), np.array(confidences, float), complete)


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def xywh_to_xyxy(boxes: Sequence[Sequence[float]]) -> np.ndarray:
    array = np.asarray(boxes, float).reshape(-1, 4)
    return np.concatenate([array[:, :2], array[:, :2] + array[:, 2:]], axis=1)


def box_area(boxes: np.ndarray) -> np.ndarray:
    return np.clip(boxes[..., 2] - boxes[..., 0], 0, None) * np.clip(boxes[..., 3] - boxes[..., 1], 0, None)


def box_intersection(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise intersection areas, shape (len(a), len(b))."""
    a, b = a[:, None, :], b[None, :, :]
    width = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    height = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    return width * height


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    inter = box_intersection(a, b)
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def match_boxes(pred: np.ndarray, gold: np.ndarray, min_iou: float) -> list[tuple[int, int, float]]:
    """One-to-one (pred, gold, IoU) pairs maximising total IoU (Hungarian), keeping pairs with IoU >= ``min_iou``."""
    if not len(pred) or not len(gold):
        return []
    iou = box_iou(pred, gold)
    rows, cols = linear_sum_assignment(iou, maximize=True)
    return [(int(i), int(j), float(iou[i, j])) for i, j in zip(rows, cols, strict=True) if iou[i, j] >= min_iou]


def normalise_intensity(image: np.ndarray) -> np.ndarray:
    low, high = np.percentile(image, [1, 99])
    return np.clip((image.astype(float) - low) / max(high - low, 1e-6), 0, 1)


def _otsu_threshold(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=256, range=(0.0, 1.0))
    centres = (edges[:-1] + edges[1:]) / 2
    p = hist / max(hist.sum(), 1)
    omega = np.cumsum(p)
    mu = np.cumsum(p * centres)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega))
    return float(centres[np.nanargmax(np.nan_to_num(between, nan=-1.0))])


def _largest_component(mask: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(mask)
    if count == 0:
        return mask
    return labels == 1 + int(np.argmax(np.bincount(labels.ravel())[1:]))


def _disk(radius: int) -> np.ndarray:
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    return x**2 + y**2 <= radius**2


def head_mask(norm: np.ndarray) -> tuple[np.ndarray, bool]:
    """Otsu foreground, largest component, holes filled, opened with a 5-pixel disk; the whole image and True (the
    fallback flag) when that covers under 10 or over 95 percent of it."""
    mask = _largest_component(norm > _otsu_threshold(norm))
    mask = _largest_component(ndimage.binary_opening(ndimage.binary_fill_holes(mask), structure=_disk(2)))
    if not 0.10 <= mask.mean() <= 0.95:
        return np.ones_like(mask, bool), True
    return mask, False


def _gutter_cuts(norm: np.ndarray, foreground: np.ndarray, axis: int) -> list[int]:
    """Cut positions along ``axis`` (1: between columns) at the centres of background runs at least 4 lines wide,
    each line mean below 0.05 and dark over more than 90 percent of its extent, with foreground on both sides."""
    dark = (norm.mean(axis=1 - axis) < 0.05) & ((norm < 0.05).mean(axis=1 - axis) > 0.9)
    profile = np.cumsum(foreground.sum(axis=1 - axis))
    cuts, start = [], None
    for index, is_dark in enumerate([*dark, False]):
        if is_dark and start is None:
            start = index
        elif not is_dark and start is not None:
            centre = (start + index) // 2
            if index - start >= 4 and 0 < profile[centre] < profile[-1]:
                cuts.append(centre)
            start = None
    return cuts


def _split_panels(norm: np.ndarray, foreground: np.ndarray, bounds: tuple[int, int, int, int], axis: int):
    x0, y0, x1, y1 = bounds
    cuts = _gutter_cuts(norm[y0:y1, x0:x1], foreground[y0:y1, x0:x1], axis)
    if not cuts:
        return [bounds]
    lo, hi = (x0, x1) if axis == 1 else (y0, y1)
    edges = [lo, *(lo + cut for cut in cuts), hi]
    parts = [(a, y0, b, y1) if axis == 1 else (x0, a, x1, b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    total = foreground.sum()
    if all(foreground[py0:py1, px0:px1].sum() >= 0.15 * total for px0, py0, px1, py1 in parts):
        return parts
    return [bounds]


def find_panels(norm: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Panel bounds (x0, y0, x1, y1): the frame split at background gutters into parts each holding at least 15
    percent of the foreground, first between columns, then each part between rows."""
    foreground = ndimage.binary_fill_holes(norm > _otsu_threshold(norm))
    height, width = norm.shape
    return [
        row_part
        for column_part in _split_panels(norm, foreground, (0, 0, width, height), axis=1)
        for row_part in _split_panels(norm, foreground, column_part, axis=0)
    ]


def _block_mean(array: np.ndarray, factor: int) -> np.ndarray:
    height, width = (s // factor * factor for s in array.shape)
    return array[:height, :width].reshape(height // factor, factor, width // factor, factor).mean(axis=(1, 3))


def find_midline(norm: np.ndarray, mask: np.ndarray, factor: int = 4) -> Midline | None:
    """The reflection line maximising the normalised cross-correlation of the masked image with its mirror, over
    angles -15..15 degrees from vertical in 1-degree steps and offsets in the central 40 percent of the mask's width,
    searched at 1/``factor`` resolution. None when the mask is too small to search."""
    small = _block_mean(norm, factor)
    small_mask = _block_mean(mask.astype(float), factor) > 0.5
    height, width = small.shape
    cx, cy = (width - 1) / 2, (height - 1) / 2
    ys, xs = np.mgrid[0:height, 0:width].astype(float)
    columns = np.arange(width)
    best: tuple[float, float, float] | None = None
    for degrees in range(-15, 16):
        cos, sin = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        source = [cy + sin * (xs - cx) + cos * (ys - cy), cx + cos * (xs - cx) - sin * (ys - cy)]
        rotated = ndimage.map_coordinates(small, source, order=1, cval=0.0)
        rotated_mask = ndimage.map_coordinates(small_mask.astype(float), source, order=0, cval=0.0) > 0.5
        occupied = np.flatnonzero(rotated_mask.any(axis=0))
        if occupied.size < 4:
            continue
        left, span = occupied[0], occupied[-1] - occupied[0]
        for twice in range(math.ceil(2 * (left + 0.3 * span)), math.floor(2 * (left + 0.7 * span)) + 1):
            source_columns = twice - columns
            inside = (source_columns >= 0) & (source_columns < width)
            mirrored_mask = np.zeros_like(rotated_mask)
            mirrored_mask[:, inside] = rotated_mask[:, source_columns[inside]]
            overlap = rotated_mask & mirrored_mask
            if overlap.sum() < 16:
                continue
            mirrored = np.zeros_like(rotated)
            mirrored[:, inside] = rotated[:, source_columns[inside]]
            a, b = rotated[overlap], mirrored[overlap]
            a, b = a - a.mean(), b - b.mean()
            denominator = math.sqrt(float((a * a).sum() * (b * b).sum()))
            score = float((a * b).sum() / denominator) if denominator > 0 else 0.0
            if best is None or score > best[0]:
                best = (score, degrees, twice / 2)
    if best is None:
        return None
    score, degrees, offset = best
    cos, sin = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    point_small = (cx + cos * (offset - cx), cy + sin * (offset - cx))
    point = tuple((coordinate + 0.5) * factor - 0.5 for coordinate in point_small)
    return Midline(point=point, direction=(-sin, cos), score=score)


def _symmetric_zones(mask: np.ndarray, midline: Midline) -> np.ndarray:
    """Zone index per pixel in the order of ``_SYMMETRIC_ZONES``; -1 outside the mask."""
    ys, xs = np.mgrid[0 : mask.shape[0], 0 : mask.shape[1]].astype(float)
    (px, py), (dx, dy) = midline.point, midline.direction
    across = (xs - px) * dy - (ys - py) * dx
    along = (xs - px) * dx + (ys - py) * dy
    right_extent = max(float(across[mask & (across > 0)].max(initial=0.0)), 1e-6)
    left_extent = max(float(-across[mask & (across < 0)].min(initial=0.0)), 1e-6)
    u = np.where(across > 0, across / right_extent, across / left_extent)
    v_low, v_high = float(along[mask].min()), float(along[mask].max())
    v = (along - v_low) / max(v_high - v_low, 1e-6)
    depth = ndimage.distance_transform_edt(mask)
    rim = mask & (depth <= 0.1 * depth.max())
    middle = mask & (np.abs(u) < 0.1)
    third = np.minimum((v * 3).astype(int), 2)
    zones = np.full(mask.shape, -1, np.int16)
    interior = mask & ~rim & ~middle
    zones[interior & (u < 0)] = 3 + third[interior & (u < 0)]
    zones[interior & (u > 0)] = 6 + third[interior & (u > 0)]
    zones[rim & ~middle & (u < 0)] = 1
    zones[rim & ~middle & (u > 0)] = 2
    zones[middle] = 0
    return zones


def _grid_zones(mask: np.ndarray) -> np.ndarray:
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    ys, xs = np.mgrid[0 : mask.shape[0], 0 : mask.shape[1]]
    row_third = np.clip((ys - rows[0]) * 3 // max(rows[-1] + 1 - rows[0], 1), 0, 2)
    col_third = np.clip((xs - cols[0]) * 3 // max(cols[-1] + 1 - cols[0], 1), 0, 2)
    return np.where(mask, row_third * 3 + col_third, -1).astype(np.int16)


def _hemispheres(mask: np.ndarray, midline: Midline | None, symmetric: bool) -> np.ndarray:
    """0 left and 1 right of the midline; an asymmetric panel splits at the centre column of its mask's extent."""
    ys, xs = np.mgrid[0 : mask.shape[0], 0 : mask.shape[1]].astype(float)
    if symmetric:
        (px, py), (dx, dy) = midline.point, midline.direction
        right = (xs - px) * dy - (ys - py) * dx > 0
    else:
        cols = np.flatnonzero(mask.any(axis=0))
        right = xs >= (cols[0] + cols[-1] + 1) / 2
    return np.where(mask, right.astype(np.int8), -1).astype(np.int8)


def build_anatomy(image: np.ndarray) -> Anatomy:
    """Head mask, panels, midlines and zones of a 2D slice, computed from the image alone so training and evaluation
    see the same partition. Zones holding under 2 percent of their panel's mask are dropped."""
    norm = normalise_intensity(image)
    foreground = np.zeros(norm.shape, bool)
    zones = np.full(norm.shape, -1, np.int16)
    hemispheres = np.full(norm.shape, -1, np.int8)
    names: list[str] = []
    sides: list[str | None] = []
    panels = []
    bounds_list = find_panels(norm)
    for index, bounds in enumerate(bounds_list):
        x0, y0, x1, y1 = bounds
        crop = norm[y0:y1, x0:x1]
        mask, fallback = head_mask(crop)
        midline = find_midline(crop, mask)
        symmetric = midline is not None and midline.score >= SYMMETRIC_MIN_NCC
        local = _symmetric_zones(mask, midline) if symmetric else _grid_zones(mask)
        zone_names = _SYMMETRIC_ZONES if symmetric else tuple(f"grid_r{r}c{c}" for r in range(3) for c in range(3))
        zone_sides = _SYMMETRIC_SIDES if symmetric else (None,) * 9
        prefix = f"p{index}/" if len(bounds_list) > 1 else ""
        counts = np.bincount(local[local >= 0], minlength=len(zone_names))
        for zone, count in enumerate(counts):
            if count >= MIN_ZONE_FRACTION * mask.sum():
                zones[y0:y1, x0:x1][local == zone] = len(names)
                names.append(prefix + zone_names[zone])
                sides.append(zone_sides[zone])
        foreground[y0:y1, x0:x1] = mask
        hemispheres[y0:y1, x0:x1] = _hemispheres(mask, midline, symmetric)
        if midline is not None:
            midline = Midline((midline.point[0] + x0, midline.point[1] + y0), midline.direction, midline.score)
        panels.append(Panel(bounds, midline, symmetric, fallback))
    return Anatomy(foreground, zones, tuple(names), tuple(sides), tuple(panels), hemispheres)


def panel_frame(anatomy: Anatomy) -> dict:
    """The panels and midlines the sandbox's ``symmetry_diff`` mirrors across."""
    return {
        "panels": [
            {
                "bounds": list(panel.bounds),
                "midline": None
                if panel.midline is None
                else {
                    "point": list(panel.midline.point),
                    "direction": list(panel.midline.direction),
                    "score": panel.midline.score,
                },
            }
            for panel in anatomy.panels
        ]
    }


def decode_slice(data_uri: str, size: int) -> tuple[np.ndarray, bool]:
    """The grayscale uint8 slice of a PNG data URI at ``size`` x ``size``, and whether it had to be resized there."""
    header, _, payload = data_uri.partition(",")
    if not header.startswith("data:image/") or not header.endswith(";base64"):
        raise ValueError(f"expected a base64 image data URI, got one starting {data_uri[:40]!r}")
    image = Image.open(io.BytesIO(base64.b64decode(payload))).convert("L")
    resized = image.size != (size, size)
    if resized:
        image = image.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(image, np.uint8), resized


def rasterise(boxes: Sequence[Sequence[float]], shape: tuple[int, int]) -> np.ndarray:
    union = np.zeros(shape, bool)
    for x1, y1, x2, y2 in boxes:
        union[max(int(y1), 0) : max(int(y2), 0), max(int(x1), 0) : max(int(x2), 0)] = True
    return union


def is_focal(box: Sequence[float], anatomy: Anatomy) -> bool:
    return float(box_area(np.asarray(box, float))) <= FOCAL_MAX_FOREGROUND_FRACTION * anatomy.foreground.sum()


def grounded_mask(pred: np.ndarray, focal_boxes: np.ndarray) -> np.ndarray:
    """Per prediction: some focal region covers at least half of it while being at most 9 times the larger of its
    area and 32^2, so tiling the image into quadrants grounds no small box."""
    if not len(pred) or not len(focal_boxes):
        return np.zeros(len(pred), bool)
    pred_area = box_area(pred)
    allowed = GROUNDING_MAX_SCALE * np.maximum(pred_area, GROUNDING_MIN_SIDE**2)
    overlap = box_intersection(pred, focal_boxes) >= GROUNDING_MIN_OVERLAP * pred_area[:, None]
    small_enough = box_area(focal_boxes)[None, :] <= allowed[:, None]
    return (overlap & small_enough).any(axis=1)


def zone_coverage(anatomy: Anatomy, union: np.ndarray) -> np.ndarray:
    """Fraction of each zone that ``union`` covers."""
    labelled = anatomy.zones >= 0
    totals = np.bincount(anatomy.zones[labelled], minlength=len(anatomy.zone_names))
    covered = np.bincount(anatomy.zones[labelled & union], minlength=len(anatomy.zone_names))
    return covered / np.maximum(totals, 1)


def outcome_credit(pred: np.ndarray, gold: np.ndarray, matches: list[tuple[int, int, float]]) -> np.ndarray:
    """Per match: its IoU, scaled by gold_area / pred_area beyond ``OVERSIZE_TOLERANCE``."""
    credit = np.zeros(len(matches))
    for index, (i, j, iou) in enumerate(matches):
        oversize = OVERSIZE_TOLERANCE * box_area(gold[j]) / max(box_area(pred[i]), 1e-9)
        credit[index] = iou * min(1.0, oversize)
    return credit


def brier_score(answer: Answer, gold: np.ndarray, matches: list[tuple[int, int, float]]) -> float:
    """mean_i (c_i - q_i)^2 over the answer's boxes, q_i being a box's outcome credit (:func:`outcome_credit`) under
    ``matches`` and 0 for an unmatched box. The answer must hold at least one box."""
    quality = np.zeros(len(answer.boxes))
    quality[[i for i, _, _ in matches]] = outcome_credit(answer.boxes, gold, matches)
    return float(np.mean((answer.confidences - quality) ** 2))


def is_bilaterally_examined(anatomy: Anatomy, focal: np.ndarray, bilateral_global: bool) -> bool:
    """Both hemispheres examined: focal inspections cover at least ``HEMISPHERE_EXAMINED_FRACTION`` of each side's
    head pixels, or the whole-image ``symmetry_diff`` ran."""
    if bilateral_global:
        return True
    union = rasterise(focal, anatomy.foreground.shape)
    for side in (0, 1):
        hemisphere = anatomy.hemispheres == side
        if not hemisphere.any() or (union & hemisphere).sum() < HEMISPHERE_EXAMINED_FRACTION * hemisphere.sum():
            return False
    return True


def supported_gold(gold: np.ndarray, inspections: np.ndarray) -> np.ndarray:
    """Per gold box: some inspection covers at least 80 percent of its area while being at most twice its width and
    twice its height, so enlarged or whole-frame reads support nothing."""
    if not len(gold) or not len(inspections):
        return np.zeros(len(gold), bool)
    covers = box_intersection(inspections, gold) >= EVIDENCE_MIN_COVER * box_area(gold)[None, :]
    width = inspections[:, 2:3] - inspections[:, 0:1] <= EVIDENCE_MAX_EXTENT * (gold[:, 2] - gold[:, 0])[None, :]
    height = inspections[:, 3:4] - inspections[:, 1:2] <= EVIDENCE_MAX_EXTENT * (gold[:, 3] - gold[:, 1])[None, :]
    return (covers & width & height).any(axis=0)


def score_episode(
    answer: Answer | None,
    gold: np.ndarray,
    anatomy: Anatomy,
    inspections: Sequence[Inspection],
    bilateral_global: bool,
    unexamined_negative_credit: float = 0.5,
    calibration_weight: float = CALIBRATION_WEIGHT,
) -> EpisodeScore:
    """O: matched credit over gold boxes plus unmatched predictions. An empty answer on a lesion-free slice scores 1
    when both hemispheres were examined (:func:`is_bilaterally_examined`), else ``unexamined_negative_credit``.
    The returned outcome is O_cal = max(0, O - ``calibration_weight`` * :func:`brier_score`), O itself when the answer
    lists no box. E: the share of gold boxes both matched by the answer and supported by an inspection (0 on a
    lesion-free slice, where nothing needs evidence). Coverage, bilateral search, grounding and satisfaction of search
    are metrics only. A missing or malformed answer, one with a missing or out-of-range confidence included, scores 0
    on both, so leaving confidences out never escapes the calibration term."""
    shape = anatomy.foreground.shape
    boxes = np.array([i.box for i in inspections], float).reshape(-1, 4)
    focal = np.array([b for b in boxes if is_focal(b, anatomy)], float).reshape(-1, 4)
    covered = zone_coverage(anatomy, rasterise(focal, shape)) >= ZONE_COVERED_FRACTION
    sided = {side for side, hit in zip(anatomy.zone_sides, covered, strict=True) if hit and side}
    supported = supported_gold(gold, boxes)
    metrics = {
        "answer_valid": float(answer is not None),
        "coverage": float(covered.mean()) if len(covered) else 0.0,
        "bilateral": float(anatomy.asymmetric or bilateral_global or sided == {"L", "R"}),
        "focal_regions": float(len(focal)),
    }
    metrics.update(_miss_metrics(gold, inspections, anatomy))
    if len(gold):
        metrics["supported_fraction"] = float(supported.mean())
    if answer is None:
        return EpisodeScore(0.0, 0.0, {**metrics, "solve_rate": 0.0})

    pred = answer.boxes
    matches = match_boxes(pred, gold, MATCH_MIN_IOU)
    denominator = len(gold) + len(pred) - len(matches)
    examined = is_bilaterally_examined(anatomy, focal, bilateral_global)
    if denominator == 0:
        outcome = 1.0 if examined else unexamined_negative_credit
    else:
        outcome = float(outcome_credit(pred, gold, matches).sum() / denominator)
    calibrated = outcome
    if len(pred):
        brier = brier_score(answer, gold, matches)
        calibrated = max(0.0, outcome - calibration_weight * brier)
        metrics["brier_score"] = brier
    else:
        metrics["empty_answer_examined"] = float(examined)
    found = np.zeros(len(gold), bool)
    found[[j for _, j, _ in matches]] = True
    evidence = float((found & supported).mean()) if len(gold) else 0.0
    grounded = grounded_mask(pred, focal)
    detections = match_boxes(pred, gold, DETECTION_IOU)
    metrics.update(
        {
            "r_out": outcome,
            "r_out_cal": calibrated,
            "r_evidence": evidence,
            "predicted_boxes": float(len(pred)),
            "search_complete": float(answer.search_complete),
            "fp30": float(len(pred) - len(detections)),
            "solve_rate": float(len(detections) == len(gold) == len(pred)),
        }
    )
    if len(gold):
        metrics["recall30"] = len(detections) / len(gold)
    if len(pred):
        copied = (box_iou(pred, boxes) > 0.95).any(axis=1) if len(boxes) else np.zeros(len(pred), bool)
        metrics["grounded_fraction"] = float(grounded.mean())
        metrics["copied_box_fraction"] = float(copied.mean())
    if detections:
        metrics["grounded_tp_fraction"] = float(np.mean([grounded[i] for i, _, _ in detections]))
    if len(gold) >= 2 and detections:
        metrics["sos_miss"] = float(len(detections) < len(gold))
    return EpisodeScore(calibrated, evidence, metrics)


def _hit_lesions(boxes: Sequence[Sequence[float]], lesions: list[np.ndarray], shape: tuple[int, int]) -> set[int]:
    union = rasterise(boxes, shape)
    return {k for k, lesion in enumerate(lesions) if (union & lesion).sum() >= LESION_HIT_FRACTION * lesion.sum()}


def _miss_metrics(gold: np.ndarray, inspections: Sequence[Inspection], anatomy: Anatomy) -> dict[str, float]:
    """``lesions_inspected``: share of gold lesions some turn's focal regions covered by half; its complement is the
    search-miss share of the miss taxonomy."""
    if not len(gold):
        return {}
    shape = anatomy.foreground.shape
    lesions = [rasterise([box], shape) for box in gold]
    turns: dict[int, list[tuple[int, int, int, int]]] = {}
    for inspection in inspections:
        if is_focal(inspection.box, anatomy):
            turns.setdefault(inspection.turn, []).append(inspection.box)
    hit = set().union(*(_hit_lesions(boxes, lesions, shape) for boxes in turns.values()))
    return {"lesions_inspected": len(hit) / len(gold)}


def turn_credit(
    num_turns: int,
    inspections: Sequence[Inspection],
    errored_turns: set[int],
    gold: np.ndarray,
    anatomy: Anatomy,
    answer_turn: int | None,
) -> list[float]:
    """u_t = clip(1 + disc + 0.3 new + 0.3 conf - 0.5 red, 0.25, 3) per assistant turn; the answer turn is 1.
    disc: the turn's focal regions first cover half of an unhit lesion; new: they first bring a lesion-free zone to 20
    percent coverage; conf: a tool not yet used on an already hit lesion covers half of it; red: a region repeats an
    earlier turn's region of the same tool at IoU >= 0.8, or a call errored."""
    shape = anatomy.foreground.shape
    lesions = [rasterise([box], shape) for box in gold]
    lesion_pixels = rasterise(gold, shape)
    zone_has_lesion = np.bincount(
        anatomy.zones[(anatomy.zones >= 0) & lesion_pixels], minlength=len(anatomy.zone_names)
    ).astype(bool)
    hit_tools: dict[int, set[str]] = {}
    covered_zones = np.zeros(len(anatomy.zone_names), bool)
    cumulative = np.zeros(shape, bool)
    earlier: list[Inspection] = []
    weights = []
    for turn in range(num_turns):
        regions = [i for i in inspections if i.turn == turn]
        if turn == answer_turn:
            weights.append(1.0)
            continue
        focal = [i for i in regions if is_focal(i.box, anatomy)]
        tool_hits = {
            tool: _hit_lesions([i.box for i in focal if i.tool == tool], lesions, shape)
            for tool in {i.tool for i in focal}
        }
        newly_hit = _hit_lesions([i.box for i in focal], lesions, shape) - set(hit_tools)
        confirmed = any(k in hit_tools and tool not in hit_tools[k] for tool, hits in tool_hits.items() for k in hits)
        for k in newly_hit:
            hit_tools[k] = set()
        for tool, hits in tool_hits.items():
            for k in hits & hit_tools.keys():
                hit_tools[k].add(tool)
        cumulative |= rasterise([i.box for i in focal], shape)
        now_covered = zone_coverage(anatomy, cumulative) >= ZONE_COVERED_FRACTION
        new_zone = bool((now_covered & ~covered_zones & ~zone_has_lesion).any())
        covered_zones |= now_covered
        redundant = turn in errored_turns or any(
            r.tool == e.tool and box_iou(np.array([r.box], float), np.array([e.box], float))[0, 0] >= REDUNDANT_IOU
            for r in regions
            for e in earlier
        )
        earlier.extend(regions)
        u = 1 + bool(newly_hit) + 0.3 * new_zone + 0.3 * confirmed - 0.5 * redundant
        weights.append(float(np.clip(u, 0.25, 3.0)))
    return weights


def token_weights(turn_weights: Sequence[float], turn_tokens: Sequence[int]) -> list[float]:
    """w_t = u_t (sum_s n_s) / (sum_s u_s n_s), so sum_t w_t n_t = sum_t n_t: the reweighting moves credit between
    turns without changing the update's size. A trainer applies w_t to positive advantages only."""
    u = np.asarray(turn_weights, float)
    n = np.asarray(turn_tokens, float)
    total = float((u * n).sum())
    if total <= 0:
        return [1.0] * len(u)
    return list(u * n.sum() / total)

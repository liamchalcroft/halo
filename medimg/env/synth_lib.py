"""Lesion renderer for the Forger: a slice's anatomy (brain, parenchyma, white matter), irregular focal,
ring-enhancing, subtle and multifocal lesions placed in its parenchyma, an edema halo spreading through its white
matter, the sham path that runs the same processing with no lesion, and the validity gate a render must pass. Lesion
intensity is set from the surrounding tissue and its texture from the slice's own noise.

Boxes are [x1, y1, x2, y2] pixel edges, x2 and y2 exclusive, as in ``rewards``.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy import ndimage
from scipy.special import expit

MIN_AREA_FRACTION = 0.0015
# About 20k px of a median IXI brain (93k px): room for a lesion whose box reaches NOVA's median of 5 percent of the
# 480 x 480 frame.
MAX_AREA_FRACTION = 0.22
MIN_CNR = 1.2
# A ring's rim, rendered and as the gate measures it, stands this many tissue SDs off its surround, so a ring reads as a
# ring and not as a blob whose core alone clears MIN_CNR.
MIN_RIM_CONTRAST = 1.6
MIN_RIM_CNR = 1.6
# The contrast magnitudes (tissue SDs) a subtle patch is rendered at.
SUBTLE_CONTRAST = (1.8, 2.5)
BRAIN_MARGIN = 4
# Central differences step a hard stamp's weight by 0.5 per pixel; a Gaussian feather of sigma s peaks at 0.4 / s.
MAX_EDGE_SLOPE = 0.3
# A lesion's mask (box, area, CNR) is where its weight reaches MASK_WEIGHT; its support (the inside check) where it
# reaches SUPPORT_WEIGHT, which takes in the feathered tail.
MASK_WEIGHT = 0.5
SUPPORT_WEIGHT = 0.05
# The CNR ring lies RING_GAP to RING_GAP + RING_WIDTH pixels outside the mask, past the feathered edge.
RING_GAP = 3
RING_WIDTH = 10
MIN_RING_PIXELS = 16
# Quantisation alone leaves a ring SD near 0.29 grey levels; a flat ring would otherwise make any step infinite CNR.
MIN_RING_STD = 0.5
# The least share of a lesion's mask that lies in parenchyma, at placement and at the gate.
PARENCHYMA_SHARE = 0.9
# A drawn centre lies at least this share of the lesion's radius from any CSF or brain edge.
CENTRE_TISSUE_DEPTH = 0.5
# Which way CSF departs from tissue per sequence: dark on T1, bright on T2.
CSF_SIDE = {"T1": -1, "T2": 1}
# CSF is the brain's most CSF-side class of TISSUE_CLASSES intensity classes, widened by CSF_RIM px into the next
# class for partial volume.
TISSUE_CLASSES = 4
CSF_RIM = 2
# Edema spreads through white matter at full strength and grey matter at this share, ramping in over EDEMA_RAMP px
# from CSF and the brain edge.
EDEMA_GREY_SHARE = 0.35
EDEMA_RAMP = 5.0
# Labels of a lesion's parts, which the gate measures one by one: its body, a ring's core, an edema halo.
BODY, CORE, HALO = 0, 1, 2
MULTIFOCAL_GAP = 4
PLACEMENT_ATTEMPTS = 200
# The shared processing chain's ranges: resampling scale, blur sigma (px), re-added noise as a fraction of the slice's.
RESAMPLE_SCALE = (0.85, 1.0)
BLUR_SIGMA = (0.2, 0.5)
NOISE_FRACTION = (0.25, 0.5)
# A lesion's target level stays inside this range so its texture survives instead of clipping flat at 0 or 1.
TARGET_RANGE = (0.03, 0.94)

_HIGHPASS_SIGMA = 1.0
_NOISE_CORRELATIONS = (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


@dataclass(frozen=True)
class Anatomy:
    """One slice's masks: ``brain`` (the HD-BET brain), ``parenchyma`` (brain tissue: the brain less its CSF and the
    CSF's partial-volume rim) and ``white_matter`` (the white-matter-like class of the parenchyma)."""

    brain: np.ndarray
    parenchyma: np.ndarray
    white_matter: np.ndarray


@dataclass(frozen=True)
class Forgery:
    """A render. ``image`` is the processed uint8 slice; ``boxes`` (n, 4) holds one gold box per lesion; ``weights``
    (n, H, W) each lesion's feathered weight; ``parts`` (n, H, W) labels each lesion's pixels BODY, CORE (a ring's
    core) or HALO (edema outside the lesion) for the gate to measure apart; ``canvas`` the float slice with its
    lesions before processing."""

    image: np.ndarray
    boxes: np.ndarray
    weights: np.ndarray
    parts: np.ndarray
    canvas: np.ndarray

    @property
    def masks(self) -> np.ndarray:
        return self.weights >= MASK_WEIGHT


@dataclass(frozen=True)
class Failure:
    lesion: int | None
    code: str
    detail: str


class RenderError(ValueError):
    """A lesion the slice cannot hold or a request outside a primitive's range, coded ``cannot_seat``, ``in_csf``,
    ``no_ring_tissue``, ``no_mask``, ``ring_too_thin``, ``ring_too_shallow`` or ``subtle_out_of_range``."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code


@dataclass(frozen=True)
class LesionCheck:
    """``rim_cnr`` is the CNR of a ring's rim alone, None for a lesion with no core."""

    area_fraction: float
    depth: float
    parenchyma_share: float
    cnr: float
    edge_slope: float
    rim_cnr: float | None


@dataclass(frozen=True)
class Verdict:
    """``failures`` carries one entry per failed check, coded ``no_lesion``, ``outside_brain``, ``in_csf``,
    ``too_small``, ``too_large``, ``low_cnr``, ``low_rim_cnr`` or ``hard_edge``; ``lesions`` the measured values per
    lesion."""

    failures: tuple[Failure, ...]
    lesions: tuple[LesionCheck, ...]

    @property
    def valid(self) -> bool:
        return not self.failures

    @property
    def reason(self) -> str | None:
        if not self.failures:
            return None
        first = self.failures[0]
        prefix = "" if first.lesion is None else f"lesion {first.lesion}: "
        return f"{prefix}{first.code} ({first.detail})"


def _class_centres(values: np.ndarray, count: int) -> np.ndarray:
    """Sorted centres of a 1D k-means of ``values`` into ``count`` classes, started at evenly spaced quantiles."""
    centres = np.quantile(values, np.linspace(0.05, 0.95, count))
    for _ in range(50):
        labels = np.argmin(np.abs(values[:, None] - centres[None]), axis=1)
        updated = np.array([values[labels == k].mean() if (labels == k).any() else centres[k] for k in range(count)])
        if np.allclose(updated, centres):
            break
        centres = updated
    return np.sort(centres)


def build_anatomy(image: np.ndarray, brain_mask: np.ndarray, sequence: str) -> Anatomy:
    """The slice's anatomy inside ``brain_mask``. On the lightly smoothed slice, flipped so CSF is bright, CSF is the
    top of TISSUE_CLASSES k-means classes, grown CSF_RIM px into the next class for partial volume plus one px
    unconditionally; white matter is the parenchyma's class of two furthest from CSF (bright on T1, dark on T2).
    Raises ValueError for a sequence outside CSF_SIDE or a brain with no parenchyma."""
    if sequence not in CSF_SIDE:
        raise ValueError(f"no CSF contrast known for sequence {sequence!r}: expected one of {sorted(CSF_SIDE)}")
    side = CSF_SIDE[sequence]
    flipped = side * ndimage.gaussian_filter(_to_float(image), 1.0)
    centres = _class_centres(flipped[brain_mask], TISSUE_CLASSES)
    core = brain_mask & (flipped > (centres[-2] + centres[-1]) / 2)
    rim = ndimage.binary_dilation(core, iterations=CSF_RIM) & (flipped > centres[-2])
    csf = ndimage.binary_dilation(core) | rim
    parenchyma = brain_mask & ~csf
    if not parenchyma.any():
        raise ValueError("the brain mask holds no parenchyma: every pixel falls in the CSF class or its rim")
    white_matter = parenchyma & (flipped < _class_centres(flipped[parenchyma], 2).mean())
    return Anatomy(brain_mask, parenchyma, white_matter)


def _to_float(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8 or image.ndim != 2:
        raise ValueError(f"expected a 2D uint8 slice, got {image.dtype} with shape {image.shape}")
    return image.astype(float) / 255.0


def _highpass(x: np.ndarray) -> np.ndarray:
    return x - ndimage.gaussian_filter(x, _HIGHPASS_SIGMA)


def _lag1_correlation(residual: np.ndarray, region: np.ndarray) -> float:
    pairs = region[:, :-1] & region[:, 1:]
    a, b = residual[:, :-1][pairs], residual[:, 1:][pairs]
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-12))


def _smooth_field(shape: tuple[int, int], rng: np.random.Generator, sigma: float) -> np.ndarray:
    white = rng.standard_normal(shape)
    return ndimage.gaussian_filter(white, sigma) if sigma > 0 else white


@cache
def _noise_correlation_table() -> np.ndarray:
    """Lag-1 correlation of high-passed noise smoothed at each of _NOISE_CORRELATIONS, measured once on a fixed field."""
    rng = np.random.default_rng(0)
    region = np.ones((256, 256), bool)
    return np.array(
        [_lag1_correlation(_highpass(_smooth_field((256, 256), rng, s)), region) for s in _NOISE_CORRELATIONS]
    )


@dataclass(frozen=True)
class _Noise:
    std: float
    correlation: float


def _estimate_noise(x: np.ndarray, region: np.ndarray) -> _Noise:
    """The robust SD (1.4826 MAD) of the slice's high-pass residual over ``region``, and the smoothing sigma whose
    high-passed white noise best matches the residual's lag-1 correlation."""
    residual = _highpass(x)
    values = residual[region]
    std = 1.4826 * float(np.median(np.abs(values - np.median(values))))
    correlation = _lag1_correlation(residual, region)
    index = int(np.argmin(np.abs(_noise_correlation_table() - correlation)))
    return _Noise(max(std, 1e-4), _NOISE_CORRELATIONS[index])


def _matched_noise(shape: tuple[int, int], rng: np.random.Generator, noise: _Noise) -> np.ndarray:
    """Noise whose high-pass residual has the SD and correlation of ``noise``."""
    field = _smooth_field(shape, rng, noise.correlation)
    return field * noise.std / float(_highpass(field).std())


def _unit_field(shape: tuple[int, int], rng: np.random.Generator, sigma: float) -> np.ndarray:
    field = _smooth_field(shape, rng, sigma)
    return (field - field.mean()) / field.std()


def _ring(mask: np.ndarray, anatomy: Anatomy) -> np.ndarray:
    """The tissue a lesion is measured against: parenchyma RING_GAP to RING_GAP + RING_WIDTH px outside ``mask``."""
    distance = ndimage.distance_transform_edt(~mask)
    return anatomy.parenchyma & (distance > RING_GAP) & (distance <= RING_GAP + RING_WIDTH)


def _parenchyma_share(mask: np.ndarray, anatomy: Anatomy) -> float:
    return float((mask & anatomy.parenchyma).sum()) / max(float(mask.sum()), 1.0)


def _tissue_stats(x: np.ndarray, region: np.ndarray) -> tuple[float, float]:
    """Mean and SD of ``x`` over ``region``, the SD floored at one grey level: the gate's CNR statistics, so a
    lesion's ``contrast`` is the CNR it is rendered at before processing."""
    values = x[region]
    return float(values.mean()), max(float(values.std()), 1 / 255)


def _box(mask: np.ndarray) -> list[int]:
    if not mask.any():
        raise RenderError(
            "no_mask", "a lesion's weight never reaches MASK_WEIGHT: raise its radius or lower its feather"
        )
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _blob(
    shape: tuple[int, int],
    centre: tuple[float, float],
    rng: np.random.Generator,
    radius: float,
    elongation: float,
    irregularity: float,
) -> np.ndarray:
    """An irregular blob of equivalent radius ``radius``: a rotated ellipse with axis ratio ``elongation`` whose
    boundary is perturbed by smooth noise of amplitude ``irregularity``, tapered to nothing at the centre so the blob
    always holds it; the component around the centre, holes filled."""
    ys, xs = np.mgrid[0 : shape[0], 0 : shape[1]].astype(float)
    angle = rng.uniform(0, np.pi)
    cos, sin = np.cos(angle), np.sin(angle)
    cy, cx = centre
    u = (xs - cx) * cos + (ys - cy) * sin
    v = -(xs - cx) * sin + (ys - cy) * cos
    a, b = radius * np.sqrt(elongation), radius / np.sqrt(elongation)
    distance = np.sqrt((u / a) ** 2 + (v / b) ** 2)
    field = 1 - distance + irregularity * np.minimum(distance, 1) * _unit_field(shape, rng, max(0.4 * radius, 1.0))
    labels, _ = ndimage.label(field > 0)
    return ndimage.binary_fill_holes(labels == labels[int(round(cy)), int(round(cx))])


def _reach(radius: float, elongation: float, irregularity: float, feather: float) -> float:
    """How far a blob's support can extend from its centre."""
    return radius * np.sqrt(elongation) * (1 + 2 * irregularity) + 2 * feather


def _place(
    shape: tuple[int, int],
    anatomy: Anatomy,
    rng: np.random.Generator,
    radius: float,
    elongation: float,
    irregularity: float,
    feather: float,
    free: np.ndarray,
    centre: tuple[float, float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """A blob and its feathered weight. ``centre`` (x, y) places it there unchecked; otherwise centres are drawn from
    parenchyma pixels in ``free`` at least ``reach`` + BRAIN_MARGIN deep in the brain and CENTRE_TISSUE_DEPTH *
    ``radius`` from CSF, until a blob's mask lies PARENCHYMA_SHARE in parenchyma. Raises RenderError when no pixel
    qualifies or PLACEMENT_ATTEMPTS draws all spill into CSF."""
    if centre is not None:
        blob = _blob(shape, (float(centre[1]), float(centre[0])), rng, radius, elongation, irregularity)
        return blob, ndimage.gaussian_filter(blob.astype(float), feather)
    reach = _reach(radius, elongation, irregularity, feather)
    depth = ndimage.distance_transform_edt(anatomy.brain)
    tissue_depth = ndimage.distance_transform_edt(anatomy.parenchyma)
    candidates = np.argwhere((depth >= reach + BRAIN_MARGIN) & (tissue_depth >= CENTRE_TISSUE_DEPTH * radius) & free)
    if len(candidates) == 0:
        raise RenderError(
            "cannot_seat",
            f"no parenchyma {CENTRE_TISSUE_DEPTH * radius:.0f} px from CSF and {reach + BRAIN_MARGIN:.0f} px deep in "
            "the brain: lower the radius or pick a slice with more tissue",
        )
    for _ in range(PLACEMENT_ATTEMPTS):
        y, x = candidates[rng.integers(len(candidates))]
        blob = _blob(shape, (float(y), float(x)), rng, radius, elongation, irregularity)
        weight = ndimage.gaussian_filter(blob.astype(float), feather)
        if _parenchyma_share(weight >= MASK_WEIGHT, anatomy) >= PARENCHYMA_SHARE:
            return blob, weight
    raise RenderError(
        "in_csf",
        f"every one of {PLACEMENT_ATTEMPTS} blobs of radius {radius:.0f} put over {1 - PARENCHYMA_SHARE:.0%} of its "
        "mask in CSF: lower the radius or pick a slice with more tissue",
    )


def _free(anatomy: Anatomy, region: np.ndarray | None) -> np.ndarray:
    return anatomy.parenchyma if region is None else anatomy.parenchyma & region


def _others(supports: np.ndarray, index: int) -> np.ndarray:
    """Pixels any lesion but ``index`` reaches, from the stacked ``supports`` (n, H, W)."""
    others = np.delete(supports, index, axis=0)
    return others.any(axis=0) if len(others) else np.zeros(supports.shape[1:], bool)


def _local_stats(canvas: np.ndarray, anatomy: Anatomy, weight: np.ndarray, occupied: np.ndarray):
    """The tissue mean over the ring around ``weight``'s mask, the step (ring SD over the mask's mean weight) that
    shifts the mask's mean by one ring SD, and the slice's noise over the ring and the mask."""
    mask = weight >= MASK_WEIGHT
    if not mask.any():
        raise RenderError(
            "no_mask", "a lesion's weight never reaches MASK_WEIGHT: raise its radius or lower its feather"
        )
    ring = _ring(mask, anatomy) & ~occupied
    if ring.sum() < MIN_RING_PIXELS:
        raise RenderError(
            "no_ring_tissue", f"the ring around a lesion holds {int(ring.sum())} parenchyma pixels: place it deeper"
        )
    mean, sd = _tissue_stats(canvas, ring)
    return mean, sd / float(weight[mask].mean()), _estimate_noise(canvas, ring | (mask & anatomy.brain))


def _replace(
    canvas: np.ndarray,
    rng: np.random.Generator,
    weight: np.ndarray,
    target: np.ndarray | float,
    noise: _Noise,
    opacity: float,
) -> np.ndarray:
    """Move ``canvas`` toward ``target`` (clipped to TARGET_RANGE) plus matched texture by ``opacity * weight``. The
    new texture is scaled so the blend of it with the slice's own keeps the slice's noise SD at full weight."""
    texture = _matched_noise(canvas.shape, rng, noise) * np.sqrt(1 - (1 - opacity) ** 2) / opacity
    level = np.clip(target, *TARGET_RANGE)
    return np.clip(canvas + opacity * weight * (level + texture - canvas), 0.0, 1.0)


def _process(canvas: np.ndarray, brain_mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The processing chain forged and sham slices share: a resampling round trip at a random scale, a light blur,
    noise matched to the slice's re-added where the slice is not background, and uint8 quantisation."""
    scale = rng.uniform(*RESAMPLE_SCALE)
    blur = rng.uniform(*BLUR_SIGMA)
    level = rng.uniform(*NOISE_FRACTION)
    small = ndimage.zoom(canvas, scale, order=1, grid_mode=True, mode="grid-constant")
    zoom_back = (canvas.shape[0] / small.shape[0], canvas.shape[1] / small.shape[1])
    x = ndimage.gaussian_filter(ndimage.zoom(small, zoom_back, order=1, grid_mode=True, mode="grid-constant"), blur)
    noise = _estimate_noise(canvas, brain_mask)
    x = x + (x > 2 / 255) * level * _matched_noise(canvas.shape, rng, noise)
    return np.clip(np.rint(x * 255), 0, 255).astype(np.uint8)


def _finish(canvas: np.ndarray, anatomy: Anatomy, rng: np.random.Generator, weights: list, parts: list) -> Forgery:
    stack = np.array(weights, np.float32).reshape(-1, *canvas.shape)
    boxes = np.array([_box(w >= MASK_WEIGHT) for w in stack], int).reshape(-1, 4)
    part_stack = np.array(parts, np.uint8).reshape(-1, *canvas.shape)
    return Forgery(_process(canvas, anatomy.brain, rng), boxes, stack, part_stack, canvas)


def add_focal_lesion(
    image: np.ndarray,
    anatomy: Anatomy,
    rng: np.random.Generator,
    *,
    radius: float = 10.0,
    contrast: float = 3.0,
    elongation: float = 1.3,
    irregularity: float = 0.3,
    feather: float = 2.0,
    opacity: float = 0.85,
    heterogeneity: float = 0.4,
    centre: tuple[float, float] | None = None,
    region: np.ndarray | None = None,
) -> Forgery:
    """One irregular blob of equivalent radius ``radius`` px whose mean sits ``contrast`` tissue SDs from its ring's
    mean (negative darkens). ``opacity`` is the share of the underlying anatomy it replaces, ``heterogeneity`` the
    SD (in tissue SDs) of its smooth internal variation. ``centre`` (x, y) overrides the drawn placement; ``region``
    (a boolean mask) confines the drawn centre to it."""
    canvas = _to_float(image)
    blob, weight = _place(
        canvas.shape, anatomy, rng, radius, elongation, irregularity, feather, _free(anatomy, region), centre
    )
    mean, step, noise = _local_stats(canvas, anatomy, weight, np.zeros_like(blob))
    target = (
        mean + contrast * step / opacity + heterogeneity * step * _unit_field(canvas.shape, rng, max(radius / 3, 1))
    )
    canvas = _replace(canvas, rng, weight, target, noise, opacity)
    return _finish(canvas, anatomy, rng, [weight], [np.full(blob.shape, BODY)])


def add_ring_lesion(
    image: np.ndarray,
    anatomy: Anatomy,
    rng: np.random.Generator,
    *,
    radius: float = 14.0,
    rim_width: float = 4.0,
    rim_irregularity: float = 0.5,
    rim_contrast: float = 5.0,
    core_contrast: float = 0.5,
    elongation: float = 1.2,
    irregularity: float = 0.2,
    feather: float = 1.8,
    opacity: float = 0.9,
    heterogeneity: float = 0.4,
    centre: tuple[float, float] | None = None,
    region: np.ndarray | None = None,
) -> Forgery:
    """An enhancing rim at ``rim_contrast`` tissue SDs around a core at ``core_contrast`` (darker when negative, e.g.
    necrosis). The rim is ``rim_width`` px thick on average, its thickness varied by smooth noise of relative amplitude
    ``rim_irregularity`` (floored at 40 percent), and its step to the core softened over the feather; otherwise as
    :func:`add_focal_lesion`. Raises RenderError for a rim under MIN_RIM_CONTRAST."""
    if abs(rim_contrast) < MIN_RIM_CONTRAST:
        raise RenderError(
            "ring_too_shallow", f"rim contrast {rim_contrast} is under {MIN_RIM_CONTRAST} tissue SDs: raise it"
        )
    canvas = _to_float(image)
    blob, weight = _place(
        canvas.shape, anatomy, rng, radius, elongation, irregularity, feather, _free(anatomy, region), centre
    )
    thickness = rim_width * np.clip(
        1 + rim_irregularity * _unit_field(canvas.shape, rng, max(radius / 2, 1)), 0.4, None
    )
    core = ndimage.distance_transform_edt(blob) > thickness
    if not core.any():
        raise RenderError(
            "ring_too_thin", f"a rim {rim_width} px thick fills the whole blob of radius {radius}: thin the rim"
        )
    mean, step, noise = _local_stats(canvas, anatomy, weight, np.zeros_like(blob))
    levels = np.where(core, core_contrast, rim_contrast) * step / opacity
    target = mean + ndimage.gaussian_filter(levels, max(feather, 1.5))
    target = target + heterogeneity * step * _unit_field(canvas.shape, rng, max(radius / 4, 1))
    canvas = _replace(canvas, rng, weight, target, noise, opacity)
    return _finish(canvas, anatomy, rng, [weight], [np.where(core, CORE, BODY)])


def add_subtle_patch(
    image: np.ndarray,
    anatomy: Anatomy,
    rng: np.random.Generator,
    *,
    radius: float = 18.0,
    contrast: float = 1.8,
    elongation: float = 1.5,
    irregularity: float = 0.4,
    feather: float = 4.0,
    heterogeneity: float = 0.3,
    centre: tuple[float, float] | None = None,
    region: np.ndarray | None = None,
) -> Forgery:
    """A low-contrast patch: an additive shift of ``contrast`` tissue SDs, modulated by ``heterogeneity``, that
    leaves the anatomy and its texture in place, with a wide feather. Raises RenderError for a contrast magnitude
    outside SUBTLE_CONTRAST."""
    if not SUBTLE_CONTRAST[0] <= abs(contrast) <= SUBTLE_CONTRAST[1]:
        raise RenderError(
            "subtle_out_of_range", f"a subtle patch's contrast magnitude lies in {SUBTLE_CONTRAST}, got {contrast}"
        )
    canvas = _to_float(image)
    blob, weight = _place(
        canvas.shape, anatomy, rng, radius, elongation, irregularity, feather, _free(anatomy, region), centre
    )
    _, step, _ = _local_stats(canvas, anatomy, weight, np.zeros_like(blob))
    shift = contrast * step * (1 + heterogeneity * _unit_field(canvas.shape, rng, max(radius / 3, 1)))
    canvas = np.clip(canvas + weight * shift, 0.0, 1.0)
    return _finish(canvas, anatomy, rng, [weight], [np.full(blob.shape, BODY)])


def add_multifocal(
    image: np.ndarray,
    anatomy: Anatomy,
    rng: np.random.Generator,
    *,
    count: int = 3,
    radius_range: tuple[float, float] = (8.0, 12.0),
    contrast: float = 3.0,
    elongation: float = 1.3,
    irregularity: float = 0.25,
    feather: float = 1.5,
    opacity: float = 0.85,
    heterogeneity: float = 0.3,
    region: np.ndarray | None = None,
) -> Forgery:
    """``count`` small focal lesions, radii drawn from ``radius_range``, each box at least MULTIFOCAL_GAP px clear of
    the others' and each centre in ``region`` where given. Raises RenderError when PLACEMENT_ATTEMPTS draws cannot
    seat them all."""
    canvas = _to_float(image)
    weights: list[np.ndarray] = []
    taken = np.zeros_like(anatomy.brain)
    free = _free(anatomy, region)
    for _ in range(PLACEMENT_ATTEMPTS):
        if len(weights) == count:
            break
        radius = rng.uniform(*radius_range)
        _, weight = _place(canvas.shape, anatomy, rng, radius, elongation, irregularity, feather, free & ~taken, None)
        x1, y1, x2, y2 = _box(weight >= MASK_WEIGHT)
        footprint = np.zeros_like(taken)
        footprint[
            max(y1 - MULTIFOCAL_GAP, 0) : y2 + MULTIFOCAL_GAP, max(x1 - MULTIFOCAL_GAP, 0) : x2 + MULTIFOCAL_GAP
        ] = 1
        if (footprint & taken).any() or (weight >= SUPPORT_WEIGHT)[taken].any():
            continue
        occupied = np.any([w >= SUPPORT_WEIGHT for w in weights], axis=0) if weights else np.zeros_like(taken)
        mean, step, noise = _local_stats(canvas, anatomy, weight, occupied)
        target = (
            mean
            + contrast * step / opacity
            + heterogeneity * step * _unit_field(canvas.shape, rng, max(radius / 3, 1))
        )
        canvas = _replace(canvas, rng, weight, target, noise, opacity)
        weights.append(weight)
        taken |= footprint | (weight >= SUPPORT_WEIGHT)
    if len(weights) < count:
        raise RenderError(
            "cannot_seat",
            f"seated {len(weights)} of {count} lesions in {PLACEMENT_ATTEMPTS} draws: lower count or radii",
        )
    return _finish(canvas, anatomy, rng, weights, [np.full(taken.shape, BODY)] * len(weights))


def _edema_bed(anatomy: Anatomy) -> np.ndarray:
    """Where edema may spread and how strongly: 1 in white matter and EDEMA_GREY_SHARE in grey, softened over a
    couple of px, ramping in over EDEMA_RAMP px from CSF and the brain edge and faded out BRAIN_MARGIN + 5 px inside
    the brain edge; exactly 0 off the parenchyma."""
    share = ndimage.gaussian_filter(np.where(anatomy.white_matter, 1.0, EDEMA_GREY_SHARE), 1.5)
    ramp = np.clip(ndimage.distance_transform_edt(anatomy.parenchyma) / EDEMA_RAMP, 0.0, 1.0)
    depth = ndimage.distance_transform_edt(anatomy.brain)
    interior = ndimage.gaussian_filter((depth >= BRAIN_MARGIN + 5).astype(float), 2.0)
    return share * ramp * interior


def apply_edema_halo(
    forgery: Forgery,
    anatomy: Anatomy,
    rng: np.random.Generator,
    *,
    width: float = 8.0,
    contrast: float = 2.5,
    irregularity: float = 0.4,
) -> Forgery:
    """A new render of ``forgery``'s canvas with a soft halo around each lesion: an additive shift of ``contrast``
    tissue SDs over a band reaching ``width`` px (modulated by smooth noise of relative amplitude ``irregularity``) out
    from the lesion's mask, whose outer edge falls as a sigmoid of softness ``width`` / 4, scaled by the edema bed so
    it follows white matter and never touches CSF. Each lesion's weight becomes the larger of its own and its halo's,
    so its box covers the halo's half-maximum extent (grey-matter edema, under half strength, stays outside it), and
    the pixels it adds to the lesion's mask are labelled HALO."""
    canvas = forgery.canvas.copy()
    bed = _edema_bed(anatomy)
    supports = forgery.weights >= SUPPORT_WEIGHT
    weights, parts = [], []
    for index, (weight, part) in enumerate(zip(forgery.weights, forgery.parts, strict=True)):
        mask = weight >= MASK_WEIGHT
        ring = _ring(mask, anatomy) & ~_others(supports, index)
        if ring.sum() < MIN_RING_PIXELS:
            raise RenderError(
                "no_ring_tissue",
                f"the ring around a lesion holds {int(ring.sum())} parenchyma pixels: place it deeper",
            )
        _, sd = _tissue_stats(canvas, ring)
        reach = width * np.clip(1 + irregularity * _unit_field(canvas.shape, rng, width), 0.3, None)
        halo = expit((reach - ndimage.distance_transform_edt(~mask)) / max(width / 4, 1.5))
        halo = ndimage.gaussian_filter(halo, 1.0) * bed
        canvas = np.clip(canvas + halo * (1 - weight) * contrast * sd, 0.0, 1.0)
        weights.append(np.maximum(weight, halo))
        parts.append(np.where(mask, part, HALO))
    return _finish(canvas, anatomy, rng, weights, parts)


def render_sham(image: np.ndarray, anatomy: Anatomy, rng: np.random.Generator) -> Forgery:
    """A clean negative: ``image`` through the forged path's processing chain with no lesion and no boxes."""
    return _finish(_to_float(image), anatomy, rng, [], [])


def assess_validity(image: np.ndarray, anatomy: Anatomy, weights: np.ndarray, parts: np.ndarray) -> Verdict:
    """Validity gate V over a processed uint8 ``image``, its per-lesion ``weights`` (n, H, W) and ``parts`` labels
    (n, H, W). Each lesion's support lies at least BRAIN_MARGIN px deep in the brain; each mask lies at least
    PARENCHYMA_SHARE in parenchyma; each mask covers MIN_AREA_FRACTION to MAX_AREA_FRACTION of the brain and all of
    them together at most MAX_AREA_FRACTION; the mean of one of the mask's parts (each of at least MIN_RING_PIXELS)
    differs from the parenchyma ring's (other lesions excluded) by at least MIN_CNR ring SDs on the quantised image,
    so a bright rim around a dark core, or a lesion inside fainter edema, is not averaged away; a ring's rim on its own
    reaches MIN_RIM_CNR; no weight changes faster than MAX_EDGE_SLOPE per pixel."""
    x = image.astype(float)
    brain_area = float(anatomy.brain.sum())
    depth = ndimage.distance_transform_edt(anatomy.brain)
    supports = weights >= SUPPORT_WEIGHT
    failures: list[Failure] = []
    checks: list[LesionCheck] = []
    if len(weights) == 0:
        failures.append(Failure(None, "no_lesion", "the render has no lesion weights"))
    for index, (weight, part) in enumerate(zip(weights, parts, strict=True)):
        mask, support = weight >= MASK_WEIGHT, weight >= SUPPORT_WEIGHT
        area = float(mask.sum()) / brain_area
        lesion_depth = float(depth[support].min()) if support.any() else 0.0
        share = _parenchyma_share(mask, anatomy)
        ring = _ring(mask, anatomy) & ~_others(supports, index)
        cnrs = {}
        if ring.sum() >= MIN_RING_PIXELS:
            sd = max(float(x[ring].std()), MIN_RING_STD)
            for label in np.unique(part[mask]):
                region = mask & (part == label)
                if region.sum() >= MIN_RING_PIXELS:
                    cnrs[int(label)] = abs(float(x[region].mean()) - float(x[ring].mean())) / sd
        cnr = max(cnrs.values(), default=0.0)
        rim_cnr = cnrs.get(BODY, 0.0) if (part[mask] == CORE).any() else None
        slope = float(np.hypot(*np.gradient(weight.astype(float))).max())
        checks.append(LesionCheck(area, lesion_depth, share, cnr, slope, rim_cnr))
        if lesion_depth < BRAIN_MARGIN:
            failures.append(Failure(index, "outside_brain", f"support {lesion_depth:.1f} px deep < {BRAIN_MARGIN}"))
        if share < PARENCHYMA_SHARE:
            failures.append(
                Failure(index, "in_csf", f"{share:.0%} of the mask in parenchyma < {PARENCHYMA_SHARE:.0%}")
            )
        if area < MIN_AREA_FRACTION:
            failures.append(Failure(index, "too_small", f"area {area:.4%} of brain < {MIN_AREA_FRACTION:.2%}"))
        if area > MAX_AREA_FRACTION:
            failures.append(Failure(index, "too_large", f"area {area:.2%} of brain > {MAX_AREA_FRACTION:.0%}"))
        if cnr < MIN_CNR:
            failures.append(Failure(index, "low_cnr", f"CNR {cnr:.2f} < {MIN_CNR} over {int(ring.sum())} ring px"))
        if rim_cnr is not None and rim_cnr < MIN_RIM_CNR:
            failures.append(Failure(index, "low_rim_cnr", f"rim CNR {rim_cnr:.2f} < {MIN_RIM_CNR}"))
        if slope > MAX_EDGE_SLOPE:
            failures.append(Failure(index, "hard_edge", f"weight slope {slope:.2f}/px > {MAX_EDGE_SLOPE}"))
    total = float(np.any(weights >= MASK_WEIGHT, axis=0).sum()) / brain_area if len(weights) else 0.0
    if len(weights) > 1 and total > MAX_AREA_FRACTION:
        failures.append(Failure(None, "too_large", f"lesions cover {total:.2%} of brain > {MAX_AREA_FRACTION:.0%}"))
    return Verdict(tuple(failures), tuple(checks))

"""Lesion renderer for the Forger: irregular focal, ring-enhancing, subtle and multifocal lesions written into clean
slices, an edema halo around them, the sham path that runs the same processing with no lesion, and the validity gate a
render must pass. Lesion intensity is set from the surrounding tissue and its texture from the slice's own noise.

Boxes are [x1, y1, x2, y2] pixel edges, x2 and y2 exclusive, as in ``rewards``.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy import ndimage
from scipy.special import expit

from medimg.env import rewards

MIN_AREA_FRACTION = 0.0015
MAX_AREA_FRACTION = 0.12
MIN_CNR = 1.2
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
BRAIN_THRESHOLD = 0.12
BRAIN_OPENING_RADIUS = 3
# Placement avoids the brain's intensity tails, which are CSF on both T1 and T2.
TISSUE_QUANTILES = (0.1, 0.9)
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
class Forgery:
    """A render. ``image`` is the processed uint8 slice; ``boxes`` (n, 4) holds one gold box per lesion; ``weights``
    (n, H, W) each lesion's feathered weight; ``canvas`` the float slice with its lesions before processing."""

    image: np.ndarray
    boxes: np.ndarray
    weights: np.ndarray
    canvas: np.ndarray

    @property
    def masks(self) -> np.ndarray:
        return self.weights >= MASK_WEIGHT


@dataclass(frozen=True)
class Failure:
    lesion: int | None
    code: str
    detail: str


@dataclass(frozen=True)
class LesionCheck:
    area_fraction: float
    depth: float
    cnr: float
    edge_slope: float


@dataclass(frozen=True)
class Verdict:
    """``failures`` carries one entry per failed check, coded ``no_lesion``, ``outside_brain``, ``too_small``,
    ``too_large``, ``low_cnr`` or ``hard_edge``; ``lesions`` the measured values per lesion."""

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


def _disk(radius: int) -> np.ndarray:
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    return x**2 + y**2 <= radius**2


def build_brain_mask(image: np.ndarray) -> np.ndarray:
    """Parenchyma mask of a single-panel slice: the largest component of the head mask's pixels above BRAIN_THRESHOLD
    in normalised intensity after an opening, holes filled. The opening cuts the thin links across the dark skull, so
    on unstripped slices the scalp and orbits fall away. Raises ValueError on a slice with no such component."""
    norm = rewards.normalise_intensity(image)
    head, _ = rewards.head_mask(norm)
    bright = ndimage.binary_opening(head & (norm > BRAIN_THRESHOLD), structure=_disk(BRAIN_OPENING_RADIUS))
    labels, count = ndimage.label(bright)
    if count == 0:
        raise ValueError("no brain component: the slice has no head pixels above BRAIN_THRESHOLD after the opening")
    return ndimage.binary_fill_holes(labels == 1 + int(np.argmax(np.bincount(labels.ravel())[1:])))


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


def _ring(mask: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
    distance = ndimage.distance_transform_edt(~mask)
    return brain_mask & (distance > RING_GAP) & (distance <= RING_GAP + RING_WIDTH)


def _tissue_stats(x: np.ndarray, region: np.ndarray) -> tuple[float, float]:
    """Mean and SD of ``x`` over ``region``, the SD floored at one grey level: the gate's CNR statistics, so a
    lesion's ``contrast`` is the CNR it is rendered at before processing."""
    values = x[region]
    return float(values.mean()), max(float(values.std()), 1 / 255)


def _box(mask: np.ndarray) -> list[int]:
    if not mask.any():
        raise ValueError("a lesion's weight never reaches MASK_WEIGHT: raise its radius or lower its feather")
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


def _draw_centre(
    x: np.ndarray, brain_mask: np.ndarray, rng: np.random.Generator, reach: float, free: np.ndarray
) -> tuple[float, float]:
    """A tissue pixel (smoothed intensity inside TISSUE_QUANTILES of the brain's) at least ``reach`` + BRAIN_MARGIN
    deep in the brain and in ``free``."""
    depth = ndimage.distance_transform_edt(brain_mask)
    smooth = ndimage.gaussian_filter(x, 2.0)
    low, high = np.quantile(smooth[brain_mask], TISSUE_QUANTILES)
    candidates = np.argwhere((depth >= reach + BRAIN_MARGIN) & (smooth >= low) & (smooth <= high) & free)
    if len(candidates) == 0:
        raise ValueError(f"no tissue {reach + BRAIN_MARGIN:.0f} px deep in the brain mask: lower the radius")
    y, x_ = candidates[rng.integers(len(candidates))]
    return float(y), float(x_)


def _local_stats(canvas: np.ndarray, brain_mask: np.ndarray, weight: np.ndarray, occupied: np.ndarray):
    """The tissue mean over the ring around ``weight``'s mask, the step (ring SD over the mask's mean weight) that
    shifts the mask's mean by one ring SD, and the slice's noise over the ring and the mask."""
    mask = weight >= MASK_WEIGHT
    if not mask.any():
        raise ValueError("a lesion's weight never reaches MASK_WEIGHT: raise its radius or lower its feather")
    ring = _ring(mask, brain_mask) & ~occupied
    if ring.sum() < MIN_RING_PIXELS:
        raise ValueError(f"the ring around a lesion holds {int(ring.sum())} brain pixels: place it deeper")
    mean, sd = _tissue_stats(canvas, ring)
    return mean, sd / float(weight[mask].mean()), _estimate_noise(canvas, ring | (mask & brain_mask))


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


def _finish(canvas: np.ndarray, brain_mask: np.ndarray, rng: np.random.Generator, weights: list) -> Forgery:
    stack = np.array(weights, np.float32).reshape(-1, *canvas.shape)
    boxes = np.array([_box(w >= MASK_WEIGHT) for w in stack], int).reshape(-1, 4)
    return Forgery(_process(canvas, brain_mask, rng), boxes, stack, canvas)


def _resolve_centre(canvas, brain_mask, rng, reach, centre) -> tuple[float, float]:
    if centre is not None:
        return float(centre[1]), float(centre[0])
    return _draw_centre(canvas, brain_mask, rng, reach, np.ones_like(brain_mask))


def add_focal_lesion(
    image: np.ndarray,
    brain_mask: np.ndarray,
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
) -> Forgery:
    """One irregular blob of equivalent radius ``radius`` px whose mean sits ``contrast`` tissue SDs from its ring's
    mean (negative darkens). ``opacity`` is the share of the underlying anatomy it replaces, ``heterogeneity`` the
    SD (in tissue SDs) of its smooth internal variation. ``centre`` (x, y) overrides the drawn placement."""
    canvas = _to_float(image)
    reach = _reach(radius, elongation, irregularity, feather)
    yx = _resolve_centre(canvas, brain_mask, rng, reach, centre)
    blob = _blob(canvas.shape, yx, rng, radius, elongation, irregularity)
    weight = ndimage.gaussian_filter(blob.astype(float), feather)
    mean, step, noise = _local_stats(canvas, brain_mask, weight, np.zeros_like(blob))
    target = (
        mean + contrast * step / opacity + heterogeneity * step * _unit_field(canvas.shape, rng, max(radius / 3, 1))
    )
    canvas = _replace(canvas, rng, weight, target, noise, opacity)
    return _finish(canvas, brain_mask, rng, [weight])


def add_ring_lesion(
    image: np.ndarray,
    brain_mask: np.ndarray,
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
) -> Forgery:
    """An enhancing rim at ``rim_contrast`` tissue SDs around a core at ``core_contrast`` (darker when negative, e.g.
    necrosis). The rim is ``rim_width`` px thick on average, its thickness varied by smooth noise of relative amplitude
    ``rim_irregularity`` (floored at 40 percent), and its step to the core softened over the feather; otherwise as
    :func:`add_focal_lesion`."""
    canvas = _to_float(image)
    reach = _reach(radius, elongation, irregularity, feather)
    yx = _resolve_centre(canvas, brain_mask, rng, reach, centre)
    blob = _blob(canvas.shape, yx, rng, radius, elongation, irregularity)
    thickness = rim_width * np.clip(
        1 + rim_irregularity * _unit_field(canvas.shape, rng, max(radius / 2, 1)), 0.4, None
    )
    core = ndimage.distance_transform_edt(blob) > thickness
    if not core.any():
        raise ValueError(f"a rim {rim_width} px thick fills the whole blob of radius {radius}: thin the rim")
    weight = ndimage.gaussian_filter(blob.astype(float), feather)
    mean, step, noise = _local_stats(canvas, brain_mask, weight, np.zeros_like(blob))
    levels = np.where(core, core_contrast, rim_contrast) * step / opacity
    target = mean + ndimage.gaussian_filter(levels, max(feather, 1.5))
    target = target + heterogeneity * step * _unit_field(canvas.shape, rng, max(radius / 4, 1))
    canvas = _replace(canvas, rng, weight, target, noise, opacity)
    return _finish(canvas, brain_mask, rng, [weight])


def add_subtle_patch(
    image: np.ndarray,
    brain_mask: np.ndarray,
    rng: np.random.Generator,
    *,
    radius: float = 18.0,
    contrast: float = 1.8,
    elongation: float = 1.5,
    irregularity: float = 0.4,
    feather: float = 4.0,
    heterogeneity: float = 0.3,
    centre: tuple[float, float] | None = None,
) -> Forgery:
    """A low-contrast patch: an additive shift of ``contrast`` tissue SDs, modulated by ``heterogeneity``, that
    leaves the anatomy and its texture in place, with a wide feather."""
    canvas = _to_float(image)
    reach = _reach(radius, elongation, irregularity, feather)
    yx = _resolve_centre(canvas, brain_mask, rng, reach, centre)
    blob = _blob(canvas.shape, yx, rng, radius, elongation, irregularity)
    weight = ndimage.gaussian_filter(blob.astype(float), feather)
    _, step, _ = _local_stats(canvas, brain_mask, weight, np.zeros_like(blob))
    shift = contrast * step * (1 + heterogeneity * _unit_field(canvas.shape, rng, max(radius / 3, 1)))
    canvas = np.clip(canvas + weight * shift, 0.0, 1.0)
    return _finish(canvas, brain_mask, rng, [weight])


def add_multifocal(
    image: np.ndarray,
    brain_mask: np.ndarray,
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
) -> Forgery:
    """``count`` small focal lesions, radii drawn from ``radius_range``, each box at least MULTIFOCAL_GAP px clear of
    the others'. Raises ValueError when PLACEMENT_ATTEMPTS draws cannot seat them all."""
    canvas = _to_float(image)
    weights: list[np.ndarray] = []
    taken = np.zeros_like(brain_mask)
    for _ in range(PLACEMENT_ATTEMPTS):
        if len(weights) == count:
            break
        radius = rng.uniform(*radius_range)
        reach = _reach(radius, elongation, irregularity, feather)
        yx = _draw_centre(canvas, brain_mask, rng, reach, ~taken)
        blob = _blob(canvas.shape, yx, rng, radius, elongation, irregularity)
        weight = ndimage.gaussian_filter(blob.astype(float), feather)
        x1, y1, x2, y2 = _box(weight >= MASK_WEIGHT)
        footprint = np.zeros_like(taken)
        footprint[
            max(y1 - MULTIFOCAL_GAP, 0) : y2 + MULTIFOCAL_GAP, max(x1 - MULTIFOCAL_GAP, 0) : x2 + MULTIFOCAL_GAP
        ] = 1
        if (footprint & taken).any() or (weight >= SUPPORT_WEIGHT)[taken].any():
            continue
        occupied = np.any([w >= SUPPORT_WEIGHT for w in weights], axis=0) if weights else np.zeros_like(taken)
        mean, step, noise = _local_stats(canvas, brain_mask, weight, occupied)
        target = (
            mean
            + contrast * step / opacity
            + heterogeneity * step * _unit_field(canvas.shape, rng, max(radius / 3, 1))
        )
        canvas = _replace(canvas, rng, weight, target, noise, opacity)
        weights.append(weight)
        taken |= footprint | (weight >= SUPPORT_WEIGHT)
    if len(weights) < count:
        raise ValueError(
            f"seated {len(weights)} of {count} lesions in {PLACEMENT_ATTEMPTS} draws: lower count or radii"
        )
    return _finish(canvas, brain_mask, rng, weights)


def apply_edema_halo(
    forgery: Forgery,
    brain_mask: np.ndarray,
    rng: np.random.Generator,
    *,
    width: float = 8.0,
    contrast: float = 2.5,
    irregularity: float = 0.4,
) -> Forgery:
    """A new render of ``forgery``'s canvas with a soft halo around each lesion: an additive shift of ``contrast``
    tissue SDs over a band reaching ``width`` px (modulated by smooth noise of relative amplitude ``irregularity``) out
    from the lesion's mask, whose outer edge falls as a sigmoid of softness ``width`` / 4, faded out BRAIN_MARGIN + 5
    px inside the brain edge. Each lesion's weight becomes the larger of its own and its halo's, so its box covers the
    halo's half-maximum extent."""
    canvas = forgery.canvas.copy()
    depth = ndimage.distance_transform_edt(brain_mask)
    interior = ndimage.gaussian_filter((depth >= BRAIN_MARGIN + 5).astype(float), 2.0)
    occupied = np.any(forgery.weights >= SUPPORT_WEIGHT, axis=0)
    weights = []
    for weight in forgery.weights:
        mask = weight >= MASK_WEIGHT
        ring = _ring(mask, brain_mask) & ~occupied
        if ring.sum() < MIN_RING_PIXELS:
            raise ValueError(f"the ring around a lesion holds {int(ring.sum())} brain pixels: place it deeper")
        _, sd = _tissue_stats(canvas, ring)
        reach = width * np.clip(1 + irregularity * _unit_field(canvas.shape, rng, width), 0.3, None)
        halo = expit((reach - ndimage.distance_transform_edt(~mask)) / max(width / 4, 1.5)) * interior
        halo = np.maximum(ndimage.gaussian_filter(halo, 1.0), mask)
        canvas = np.clip(canvas + halo * (1 - weight) * contrast * sd, 0.0, 1.0)
        weights.append(np.maximum(weight, halo))
    return _finish(canvas, brain_mask, rng, weights)


def render_sham(image: np.ndarray, brain_mask: np.ndarray, rng: np.random.Generator) -> Forgery:
    """A clean negative: ``image`` through the forged path's processing chain with no lesion and no boxes."""
    return _finish(_to_float(image), brain_mask, rng, [])


def assess_validity(image: np.ndarray, brain_mask: np.ndarray, weights: np.ndarray) -> Verdict:
    """Validity gate V over a processed uint8 ``image`` and its per-lesion ``weights`` (n, H, W). Each lesion's
    support lies at least BRAIN_MARGIN px deep in ``brain_mask``; each mask covers MIN_AREA_FRACTION to
    MAX_AREA_FRACTION of the brain and all of them together at most MAX_AREA_FRACTION; each mask's mean differs from
    its ring's (other lesions excluded) by at least MIN_CNR ring SDs on the quantised image; no weight changes faster
    than MAX_EDGE_SLOPE per pixel."""
    x = image.astype(float)
    brain_area = float(brain_mask.sum())
    depth = ndimage.distance_transform_edt(brain_mask)
    occupied = np.any(weights >= SUPPORT_WEIGHT, axis=0) if len(weights) else np.zeros_like(brain_mask)
    failures: list[Failure] = []
    checks: list[LesionCheck] = []
    if len(weights) == 0:
        failures.append(Failure(None, "no_lesion", "the render has no lesion weights"))
    for index, weight in enumerate(weights):
        mask, support = weight >= MASK_WEIGHT, weight >= SUPPORT_WEIGHT
        area = float(mask.sum()) / brain_area
        lesion_depth = float(depth[support].min()) if support.any() else 0.0
        ring = _ring(mask, brain_mask) & ~occupied
        if ring.sum() >= MIN_RING_PIXELS and mask.any():
            cnr = abs(float(x[mask].mean()) - float(x[ring].mean())) / max(float(x[ring].std()), MIN_RING_STD)
        else:
            cnr = 0.0
        slope = float(np.hypot(*np.gradient(weight.astype(float))).max())
        checks.append(LesionCheck(area, lesion_depth, cnr, slope))
        if lesion_depth < BRAIN_MARGIN:
            failures.append(Failure(index, "outside_brain", f"support {lesion_depth:.1f} px deep < {BRAIN_MARGIN}"))
        if area < MIN_AREA_FRACTION:
            failures.append(Failure(index, "too_small", f"area {area:.4%} of brain < {MIN_AREA_FRACTION:.2%}"))
        if area > MAX_AREA_FRACTION:
            failures.append(Failure(index, "too_large", f"area {area:.2%} of brain > {MAX_AREA_FRACTION:.0%}"))
        if cnr < MIN_CNR:
            failures.append(Failure(index, "low_cnr", f"CNR {cnr:.2f} < {MIN_CNR} over {int(ring.sum())} ring px"))
        if slope > MAX_EDGE_SLOPE:
            failures.append(Failure(index, "hard_edge", f"weight slope {slope:.2f}/px > {MAX_EDGE_SLOPE}"))
    total = float(np.any(weights >= MASK_WEIGHT, axis=0).sum()) / brain_area if len(weights) else 0.0
    if len(weights) > 1 and total > MAX_AREA_FRACTION:
        failures.append(Failure(None, "too_large", f"lesions cover {total:.2%} of brain > {MAX_AREA_FRACTION:.0%}"))
    return Verdict(tuple(failures), tuple(checks))

"""Synthetic brain slices for the localiser tests: a mirror-symmetric head (bright rim, textured interior, dark
midline) about a known, optionally tilted axis, with bright square lesions where asked, and the same head dimmed with
two lateral ventricles for the Forger's tests."""

import math

import numpy as np

SIZE = 480
YS, XS = np.mgrid[0:SIZE, 0:SIZE].astype(float)
# The synthetic head's normalised radius: its textured interior (the brain) lies inside 0.85, its bright rim outside.
HEAD_RADIUS = ((XS - 240) / (0.31 * SIZE)) ** 2 + ((YS - 240) / (0.4 * SIZE)) ** 2
# Two lateral ventricles, 12 percent of the brain: a lesion drawn anywhere in the brain often lands in one.
VENTRICLES = np.logical_or.reduce([((XS - x) / 25) ** 2 + ((YS - 230) / 60) ** 2 < 1 for x in (195, 285)])


def synthetic_brain(
    size: int = 480,
    tilt_degrees: float = 0.0,
    centre_shift: float = 0.0,
    lesions: tuple[tuple[int, int, int, int], ...] = (),
    lesion_intensity: float = 1.0,
    noise: float = 0.0,
) -> np.ndarray:
    """uint8 slice; ``lesions`` are [x1, y1, x2, y2] boxes filled at ``lesion_intensity``, and ``noise`` the standard
    deviation of seeded Gaussian noise added inside the head, which breaks its mirror symmetry."""
    ys, xs = np.mgrid[0:size, 0:size].astype(float)
    cx, cy = size / 2 + centre_shift, size / 2
    cos, sin = math.cos(math.radians(tilt_degrees)), math.sin(math.radians(tilt_degrees))
    across = (xs - cx) * cos + (ys - cy) * sin
    along = -(xs - cx) * sin + (ys - cy) * cos
    radius = (across / (0.31 * size)) ** 2 + (along / (0.4 * size)) ** 2
    image = np.where(radius < 1, 0.55, 0.0)
    image = np.where((radius > 0.85) & (radius < 1), 0.9, image)
    image += np.where(radius < 0.85, 0.15 * np.cos(np.abs(across) / 12) * np.cos(along / 20), 0.0)
    image = np.where((np.abs(across) < 4) & (radius < 0.85), 0.2, image)
    for x1, y1, x2, y2 in lesions:
        image[y1:y2, x1:x2] = lesion_intensity
    image += np.where(radius < 1, np.random.default_rng(0).normal(0.0, noise, image.shape), 0.0)
    return np.clip(image * 255, 0, 255).astype(np.uint8)


def with_ventricles(level: int) -> np.ndarray:
    """The synthetic brain dimmed to 70 percent, so its tissue (0.55 of full scale before dimming, SD near 0.08) has
    headroom for a bright lesion below TARGET_RANGE's ceiling, as real slices do; its ventricles filled at ``level``
    with the tissue's noise: dark CSF for a T1 slice, bright for a T2."""
    noise = np.random.default_rng(1).normal(0.0, 5.0, (SIZE, SIZE))
    base = synthetic_brain(noise=0.03) * 0.7
    return np.clip(np.where(VENTRICLES, level + noise, base), 0, 255).astype(np.uint8)

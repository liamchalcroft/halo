import numpy as np
import pytest
from scipy import ndimage

from medimg.env import synth_lib
from medimg.env.synth_lib import Forgery, assess_validity
from medimg.tests.brains import synthetic_brain


@pytest.fixture(scope="module")
def image() -> np.ndarray:
    """The synthetic brain dimmed to 70 percent, so its tissue (0.55 of full scale before dimming, SD near 0.08) has
    headroom for a bright lesion below TARGET_RANGE's ceiling, as real slices do."""
    return (synthetic_brain(noise=0.03) * 0.7).astype(np.uint8)


@pytest.fixture(scope="module")
def brain(image) -> np.ndarray:
    return synth_lib.build_brain_mask(image)


def focal(image, brain, rng, **kwargs):
    return synth_lib.add_focal_lesion(image, brain, rng, **kwargs)


def ring(image, brain, rng, **kwargs):
    return synth_lib.add_ring_lesion(image, brain, rng, **kwargs)


def subtle(image, brain, rng, **kwargs):
    return synth_lib.add_subtle_patch(image, brain, rng, **kwargs)


def multifocal(image, brain, rng, **kwargs):
    return synth_lib.add_multifocal(image, brain, rng, **kwargs)


def edema(image, brain, rng, **kwargs):
    return synth_lib.apply_edema_halo(synth_lib.add_focal_lesion(image, brain, rng), brain, rng, **kwargs)


PRIMITIVES = [focal, ring, subtle, multifocal, edema]


def render(primitive, image, brain, seed, **kwargs) -> Forgery:
    return primitive(image, brain, np.random.default_rng(seed), **kwargs)


def codes(verdict) -> set[str]:
    return {failure.code for failure in verdict.failures}


def highpass_std(image: np.ndarray, region: np.ndarray) -> float:
    x = image.astype(float)
    return float((x - ndimage.gaussian_filter(x, 1.0))[region].std())


def highpass_robust_std(image: np.ndarray, region: np.ndarray) -> float:
    """1.4826 MAD of the high-pass residual: the noise SD with anatomical edges discounted."""
    x = image.astype(float) if image.dtype == np.uint8 else image * 255
    values = (x - ndimage.gaussian_filter(x, 1.0))[region]
    return 1.4826 * float(np.median(np.abs(values - np.median(values))))


def surround(mask: np.ndarray, brain: np.ndarray) -> np.ndarray:
    distance = ndimage.distance_transform_edt(~mask)
    return brain & (distance > 3) & (distance <= 13)


def lesion_free_region(brain: np.ndarray, forgery: Forgery) -> np.ndarray:
    """Brain pixels at least 12 px clear of every lesion's support and 8 px inside the brain edge."""
    support = np.any(forgery.weights >= synth_lib.SUPPORT_WEIGHT, axis=0)
    return ndimage.binary_erosion(brain, iterations=8) & (ndimage.distance_transform_edt(~support) > 12)


# Brain mask


def test_brain_mask_drops_a_scalp_ring_across_a_dark_skull(image):
    ys, xs = np.mgrid[0:480, 0:480].astype(float)
    radius = ((xs - 240) / (0.31 * 480)) ** 2 + ((ys - 240) / (0.4 * 480)) ** 2
    scalp = (radius > 1.12) & (radius < 1.25)
    with_scalp = np.where(scalp, 200, image).astype(np.uint8)
    mask = synth_lib.build_brain_mask(with_scalp)
    assert mask[240, 240]
    assert not mask[scalp].any()
    assert mask[radius < 0.8].all()


def test_float_slice_is_refused(brain):
    with pytest.raises(ValueError, match="2D uint8"):
        synth_lib.add_focal_lesion(np.zeros((480, 480)), brain, np.random.default_rng(0))


# Determinism, boxes, range


@pytest.mark.parametrize("primitive", PRIMITIVES)
def test_render_is_deterministic_under_a_seed(primitive, image, brain):
    first, again, other = (render(primitive, image, brain, seed) for seed in (3, 3, 4))
    assert np.array_equal(first.image, again.image)
    assert np.array_equal(first.boxes, again.boxes)
    assert np.array_equal(first.weights, again.weights)
    assert not np.array_equal(first.image, other.image)


@pytest.mark.parametrize("primitive", PRIMITIVES)
def test_gold_box_is_the_tight_bound_of_its_mask(primitive, image, brain):
    forgery = render(primitive, image, brain, 5)
    assert len(forgery.boxes) == len(forgery.masks) >= 1
    for (x1, y1, x2, y2), mask in zip(forgery.boxes, forgery.masks, strict=True):
        inside = np.zeros_like(mask)
        inside[y1:y2, x1:x2] = True
        assert mask.any() and not (mask & ~inside).any()
        assert mask[y1, x1:x2].any() and mask[y2 - 1, x1:x2].any()
        assert mask[y1:y2, x1].any() and mask[y1:y2, x2 - 1].any()


@pytest.mark.parametrize("sign", [1, -1])
def test_extreme_contrast_stays_textured_within_uint8(sign, image, brain):
    forgery = render(focal, image, brain, 2, contrast=40.0 * sign)
    mask = forgery.masks[0]
    assert forgery.image.dtype == np.uint8
    lesion = forgery.image[ndimage.binary_erosion(mask, iterations=2)]
    around = forgery.image[surround(mask, brain)]
    if sign > 0:
        assert 180 < np.median(lesion) < 255 and lesion.mean() > around.mean() + 60
    else:
        assert 0 < np.median(lesion) < 40 and lesion.mean() < around.mean() - 30
    assert (lesion == (255 if sign > 0 else 0)).mean() < 0.05
    assert highpass_robust_std(forgery.image, ndimage.binary_erosion(mask, iterations=2)) > 1.0


def test_multifocal_boxes_keep_their_gap(image, brain):
    for seed in range(4):
        boxes = render(multifocal, image, brain, seed, count=4).boxes
        assert len(boxes) == 4
        for i in range(4):
            for j in range(i + 1, 4):
                (ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2) = boxes[i], boxes[j]
                gap = max(bx1 - ax2, ax1 - bx2, by1 - ay2, ay1 - by2)
                assert gap >= synth_lib.MULTIFOCAL_GAP, (seed, boxes[i], boxes[j])


def test_multifocal_that_cannot_fit_raises(image, brain):
    with pytest.raises(ValueError, match="seated"):
        render(multifocal, image, brain, 0, count=40, radius_range=(20.0, 24.0))


def test_edema_box_contains_the_lesion_and_brightens_its_surround(image, brain):
    base = render(focal, image, brain, 6)
    halo = synth_lib.apply_edema_halo(base, brain, np.random.default_rng(6), width=10.0, contrast=2.0)
    (bx1, by1, bx2, by2), (hx1, hy1, hx2, hy2) = base.boxes[0], halo.boxes[0]
    assert hx1 < bx1 and hy1 < by1 and hx2 > bx2 and hy2 > by2
    band = (halo.masks[0] & ~ndimage.binary_dilation(base.masks[0], iterations=2)) & brain
    assert band.sum() > 100
    assert (halo.canvas - base.canvas)[band].mean() > 0.01
    far = ~ndimage.binary_dilation(halo.weights[0] > 0.01, iterations=3)
    assert np.abs(halo.canvas - base.canvas)[far].max() < 0.5 / 255


# Texture and the sham path


@pytest.mark.parametrize("primitive", [focal, ring, multifocal])
def test_lesion_texture_matches_the_surrounding_noise(primitive, image, brain):
    """Measured on the canvas, before the processing chain re-adds noise everywhere: a lesion that replaced the anatomy
    without its own texture would read near 1 - opacity here."""
    forgery = render(primitive, image, brain, 8)
    for mask in forgery.masks:
        interior = ndimage.binary_erosion(mask, iterations=3)
        ratio = highpass_robust_std(forgery.canvas, interior) / highpass_robust_std(
            forgery.canvas, surround(mask, brain)
        )
        assert 0.75 < ratio < 1.35, ratio


def test_sham_adds_no_lesion(image, brain):
    sham = synth_lib.render_sham(image, brain, np.random.default_rng(0))
    forged = render(focal, image, brain, 0)
    assert sham.boxes.shape == (0, 4) and sham.weights.shape == (0, 480, 480)
    assert (sham.image != image).any()
    interior = ndimage.binary_erosion(brain, iterations=12)

    def local_shift(render_image):
        return np.abs(ndimage.uniform_filter(render_image.astype(float) - image, 15)[interior]).max()

    assert local_shift(sham.image) < 5
    assert local_shift(forged.image) > 30


def test_sham_matches_the_forged_processing_statistics(image, brain):
    """Away from the lesions, forged and sham slices share their noise SD and histogram, while the raw slice (no
    processing) differs from both by more than they differ from each other."""
    seeds = range(6)
    forged = [render(primitive, image, brain, seed) for seed in seeds for primitive in (focal, ring)]
    shams = [synth_lib.render_sham(image, brain, np.random.default_rng(100 + seed)) for seed in range(12)]
    region = np.logical_and.reduce([lesion_free_region(brain, forgery) for forgery in forged])
    assert region.sum() > 20_000
    forged_noise = np.mean([highpass_std(f.image, region) for f in forged])
    sham_noise = np.mean([highpass_std(s.image, region) for s in shams])
    raw_noise = highpass_std(image, region)
    assert abs(forged_noise / sham_noise - 1) < 0.03
    assert abs(raw_noise / sham_noise - 1) > 3 * abs(forged_noise / sham_noise - 1)

    def histogram(images):
        return np.mean([np.bincount(x[region], minlength=256) / region.sum() for x in images], axis=0)

    sham_hist = histogram([s.image for s in shams])
    forged_distance = 0.5 * np.abs(histogram([f.image for f in forged]) - sham_hist).sum()
    assert forged_distance < 0.02
    assert 0.5 * np.abs(histogram([image]) - sham_hist).sum() > 3 * forged_distance


# Validity gate


# Gate-passing settings where a primitive's defaults sit near the CNR floor by design.
TYPICAL = {subtle: {"contrast": 2.5}, edema: {"contrast": 3.0}}


@pytest.mark.parametrize("primitive", PRIMITIVES)
def test_gate_accepts_typical_renders(primitive, image, brain):
    for seed in range(4):
        forgery = render(primitive, image, brain, seed, **TYPICAL.get(primitive, {}))
        verdict = assess_validity(forgery.image, brain, forgery.weights)
        assert verdict.valid, (seed, verdict.reason)
        assert all(check.edge_slope <= synth_lib.MAX_EDGE_SLOPE for check in verdict.lesions)


def test_gate_rejects_a_lesion_outside_the_brain(image, brain):
    depth = ndimage.distance_transform_edt(brain)
    y, x = np.argwhere((depth > 1) & (depth < 3))[0]
    forgery = render(focal, image, brain, 0, centre=(float(x), float(y)))
    verdict = assess_validity(forgery.image, brain, forgery.weights)
    assert "outside_brain" in codes(verdict)
    assert verdict.lesions[0].depth < synth_lib.BRAIN_MARGIN


def test_gate_rejects_a_lesion_below_the_minimum_area(image, brain):
    forgery = render(focal, image, brain, 0, radius=4.0, irregularity=0.1, feather=1.5, contrast=6.0)
    verdict = assess_validity(forgery.image, brain, forgery.weights)
    assert codes(verdict) == {"too_small"}
    assert 0 < verdict.lesions[0].area_fraction < synth_lib.MIN_AREA_FRACTION


def test_gate_rejects_a_lesion_above_the_maximum_area(image, brain):
    forgery = render(focal, image, brain, 0, radius=70.0, elongation=1.0, irregularity=0.1, centre=(240.0, 240.0))
    verdict = assess_validity(forgery.image, brain, forgery.weights)
    assert "too_large" in codes(verdict)
    assert verdict.lesions[0].area_fraction > synth_lib.MAX_AREA_FRACTION


def test_gate_rejects_a_low_contrast_lesion(image, brain):
    forgery = render(focal, image, brain, 0, contrast=0.3)
    verdict = assess_validity(forgery.image, brain, forgery.weights)
    assert codes(verdict) == {"low_cnr"}
    assert verdict.lesions[0].cnr < synth_lib.MIN_CNR
    assert verdict.reason.startswith("lesion 0: low_cnr")


def test_gate_rejects_a_hard_stamped_edge(image, brain):
    forgery = render(focal, image, brain, 0)
    stamped = forgery.masks.astype(np.float32)
    verdict = assess_validity(forgery.image, brain, stamped)
    assert codes(verdict) == {"hard_edge"}
    assert assess_validity(forgery.image, brain, forgery.weights).valid


def test_gate_rejects_a_sham(image, brain):
    sham = synth_lib.render_sham(image, brain, np.random.default_rng(0))
    assert codes(assess_validity(sham.image, brain, sham.weights)) == {"no_lesion"}


def test_gate_is_deterministic(image, brain):
    forgery = render(ring, image, brain, 1)
    assert assess_validity(forgery.image, brain, forgery.weights) == assess_validity(
        forgery.image, brain, forgery.weights
    )

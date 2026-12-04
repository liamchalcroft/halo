import numpy as np
import pytest
from scipy import ndimage

from medimg.env import synth_lib
from medimg.env.synth_lib import Anatomy, Forgery, assess_validity
from medimg.tests.brains import synthetic_brain

SIZE = 480
YS, XS = np.mgrid[0:SIZE, 0:SIZE].astype(float)
# The synthetic head's normalised radius: its textured interior (the brain) lies inside 0.85, its bright rim outside.
HEAD_RADIUS = ((XS - 240) / (0.31 * SIZE)) ** 2 + ((YS - 240) / (0.4 * SIZE)) ** 2
# Two lateral ventricles, 12 percent of the brain: a lesion drawn anywhere in the brain often lands in one.
VENTRICLES = np.logical_or.reduce([((XS - x) / 25) ** 2 + ((YS - 230) / 60) ** 2 < 1 for x in (195, 285)])


def with_ventricles(level: int) -> np.ndarray:
    """The synthetic brain dimmed to 70 percent, so its tissue (0.55 of full scale before dimming, SD near 0.08) has
    headroom for a bright lesion below TARGET_RANGE's ceiling, as real slices do; its ventricles filled at ``level``
    with the tissue's noise: dark CSF for a T1 slice, bright for a T2."""
    noise = np.random.default_rng(1).normal(0.0, 5.0, (SIZE, SIZE))
    base = synthetic_brain(noise=0.03) * 0.7
    return np.clip(np.where(VENTRICLES, level + noise, base), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def image() -> np.ndarray:
    return with_ventricles(25)


@pytest.fixture(scope="module")
def brain(image) -> Anatomy:
    return synth_lib.build_anatomy(image, HEAD_RADIUS < 0.85, "T1")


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


def ring_edema(image, brain, rng, **kwargs):
    return synth_lib.apply_edema_halo(synth_lib.add_ring_lesion(image, brain, rng), brain, rng, **kwargs)


PRIMITIVES = [focal, ring, subtle, multifocal, edema, ring_edema]


def render(primitive, image, brain, seed, **kwargs) -> Forgery:
    return primitive(image, brain, np.random.default_rng(seed), **kwargs)


def codes(verdict) -> set[str]:
    return {failure.code for failure in verdict.failures}


def gate(forgery: Forgery, brain: Anatomy):
    return assess_validity(forgery.image, brain, forgery.weights, forgery.parts)


def highpass_std(image: np.ndarray, region: np.ndarray) -> float:
    x = image.astype(float)
    return float((x - ndimage.gaussian_filter(x, 1.0))[region].std())


def highpass_robust_std(image: np.ndarray, region: np.ndarray) -> float:
    """1.4826 MAD of the high-pass residual: the noise SD with anatomical edges discounted."""
    x = image.astype(float) if image.dtype == np.uint8 else image * 255
    values = (x - ndimage.gaussian_filter(x, 1.0))[region]
    return 1.4826 * float(np.median(np.abs(values - np.median(values))))


def surround(mask: np.ndarray, brain: Anatomy) -> np.ndarray:
    distance = ndimage.distance_transform_edt(~mask)
    return brain.parenchyma & (distance > 3) & (distance <= 13)


def lesion_free_region(brain: Anatomy, forgery: Forgery) -> np.ndarray:
    """Parenchyma at least 12 px clear of every lesion's support and 8 px inside the brain edge."""
    support = np.any(forgery.weights >= synth_lib.SUPPORT_WEIGHT, axis=0)
    inside = ndimage.binary_erosion(brain.brain, iterations=8) & brain.parenchyma
    return inside & (ndimage.distance_transform_edt(~support) > 12)


# Anatomy


@pytest.mark.parametrize(("sequence", "level"), [("T1", 25), ("T2", 235)])
def test_parenchyma_leaves_out_the_ventricles_on_either_contrast(sequence, level):
    anatomy = synth_lib.build_anatomy(with_ventricles(level), HEAD_RADIUS < 0.85, sequence)
    assert not anatomy.parenchyma[VENTRICLES].any()
    far = (HEAD_RADIUS < 0.75) & (ndimage.distance_transform_edt(~VENTRICLES) > 6)
    assert anatomy.parenchyma[far].mean() > 0.9
    assert (anatomy.white_matter <= anatomy.parenchyma).all()
    assert 0.3 < anatomy.white_matter.sum() / anatomy.parenchyma.sum() < 0.7
    image = with_ventricles(level)
    grey = anatomy.parenchyma & ~anatomy.white_matter
    white_is_brighter = image[anatomy.white_matter].mean() > image[grey].mean() + 10
    assert white_is_brighter == (sequence == "T1")


def test_parenchyma_follows_the_sequence_not_the_brightness(image):
    """Read as T2, the dark T1 ventricles are tissue and the brightest tissue is taken for CSF instead."""
    as_t2 = synth_lib.build_anatomy(image, HEAD_RADIUS < 0.85, "T2")
    assert as_t2.parenchyma[VENTRICLES].mean() > 0.9


def test_unknown_sequence_is_refused(image):
    with pytest.raises(ValueError, match="no CSF contrast known for sequence 'FLAIR'"):
        synth_lib.build_anatomy(image, HEAD_RADIUS < 0.85, "FLAIR")


def test_float_slice_is_refused(brain):
    with pytest.raises(ValueError, match="2D uint8"):
        synth_lib.add_focal_lesion(np.zeros((480, 480)), brain, np.random.default_rng(0))


# Placement away from CSF


@pytest.mark.parametrize("primitive", [focal, ring, subtle, multifocal])
def test_drawn_lesions_sit_in_parenchyma_not_the_ventricles(primitive, image, brain):
    for seed in range(12):
        for mask in render(primitive, image, brain, seed).masks:
            share = (mask & brain.parenchyma).sum() / mask.sum()
            assert share >= synth_lib.PARENCHYMA_SHARE, (seed, share)
            assert (mask & VENTRICLES).sum() / mask.sum() < 1 - synth_lib.PARENCHYMA_SHARE


def test_placement_refuses_a_brain_that_is_mostly_csf(image, brain):
    sliver = Anatomy(brain.brain, brain.parenchyma & (np.abs(XS - 240) < 6), brain.white_matter)
    with pytest.raises(ValueError, match="CSF"):
        render(focal, image, sliver, 0, radius=12.0)


def test_gate_rejects_a_lesion_in_a_ventricle(image, brain):
    forgery = render(focal, image, brain, 0, radius=12.0, centre=(195.0, 230.0))
    verdict = gate(forgery, brain)
    assert "in_csf" in codes(verdict)
    assert verdict.lesions[0].parenchyma_share < synth_lib.PARENCHYMA_SHARE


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


def test_edema_never_reaches_csf_and_favours_white_matter(image, brain):
    """A wide halo beside a ventricle: every CSF pixel off the lesion's own support is left exactly as it was, while
    the parenchyma around the lesion brightens, white matter more than grey."""
    base = render(focal, image, brain, 6, radius=9.0, centre=(240.0, 230.0))
    halo = synth_lib.apply_edema_halo(base, brain, np.random.default_rng(6), width=40.0, contrast=3.0)
    shift = halo.canvas - base.canvas
    csf = brain.brain & ~brain.parenchyma & ~(base.weights[0] >= synth_lib.SUPPORT_WEIGHT)
    near = ndimage.distance_transform_edt(~base.masks[0]) < 30
    assert (csf & near).sum() > 500
    assert np.abs(shift[csf]).max() == 0.0
    band = near & ~ndimage.binary_dilation(base.masks[0], iterations=2)
    assert shift[band & brain.parenchyma].mean() > 0
    all_grey = Anatomy(brain.brain, brain.parenchyma, np.zeros_like(brain.white_matter))
    grey_halo = synth_lib.apply_edema_halo(base, all_grey, np.random.default_rng(6), width=40.0, contrast=3.0)
    ratio = shift / np.maximum(grey_halo.canvas - base.canvas, 1e-9)
    deep_white = band & ndimage.binary_erosion(brain.white_matter, iterations=4)
    deep_grey = band & ndimage.binary_erosion(brain.parenchyma & ~brain.white_matter, iterations=4)
    assert deep_white.sum() > 50 and deep_grey.sum() > 50
    assert np.median(ratio[deep_white]) > 0.8 / synth_lib.EDEMA_GREY_SHARE
    assert 0.9 < np.median(ratio[deep_grey]) < 1.1


def test_a_lesion_inside_faint_edema_is_measured_by_its_body(image, brain):
    """The halo's pixels are labelled HALO and the lesion's keep theirs, so a lesion inside faint edema is measured
    on its body instead of on the whole mask, whose mean the halo dilutes."""
    grown_count = 0
    for seed in range(6):
        base = render(focal, image, brain, seed, radius=8.0, contrast=2.5)
        halo = synth_lib.apply_edema_halo(base, brain, np.random.default_rng(seed), width=16.0, contrast=0.4)
        grown = halo.masks[0] & ~base.masks[0]
        assert (halo.parts[0][base.masks[0]] == synth_lib.BODY).all()
        assert (halo.parts[0][grown] == synth_lib.HALO).all()
        verdict = gate(halo, brain)
        assert verdict.valid, (seed, verdict.reason)
        if grown.sum() > 0.5 * base.masks[0].sum():
            grown_count += 1
            whole = assess_validity(halo.image, brain, halo.weights, np.full_like(halo.parts, synth_lib.BODY))
            assert verdict.lesions[0].cnr > whole.lesions[0].cnr + 0.3, seed
    assert grown_count >= 4


def test_edema_box_contains_the_lesion_and_brightens_its_surround(image, brain):
    base = render(focal, image, brain, 6)
    halo = synth_lib.apply_edema_halo(base, brain, np.random.default_rng(6), width=10.0, contrast=2.0)
    (bx1, by1, bx2, by2), (hx1, hy1, hx2, hy2) = base.boxes[0], halo.boxes[0]
    assert hx1 <= bx1 and hy1 <= by1 and hx2 >= bx2 and hy2 >= by2
    assert (hx2 - hx1) * (hy2 - hy1) > 1.5 * (bx2 - bx1) * (by2 - by1)
    band = (halo.masks[0] & ~ndimage.binary_dilation(base.masks[0], iterations=2)) & brain.parenchyma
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
    assert sham.boxes.shape == (0, 4) and sham.weights.shape == sham.parts.shape == (0, 480, 480)
    assert (sham.image != image).any()
    interior = ndimage.binary_erosion(brain.brain, iterations=12)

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
TYPICAL = {subtle: {"contrast": 2.5}, edema: {"contrast": 3.0}, ring_edema: {"contrast": 3.0}}


@pytest.mark.parametrize("primitive", PRIMITIVES)
def test_gate_accepts_typical_renders(primitive, image, brain):
    for seed in range(4):
        forgery = render(primitive, image, brain, seed, **TYPICAL.get(primitive, {}))
        verdict = gate(forgery, brain)
        assert verdict.valid, (seed, verdict.reason)
        assert all(check.edge_slope <= synth_lib.MAX_EDGE_SLOPE for check in verdict.lesions)


def test_gate_rejects_a_lesion_outside_the_brain(image, brain):
    depth = ndimage.distance_transform_edt(brain.brain)
    y, x = np.argwhere((depth > 1) & (depth < 3))[0]
    forgery = render(focal, image, brain, 0, centre=(float(x), float(y)))
    verdict = gate(forgery, brain)
    assert "outside_brain" in codes(verdict)
    assert verdict.lesions[0].depth < synth_lib.BRAIN_MARGIN


def test_gate_rejects_a_lesion_below_the_minimum_area(image, brain):
    forgery = render(focal, image, brain, 0, radius=4.0, irregularity=0.1, feather=1.5, contrast=6.0)
    verdict = gate(forgery, brain)
    assert codes(verdict) == {"too_small"}
    assert 0 < verdict.lesions[0].area_fraction < synth_lib.MIN_AREA_FRACTION


def test_gate_rejects_a_lesion_above_the_maximum_area(image, brain):
    forgery = render(focal, image, brain, 0, radius=70.0, elongation=1.0, irregularity=0.1, centre=(240.0, 240.0))
    verdict = gate(forgery, brain)
    assert "too_large" in codes(verdict)
    assert verdict.lesions[0].area_fraction > synth_lib.MAX_AREA_FRACTION


def test_gate_rejects_a_low_contrast_lesion(image, brain):
    forgery = render(focal, image, brain, 0, contrast=0.3)
    verdict = gate(forgery, brain)
    assert codes(verdict) == {"low_cnr"}
    assert verdict.lesions[0].cnr < synth_lib.MIN_CNR
    assert verdict.reason.startswith("lesion 0: low_cnr")


def test_gate_rejects_a_hard_stamped_edge(image, brain):
    forgery = render(focal, image, brain, 0)
    stamped = forgery.masks.astype(np.float32)
    verdict = assess_validity(forgery.image, brain, stamped, forgery.parts)
    assert codes(verdict) == {"hard_edge"}
    assert gate(forgery, brain).valid


def test_gate_rejects_a_sham(image, brain):
    sham = synth_lib.render_sham(image, brain, np.random.default_rng(0))
    assert codes(gate(sham, brain)) == {"no_lesion"}


def test_gate_is_deterministic(image, brain):
    forgery = render(ring, image, brain, 1)
    assert gate(forgery, brain) == gate(forgery, brain)


def test_ring_contrast_is_read_from_its_rim_and_core_apart(image, brain):
    """A bright rim around a dark core averages out near the tissue level: measured over the whole mask most such
    rings fail CNR, measured by part every one passes."""
    whole_failures = 0
    for seed in range(6):
        forgery = render(ring, image, brain, seed, rim_contrast=3.0, core_contrast=-2.0)
        verdict = gate(forgery, brain)
        assert verdict.valid, (seed, verdict.reason)
        whole = assess_validity(forgery.image, brain, forgery.weights, np.full_like(forgery.parts, synth_lib.BODY))
        assert verdict.lesions[0].cnr > whole.lesions[0].cnr + 0.8, seed
        whole_failures += "low_cnr" in codes(whole)
    assert whole_failures >= 4

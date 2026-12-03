"""NOVA localisation scoring (AP at IoU 0.30 and 0.50, AP averaged over 0.50:0.95, TP30/FP30, ACC50) from scored
prediction boxes and gold boxes, and case-clustered bootstrap intervals for one prediction set's metrics and for the
difference of two. NOVA publishes no scorer; ``DEFINITIONS`` states the one used here."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

DEFINITIONS = """\
Boxes. Predictions are [x1, y1, x2, y2] and gold boxes NOVA's [x, y, w, h], both in pixels of the 480 x 480 image,
read as pixel edges: gold [x, y, w, h] is [x, y, x + w, y + h]. IoU is area(A & B) / area(A | B) on those rectangles.

Matching at threshold t (per image, as COCO): predictions in descending confidence (ties keep submission order); each
takes the unmatched gold box of highest IoU with it, and is a true positive if that IoU >= t, else a false positive.
Every gold box is matched at most once; gold boxes left unmatched are false negatives.

AP@t (reported as mAP, NOVA having one class): all images pooled, predictions ranked by confidence, precision and
recall over all gold boxes (images without predictions still count their gold boxes), precision made non-increasing
from the right, then averaged over the 101 recall points 0, 0.01, ..., 1 (COCO interpolation; a recall level never
reached contributes 0). mAP30 = AP@0.30, mAP50 = AP@0.50, mAP50:95 = mean of AP@0.50, 0.55, ..., 0.95.

TP30 / FP30: true and false positives at t = 0.30 over all predictions, no confidence cut-off (TP30 is out of all
gold boxes, 1068 on NOVA).

ACC50: the fraction of images with at least one prediction of IoU >= 0.50 with some gold box of that image, matching
ignored.

Paired bootstrap: cases (patients) are resampled with replacement, each draw taking all of the case's images, and every
metric is recomputed for both prediction sets on the same draw; the interval is the percentile interval of the
difference (b - a). Several sets of one model (sampling seeds) report the mean of each metric over the sets, its
interval the percentile interval of that mean over the same draws, a drawn case carrying its images in every set."""

IOU_THRESHOLDS = (0.30, *np.round(np.arange(0.50, 0.951, 0.05), 2).tolist())
RECALL_POINTS = np.linspace(0.0, 1.0, 101)
METRICS = ("map30", "map50", "map50_95", "tp30", "fp30", "acc50")


@dataclass(frozen=True)
class Prediction:
    box: tuple[float, float, float, float]
    confidence: float


@dataclass(frozen=True)
class ImageMatches:
    """Per prediction of one image: its confidence and whether it is a true positive at each of ``IOU_THRESHOLDS``;
    per gold box, in the given order, whether a prediction matched it at 0.30."""

    confidences: np.ndarray
    true_positive: np.ndarray
    gold_count: int
    hit50: bool
    gold_matched30: np.ndarray


def _area(boxes: np.ndarray) -> np.ndarray:
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def _iou(pred: np.ndarray, gold: np.ndarray) -> np.ndarray:
    p, g = pred[:, None, :], gold[None, :, :]
    width = np.clip(np.minimum(p[..., 2], g[..., 2]) - np.maximum(p[..., 0], g[..., 0]), 0, None)
    height = np.clip(np.minimum(p[..., 3], g[..., 3]) - np.maximum(p[..., 1], g[..., 1]), 0, None)
    inter = width * height
    union = _area(pred)[:, None] + _area(gold)[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def match_image(predictions: Sequence[Prediction], gold_xywh: Sequence[Sequence[float]]) -> ImageMatches:
    order = sorted(range(len(predictions)), key=lambda i: -predictions[i].confidence)
    pred = np.array([predictions[i].box for i in order], float).reshape(-1, 4)
    gold = np.asarray(gold_xywh, float).reshape(-1, 4)
    gold = np.concatenate([gold[:, :2], gold[:, :2] + gold[:, 2:]], axis=1)
    iou = _iou(pred, gold) if len(pred) and len(gold) else np.zeros((len(pred), len(gold)))
    true_positive = np.zeros((len(pred), len(IOU_THRESHOLDS)), bool)
    matched = np.zeros((len(IOU_THRESHOLDS), len(gold)), bool)
    for t, threshold in enumerate(IOU_THRESHOLDS):
        for p in range(len(pred)):
            if matched[t].all():
                break
            candidates = np.where(matched[t], -1.0, iou[p])
            best = int(np.argmax(candidates))
            if candidates[best] >= threshold:
                true_positive[p, t] = True
                matched[t, best] = True
    hit50 = bool((iou >= 0.5).any()) if iou.size else False
    confidences = np.array([predictions[i].confidence for i in order], float)
    return ImageMatches(confidences, true_positive, len(gold), hit50, matched[0])


def average_precision(confidences: np.ndarray, true_positive: np.ndarray, gold_count: int) -> float:
    """101-point interpolated AP of pooled predictions; ``true_positive`` is one column (one threshold)."""
    if gold_count == 0:
        raise ValueError("AP is undefined without gold boxes")
    if not len(confidences):
        return 0.0
    order = np.argsort(-confidences, kind="stable")
    tp = np.cumsum(true_positive[order])
    fp = np.cumsum(~true_positive[order])
    recall = tp / gold_count
    precision = tp / np.maximum(tp + fp, 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    reached = np.searchsorted(recall, RECALL_POINTS, side="left")
    interpolated = np.where(reached < len(envelope), envelope[np.minimum(reached, len(envelope) - 1)], 0.0)
    return float(interpolated.mean())


def score_matches(images: Sequence[ImageMatches]) -> dict[str, float]:
    confidences = np.concatenate([m.confidences for m in images])
    true_positive = np.concatenate([m.true_positive for m in images]).reshape(-1, len(IOU_THRESHOLDS))
    gold_count = sum(m.gold_count for m in images)
    ap = [average_precision(confidences, true_positive[:, t], gold_count) for t in range(len(IOU_THRESHOLDS))]
    return {
        "map30": ap[0],
        "map50": ap[1],
        "map50_95": float(np.mean(ap[1:])),
        "tp30": float(true_positive[:, 0].sum()),
        "fp30": float((~true_positive[:, 0]).sum()),
        "acc50": float(np.mean([m.hit50 for m in images])),
    }


def _match_all(
    predictions: Mapping[str, Sequence[Prediction]], gold: Mapping[str, Sequence[Sequence[float]]]
) -> dict[str, ImageMatches]:
    unknown = sorted(set(predictions) - set(gold))
    if unknown:
        raise ValueError(f"predictions for images without gold boxes: {unknown[:5]}")
    return {image: match_image(predictions.get(image, ()), boxes) for image, boxes in gold.items()}


def score(
    predictions: Mapping[str, Sequence[Prediction]], gold: Mapping[str, Sequence[Sequence[float]]]
) -> dict[str, float]:
    """Every metric of ``METRICS`` over the images of ``gold`` (image id -> [x, y, w, h] boxes); an image missing
    from ``predictions`` has none."""
    return score_matches(list(_match_all(predictions, gold).values()))


def _case_resamples(
    gold: Mapping[str, Sequence[Sequence[float]]],
    case_of: Callable[[str], str] | Mapping[str, str],
    resamples: int,
    seed: int,
) -> Iterator[list[str]]:
    """``resamples`` draws of the cases with replacement, each as the images of its drawn cases."""
    lookup = case_of if callable(case_of) else case_of.__getitem__
    cases: dict[str, list[str]] = {}
    for image in gold:
        cases.setdefault(lookup(image), []).append(image)
    case_images = list(cases.values())
    rng = np.random.default_rng(seed)
    for _ in range(resamples):
        yield [image for c in rng.integers(0, len(case_images), len(case_images)) for image in case_images[c]]


def bootstrap(
    prediction_sets: Sequence[Mapping[str, Sequence[Prediction]]],
    gold: Mapping[str, Sequence[Sequence[float]]],
    case_of: Callable[[str], str] | Mapping[str, str],
    resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Per metric: ``value``, the mean over ``prediction_sets`` (one per sampling seed) of the metric on all images,
    ``per_set`` values, and the percentile interval ``low``/``high`` of that mean over ``resamples`` case-level
    resamples, each drawn case carrying its images in every set."""
    matches = [_match_all(predictions, gold) for predictions in prediction_sets]
    per_set = [score_matches(list(m.values())) for m in matches]
    draws = {metric: np.empty(resamples) for metric in METRICS}
    for r, drawn in enumerate(_case_resamples(gold, case_of, resamples, seed)):
        results = [score_matches([m[image] for image in drawn]) for m in matches]
        for metric in METRICS:
            draws[metric][r] = np.mean([result[metric] for result in results])
    tail = (1 - confidence_level) / 2 * 100
    return {
        metric: {
            "value": float(np.mean([result[metric] for result in per_set])),
            "per_set": [result[metric] for result in per_set],
            "low": float(np.percentile(draws[metric], tail)),
            "high": float(np.percentile(draws[metric], 100 - tail)),
        }
        for metric in METRICS
    }


def paired_bootstrap(
    predictions_a: Mapping[str, Sequence[Prediction]],
    predictions_b: Mapping[str, Sequence[Prediction]],
    gold: Mapping[str, Sequence[Sequence[float]]],
    case_of: Callable[[str], str] | Mapping[str, str],
    resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Per metric: ``difference`` (b - a on all images) and its percentile interval ``low``/``high`` over
    ``resamples`` case-level resamples drawn alike for both sets."""
    matches_a, matches_b = _match_all(predictions_a, gold), _match_all(predictions_b, gold)
    point_a, point_b = score_matches(list(matches_a.values())), score_matches(list(matches_b.values()))
    draws = {metric: np.empty(resamples) for metric in METRICS}
    for r, drawn in enumerate(_case_resamples(gold, case_of, resamples, seed)):
        a = score_matches([matches_a[image] for image in drawn])
        b = score_matches([matches_b[image] for image in drawn])
        for metric in METRICS:
            draws[metric][r] = b[metric] - a[metric]
    tail = (1 - confidence_level) / 2 * 100
    return {
        metric: {
            "difference": point_b[metric] - point_a[metric],
            "low": float(np.percentile(draws[metric], tail)),
            "high": float(np.percentile(draws[metric], 100 - tail)),
        }
        for metric in METRICS
    }

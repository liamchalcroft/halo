"""A conventional detector baseline for the localiser: torchvision's Faster R-CNN ResNet-50-FPN (COCO weights),
class-agnostic, trained on brain_v3b's train rows (the slices and boxes the agent trained on) at the slices' own
480 x 480 size, the epoch chosen on brain_v3b dev-300 by mAP30 and then run once on each further eval set. Its outputs
are medimg.eval.eval_run prediction records (one deterministic pass, seed 0), so the pinned scorer reads them
unchanged. medimg/eval/modal_detector.py runs it on a Modal GPU."""

import json
import logging
import math
import pathlib
import time
from typing import Any

import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from medimg.env.rewards import FRAME_SIZE, MAX_ANSWER_BOXES
from medimg.eval import eval_set, nova_scorer

logger = logging.getLogger(__name__)

# torchvision's detection reference recipe for this model (references/detection: SGD, momentum 0.9, weight decay 1e-4,
# lr 0.02 at batch 16 with a linear warm-up over 1000 iterations, horizontal flips), its learning rate scaled linearly
# to batch 8 and its 26-epoch schedule shortened to 12 with the drops at 8 and 11 (the 1x schedule).
RECIPE = {
    "model": "fasterrcnn_resnet50_fpn",
    "weights": "COCO_V1",
    "classes": 2,
    "input": "the 480 x 480 slice, grayscale replicated to 3 channels, scaled to [0, 1] (the model normalises it)",
    "min_size": FRAME_SIZE,
    "max_size": FRAME_SIZE,
    "epochs": 12,
    "lr_steps": [8, 11],
    "lr_gamma": 0.1,
    "batch_size": 8,
    "lr": 0.01,
    "momentum": 0.9,
    "weight_decay": 1e-4,
    "warmup_iters": 1000,
    "warmup_factor": 0.001,
    "horizontal_flip": 0.5,
    "amp": True,
    "score_threshold": 0.05,
    "nms_iou": 0.5,
    "boxes_per_image": MAX_ANSWER_BOXES,
    "seed": 0,
}


# The episode statistics of an eval prediction record, for a single pass with no turns, tools or text.
EPISODE_STATS = {
    "turns": 1,
    "tool_calls": 0,
    "focal_anomalies_calls": 0,
    "failed_cells": 0,
    "guard_refusals": 0,
    "length_capped": False,
    "completion_tokens": 0,
    "reward": None,
    "error": None,
    "generation_error": None,
    "request_error": None,
    "final_response": None,
    "messages": [],
}


def target_boxes(gold_xywh: list[list[float]]) -> list[list[float]]:
    """Gold [x, y, w, h] boxes as [x1, y1, x2, y2] training targets, those with no area left out (the detector refuses
    a degenerate box)."""
    return [[x, y, x + w, y + h] for x, y, w, h in gold_xywh if w > 0 and h > 0]


def prediction_record(row: dict[str, Any], boxes: list[list[float]], scores: list[float]) -> dict[str, Any]:
    """An eval prediction record for ``row`` (its ``image``, ``case`` and ``gold``): the ``MAX_ANSWER_BOXES``
    highest-scoring boxes clipped to the frame, each score its confidence."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:MAX_ANSWER_BOXES]
    predictions = [
        {"box": [min(max(float(v), 0.0), FRAME_SIZE) for v in boxes[i]], "confidence": float(scores[i])} for i in order
    ]
    return {
        "image": row["image"],
        "case": row["case"],
        "seed": 0,
        "gold": row["gold"],
        "lesion": bool(row["gold"]),
        "completed": True,
        "parsed": True,
        "predictions": predictions,
        **EPISODE_STATS,
    }


def load_slice(path: str) -> torch.Tensor:
    """The slice at ``path`` as a 3 x 480 x 480 float tensor in [0, 1]; raises on any other size."""
    picture = Image.open(path)
    if picture.size != (FRAME_SIZE, FRAME_SIZE):
        raise ValueError(f"{path} is {picture.size}, not the {FRAME_SIZE} x {FRAME_SIZE} frame")
    return torch.from_numpy(np.asarray(picture.convert("RGB"), np.float32) / 255.0).permute(2, 0, 1).contiguous()


def flip(picture: torch.Tensor, boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``picture`` and its [x1, y1, x2, y2] ``boxes`` mirrored left to right."""
    mirrored = torch.stack([FRAME_SIZE - boxes[:, 2], boxes[:, 1], FRAME_SIZE - boxes[:, 0], boxes[:, 3]], 1)
    return picture.flip(-1), mirrored


class TrainSlices(torch.utils.data.Dataset):
    """Train rows (``path`` and ``targets``) as (image, target), each mirrored with probability ``flip_rate``."""

    def __init__(self, rows: list[dict[str, Any]], flip_rate: float):
        self.rows = rows
        self.flip_rate = flip_rate

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        row = self.rows[index]
        picture = load_slice(row["path"])
        boxes = torch.tensor(row["targets"], dtype=torch.float32).reshape(-1, 4)
        if torch.rand(()) < self.flip_rate:
            picture, boxes = flip(picture, boxes)
        return picture, {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64)}


def _collate(batch):
    return tuple(zip(*batch, strict=True))


def build_model() -> torch.nn.Module:
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1,
        min_size=RECIPE["min_size"],
        max_size=RECIPE["max_size"],
        box_score_thresh=RECIPE["score_threshold"],
        box_nms_thresh=RECIPE["nms_iou"],
        box_detections_per_img=RECIPE["boxes_per_image"],
    )
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    return model


@torch.no_grad()
def predict(model: torch.nn.Module, rows: list[dict[str, Any]], device: str) -> list[dict[str, Any]]:
    """One prediction record per eval-set row, in row order."""
    model.eval()
    records = []
    for start in range(0, len(rows), 16):
        batch = rows[start : start + 16]
        outputs = model([load_slice(row["path"]).to(device) for row in batch])
        for row, output in zip(batch, outputs, strict=True):
            records.append(prediction_record(row, output["boxes"].tolist(), output["scores"].tolist()))
    return records


def library_versions() -> dict[str, str]:
    """torch's and torchvision's versions as plain strings: torch's own version type would make the returned summary
    need torch to unpickle on the launching host."""
    return {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__)}


def map30(records: list[dict[str, Any]]) -> float:
    predictions = {
        r["image"]: [nova_scorer.Prediction(tuple(p["box"]), p["confidence"]) for p in r["predictions"]]
        for r in records
    }
    return nova_scorer.score(predictions, {r["image"]: r["gold"] for r in records})["map30"]


def _write_records(path: pathlib.Path, records: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


def train_and_predict(
    out: pathlib.Path, train_rows_path: pathlib.Path, dev_set: pathlib.Path, eval_sets: dict[str, pathlib.Path]
) -> dict[str, Any]:
    """Train under ``RECIPE`` on a CUDA device, keep the epoch with the best dev mAP30 (best.pt and its dev records),
    predict each of ``eval_sets`` (name -> eval-set directory) once with it, and write train.json; returns its
    content. ``train_rows_path`` holds the train rows (``image`` path and [x, y, w, h] ``boxes``)."""
    torch.manual_seed(RECIPE["seed"])
    train_rows = [json.loads(line) for line in train_rows_path.read_text().splitlines() if line.strip()]
    for row in train_rows:
        row["path"] = row["image"]
        row["targets"] = target_boxes(row["boxes"])
    dev_meta, dev_rows = eval_set.load(dev_set)
    loader = torch.utils.data.DataLoader(
        TrainSlices(train_rows, RECIPE["horizontal_flip"]),
        batch_size=RECIPE["batch_size"],
        shuffle=True,
        num_workers=6,
        collate_fn=_collate,
        generator=torch.Generator().manual_seed(RECIPE["seed"]),
        drop_last=True,
    )
    device = "cuda"
    model = build_model().to(device)
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=RECIPE["lr"],
        momentum=RECIPE["momentum"],
        weight_decay=RECIPE["weight_decay"],
    )
    per_epoch = len(loader)

    def lr_factor(step: int) -> float:
        warm = RECIPE["warmup_factor"] + (1 - RECIPE["warmup_factor"]) * min(step / RECIPE["warmup_iters"], 1.0)
        return warm * RECIPE["lr_gamma"] ** sum(step >= milestone * per_epoch for milestone in RECIPE["lr_steps"])

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=RECIPE["amp"])
    history, best = [], (-1.0, 0)
    started = time.monotonic()
    for epoch in range(1, RECIPE["epochs"] + 1):
        model.train()
        losses = []
        for images, targets in loader:
            images = [picture.to(device) for picture in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast("cuda", dtype=torch.float16, enabled=RECIPE["amp"]):
                loss = sum(model(images, targets).values())
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"epoch {epoch}: the training loss is {loss.item()}")
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
        dev_records = predict(model, dev_rows, device)
        dev_map30 = map30(dev_records)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "dev_map30": dev_map30})
        logger.info("epoch %d loss %.4f dev mAP30 %.4f", epoch, history[-1]["loss"], dev_map30)
        if dev_map30 > best[0]:
            best = (dev_map30, epoch)
            torch.save(model.state_dict(), out / "best.pt")
            _write_records(out / f"{dev_meta['name']}.predictions.jsonl", dev_records)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    sets = {"dev": {**dev_meta, "reference": str(dev_set)}}
    for name, directory in eval_sets.items():
        meta, rows = eval_set.load(directory)
        _write_records(out / f"{meta['name']}.predictions.jsonl", predict(model, rows, device))
        sets[name] = {**meta, "reference": str(directory)}
    summary = {
        "recipe": RECIPE,
        **library_versions(),
        "gpu": torch.cuda.get_device_name(),
        "train_rows": len(train_rows),
        "train_rows_with_boxes": sum(bool(row["targets"]) for row in train_rows),
        "train_boxes": sum(len(row["targets"]) for row in train_rows),
        "degenerate_boxes_left_out": sum(len(row["boxes"]) - len(row["targets"]) for row in train_rows),
        "iterations_per_epoch": per_epoch,
        "history": history,
        "chosen_epoch": best[1],
        "chosen_dev_map30": best[0],
        "eval_sets": sets,
        "wall_s": round(time.monotonic() - started),
    }
    (out / "train.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary

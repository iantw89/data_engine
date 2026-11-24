"""Shared by the RF-DETR against YOLOv8x-pose-p6 comparison (person recall). Not a script.

Data: ``cvat_labeling/finetuning/data/curated_v8_al`` (reviewed boxes and keypoints, images 1280x960), with the
recording-disjoint parts of ``experiments/vitpose_h/vp_release.py`` (the same rule, repeated here so that this
experiment does not import the ViTPose code):

    train      440 images  the v8 train split without the two recordings held out for validation
    val_gym     42 images  curated v6 validation (20250505071549, frames 240..300)
    val_felix   87 images  two development recordings held out whole
    test_old    55 images  the audit images of curated v7 (448 people)
    test_new    47 images  the audit images of the five newly accepted jobs (370 people)

Nothing is written outside ``C:\\data_engine_data\\_scratch\\rfdetr``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FT = Path(r"C:\Users\iantw\git\cvat_labeling\finetuning")
DATA = FT / "data" / "curated_v8_al"
SCRATCH = Path(r"C:\data_engine_data\_scratch\rfdetr")
HOLD = ("felix_20251213100019_20251213110029", "felix_20260425205028_20260425205221")
PARTS = ("train", "val_gym", "val_felix", "test_old", "test_new")
BODY = list(range(5, 17))


def parts() -> dict[str, list[dict]]:
    records = json.loads((DATA / "records.json").read_text())
    old_test = {r["image_sha256"] for r in json.loads((FT / "data" / "curated_v7_al" / "records.json").read_text())
                if r["split"] == "test"}
    out = {"train": [r for r in records if r["split"] == "train" and r.get("recording") not in HOLD],
           "val_gym": [r for r in records if r["split"] == "val"],
           "val_felix": [r for r in records if r["split"] == "train" and r.get("recording") in HOLD],
           "test_old": [r for r in records if r["split"] == "test" and r["image_sha256"] in old_test],
           "test_new": [r for r in records if r["split"] == "test" and r["image_sha256"] not in old_test]}
    assert sum(len(v) for v in out.values()) == len(records)
    recordings = {name: {r.get("recording", "20250505071549") for r in part} for name, part in out.items()}
    test = recordings["test_old"] | recordings["test_new"]
    assert not test & (recordings["train"] | recordings["val_gym"] | recordings["val_felix"]), "a test recording is trained or selected on"
    assert not recordings["val_felix"] & recordings["train"], "a validation recording is trained on"
    assert len(out["test_old"]) == 55 and len(out["train"]) == 440, {k: len(v) for k, v in out.items()}
    return out


def boxes_of(record: dict) -> np.ndarray:
    return np.array([t["box"] for t in record["targets"]], np.float64).reshape(-1, 4)


def ignore_of(record: dict) -> np.ndarray:
    return np.array([g["box"] for g in record.get("ignore_regions", [])], np.float64).reshape(-1, 4)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def attributes(record: dict) -> dict[str, np.ndarray]:
    """Per reviewed person: box height (px at 1280), share of labelled body joints marked occluded, cut by the
    image border, crowded (another reviewed box overlaps it with IoU >= 0.2)."""
    boxes = boxes_of(record)
    width, height = record["width"], record["height"]
    occluded, cut = [], []
    for target, box in zip(record["targets"], boxes):
        points = np.array(target["keypoints"], np.float64)[BODY]
        labelled = points[:, 2] > 0
        occluded.append(float((points[labelled, 2] == 1).mean()) if labelled.any() else np.nan)
        cut.append(bool(box[0] <= 2 or box[1] <= 2 or box[2] >= width - 2 or box[3] >= height - 2
                        or target.get("off_image_joints_marked_outside")))
    overlap = iou_matrix(boxes, boxes)
    np.fill_diagonal(overlap, 0)
    return {"height": boxes[:, 3] - boxes[:, 1], "occluded": np.array(occluded), "cut": np.array(cut, bool),
            "crowded": overlap.max(axis=1) >= 0.2 if len(boxes) else np.zeros(0, bool)}


def match(record: dict, boxes: np.ndarray, scores: np.ndarray, iou: float = 0.5):
    """Greedy, best score first: a prediction takes the unmatched reviewed box it overlaps most (IoU >= ``iou``).

    Returns (target_of (n_pred,) index of the reviewed person or -1, ignored (n_pred,) bool: unmatched and centred
    in an ignore region - neither right nor wrong, as cvat_labeling's evaluation treats it, iou_of (n_pred,))."""
    targets, regions = boxes_of(record), ignore_of(record)
    order = np.argsort(-scores, kind="stable")
    overlap = iou_matrix(boxes, targets)
    target_of = np.full(len(boxes), -1, np.int64)
    iou_of = np.zeros(len(boxes))
    taken = np.zeros(len(targets), bool)
    for p in order:
        if len(targets):
            candidates = np.where(taken, -1.0, overlap[p])
            best = int(np.argmax(candidates))
            if candidates[best] >= iou:
                target_of[p], iou_of[p], taken[best] = best, candidates[best], True
    ignored = np.zeros(len(boxes), bool)
    if len(regions) and len(boxes):
        cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
        inside = ((cx[:, None] >= regions[None, :, 0]) & (cx[:, None] <= regions[None, :, 2])
                  & (cy[:, None] >= regions[None, :, 1]) & (cy[:, None] <= regions[None, :, 3])).any(axis=1)
        ignored = inside & (target_of < 0)
    return target_of, ignored, iou_of


def load_predictions(name: str) -> dict[str, dict]:
    """{image file name: {"boxes": (n, 4) xyxy in the image's pixels, "scores": (n,)}} of one detector variant."""
    data = json.loads((SCRATCH / "predictions" / f"{name}.json").read_text())
    return {k: {"boxes": np.array(v["boxes"], np.float64).reshape(-1, 4), "scores": np.array(v["scores"], np.float64)}
            for k, v in data["images"].items()}

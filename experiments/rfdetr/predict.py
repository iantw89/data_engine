"""Run one detector variant over the reviewed validation and test images and keep every box it proposes.

    <cvat_labeling venv> predict.py yolo   --weights best.pt --imgsz 1280 --name yolo_v6_1280
    <scratch venv>       predict.py rfdetr --size large [--weights checkpoint.pth] --resolution 704 --name rfdetr_l_coco_704

Output ``<scratch>/predictions/NAME.json``: per image file name the boxes (xyxy, pixels of the 1280x960 image) and
scores of class person, down to a low score (0.01) so that the whole recall / false-positive curve can be drawn.
YOLO: Ultralytics as cvat_labeling's prelabelling runs it - NMS IoU 0.7 (the policy's ``image_inference``).
RF-DETR: the package's own post-processing (no NMS; the top queries), person class only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import common

FLOOR = 0.01


def images() -> list[str]:
    parts = common.parts()
    return [r["image"] for name in ("val_gym", "val_felix", "test_old", "test_new") for r in parts[name]]


def run_yolo(args) -> dict:
    from ultralytics import YOLO

    model = YOLO(str(args.weights), task="pose")
    out, files = {}, images()
    started = time.time()
    for start in range(0, len(files), 8):
        batch = files[start:start + 8]
        results = model.predict(batch, imgsz=args.imgsz, conf=FLOOR, iou=0.7, max_det=300, device=0, half=False, verbose=False)
        for path, result in zip(batch, results):
            out[Path(path).name] = {"boxes": result.boxes.xyxy.cpu().numpy().round(2).tolist(),
                                    "scores": result.boxes.conf.cpu().numpy().round(5).tolist()}
    return {"images": out, "seconds": round(time.time() - started, 1)}


def load_rfdetr(size: str, weights: str | None, resolution: int | None):
    import rfdetr

    cls = {"large": "RFDETRLarge", "medium": "RFDETRMedium", "xlarge": "RFDETRXLarge", "2xlarge": "RFDETR2XLarge"}[size]
    options = {}
    if weights:
        options["pretrain_weights"] = str(weights)
    if resolution:
        options["resolution"] = int(resolution)
    return getattr(rfdetr, cls)(**options)


def person_class(model, fine_tuned: bool) -> int:
    if fine_tuned:
        return -1  # one class: take everything
    from rfdetr.assets.coco_classes import COCO_CLASSES

    names = COCO_CLASSES if isinstance(COCO_CLASSES, dict) else dict(enumerate(COCO_CLASSES))
    found = [k for k, v in names.items() if v == "person"]
    assert len(found) == 1, found
    return int(found[0])


def run_rfdetr(args) -> dict:
    from PIL import Image

    model = load_rfdetr(args.size, args.weights, args.resolution)
    wanted = person_class(model, bool(args.weights))
    out, files = {}, images()
    started = time.time()
    for path in files:
        detections = model.predict(Image.open(path).convert("RGB"), threshold=FLOOR, shape=tuple(args.shape) if args.shape else None)
        keep = np.ones(len(detections), bool) if wanted < 0 else detections.class_id == wanted
        out[Path(path).name] = {"boxes": np.asarray(detections.xyxy)[keep].round(2).tolist(),
                                "scores": np.asarray(detections.confidence)[keep].round(5).tolist()}
    return {"images": out, "seconds": round(time.time() - started, 1), "person_class": wanted}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("yolo", "rfdetr"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--weights")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--size", default="large")
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--shape", type=int, nargs=2, help="RF-DETR: height width of the network input (default: square at its resolution)")
    args = parser.parse_args()
    result = run_yolo(args) if args.kind == "yolo" else run_rfdetr(args)
    result["meta"] = {k: (str(v) if v is not None else None) for k, v in vars(args).items()}
    target = common.SCRATCH / "predictions" / f"{args.name}.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result), encoding="utf-8")
    counts = [len(v["scores"]) for v in result["images"].values()]
    print(args.name, len(counts), "images,", sum(counts), "boxes,", result["seconds"], "s")

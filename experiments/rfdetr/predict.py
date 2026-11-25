"""Run one detector variant over the reviewed validation and test images and keep every box it proposes.

    <cvat_labeling venv> predict.py yolo   --weights best.pt --imgsz 1280 --name yolo_v6_1280
    <scratch venv>       predict.py rfdetr --size large [--weights checkpoint.pth] --resolution 704 --name rfdetr_l_coco_704

Output ``<scratch>/predictions/NAME.json``: per image file name the boxes (xyxy, pixels of the 1280x960 image) and
scores of class person, down to a low score (0.01) so that the whole recall / false-positive curve can be drawn.
YOLO: Ultralytics as cvat_labeling's prelabelling runs it - NMS IoU 0.7 (the policy's ``image_inference``).
RF-DETR: the package's own post-processing (no NMS; the top queries), person class only. ``--native`` feeds it the
native 2048x1536 frame of each image (``make_native.py``) and scales its boxes back by 0.625.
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


MEAN_RGB = (124, 116, 104)  # ImageNet mean: zero after the model's normalisation, as the training batch's padding


def crop_box(width: int, height: int, block: int = 40) -> tuple[int, int, int, int]:
    """The centred crop whose sides are the largest multiples of ``block`` (2048x1536 -> 2040x1520 at x 4, y 8)."""
    W, H = width // block * block, height // block * block
    left, top = (width - W) // 2, (height - H) // 2
    return left, top, left + W, top + H


def rfdetr_detect(model, image, shape, pad: bool, threshold: float = FLOOR, crop: bool = False):
    """One image through RF-DETR. ``crop``: no resize and no padding - the centred crop of ``crop_box`` is run at exactly
    its size (padding would make the decoder read the image extent off a mask rounded to the patch grid). ``pad``: no
    resize - padded right and bottom (mean colour) to the next multiple of patch x windows. Boxes are in the original
    image's pixels."""
    from PIL import Image

    if crop:
        block = model.model_config.patch_size * model.model_config.num_windows
        width, height = image.size
        left, top, right, bottom = crop_box(width, height, block)
        detections = model.predict(image.crop((left, top, right, bottom)), threshold=threshold, shape=(bottom - top, right - left))
        detections.xyxy = np.asarray(detections.xyxy) + np.array([left, top, left, top], np.float32)
        return detections
    if pad:
        block = model.model_config.patch_size * model.model_config.num_windows
        width, height = image.size
        H, W = -(-height // block) * block, -(-width // block) * block
        canvas = Image.new("RGB", (W, H), MEAN_RGB)
        canvas.paste(image, (0, 0))
        detections = model.predict(canvas, threshold=threshold, shape=(H, W))
        detections.xyxy = np.clip(np.asarray(detections.xyxy), 0, [width, height, width, height])
        return detections
    return model.predict(image, threshold=threshold, shape=tuple(shape) if shape else None)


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
    scale = 0.625 if args.native else 1.0
    for path in files:
        source = common.SCRATCH / "native" / f"{Path(path).stem}.png" if args.native else path
        detections = rfdetr_detect(model, Image.open(source).convert("RGB"), args.shape, args.pad, crop=args.crop)
        keep = np.ones(len(detections), bool) if wanted < 0 else detections.class_id == wanted
        out[Path(path).name] = {"boxes": (np.asarray(detections.xyxy)[keep] * scale).round(2).tolist(),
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
    parser.add_argument("--pad", action="store_true", help="RF-DETR: no resize; pad to the next multiple of patch x windows")
    parser.add_argument("--crop", action="store_true", help="RF-DETR: no resize, no padding; the centred crop to multiples of patch x windows")
    parser.add_argument("--native", action="store_true", help="RF-DETR: read the 2048x1536 frames of make_native.py; boxes are scaled back to 1280x960")
    args = parser.parse_args()
    result = run_yolo(args) if args.kind == "yolo" else run_rfdetr(args)
    result["meta"] = {k: (str(v) if v is not None else None) for k, v in vars(args).items()}
    target = common.SCRATCH / "predictions" / f"{args.name}.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result), encoding="utf-8")
    counts = [len(v["scores"]) for v in result["images"].values()]
    print(args.name, len(counts), "images,", sum(counts), "boxes,", result["seconds"], "s")

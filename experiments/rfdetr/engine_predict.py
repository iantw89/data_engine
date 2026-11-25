"""Run one detector variant over the window frames of a recording (``engine_frames.py``).

    <cvat_labeling venv> engine_predict.py felix yolo   --weights best.pt --imgsz 1280 --name yolo_v6_1280
    <scratch venv>       engine_predict.py felix rfdetr --weights checkpoint.pth --resolution 704 --name rfdetr_l_ft_704

The frames are the recording's native 2048x1536 pictures. YOLO scales them to ``imgsz`` on the long side, as the
detect stage does (1280); RF-DETR scales to its square resolution. Boxes are kept down to score 0.05, in native pixels.
Output ``<scratch>/engine/<recording>/NAME.npz``: ``entry`` (index into index.json's frames), ``box`` (n, 4), ``score``.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import common
import predict

FLOOR = 0.05

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("recording")
    parser.add_argument("kind", choices=("yolo", "rfdetr"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--weights")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--size", default="large")
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--shape", type=int, nargs=2)
    parser.add_argument("--pad", action="store_true", help="RF-DETR: the native frame, padded, no resize")
    parser.add_argument("--crop", action="store_true", help="RF-DETR: the native frame's centred crop to multiples of 40, no resize")
    args = parser.parse_args()
    frames = json.loads((common.SCRATCH / "frames" / args.recording / "index.json").read_text())["frames"]
    entry, box, score = [], [], []
    started = time.time()
    if args.kind == "yolo":
        from ultralytics import YOLO

        model = YOLO(str(args.weights), task="pose")
        for start in range(0, len(frames), 8):
            batch = frames[start:start + 8]
            results = model.predict([f["file"] for f in batch], imgsz=args.imgsz, conf=FLOOR, iou=0.7, max_det=300, device=0,
                                    half=False, verbose=False)
            for k, result in enumerate(results):
                n = len(result.boxes)
                entry.append(np.full(n, start + k)), box.append(result.boxes.xyxy.cpu().numpy()), score.append(result.boxes.conf.cpu().numpy())
    else:
        from PIL import Image

        model = predict.load_rfdetr(args.size, args.weights, args.resolution)
        wanted = predict.person_class(model, bool(args.weights))
        for k, f in enumerate(frames):
            detections = predict.rfdetr_detect(model, Image.open(f["file"]).convert("RGB"), args.shape, args.pad, FLOOR, crop=args.crop)
            keep = np.ones(len(detections), bool) if wanted < 0 else detections.class_id == wanted
            entry.append(np.full(int(keep.sum()), k)), box.append(np.asarray(detections.xyxy)[keep]), score.append(np.asarray(detections.confidence)[keep])
    seconds = time.time() - started
    target = common.SCRATCH / "engine" / args.recording / f"{args.name}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, entry=np.concatenate(entry).astype(np.int32), box=np.concatenate(box).astype(np.float32).reshape(-1, 4),
                        score=np.concatenate(score).astype(np.float32), seconds=seconds, frames=len(frames))
    print(args.recording, args.name, len(frames), "frames,", sum(len(s) for s in score), "boxes,", f"{seconds:.0f} s ({len(frames) / seconds:.1f} frames/s incl. reading PNG)")

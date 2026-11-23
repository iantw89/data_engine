"""Accuracy of a refiner through the production path (TensorRT fp16, the GPU crop kernel, the production decode),
on the reviewed boxes of the curated validation and test images. Runs in data_management's interpreter.

The fine-tunes are scored with the Hugging Face path (bf16, HF decode); what the engine runs is the ONNX export
through ``data_management.live_vitpose.GpuViTPose``. This scores that path with the same metric (body joints 5..16,
error over the diagonal of the reviewed box), so a loss in the export or in half precision would show.

    python trt_parity.py NAME=MODEL.onnx [NAME=MODEL.onnx ...] --out OUT.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

DATA = Path(r"C:\Users\iantw\git\cvat_labeling\finetuning\data")


def records(name: str, split: str):
    return [r for r in json.loads((DATA / name / "records.json").read_text()) if r["split"] == split]


def score(runner, rows) -> dict:
    from data_management.live_vitpose import decode_heatmaps

    errors, normalized = [], []
    for record in rows:
        image = cv2.imread(record["image"])
        boxes = np.array([t["box"] for t in record["targets"]], np.float32).reshape(-1, 4)
        if not len(boxes):
            continue
        points = decode_heatmaps(runner.heatmaps([image], [boxes]), boxes)
        for target, box, found in zip(record["targets"], boxes, points):
            truth = np.array(target["keypoints"], np.float32)[5:]
            available = truth[:, 2] > 0
            error = np.linalg.norm(found[5:, :2] - truth[:, :2], axis=1)[available]
            errors += error.tolist()
            normalized += (error / np.linalg.norm(box[2:] - box[:2])).tolist()
    normalized = np.array(normalized)
    return {"joints": int(len(errors)), "pck_0.10": float((normalized <= .1).mean()), "pck_0.05": float((normalized <= .05).mean()),
            "mean_px": float(np.mean(errors)), "median_px": float(np.median(errors))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", help="NAME=MODEL.onnx")
    parser.add_argument("--out")
    args = parser.parse_args()
    from data_management.live_vitpose import GpuViTPose

    sets = {"val": records("curated_v6", "val"), "test": records("curated_v7_al", "test")}
    report = {}
    for item in args.models:
        name, path = item.split("=", 1)
        runner = GpuViTPose(Path(path), batch_size=64)
        report[name] = {key: score(runner, rows) for key, rows in sets.items()}
        print(name, json.dumps(report[name]), flush=True)
        del runner
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

"""cvat_labeling's own YOLOv8x-pose-p6 recipe on the comparison's training images, written to the scratch directory.

    cd C:\\Users\\iantw\\git\\cvat_labeling\\finetuning
    .venv\\Scripts\\python.exe <this file> [--name yolo_v8split]

The recipe is ``train_pose.py --augment-and-select --epochs 120`` exactly as curated v6 and v7_al were trained
(regional loss, synchronized augmentation, selection by validation end-to-end PCK, stop after 10 epochs without a
lower validation loss). Only two things differ, both from outside that repository: the data set
(``<scratch>/data_yolo``: 440 training images, val_gym + val_felix to select on) and where the run is written
(``train_pose.ROOT`` is pointed at ``<scratch>/yolo`` for the duration, so nothing lands in cvat_labeling's ``runs``).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

FT = Path(r"C:\Users\iantw\git\cvat_labeling\finetuning")
SCRATCH = Path(r"C:\data_engine_data\_scratch\rfdetr")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="yolo_v8split")
    parser.add_argument("--batch", default="2")
    args = parser.parse_args()
    sys.path.insert(0, str(FT))
    import train_pose  # noqa: E402

    out = SCRATCH / "yolo"
    (out / "runs").mkdir(parents=True, exist_ok=True)
    train_pose.ROOT = out
    sys.argv = ["train_pose.py", "--model", str(FT / "weights" / "yolov8x-pose-p6.pt"),
                "--data", str(SCRATCH / "data_yolo" / "dataset.yaml"), "--augment-and-select", "--epochs", "120",
                "--batch", args.batch, "--name", args.name]
    train_pose.main()

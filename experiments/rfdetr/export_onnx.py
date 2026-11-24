"""Export an RF-DETR checkpoint (or the published weights) to ONNX with a fixed batch and input shape.

    <scratch venv> export_onnx.py --name rfdetr_l_704_b8 [--weights checkpoint.pth] --resolution 704 [--shape 704 704] --batch 8

The package's own exporter (opset 17). ``--shape`` may be non-square (both sides divisible by 32), e.g. 960 1280 for
the recordings' 4:3 frames. Output: ``<scratch>/onnx/NAME/``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import predict

SCRATCH = Path(r"C:\data_engine_data\_scratch\rfdetr")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--weights")
    parser.add_argument("--size", default="large")
    parser.add_argument("--resolution", type=int, default=704)
    parser.add_argument("--shape", type=int, nargs=2)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    model = predict.load_rfdetr(args.size, args.weights, args.resolution)
    out = SCRATCH / "onnx" / args.name
    out.mkdir(parents=True, exist_ok=True)
    model.export(output_dir=str(out), shape=tuple(args.shape) if args.shape else None, batch_size=args.batch, verbose=False)
    for path in sorted(out.iterdir()):
        print(path.name, f"{path.stat().st_size / 1e6:.1f} MB")

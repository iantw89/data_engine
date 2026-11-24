"""Turn an exported pose model into a release the engine can be pointed at: a directory of its own, named after
its content, with a manifest.

    python release_model.py --staging DIR_WITH_model.onnx --run RUN_DIR --name vitpose-plus-huge-curated-v8 \
        --root C:\\data_engine_data\\_models\\vitpose [--note-file release_path.txt]

The directory is ``<root>/<name>-<first 12 hex of the content hash>``: the hash covers ``model.onnx`` and every
weight file it names (``data_engine.pose_model.identity``), which is what the engine records with a detect run and
pins with a workspace. One directory per release matters for a second reason: data_management keeps the TensorRT
engine in ``<model directory>/.cache`` under a key made of the ``.onnx`` file alone, and two fine-tunes of one
architecture can have the same ``.onnx`` graph with different weight files beside it.
Run with the engine's interpreter (``PYTHONPATH=src``).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from data_engine import pose_model
from data_engine.workspace import file_sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="the fine-tune's output directory (vp_release.py)")
    parser.add_argument("--name", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--architecture", default="ViTPose+-H (usyd-community/vitpose-plus-huge), COCO body expert only")
    parser.add_argument("--note-file", type=Path)
    args = parser.parse_args()

    onnx = args.staging / "model.onnx"
    sha, files = pose_model.identity(onnx)
    target = args.root / f"{args.name}-{sha[:12]}"
    if target.exists():
        raise FileExistsError(f"{target} exists: a release is never overwritten")
    args.root.mkdir(parents=True, exist_ok=True)
    os.rename(args.staging, target)
    onnx = target / "model.onnx"
    listed = [onnx.name, *pose_model.external_files(onnx)]
    assert len(listed) == files
    provenance = json.loads((args.run / "provenance.json").read_text(encoding="utf-8"))
    report = json.loads((args.run / "eval_best" / "metrics.json").read_text(encoding="utf-8"))["report"]
    history = json.loads((args.run / "history.json").read_text(encoding="utf-8"))
    here = Path(__file__).resolve().parent
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True).stdout.strip()
    manifest = {
        "name": target.name, "model": onnx.name, "content_sha256": sha,
        "content_sha256_is": "sha256 over the lines '<file name> <sha256 of the file>' of model.onnx and then of every "
                             "weight file it names, in name order (data_engine/pose_model.py)",
        "architecture": args.architecture, "input": "pixel_values (people, 3, 256, 192), crop 3:4 x1.25 as data_management/live_vitpose.py",
        "output": "heatmaps (people, 17, 64, 48)",
        "training": {key: provenance[key] for key in ("data", "records_sha256", "split", "held_out_for_validation", "training", "seed",
                                                      "model", "weights_sha256", "script_sha256", "recipe_script_sha256")},
        "selection": json.loads((args.run / "selection.json").read_text(encoding="utf-8")),
        "epochs_run": len(history), "stopping": json.loads((args.run / "training_summary.json").read_text(encoding="utf-8"))["stopping"],
        "checkpoint": {"path": str(args.run / "best"), "model_safetensors_sha256": file_sha256(args.run / "best" / "model.safetensors")},
        "metrics": {name: {"pck_0.10": item["overall"]["pck_0.10_matched"], "pck_0.05": item["overall"]["pck_0.05_matched"],
                           "mean_px": item["overall"]["mean_error_px_matched"], "pck_0.10_end_to_end": item["overall"]["pck_0.10_end_to_end"]}
                    for name, item in report.items()},
        "metrics_note": "oracle = reviewed boxes, fixed = the curated v6 YOLO's boxes with missed people counted; "
                        "val_* selected the checkpoint, test_* were read once at the end (Hugging Face path, bf16)",
        "export": {"script": "experiments/vitpose_h/export_onnx.py", "opset": 17, "engine_commit": commit},
        "released_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "files": [{"name": name, "bytes": (target / name).stat().st_size, "sha256": file_sha256(target / name)} for name in listed],
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    assert pose_model.identity(onnx) == (sha, files)
    if args.note_file:
        args.note_file.write_text(str(target), encoding="utf-8")
    print(f"released {target}: {files} files, {sum(item['bytes'] for item in manifest['files']) / 2**30:.2f} GB, content {sha}")


if __name__ == "__main__":
    main()

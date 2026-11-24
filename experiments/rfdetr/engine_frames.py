"""Frames of a recording's windows, written once as PNG so that every detector reads the same pixels.

    <engine venv, PYTHONPATH=src> engine_frames.py felix  --windows 6000 18000 30000 --length 600 --step 5
    <engine venv, PYTHONPATH=src> engine_frames.py golden --windows 1500 3600 --length 600

felix: the sync instants t0, t0 + step, ... of each window, every camera that shows a frame there (2 frames a second).
golden: the reference's labelled frames (every fifth native frame) whose sync instant lies in a window.
The live workspaces are only read: frames come from the videos, the frame-time caches are copied to scratch first.
Output: ``<scratch>/frames/<name>/<camera>/<native frame>.png`` and ``<scratch>/frames/<name>/index.json``
(camera, camera index, native frame, sync instant, file). Frames within 10 native frames of an image the detectors
were trained on are left out (felix: 42 active-learning images of this recording are in the training set).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from data_engine.config import RECIPE
from data_engine.solve.scene import load_scene
from data_engine.video import ExactReader, frame_times
from data_engine.workspace import Workspace

import common

WORKSPACES = {"felix": "felix_20251223173052_20251223183103", "golden": "golden_20250505071549_20250505080000@first600s"}
LABELS = Path(r"C:\Users\iantw\git\data_management\data\labels\data")


def trained_frames(recording: str) -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    for record in json.loads((common.DATA / "records.json").read_text()):
        if record.get("recording") == recording:
            out.setdefault(str(record["camera"]).split(":")[-1], set()).add(int(record["native_frame"]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=tuple(WORKSPACES))
    parser.add_argument("--windows", type=int, nargs="+", required=True)
    parser.add_argument("--length", type=int, default=600)
    parser.add_argument("--step", type=int, default=5)
    args = parser.parse_args()
    ws = Workspace(WORKSPACES[args.name])
    scene = load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)
    out = common.SCRATCH / "frames" / args.name
    index_dir = out / "frame_index"
    index_dir.mkdir(parents=True, exist_ok=True)
    for source in ws.path("frame_index").glob("*.npy"):
        if not (index_dir / source.name).is_file():
            shutil.copy2(source, index_dir / source.name)
    avoid = trained_frames(ws.dataset_id.split("@")[0])
    entries, started = [], time.time()
    for camera in scene.cameras:
        native = scene.native[:, camera.index]
        wanted: dict[int, int] = {}
        if args.name == "golden":
            t_of_frame = {int(f): t for t, f in enumerate(native) if f >= 0}
            reference = json.loads((LABELS / f"{ws.dataset_id.split('@')[0]}.two_d_tracklets.cvat_identity" / "cameras" / f"{camera.camera}.json").read_text())
            for entry in reference["frames"]:
                t = t_of_frame.get(int(entry["frame"]))
                if t is not None and any(w <= t < w + args.length for w in args.windows):
                    wanted[int(entry["frame"])] = t
        else:
            for window in args.windows:
                for t in range(window, min(window + args.length, len(native)), args.step):
                    if native[t] >= 0 and (t == 0 or native[t] != native[t - 1]):
                        wanted[int(native[t])] = t
        near = avoid.get(camera.camera, set())
        wanted = {f: t for f, t in wanted.items() if not any(abs(f - g) <= 10 for g in near)}
        described = ws.dataset.cameras[camera.camera]
        readers: dict[str, ExactReader] = {}
        (out / camera.camera).mkdir(exist_ok=True)
        for frame in sorted(wanted):
            target = out / camera.camera / f"{frame}.png"
            if not target.is_file():
                path, local = described.locate(frame)
                if path not in readers:
                    for reader in readers.values():
                        reader.close()
                    readers = {path: ExactReader(path, frame_times(path, index_dir))}
                image = readers[path].read(local)
                cv2.imwrite(str(target), image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            entries.append({"camera": camera.camera, "camera_index": camera.index, "frame": frame, "t": wanted[frame], "file": str(target)})
        for reader in readers.values():
            reader.close()
        print(camera.camera, len(wanted), "frames", f"{time.time() - started:.0f} s", flush=True)
    (out / "index.json").write_text(json.dumps({"workspace": ws.dataset_id, "windows": args.windows, "length": args.length,
                                                "step": args.step, "frames": entries}), encoding="utf-8")
    print(len(entries), "frames in", out)


if __name__ == "__main__":
    main()

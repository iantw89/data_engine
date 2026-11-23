"""What an embedding pass would cost per recording: how many crops each choice embeds (golden and the felix hour).

    python experiments/reid_tracking/cost.py

"all": every kept detection (what BoT-SORT and Autofit are handed: a tracker needs a vector for every detection it
associates). "contested": kept detections whose box overlaps another kept box of the same frame (IoU >= 0.1) - the
only ones for which appearance can change an assignment between overlapping candidates. "clear": the views the
fine-tune's gate accepts on its grid are far fewer (golden 4,280 per model in the cluster replay, felix 14,139) and
are no option here: a tracker cannot use a vector that every fifth detection has.
Workspaces are only read.
"""
from __future__ import annotations

import json

import numpy as np

import common
from data_engine.config import RECIPE
from data_engine.solve.scene import load_scene
from data_engine.workspace import Workspace


def contested(camera) -> int:
    boxes, start = camera.detections.boxes, camera.detections.start
    count = 0
    for frame in range(len(start) - 1):
        rows = np.arange(start[frame], start[frame + 1])
        rows = rows[camera.kept[rows]]
        if len(rows) < 2:
            continue
        b = boxes[rows, :4].astype(np.float64)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        w = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
        h = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
        inter = w * h
        iou = inter / np.maximum(area[:, None] + area[None, :] - inter, 1e-9)
        np.fill_diagonal(iou, 0.0)
        count += int((iou.max(axis=1) >= 0.1).sum())
    return count


def main() -> None:
    result = {}
    for name in (common.GOLDEN, "felix_20251223173052_20251223183103"):
        ws = Workspace(name)
        scene = load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)
        kept = int(sum(int(camera.kept.sum()) for camera in scene.cameras))
        result[name] = {"kept_detections": kept, "contested": int(sum(contested(camera) for camera in scene.cameras)),
                        "seconds": round(scene.T / 10.0, 1), "cameras": len(scene.cameras)}
        result[name]["contested_share"] = round(result[name]["contested"] / max(1, kept), 4)
        result[name]["gb_float16_2048"] = round(kept * 2048 * 2 / 2 ** 30, 2)
        print(name, result[name], flush=True)
    (common.SCRATCH / "cost.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

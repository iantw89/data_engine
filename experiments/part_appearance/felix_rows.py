"""Which felix detections the experiments need crops of (written to <scratch>/felix_rows.npz, per camera).

    python experiments/part_appearance/felix_rows.py

1. every detection a reviewer judged (keys of answered group questions and of human constraints) and, around each,
   the detections of the same single-camera tracklet within 4 s (every second frame): the "window" of a judged image;
2. every detection of the tracklet stretch of an answered continuity question (every frame);
3. a training sample for recording-specific models: the detections of tracked identities (the engine's current
   solution) on every 30th sync frame (3 s), without any reviewer label.
Also writes <scratch>/felix_rows_judged.npz (1 and 2 only): what a model evaluated on the answers must not be trained on.
Then: ``extract_crops.py felix <scratch>/felix_rows.npz``. Read-only on the workspace (database through a copy).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

from data_engine.store import parse_det_key  # noqa: E402

REACH, STRIDE, TRAIN_STEP = 40, 2, 30


def task_keys(payload: dict) -> list[str]:
    keys = list(payload.get("reference_keys") or [])
    for candidate in payload.get("candidates") or []:
        keys += candidate.get("keys") or []
    keys += (payload.get("other_before") or {}).get("keys") or []
    keys += [panel["highlight"][0] for panel in payload.get("panels") or [] if panel.get("highlight")]
    return keys


def main() -> None:
    ws, scene = common.open_workspace("felix")
    db = common.database_copy("felix")
    by_name = {camera.camera: camera for camera in scene.cameras}
    wanted = {camera.index: set() for camera in scene.cameras}
    judged = set()
    for task_type, payload, in db.execute("select type, payload from tasks where answer is not null"):
        payload = json.loads(payload)
        keys = task_keys(payload)
        judged.update(keys)
        if task_type == "continuity" and keys:
            camera, first, _ = parse_det_key(keys[0])
            _, last, _ = parse_det_key(keys[-1])
            cam = by_name[camera]
            row = cam.detections.row_of_key(keys[0])
            ids = {int(cam.raw_tracklet[cam.detections.row_of_key(key)]) for key in keys} - {-1}
            frames = cam.detections.frame_of_row
            rows = np.flatnonzero(np.isin(cam.raw_tracklet, sorted(ids)) & (frames >= first - 20) & (frames <= last + 20))
            wanted[cam.index].update(int(r) for r in rows)
    for a, b in db.execute("select a, b from constraints where source='human' and kind in ('same', 'different', 'split', 'bad_pose', 'not_person')"):
        for key in json.loads(a) + json.loads(b or "[]"):
            if isinstance(key, str) and key.count("/") == 2:
                judged.add(key)
    counts = {"judged keys": len(judged), "judged keys not in the store": 0}
    for key in judged:
        camera, frame, det = parse_det_key(key)
        cam = by_name.get(camera)
        try:
            row = cam.detections.row(frame, det)
        except (KeyError, AttributeError, IndexError):
            counts["judged keys not in the store"] += 1
            continue
        wanted[cam.index].add(int(row))
        tracklet, t = int(cam.raw_tracklet[row]), int(cam.t[row])
        if tracklet < 0 or t < 0:
            continue
        lo, hi = np.searchsorted(cam.t[cam.order], [t - REACH, t + REACH + 1])
        near = cam.order[lo:hi]
        near = near[(cam.raw_tracklet[near] == tracklet) & ((cam.t[near] - t) % STRIDE == 0)]
        wanted[cam.index].update(int(r) for r in near)
    counts["rows for judged detections and continuity stretches"] = sum(len(v) for v in wanted.values())
    np.savez(common.SCRATCH / "felix_rows_judged.npz", **{scene.cameras[i].camera: np.array(sorted(v), np.int64) for i, v in wanted.items()})
    with np.load(common.latest_round_file(ws, "solution.npz")) as solution:
        for camera in scene.cameras:
            identity = solution[f"identity_{camera.camera}"]
            rows = np.flatnonzero((identity >= 0) & (camera.t >= 0) & (camera.t % TRAIN_STEP == 0) & camera.kept)
            boxes = camera.detections.boxes[rows]
            rows = rows[(boxes[:, 3] - boxes[:, 1]) >= 64]
            wanted[camera.index].update(int(r) for r in rows)
    counts["rows in all"] = sum(len(v) for v in wanted.values())
    np.savez(common.SCRATCH / "felix_rows.npz", **{scene.cameras[i].camera: np.array(sorted(v), np.int64) for i, v in wanted.items()})
    print(counts, {scene.cameras[i].camera: len(v) for i, v in wanted.items()})


if __name__ == "__main__":
    main()

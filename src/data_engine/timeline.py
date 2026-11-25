"""The frames around a review image, following the person's single-camera raw tracklet (the time slider).

A reviewer judges a person at one moment; what happened just before and after - walking into or out of an
occlusion, who was next to them - often decides the answer. For a panel this module lists, step by step in
time, where the raw tracklet of the panel's detection is: the frame, the raw tracklet's detection in it and its box.

Nothing is estimated. Where the raw tracklet has no detection (before it starts, after it ends, in a gap) the step
has no detection (``key`` is None) and carries the box of the raw tracklet's nearest detection in time, which only
places the crop window: the reviewer sees the spot the person was last (or will next be) tracked at.
"""

from __future__ import annotations

import threading

import numpy as np

from .store import parse_det_key

MAX_SECONDS = 30.0
_lock = threading.Lock()
_raw_tracklets: dict[str, tuple[int, np.ndarray]] = {}  # raw tracklet file -> (mtime, raw tracklet id per detection row)


def raw_tracklet_ids(workspace, camera: str) -> np.ndarray | None:
    """Raw tracklet id of every detection row of a camera (-1: in no raw tracklet), or None before the tracklet stage."""
    path = workspace.path("tracklets", f"{camera}.npz")
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        return None
    with _lock:
        held = _raw_tracklets.get(str(path))
        if held is None or held[0] != stamp:
            with np.load(path) as data:
                held = _raw_tracklets[str(path)] = (stamp, np.where(data["kept"], data["tracklet"], -1).astype(np.int64))
        return held[1]


def panel_timeline(workspace, panel: dict, *, seconds: float = 10.0, step: float = 0.1) -> dict:
    """Steps ``k`` (``k * step`` seconds from the panel's frame, both directions up to ``seconds``):
    ``{"k", "frame", "key", "box"}``; steps outside the recording are left out. ``key`` is the detection of the
    panel's raw tracklet in that frame, or None (see the module text); ``box`` is None only when the panel has none.

    The panel's detection is its first highlighted key in its own frame. Without one, or when that detection
    is in no raw tracklet, every step shows the panel's own box in another frame."""
    camera, frame = str(panel["camera"]), int(panel["frame"])
    seconds, step = float(min(max(seconds, 0.0), MAX_SECONDS)), float(max(step, 0.02))
    store = workspace.detections.camera(camera)
    try:
        fps = float(workspace.dataset.cameras[camera].fps or 10.0)
    except (KeyError, AttributeError):
        fps = 10.0
    own_key, row = None, None
    for key in panel.get("highlight") or []:
        try:
            name, at, index = parse_det_key(key)
            if name == camera and at == frame:
                own_key, row = key, store.row(at, index)
                break
        except (KeyError, ValueError, IndexError):
            continue
    raw_tracklet, rows, frames = None, None, None
    if row is not None:
        ids = raw_tracklet_ids(workspace, camera)
        if ids is not None and row < len(ids) and ids[row] >= 0:
            raw_tracklet = int(ids[row])
            rows = np.flatnonzero(ids == raw_tracklet)  # rows are in frame order
            frames = np.asarray(store.frame_of_row)[rows]
    own_box = [float(v) for v in panel["box"][:4]] if panel.get("box") is not None else None
    count = int(round(seconds / step))
    steps = []
    for k in range(-count, count + 1):
        at = frame + int(round(k * step * fps))
        if not 0 <= at < int(store.frame_count):
            continue
        if k == 0:
            steps.append({"k": 0, "frame": frame, "key": own_key, "box": own_box})
            continue
        key, box = None, own_box
        if frames is not None and len(frames):
            i = int(np.searchsorted(frames, at))
            if i < len(frames) and int(frames[i]) == at:
                key = store.key(int(rows[i]))
            else:  # no detection of the raw tracklet here: the crop stays where it is tracked nearest in time
                i = min((j for j in (i - 1, i) if 0 <= j < len(frames)), key=lambda j: abs(int(frames[j]) - at))
            box = [round(float(v), 1) for v in store.boxes[int(rows[i])][:4]]
        steps.append({"k": k, "frame": at, "key": key, "box": box})
    return {"camera": camera, "frame": frame, "tracklet": raw_tracklet, "step_seconds": step, "steps": steps}

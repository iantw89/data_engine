"""Shared helpers of the head-first experiments (read-only on the workspaces). Not a script.

Everything is written under ``C:\\data_engine_data\\_scratch\\head_first`` (``SCRATCH``).

* ``open_scene(name)``         workspace + scene (no rays unless asked); the engine database is never opened
                               for writing (``database_copy`` takes a copy through a read-only connection).
* ``detection_table(name)``    one row per kept detection on the timeline: camera, row, t, box height, joints found,
                               cut by the border, overlap by another box, clear view (``solve/link_ranking.py``'s
                               rule), and for golden the reference person. Cached in scratch.
* ``round_view(name, round)``  what one round's solution says about every detection of the table: component,
                               identity, seen by 2+ cameras at that instant (as the solution groups it), triangulated,
                               and the span of the identity in seconds.
* ``head_mask(...)``           the operational "head": clear AND seen by 2+ cameras at that instant.

Definitions (also in REPORT.md):
  clear view   >= 13 of 17 joints found (peak >= the engine's joint gate, inside the image), box not cut by the border
               (4 px), at most 20% of the box covered by another kept box of the same instant, box >= 96 px tall
               (``RECIPE["link_ranking"]``, the engine's own rule for "appearance means something").
  multi-view   the person is seen by 2+ cameras at that instant: golden - the reference person has a labelled detection
               in 2+ cameras at that sync instant; felix - the detection's component (latest solution, all answers) has
               member detections in 2+ cameras at that instant.
  head         clear AND multi-view.  Everything else is tail, broken down by the first failing reason.
  long-lived   an identity whose detections span >= 60 s (also reported: 300 s).
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from data_engine.config import RECIPE  # noqa: E402
from data_engine.solve.scene import Scene, load_scene  # noqa: E402
from data_engine.workspace import Workspace  # noqa: E402

SCRATCH = Path(r"C:\data_engine_data\_scratch\head_first")
WORKSPACES = {"golden": "golden_20250505071549_20250505080000@first600s", "felix": "felix_20251223173052_20251223183103"}
STORE = Path(r"C:\Users\iantw\git\data_management\data\labels")
JOINT_PEAK = RECIPE["geometry"]["joint_peak"]
CLEAR = RECIPE["link_ranking"]
FPS = 10.0
LONG_S = (60.0, 300.0)

_scenes: dict[str, tuple[Workspace, Scene]] = {}


def open_scene(name: str, *, rays: bool = False) -> tuple[Workspace, Scene]:
    key = f"{name}:{rays}"
    if key not in _scenes:
        ws = Workspace(WORKSPACES.get(name, name))
        _scenes[key] = (ws, load_scene(ws, joint_peak=JOINT_PEAK, rays=rays))
    return _scenes[key]


def database_copy(name: str, *, fresh: bool = False) -> sqlite3.Connection:
    """A scratch copy of the workspace's engine database, taken through a read-only connection."""
    ws = Workspace(WORKSPACES.get(name, name))
    target_path = SCRATCH / f"db_{name}.sqlite3"
    if fresh or not target_path.is_file():
        SCRATCH.mkdir(parents=True, exist_ok=True)
        source = sqlite3.connect(f"file:{ws.path('engine.sqlite3')}?mode=ro", uri=True)
        target = sqlite3.connect(str(target_path))
        source.backup(target)
        target.close(), source.close()
    return sqlite3.connect(f"file:{target_path}?mode=ro", uri=True)


def image_sizes(scene: Scene) -> list[tuple[int, int]]:
    cameras = scene.workspace.dataset.cameras
    return [(int(cameras[c.camera].width), int(cameras[c.camera].height)) for c in scene.cameras]


# --------------------------------------------------------------------------- detections
def _overlap(boxes: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Largest share of each box covered by another box of the same instant (rows sorted by t)."""
    n = len(boxes)
    out = np.zeros(n)
    if not n:
        return out
    starts = np.searchsorted(t, t, side="left")
    ends = np.searchsorted(t, t, side="right")
    area = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1e-9)
    index = np.arange(n)
    for k in range(int((ends - starts).max())):
        partner = starts + k
        ok = (partner < ends) & (partner != index)
        if not ok.any():
            continue
        i, j = index[ok], partner[ok]
        w = np.minimum(boxes[i, 2], boxes[j, 2]) - np.maximum(boxes[i, 0], boxes[j, 0])
        h = np.minimum(boxes[i, 3], boxes[j, 3]) - np.maximum(boxes[i, 1], boxes[j, 1])
        share = np.clip(w, 0, None) * np.clip(h, 0, None) / area[i]
        np.maximum.at(out, i, share)
    return out


def detection_table(name: str) -> dict[str, np.ndarray]:
    path = SCRATCH / f"detections_{name}.npz"
    if path.is_file():
        with np.load(path) as data:
            return {k: data[k] for k in data.files}
    ws, scene = open_scene(name)
    sizes = image_sizes(scene)
    parts: dict[str, list] = {k: [] for k in ("cam", "row", "t", "height", "joints", "cut", "overlap", "person")}
    reference = None
    if name == "golden":
        from data_engine.evaluation import load_reference
        reference = load_reference(scene, STORE, WORKSPACES["golden"].split("@")[0])
    for camera in scene.cameras:
        rows = camera.order  # kept, on the timeline, sorted by t
        t = camera.t[rows]
        boxes = camera.detections.boxes[rows, :4].astype(np.float64)
        points = camera.detections.keypoints[rows]
        width, height = sizes[camera.index]
        inside = (points[:, :, 0] >= 0) & (points[:, :, 0] < width) & (points[:, :, 1] >= 0) & (points[:, :, 1] < height)
        joints = ((points[:, :, 2] >= JOINT_PEAK) & inside).sum(axis=1)
        b = CLEAR["border_px"]
        cut = (boxes[:, 0] <= b) | (boxes[:, 1] <= b) | (boxes[:, 2] >= width - b) | (boxes[:, 3] >= height - b)
        parts["cam"].append(np.full(len(rows), camera.index, np.int8))
        parts["row"].append(rows.astype(np.int64))
        parts["t"].append(t.astype(np.int32))
        parts["height"].append((boxes[:, 3] - boxes[:, 1]).astype(np.float32))
        parts["joints"].append(joints.astype(np.int8))
        parts["cut"].append(cut)
        parts["overlap"].append(_overlap(boxes, t).astype(np.float32))
        parts["person"].append(reference.person[camera.index][rows] if reference is not None
                               else np.full(len(rows), -1, np.int32))
    table = {k: np.concatenate(v) for k, v in parts.items()}
    table["clear"] = (table["joints"] >= CLEAR["min_joints"]) & (table["overlap"] <= CLEAR["max_overlap"]) \
        & ~table["cut"] & (table["height"] >= CLEAR["min_height_px"])
    if reference is not None:
        # labelled frames only: the reference person and in how many cameras it is labelled at that sync instant
        # The cameras' labelled frames do not fall on the same sync instants (golden-6 at t = 1 mod 5, the others
        # at 3 or 4), so "labelled in 2+ cameras at that instant" is counted within +-2 sync frames (0.2 s).
        labelled = table["person"] >= 0
        present = set(zip(table["person"][labelled].tolist(), table["t"][labelled].tolist(), table["cam"][labelled].tolist()))
        n_cams = len(scene.cameras)
        views = np.zeros(len(table["t"]), np.int8)
        for k in np.flatnonzero(labelled):
            p, tt = int(table["person"][k]), int(table["t"][k])
            views[k] = sum(1 for c in range(n_cams) if any((p, tt + d, c) in present for d in (-2, -1, 0, 1, 2)))
        table["ref_views"] = views
        on_frame = np.zeros(len(table["t"]), bool)
        for camera in scene.cameras:
            sel = table["cam"] == camera.index
            frames = camera.detections.frame_of_row[table["row"][sel]]
            on_frame[sel] = np.isin(frames, reference.labelled_frames[camera.index])
        table["labelled_frame"] = on_frame
    np.savez_compressed(path, **table)
    return table


def tail_reason(table: dict[str, np.ndarray], multi: np.ndarray) -> np.ndarray:
    """First failing reason, in this order: single-view, cut by the image border, small (< 96 px), partial (< 13
    joints), overlapped (> 20% covered); 'head' when none fails. Border-cut detections come first among the image
    reasons because their keypoints are the least trustworthy (the pose model fits a whole skeleton into what is
    visible), whatever their joint count says."""
    reason = np.full(len(table["t"]), "head", dtype="<U10")
    overlapped = table["overlap"] > CLEAR["max_overlap"]
    partial = table["joints"] < CLEAR["min_joints"]
    small = table["height"] < CLEAR["min_height_px"]
    reason[overlapped] = "overlapped"
    reason[partial] = "partial"
    reason[small] = "small"
    reason[table["cut"]] = "cut"
    reason[~multi] = "single"
    return reason


# --------------------------------------------------------------------------- solutions
def round_dirs(name: str) -> list[Path]:
    ws, _ = open_scene(name)
    return sorted(d for d in ws.path("rounds").glob("r[0-9]*") if (d / "solution.npz").is_file()
                  and (d / "tracks3d.npz").is_file())


def round_view(name: str, directory: Path, table: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per detection of ``table``: component, identity (-1 unless the component has 3D), multi (component has rows in
    2+ cameras at this instant), triangulated (root measured at this instant), span_s of the identity."""
    ws, scene = open_scene(name)
    with np.load(directory / "solution.npz") as solution:
        cameras = [str(c) for c in solution["cameras"]]
        component = np.full(len(table["t"]), -1, np.int64)
        identity = np.full(len(table["t"]), -1, np.int64)
        atom = np.full(len(table["t"]), -1, np.int64)
        for camera in scene.cameras:
            sel = np.flatnonzero(table["cam"] == camera.index)
            rows = table["row"][sel]
            comp = solution[f"component_{camera.camera}"]
            ident = solution[f"identity_{camera.camera}"]
            ok = rows < len(comp)
            component[sel[ok]] = comp[rows[ok]]
            identity[sel[ok]] = ident[rows[ok]]
            if f"atom_{camera.camera}" in solution.files:
                at = solution[f"atom_{camera.camera}"]
                atom[sel[ok]] = at[rows[ok]]
    with np.load(directory / "tracks3d.npz") as tracks:
        t3 = tracks["t"].astype(np.int64)
        ident3 = tracks["identity"].astype(np.int64)
        rows3 = tracks["rows"]
        root_ok = np.isfinite(tracks["root"][:, 0])
        cams3 = [str(c) for c in tracks["cameras"]]
    n_views = (rows3 >= 0).sum(axis=1)
    multi = np.zeros(len(table["t"]), bool)
    tri = np.zeros(len(table["t"]), bool)
    # map (camera, row) -> table index
    for c_name in cams3:
        c = scene.camera_index(c_name)
        sel = np.flatnonzero(table["cam"] == c)
        lookup = np.full(int(table["row"][sel].max()) + 1 if len(sel) else 1, -1, np.int64)
        lookup[table["row"][sel]] = sel
        col = cams3.index(c_name)
        present = rows3[:, col] >= 0
        r = rows3[present, col]
        okr = r < len(lookup)
        idx = lookup[r[okr]]
        good = idx >= 0
        idx = idx[good]
        multi[idx] |= (n_views[present][okr][good] >= 2)
        tri[idx] |= root_ok[present][okr][good]
    span = np.zeros(len(table["t"]), np.float32)
    if len(t3):
        order = np.argsort(ident3, kind="stable")
        ids, first = np.unique(ident3[order], return_index=True)
        lo = np.minimum.reduceat(t3[order], first)
        hi = np.maximum.reduceat(t3[order], first)
        span_of = dict(zip(ids.tolist(), ((hi - lo) / FPS).tolist()))
        has = identity >= 0
        span[has] = np.array([span_of.get(int(i), 0.0) for i in identity[has]], np.float32)
    return {"component": component, "identity": identity, "multi": multi, "tri": tri, "span_s": span, "atom": atom}


def head_mask(name: str, table: dict[str, np.ndarray], final_view: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Multi-view used for the head: golden from the reference, felix from the latest solution."""
    if name == "golden":
        return table["ref_views"] >= 2
    return final_view["multi"]


# --------------------------------------------------------------------------- tasks
def load_tasks(db: sqlite3.Connection) -> list[dict]:
    out = []
    for row in db.execute("select id, type, status, priority, round, subject, payload, answer, answered_by, created, "
                          "answered, applied_round from tasks order by id"):
        task = dict(zip(("id", "type", "status", "priority", "round", "subject", "payload", "answer", "answered_by",
                         "created", "answered", "applied_round"), row))
        task["payload"] = json.loads(task["payload"]) if task["payload"] else {}
        task["answer"] = json.loads(task["answer"]) if task["answer"] else None
        out.append(task)
    return out


def task_keys(task: dict) -> tuple[list[str], list[list[str]]]:
    payload = task["payload"]
    reference = list(payload.get("reference_keys") or [])
    candidates = [list(c.get("keys") or []) for c in payload.get("candidates") or []]
    return reference, candidates


class KeyIndex:
    """detection key -> index into a detection table."""

    def __init__(self, name: str, table: dict[str, np.ndarray]):
        ws, scene = open_scene(name)
        self.scene = scene
        self.lookup = []
        for camera in scene.cameras:
            sel = np.flatnonzero(table["cam"] == camera.index)
            lookup = np.full(len(camera.kept), -1, np.int64)
            lookup[table["row"][sel]] = sel
            self.lookup.append(lookup)
        self.names = {camera.camera: camera.index for camera in scene.cameras}

    def __call__(self, key: str) -> int:
        from data_engine.store import parse_det_key
        camera, frame, index = parse_det_key(key)
        c = self.names[camera]
        try:
            row = self.scene.cameras[c].detections.row(frame, index)
        except KeyError:
            return -1
        return int(self.lookup[c][row]) if row < len(self.lookup[c]) else -1


def write_report(name: str, lines: list[str]) -> None:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    (SCRATCH / name).write_text(text, encoding="utf-8")
    print(text)

"""What the first grouping reads: detections, the single-camera tracker's raw tracklets, the two Autofit passes.

``Inputs`` is plain arrays indexed by detection id (0..N-1), whatever produced them. The normal source is a pipeline
workspace's own ``inputs/`` (``from_pipeline``; ``de2.pipeline``'s tracklets and autofit stages, the confirmed
alignment generation, the decided calibration). ``from_old_workspace`` reads an old engine workspace instead
(explicit override, strictly read-only): the raw detection store, ``tracklets/<cam>.npz`` (``kept``, ``tracklet``:
the post-filter and BoT-SORT raw tracklets) and ``evidence/autofit/labels.npz`` / ``reverse/labels.npz``
(``raw_<cam>``: Autofit's raw track id per store row). Never the old ``rounds/`` or ``solve_state/``. Both go through
``read`` (every file named).

Detection ids are the store's rows camera by camera (det = camera offset + row), as ``de2.importer`` makes them, so a
grouped workspace and an imported one name the same detection with the same id.
"""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Inputs:
    det: dict  # State.create's det table: cam, frame, idx, t, clear, kept, gen, cameras
    raw: np.ndarray  # (N,) int64 raw tracklet id of the single-camera tracker (-1: in none)
    forward: np.ndarray  # (N,) int64 Autofit forward-pass track id (-1: not tracked)
    backward: np.ndarray  # (N,) int64 Autofit backward-pass track id (-1: not tracked, or no backward pass)
    boxes: np.ndarray  # (N, 5) float32 x1 y1 x2 y2 score, native pixels
    kp: np.ndarray  # (N, 17, 3) float32 x, y, peak, native pixels
    cams: list  # per camera index: data_engine.geometry.Cam or None (no calibration)
    source: dict = field(default_factory=dict)  # source.json of the workspace made from these inputs
    fingerprints: dict = field(default_factory=dict)  # of every input file read
    timings: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(len(self.raw))

    @property
    def cameras(self) -> list:
        return [str(c) for c in self.det["cameras"]]


def _digest(path: Path, full_limit: int = 256 << 20) -> dict | None:
    """Size, mtime and sha256 (whole file up to full_limit bytes, else of its first and last MiB)."""
    path = Path(path)
    if not path.is_file():
        return None
    st = path.stat()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if st.st_size <= full_limit:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        else:
            h.update(f.read(1 << 20))
            f.seek(max(0, st.st_size - (1 << 20)))
            h.update(f.read())
    return {"path": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": h.hexdigest(),
            "partial": st.st_size > full_limit}


def _autofit(path: Path, cameras: list, lengths: list) -> np.ndarray:
    out = []
    with np.load(path) as z:
        for c, m in zip(cameras, lengths):
            full = np.full(m, -1, np.int64)
            key = f"raw_{c}"
            if key in z.files:
                given = z[key].astype(np.int64)
                full[:min(len(given), m)] = given[:m]
            out.append(full)
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def from_pipeline(p) -> Inputs:
    """The normal source: a pipeline workspace's own ``inputs/`` (``de2.pipeline``: ingest's ``dataset.json``, the
    confirmed alignment generation's sync table, the decided calibration, the tracklets and Autofit stages' outputs)
    and the detection store ``source.json`` names. ``source`` is the workspace's whole ``source.json``."""
    src = p.source()
    autofit = src["autofit"]
    inputs = read(Path(src["dataset_json"]["path"]), Path(src["sync_table"]["path"]),
                  Path(src["detection_store"]["path"]), Path(src["tracklets"]["path"]),
                  Path(autofit["forward"]["path"]),
                  Path(autofit["backward"]["path"]) if autofit.get("backward") else None,
                  _calibration(src, p))
    inputs.source = {**src, "grouped_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    return inputs


def _calibration(src: dict, p) -> Path:
    """The decided calibration as a verified local file (the data_management version's cached copy, or a de2
    candidate): de2.dm_adapter.calibration_file."""
    from .. import dm_adapter
    return dm_adapter.calibration_file(src["calibration"], data_root=p.data_root)


def from_old_workspace(old_dir, autofit_dir=None) -> Inputs:
    """Read an old engine workspace (read-only; an explicit override of the pipeline's inputs). ``autofit_dir``: a
    directory holding ``forward/labels.npz`` and ``reverse/labels.npz`` (or ``labels.npz`` + ``reverse/labels.npz``)
    to use in place of the workspace's own ``evidence/autofit`` (e.g. passes run without reviewer hints)."""
    old = Path(old_dir)
    af = Path(autofit_dir) if autofit_dir else old / "evidence" / "autofit"
    fwd_path = af / "forward" / "labels.npz" if (af / "forward" / "labels.npz").is_file() else af / "labels.npz"
    bwd_path = af / "reverse" / "labels.npz"
    inputs = read(old / "dataset.json", old / "alignment" / "sync_table.npz", old / "detections" / "raw",
                  old / "tracklets", fwd_path, bwd_path if bwd_path.is_file() else None,
                  old / "calibration" / "calibration.json")
    inputs.source.update({"old_workspace": str(old), "old_database": str(old / "engine.sqlite3")})
    return inputs


def read(dataset_json: Path, sync_table: Path, store: Path, tracklets: Path, fwd_path: Path, bwd_path: Path | None,
         calibration: Path) -> Inputs:
    """The arrays of ``Inputs`` from files named one by one (read-only)."""
    from data_engine.config import RECIPE
    from data_engine.dataset import Dataset
    from data_engine.geometry import load_calibration
    from data_engine.store import load_camera

    from ..importer import clear_views

    started = time.perf_counter()
    dataset = Dataset.load(dataset_json)
    with np.load(sync_table) as table:
        cameras = [str(c) for c in table["cameras"]]
        native = table["native"].astype(np.int64)
    peak = float(RECIPE["geometry"]["joint_peak"])

    def one(c: int) -> dict:
        name = cameras[c]
        info = dataset.cameras[name]
        d = load_camera(store, name, info.frame_count)
        m = len(d.boxes)
        with np.load(tracklets / f"{name}.npz") as z:
            kept, raw = z["kept"].astype(bool), z["tracklet"].astype(np.int64)
        if len(kept) != m or len(raw) != m:
            raise ValueError(f"{name}: tracklets/{name}.npz has {len(kept)} rows, the raw store {m}")
        frame_of_row = d.frame_of_row
        sync_of_frame = np.full(info.frame_count, -1, np.int32)
        shown = np.flatnonzero(native[:, c] >= 0)
        frames = native[shown, c]
        ok = frames < info.frame_count
        sync_of_frame[frames[ok][::-1]] = shown[ok][::-1].astype(np.int32)
        t = sync_of_frame[frame_of_row] if m else np.zeros(0, np.int32)
        clear = clear_views(d.boxes, d.keypoints, frame_of_row, kept, (int(info.width), int(info.height)), peak,
                            RECIPE["link_ranking"]) if m else np.zeros(0, bool)
        idx = (np.arange(m, dtype=np.int64) - d.start[frame_of_row]).astype(np.int32)
        return {"cam": np.full(m, c, np.int16), "frame": frame_of_row.astype(np.int32), "idx": idx,
                "t": t.astype(np.int32), "clear": clear, "kept": kept, "raw": np.where(kept, raw, -1),
                "boxes": np.asarray(d.boxes, np.float32), "kp": np.asarray(d.keypoints, np.float32)}

    with ThreadPoolExecutor(max_workers=min(len(cameras), 8)) as pool:
        tables = list(pool.map(one, range(len(cameras))))
    t_read = time.perf_counter() - started
    det = {k: np.concatenate([x[k] for x in tables]) for k in ("cam", "frame", "idx", "t", "clear", "kept")}
    n = len(det["cam"])
    det["gen"] = np.zeros(n, np.int16)
    det["cameras"] = np.array(cameras)
    lengths = [len(x["cam"]) for x in tables]
    forward = _autofit(fwd_path, cameras, lengths)
    backward = _autofit(bwd_path, cameras, lengths) if bwd_path is not None and bwd_path.is_file() \
        else np.full(n, -1, np.int64)
    widths = {dataset.cameras[c].calibration_id: float(dataset.cameras[c].width) for c in cameras
              if dataset.cameras[c].calibration_id is not None}
    calib = load_calibration(calibration, widths)
    cams = [calib.get(dataset.cameras[c].calibration_id) for c in cameras]
    shards = sorted(Path(store).glob("*/[0-9]*.npz"))
    digest = hashlib.sha256()
    for shard in shards:
        s = shard.stat()
        digest.update(f"{shard.relative_to(Path(store).parents[1]).as_posix()}:{s.st_size}:{s.st_mtime_ns};".encode())
    fingerprints = {"detection_store": {"path": str(store), "shards": len(shards),
                                        "sha256_of_sizes_mtimes": digest.hexdigest()},
                    "tracklets": {c: _digest(tracklets / f"{c}.npz") for c in cameras},
                    "autofit_forward": _digest(fwd_path),
                    "autofit_backward": _digest(bwd_path) if bwd_path is not None else None,
                    "dataset_json": _digest(dataset_json), "calibration": _digest(calibration),
                    "sync_table": _digest(sync_table)}
    videos = {camera: [part.path for part in info.parts] for camera, info in sorted(dataset.cameras.items())}
    source = {"grouped_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "origin": "grouping",
              "detection_store": fingerprints["detection_store"], "tracklets": {"path": str(tracklets)},
              "autofit": {"forward": fingerprints["autofit_forward"], "backward": fingerprints["autofit_backward"]},
              "dataset_json": fingerprints["dataset_json"], "calibration": fingerprints["calibration"],
              "sync_table": fingerprints["sync_table"], "videos": videos}
    raw = np.concatenate([x["raw"] for x in tables])
    inputs = Inputs(det=det, raw=raw, forward=forward, backward=backward,
                    boxes=np.concatenate([x["boxes"] for x in tables]), kp=np.concatenate([x["kp"] for x in tables]),
                    cams=cams, source=source, fingerprints=fingerprints)
    inputs.timings = {"read_s": round(t_read, 2), "total_s": round(time.perf_counter() - started, 2)}
    return inputs


def fingerprint_json(inputs: Inputs) -> str:
    return json.dumps(inputs.fingerprints, sort_keys=True, default=str)

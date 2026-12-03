"""Recovery of missed detections as FIRST-CLASS detections (docs/REDESIGN.md section 11).

The old engine kept recovered poses beside the detection store, with no key, so nobody could answer about them. Here
an accepted pose becomes a new detection: a new ``det`` id appended to the det table, its box and keypoints in a
de2-owned store under the workspace (the shared store stays immutable), attached to the identity by a machine
statement (rule ``recover``) - logged, and undone like any statement (``State.retract`` of that evidence row; the
detections then stand alone, open to questions).

Pipeline (only ``run_jobs`` needs a GPU, and it runs only inside the owner's GPU queue)

1. ``plan_recover(state, scope=None) -> JobList`` (CPU). For every identity in scope (all by default):
   * ``missing_view``: an instant where the identity is measured in 3D and a calibrated camera that has a frame then
     and no member detection of it should see it - its measured pose, projected (``geometry3d`` cameras), puts
     >= ``RECOVER_MIN_BODY_IN_VIEW`` body joints and >= ``RECOVER_MIN_BOX_IN_VIEW`` of the box inside the image;
   * ``unmeasured``: an instant inside one of its tracks (``State.tracks_of``) with no measured position, looked at
     with the nearest measured poses within ``RECOVER_REACH_FRAMES`` as a hint (``solve/coverage.make_hint``: where
     to look, never an output), when >= 2 cameras with rays ``RECOVER_MIN_ANGLE_DEG`` apart should see it.
   A job is (camera, frame, box hint, identity, why). A kept detection already in that frame whose box overlaps the
   hint box by >= ``RECOVER_ALREADY_IOU`` is not a crop to read (an attach question; counted in ``counts``).
2. ``save_jobs(state, jobs, path)``; ``gpuq_command(dataset, jobs_file)`` -> the exact ``gpuq submit ... --preemptible
   --resumable`` line and the ``gpuq run`` line; ``python -m de2 recover-run`` -> ``run_jobs(jobs_file, out_dir)``:
   reads the crops with the workspace's PINNED pose model (``detections/pose_model.json`` of the old workspace, its
   content hash checked with ``data_engine.pose_model.identity``) through the old worker
   ``workers/recover_trt.py --serve`` in data_management's interpreter, ``RECOVER_CHUNK`` crops at a time; each chunk
   ends with its result renamed into place and an atomic done-marker, so a rerun continues where it stopped.
   ``run_jobs`` refuses to start outside ``gpuq run`` (no ``GPUQ_JOB_ID``).
3. ``accept_reads(state, jobs, keypoints, boxes)`` (CPU): per case the read poses plus the identity's own member
   detections at that instant are judged by the old acceptance (``solve/coverage.accept_case``: competitor rule,
   consistent set, gated triangulation, tier A = 3+ cameras, tier B = 2 cameras with strong image evidence).
4. ``apply_recovered(state, results, author)``: accepted reads become detections (``RecoveredStore``), tracklets
   (one per identity, camera and run of consecutive instants, origin ``recover:<batch>``) and one
   ``add_machine_edges('recover', ...)`` statement (checks on).

Two-store read path. A recovered detection's det row has ``idx = RECOVER_IDX_BASE + k`` (k = its row among the
recovered detections of that camera and frame), so keys stay unique and ``idx >= RECOVER_IDX_BASE`` tells a reader to
use ``RecoveredStore`` instead of the shared store. ``RecoveredStore.shared_count()`` = the number of det ids that
come from the shared store (ids >= it are recovered and NOT sorted by camera). Changes others must make:
``web/images.py`` (``Source.detection`` / ``frame_boxes``: rows with idx >= RECOVER_IDX_BASE from
``RecoveredStore.detection`` / ``frame_boxes``), ``geometry3d.Geometry._from_source`` (fill rows < shared_count from the
shared store with camera slices taken over ``det['cam'][:shared_count]``; rows >= it from ``RecoveredStore.arrays()``;
add ``RecoveredStore.signature()`` to the cache fingerprint; ``_seed`` offsets over the shared rows only). Until then
``apply_recovered`` extends a live ``Geometry``'s arrays in memory.

The detections are appended by ``State.change_detections`` (``det['store'] == 1``; one atomic statement, kind
``detections``, rolled forward or back by ``State.open`` itself; see "Detection stores" in ``de2.state``).
``repair(workspace)`` only finishes this store's own index after an interruption.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import config
from .state import BAD_POSE, OUT, STORE_RECOVERED, State

STORE_DIR = "recovered"
# declared like de2.grouping.rules.SIMULTANEOUS: a recovered detection joins its identity by triangulation at its instant
RULE_SIMULTANEOUS = {"recover": True}
WHY = ("missing_view", "unmeasured")
TIER_SCORE = {"A": 1.0, "B": 0.8}
GPUQ_DEFAULT = Path(os.environ.get("GPUQ_HOME", r"G:\My Drive\gpu-allocation"))
WORKTREE_SRC = Path(__file__).resolve().parents[1]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _atomic_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- the de2-owned store
class RecoveredStore:
    """Recovered detections of one workspace: ``<workspace>/recovered/batch_<id>.npz`` (det, cam, frame, idx, t,
    box (n, 5), keypoints (n, 17, 3), identity, tier) listed in ``index.json``. Immutable once written."""

    _cache: dict = {}
    _cache_lock = threading.Lock()

    def __init__(self, workspace):
        self.ws = workspace
        self.root = Path(workspace.root) / STORE_DIR
        self.index_path = self.root / "index.json"

    def index(self) -> dict:
        if not self.index_path.is_file():
            return {"shared": None, "batches": []}
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def shared_count(self, n_det: int | None = None) -> int:
        """Det ids below this come from the shared store."""
        shared = self.index().get("shared")
        if shared is None:
            if n_det is None:
                with np.load(self.ws.det_npz, allow_pickle=False) as z:
                    n_det = len(z["cam"])
            return int(n_det)
        return int(shared)

    def signature(self) -> str:
        return hashlib.sha256(json.dumps(self.index(), sort_keys=True).encode()).hexdigest()[:16]

    def info(self) -> dict:
        ix = self.index()
        return {"batches": len(ix["batches"]), "detections": sum(b["count"] for b in ix["batches"]),
                "signature": self.signature()}

    def arrays(self) -> dict:
        """Every recovered detection, sorted by det id."""
        key = (str(self.root), self.signature())
        with self._cache_lock:
            held = self._cache.get(str(self.root))
            if held is not None and held[0] == key:
                return held[1]
        parts = []
        for b in self.index()["batches"]:
            with np.load(self.root / b["file"], allow_pickle=False) as z:
                parts.append({k: z[k] for k in ("det", "cam", "frame", "idx", "t", "box", "keypoints", "identity",
                                                  "tier")})
        if parts:
            out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            o = np.argsort(out["det"], kind="stable")
            out = {k: v[o] for k, v in out.items()}
        else:
            out = {"det": np.zeros(0, np.int64), "cam": np.zeros(0, np.int16), "frame": np.zeros(0, np.int32),
                   "idx": np.zeros(0, np.int32), "t": np.zeros(0, np.int32), "box": np.zeros((0, 5), np.float32),
                   "keypoints": np.zeros((0, 17, 3), np.float32), "identity": np.zeros(0, np.int64),
                   "tier": np.zeros(0, "<U1")}
        with self._cache_lock:
            self._cache[str(self.root)] = (key, out)
        return out

    def detection(self, camera_index: int, frame: int, idx: int) -> tuple[np.ndarray, np.ndarray]:
        """(box (5,), keypoints (17, 3)) of a recovered detection by its key; KeyError when unknown."""
        a = self.arrays()
        hit = np.flatnonzero((a["cam"] == camera_index) & (a["frame"] == frame) & (a["idx"] == idx))
        if not len(hit):
            raise KeyError((camera_index, frame, idx))
        return a["box"][hit[0]], a["keypoints"][hit[0]]

    def frame_boxes(self, camera_index: int, frame: int) -> np.ndarray:
        a = self.arrays()
        sel = (a["cam"] == camera_index) & (a["frame"] == frame)
        return a["box"][sel][np.argsort(a["idx"][sel])]


# --------------------------------------------------------------------------- inputs
def _geometry(state: State, geometry=None):
    if geometry is not None:
        return geometry
    from .geometry3d import Geometry
    with state.lock:
        return Geometry.of(state)


def _inputs(state: State) -> dict:
    """Image sizes per camera and the native frame of each (sync instant, camera), from source.json."""
    from data_engine.dataset import Dataset
    src = state.ws.source()
    ds = Dataset.load(Path(src["dataset_json"]["path"]))
    with np.load(src["sync_table"]["path"]) as z:
        native = z["native"].astype(np.int64)
    sizes = [(float(ds.cameras[c].width), float(ds.cameras[c].height)) for c in state.cameras]
    return {"sizes": sizes, "native": native, "dataset_json": src["dataset_json"]["path"],
            "old_workspace": src.get("old_workspace")}


def _recipe() -> tuple[dict, dict]:
    geometry = {"joint_peak": config.JOINT_PEAK, "max_reprojection_px": config.MAX_REPROJECTION_PX,
                "min_ray_angle_deg": config.MIN_RAY_ANGLE_DEG, "root_z_range_in": list(config.RECOVER_ROOT_Z_RANGE_IN)}
    recipe = {"box_margin": dict(config.RECOVER_BOX_MARGIN), "min_body_in_view": config.RECOVER_MIN_BODY_IN_VIEW,
              "min_box_in_view": config.RECOVER_MIN_BOX_IN_VIEW, "competitor_iou": config.RECOVER_COMPETITOR_IOU,
              "min_pair_joints": config.RECOVER_MIN_PAIR_JOINTS, "search_radius_in": config.RECOVER_SEARCH_RADIUS_IN,
              "other_identity_clear_in": config.RECOVER_OTHER_IDENTITY_CLEAR_IN, "tiers": config.RECOVER_TIERS}
    return geometry, recipe


def _views(cam, sizes, poses: np.ndarray):
    """Vectorised ``coverage.view_in``: for poses (n, 17, 3) inches -> (ok (n,), boxes (n, 4), points (n, 17, 2))."""
    w, h = sizes
    m = config.RECOVER_BOX_MARGIN
    pts = cam.project(poses.reshape(-1, 3)).reshape(len(poses), 17, 2) if len(poses) else np.zeros((0, 17, 2))
    known = np.isfinite(pts).all(axis=2)
    body = pts[:, 5:17]
    inside = known[:, 5:17] & (body[..., 0] >= 0) & (body[..., 0] < w) & (body[..., 1] >= 0) & (body[..., 1] < h)
    with np.errstate(invalid="ignore"):
        lo = np.where(known[..., None], pts, np.inf).min(axis=1)
        hi = np.where(known[..., None], pts, -np.inf).max(axis=1)
    height = hi[:, 1] - lo[:, 1]
    boxes = np.stack([lo[:, 0] - m["left"] * height, lo[:, 1] - m["top"] * height,
                      hi[:, 0] + m["right"] * height, hi[:, 1] + m["bottom"] * height], axis=1)
    area = np.maximum(boxes[:, 2] - boxes[:, 0], 1e-6) * np.maximum(boxes[:, 3] - boxes[:, 1], 1e-6)
    share = np.clip(np.minimum(boxes[:, 2], w) - np.maximum(boxes[:, 0], 0), 0, None) * \
        np.clip(np.minimum(boxes[:, 3], h) - np.maximum(boxes[:, 1], 0), 0, None) / area
    ok = (known.sum(axis=1) >= 4) & (inside.sum(axis=1) >= config.RECOVER_MIN_BODY_IN_VIEW) & \
        (np.nan_to_num(share) >= config.RECOVER_MIN_BOX_IN_VIEW)
    return ok, boxes, pts


def _iou_many(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    w = np.minimum(box[2], others[:, 2]) - np.maximum(box[0], others[:, 0])
    h = np.minimum(box[3], others[:, 3]) - np.maximum(box[1], others[:, 1])
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    union = (box[2] - box[0]) * (box[3] - box[1]) + (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1]) \
        - inter
    return inter / np.maximum(union, 1e-9)


class _FrameIndex:
    """Detections of each (camera, frame), for the "already a detection" test."""

    def __init__(self, state: State):
        cam, frame = state.det["cam"].astype(np.int64), state.det["frame"].astype(np.int64)
        key = (cam << 32) | frame
        self.order = np.argsort(key, kind="stable")
        self.keys = key[self.order]

    def dets(self, c: int, f: int) -> np.ndarray:
        k = (int(c) << 32) | int(f)
        lo, hi = np.searchsorted(self.keys, [k, k + 1])
        return self.order[lo:hi]


class JobList(list):
    """The jobs of a plan (dicts) with ``counts``."""
    counts: dict


# --------------------------------------------------------------------------- 1. plan (CPU)
def _scope(state: State, scope) -> list[int]:
    if scope is None:
        return [int(r["id"]) for r in state.identities()]
    if isinstance(scope, (int, np.integer)):
        return [int(scope)]
    return [int(x) for x in scope]


def plan_recover(state: State, scope=None, *, geometry=None, sizes=None, native=None) -> JobList:
    """Jobs for every instant inside an identity's tracks where a camera that should see it has no detection of it
    (see the module docstring). ``scope``: an identity id or ids (default all). ``sizes`` [(w, h)] per camera and
    ``native`` (T, C) frames default to the workspace's dataset.json and sync table."""
    from data_engine.solve import coverage

    from .geometry3d import INCH

    g = _geometry(state, geometry)
    if sizes is None or native is None:
        found = _inputs(state)
        sizes = found["sizes"] if sizes is None else sizes
        native = found["native"] if native is None else native
    native = np.asarray(native, np.int64)
    C = len(state.cameras)
    cams = list(g.cams)
    centers = [cam.center if cam is not None else None for cam in cams]
    index = _FrameIndex(state)
    flags, kept = state.flags, state.det["kept"]
    jobs = JobList()
    counts = {"identities": 0, "measured_instants": 0, "unmeasured_instants": 0, "without_hint": 0,
              "seen_by_fewer_than_2_cameras": 0, "already_a_detection": 0, "other_identity_there": 0,
              "missing_view": 0, "unmeasured": 0, "cases": 0}
    T = len(native)
    case = 0
    for identity in _scope(state, scope):
        with state.lock:
            try:
                p = g.positions(identity)
                tracks = state.tracks_of(identity)
            except KeyError:
                continue
        if not len(p) or not tracks:
            continue
        counts["identities"] += 1
        measured = p.measured
        m_t = p.t[measured].astype(np.int64)
        poses_m = p.joints[measured].astype(np.float64) / INCH
        dets_m = p.dets[measured]
        counts["measured_instants"] += int(len(m_t))
        found: list[tuple] = []  # (case, camera, t, box, why, pose, hint_kind, hint_frames)
        # missing views at measured instants
        case_of_row = np.arange(len(m_t)) + case
        if len(m_t):
            case += len(m_t)
            for c in range(C):
                if cams[c] is None:
                    continue
                need = (dets_m[:, c] < 0) & (m_t < T) & (native[np.clip(m_t, 0, T - 1), c] >= 0)
                rows = np.flatnonzero(need)
                if not len(rows):
                    continue
                ok, boxes, _ = _views(cams[c], sizes[c], poses_m[rows])
                for k in np.flatnonzero(ok).tolist():
                    r = int(rows[k])
                    found.append((int(case_of_row[r]), c, int(m_t[r]), boxes[k], 0, poses_m[r], 0, 0))
        # unmeasured instants inside its tracks
        have = set(m_t.tolist())
        inside = [t for tr in tracks for t in range(int(tr["t0"]), int(tr["t1"]) + 1) if t not in have and t < T]
        counts["unmeasured_instants"] += len(inside)
        if inside and len(m_t):
            presence = coverage.build_presence(np.full(len(m_t), identity, np.int64), m_t,
                                               p.root[measured].astype(np.float64) / INCH, poses_m)
            member_at = {int(t): p.dets[k] for k, t in enumerate(p.t.tolist())}
            hints = []
            for t in inside:
                hint = coverage.make_hint(presence, identity, int(t), config.RECOVER_REACH_FRAMES)
                if hint is None:
                    counts["without_hint"] += 1
                else:
                    hints.append(hint)
            if hints:
                poses_h = np.stack([hh.pose for hh in hints])
                views = [dict() for _ in hints]
                for c in range(C):
                    if cams[c] is None:
                        continue
                    th = np.array([hh.t for hh in hints])
                    has_frame = native[th, c] >= 0
                    rows = np.flatnonzero(has_frame)
                    if not len(rows):
                        continue
                    ok, boxes, _ = _views(cams[c], sizes[c], poses_h[rows])
                    for k in np.flatnonzero(ok).tolist():
                        views[int(rows[k])][c] = boxes[k]
                for hh, v in zip(hints, views):
                    seen = sorted(v)
                    if len(seen) >= 2:
                        dirs = {c: (centers[c] - hh.root) / np.linalg.norm(centers[c] - hh.root) for c in seen}
                        wide = any(np.degrees(np.arccos(np.clip(dirs[a] @ dirs[b], -1, 1))) >= config.RECOVER_MIN_ANGLE_DEG
                                   for i, a in enumerate(seen) for b in seen[i + 1:])
                    else:
                        wide = False
                    if not wide:
                        counts["seen_by_fewer_than_2_cameras"] += 1
                        continue
                    row = member_at.get(int(hh.t))
                    for c in seen:
                        if row is not None and row[c] >= 0:
                            continue  # its own detection there: an existing view, not a crop to read
                        found.append((case, c, int(hh.t), v[c], 1, hh.pose, int(hh.kind), int(hh.distance)))
                    case += 1
        # a kept detection already there is not a crop to read
        for cs, c, t, box, why, pose, kind, dist in found:
            f = int(native[t, c])
            there = index.dets(c, f)
            there = there[kept[there] & ((flags[there] & OUT) == 0)]
            if len(there):
                iou = _iou_many(np.asarray(box, np.float64), np.asarray(g.boxes[there, :4], np.float64))
                k = int(np.argmax(iou))
                if iou[k] >= config.RECOVER_ALREADY_IOU:
                    tl = int(state.tracklet_of[int(there[k])])
                    who = state.identity_of(tl) if tl >= 0 else None
                    lone = who is None or state.identity_summary(who)["n_tracklets"] == 1
                    # a lone tracklet there is an attach question; a detection of a built identity, a competitor
                    counts["already_a_detection" if lone else "other_identity_there"] += 1
                    continue
            jobs.append({"job": len(jobs), "case": int(cs), "identity": int(identity), "camera": int(c),
                         "camera_name": state.cameras[c], "frame": f, "t": int(t),
                         "box": np.asarray(box, np.float32), "why": WHY[why], "hint_kind": kind, "hint_frames": dist,
                         "pose": np.asarray(pose, np.float32)})
            counts[WHY[why]] += 1
    counts["cases"] = len({j["case"] for j in jobs})
    counts["jobs"] = len(jobs)
    jobs.counts = counts
    return jobs


def _pose_pin(state: State) -> dict | None:
    """The pose model the workspace's detections were made with (old workspace's detections/pose_model.json)."""
    try:
        old = Path(state.ws.source()["old_workspace"])
    except (OSError, KeyError, ValueError):
        return None
    pin = old / "detections" / "pose_model.json"
    return json.loads(pin.read_text(encoding="utf-8")) if pin.is_file() else None


def save_jobs(state: State, jobs, path: Path) -> Path:
    """The jobs file the worker and the acceptance read (npz, written atomically)."""
    path = Path(path)
    n = len(jobs)
    pin = _pose_pin(state)
    try:
        dataset_json = state.ws.source()["dataset_json"]["path"]
    except (OSError, KeyError, ValueError):
        dataset_json = ""
    log = state.log(limit=1)
    meta = {"dataset": state.ws.dataset, "n_det": state.n_det, "evidence": int(log[0]["id"]) if log else 0,
            "created": _now(), "counts": getattr(jobs, "counts", {}), "pose_model": pin, "dataset_json": dataset_json,
            "chunk": config.RECOVER_CHUNK}
    _atomic_npz(path, cameras=np.array(state.cameras),
                camera=np.array([j["camera"] for j in jobs], np.int16).reshape(n),
                frame=np.array([j["frame"] for j in jobs], np.int64).reshape(n),
                box=np.array([j["box"] for j in jobs], np.float32).reshape(n, 4),
                t=np.array([j["t"] for j in jobs], np.int64).reshape(n),
                identity=np.array([j["identity"] for j in jobs], np.int64).reshape(n),
                case=np.array([j["case"] for j in jobs], np.int64).reshape(n),
                why=np.array([WHY.index(j["why"]) for j in jobs], np.int8).reshape(n),
                hint_kind=np.array([j["hint_kind"] for j in jobs], np.int8).reshape(n),
                hint_frames=np.array([j["hint_frames"] for j in jobs], np.int32).reshape(n),
                pose=np.array([j["pose"] for j in jobs], np.float32).reshape(n, 17, 3),
                meta=np.array(json.dumps(meta, default=str)))
    return path


def load_jobs(path: Path) -> dict:
    with np.load(Path(path), allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    out["meta"] = json.loads(str(out["meta"]))
    out["cameras"] = [str(c) for c in out["cameras"]]
    return out


# --------------------------------------------------------------------------- 2. the GPU worker (queue only)
def gpuq_command(dataset: str, jobs_file: Path, out_dir: Path | None = None, data_root: Path | None = None) -> dict:
    """The exact queue lines for the owner / orchestrator (nothing is run here). The job is preemptible and
    resumable: chunks with a done-marker are not read again."""
    jobs_file = Path(jobs_file)
    out_dir = Path(out_dir) if out_dir is not None else jobs_file.with_suffix("")
    with np.load(jobs_file, allow_pickle=False) as z:
        n = int(len(z["camera"]))
    minutes = int(math.ceil(n / config.RECOVER_CROPS_PER_MINUTE)) + 5  # + loading the model and the videos
    gpuq = f'python "{GPUQ_DEFAULT / "gpuq.py"}"'
    py = sys.executable
    root = f' --data-root "{data_root}"' if data_root else ""
    cmd = f'"{py}" -m de2 recover-run {dataset} --jobs "{jobs_file}" --out "{out_dir}"{root}'
    title = f"de2 recover {dataset}: {n} crops"
    submit = (f'{gpuq} submit --title "{title}" --mem {config.RECOVER_GPU_MEM_GB} --minutes {minutes} '
              f'--executors ian-4090 --priority normal --owner "claude-code / data_engine-next / de2 recover" '
              f'--repo "{WORKTREE_SRC}" --cmd "{cmd.replace(chr(34), chr(92) + chr(34))}" --data "{jobs_file.parent}" '
              f'--preemptible --resumable')
    run = (f'{gpuq} run <JOB_ID> --wait --detach --cwd "{WORKTREE_SRC}" -- "{py}" -m de2 recover-run {dataset} '
           f'--jobs "{jobs_file}" --out "{out_dir}"{root}')
    return {"submit": submit, "run": run, "wait": f"{gpuq} wait <JOB_ID>", "crops": n, "minutes": minutes,
            "mem_gb": config.RECOVER_GPU_MEM_GB, "out": str(out_dir),
            "note": "submit prints the job id; put it in place of <JOB_ID>. The cwd is the worktree's src folder so "
                    "that '-m de2' and 'data_engine' import without PYTHONPATH."}


def chunks(n: int) -> list[tuple[int, int]]:
    size = int(config.RECOVER_CHUNK)
    return [(k, min(k + size, n)) for k in range(0, n, size)]


def _chunk_paths(out_dir: Path, k: int) -> dict:
    stem = f"chunk_{k:05d}"
    return {"requests": out_dir / f"{stem}.requests.npz", "result": out_dir / f"{stem}.npz",
            "tmp": out_dir / f"{stem}.result.tmp.npz", "done": out_dir / f"{stem}.done"}


def _request_sha(cameras, camera, frame, box) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(list(cameras)).encode())
    for a in (camera, frame, box):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def worker_command(jobs: dict, interpreter: Path | None = None) -> list[str]:
    """The pose worker as the old recover stage starts it: the pinned model, data_management's interpreter."""
    from data_engine.config import load_site
    pin = jobs["meta"].get("pose_model")
    if not pin:
        raise RuntimeError("recover.no_pose_model")
    m = config.RECOVER_BOX_MARGIN
    python = Path(interpreter) if interpreter else load_site().interpreter("data_management")
    worker = WORKTREE_SRC / "data_engine" / "workers" / "recover_trt.py"
    return [str(python), str(worker), "--serve", "--dataset-json", str(jobs["meta"]["dataset_json"]),
            "--vitpose", str(pin["path"]),
            "--margins", ",".join(str(m[s]) for s in ("left", "right", "top", "bottom")),
            "--decoders", str(config.RECOVER_WORKER_DECODERS), "--frames", str(config.RECOVER_WORKER_FRAMES)]


def run_jobs(jobs_file: Path, out_dir: Path, interpreter: Path | None = None, log=print) -> dict:
    """Read every chunk's crops that has no done-marker (GPU; ONLY inside ``gpuq run``). Returns counts."""
    if not os.environ.get("GPUQ_JOB_ID"):
        raise RuntimeError("recover.not_in_queue: run_jobs reads crops on the GPU and starts only under 'gpuq run'")
    from data_engine import pose_model
    jobs = load_jobs(jobs_file)
    pin = jobs["meta"].get("pose_model")
    if not pin:
        raise RuntimeError("recover.no_pose_model")
    sha, _ = pose_model.identity(Path(pin["path"]))
    if sha != pin["sha256"]:
        raise pose_model.PoseModelUnavailable(f"{pin['path']} changed since the detections were made with it")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for k, (a, b) in enumerate(chunks(len(jobs["camera"]))):
        paths = _chunk_paths(out_dir, k)
        sha_k = _request_sha(jobs["cameras"], jobs["camera"][a:b], jobs["frame"][a:b], jobs["box"][a:b])
        if paths["done"].is_file() and json.loads(paths["done"].read_text(encoding="utf-8")).get("request") == sha_k \
                and paths["result"].is_file():
            continue
        todo.append((k, a, b, sha_k, paths))
    counts = {"chunks": len(chunks(len(jobs["camera"]))), "to_read": len(todo), "read": 0, "seconds": 0.0}
    if not todo:
        return counts
    proc = subprocess.Popen(worker_command(jobs, interpreter), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, bufsize=1)
    try:
        ready = proc.stdout.readline().strip()
        while ready and not ready.startswith("READY"):
            log(ready)
            ready = proc.stdout.readline().strip()
        if not ready:
            raise RuntimeError("recover.worker_failed: the pose worker ended before it was ready")
        for k, a, b, sha_k, paths in todo:
            _atomic_npz(paths["requests"], cameras=np.array(jobs["cameras"]), camera=jobs["camera"][a:b],
                        frame=jobs["frame"][a:b], box=jobs["box"][a:b])
            paths["tmp"].unlink(missing_ok=True)
            started = time.time()
            proc.stdin.write(json.dumps({"requests": str(paths["requests"]), "out": str(paths["tmp"])}) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline().strip()
            while line and not line.startswith("RESULT"):
                log(line)
                line = proc.stdout.readline().strip()
            if not line.startswith("RESULT ok") or not paths["tmp"].is_file():
                raise RuntimeError(f"recover.worker_failed: chunk {k}: {line[:200]}")
            os.replace(paths["tmp"], paths["result"])
            _atomic_json(paths["done"], {"request": sha_k, "jobs": [a, b], "seconds": round(time.time() - started, 1),
                                         "model": pin["sha256"], "finished": _now()})
            paths["requests"].unlink(missing_ok=True)
            counts["read"] += 1
            counts["seconds"] += time.time() - started
            log(f"chunk {k}: {b - a} crops in {time.time() - started:.1f} s")
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
        proc.wait(timeout=120)
    return counts


def collect_reads(jobs: dict, out_dir: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """(keypoints (J, 17, 3), boxes (J, 4), chunks missing): NaN where a chunk has no done-marker."""
    J = len(jobs["camera"])
    kp = np.full((J, 17, 3), np.nan, np.float32)
    box = np.full((J, 4), np.nan, np.float32)
    missing = 0
    for k, (a, b) in enumerate(chunks(J)):
        paths = _chunk_paths(Path(out_dir), k)
        if not (paths["done"].is_file() and paths["result"].is_file()):
            missing += 1
            continue
        with np.load(paths["result"]) as z:
            kp[a:b], box[a:b] = z["keypoints"], z["box"]
    return kp, box, missing


# --------------------------------------------------------------------------- 3. acceptance (CPU)
def accept_reads(state: State, jobs: dict, keypoints: np.ndarray, boxes: np.ndarray, *, geometry=None) -> dict:
    """Judge every case with the old acceptance (``coverage.accept_case``): the poses read for its jobs plus the
    identity's member detections at that instant. Returns the accepted NEW detections as arrays (identity, t,
    camera, frame, box (n, 5), keypoints, tier, case, job, why, anchor = a member detection it was triangulated
    with or -1) and ``reasons`` (cases per outcome)."""
    from data_engine.solve import coverage

    from .geometry3d import INCH

    g = _geometry(state, geometry)
    geometry_rec, recipe = _recipe()
    C = len(state.cameras)
    scene = SimpleNamespace(cameras=[SimpleNamespace(index=c, cam=g.cams[c]) for c in range(C)])
    case = np.asarray(jobs["case"], np.int64)
    order = np.argsort(case, kind="stable")
    bounds = np.flatnonzero(np.r_[True, case[order][1:] != case[order][:-1], True]) if len(case) else np.zeros(1, int)
    wanted_t = set(np.asarray(jobs["t"]).tolist())
    # measured positions of every identity at the instants asked about (the competitor rule, "another identity")
    at_t: dict[int, list] = {}
    sample = []
    for r in state.identities():
        with state.lock:
            p = g.positions(int(r["id"]))
        if not len(p):
            continue
        m = p.measured
        sample.append(p.joints[m][::10].astype(np.float64) / INCH)
        sel = np.flatnonzero(m & np.isin(p.t, list(wanted_t)))
        for k in sel.tolist():
            at_t.setdefault(int(p.t[k]), []).append((int(r["id"]), p.joints[k].astype(np.float64) / INCH,
                                                     p.root[k].astype(np.float64) / INCH, p.dets[k]))
    ranges = coverage.bone_ranges(np.concatenate(sample) if sample else np.zeros((0, 17, 3)), )
    reasons: dict[str, int] = {}
    out = {k: [] for k in ("identity", "t", "camera", "frame", "box", "keypoints", "tier", "case", "job", "why",
                           "anchor")}
    for s, e in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
        rows = order[s:e]
        j0 = int(rows[0])
        who, t = int(jobs["identity"][j0]), int(jobs["t"][j0])
        pose = jobs["pose"][j0].astype(np.float64)
        others = [x for x in at_t.get(t, []) if x[0] != who]
        own = [x for x in at_t.get(t, []) if x[0] == who]
        items = []
        for j in rows.tolist():
            items.append((j, int(jobs["camera"][j]), jobs["box"][j].astype(np.float64),
                          keypoints[j].astype(np.float64), boxes[j].astype(np.float64)))
        member_row = own[0][3] if own else None
        if member_row is None:  # an unmeasured instant: its member detections there, if any
            with state.lock:
                member_row = _members_at(state, g, who, t)
        if member_row is not None:
            for c in range(C):
                d = int(member_row[c])
                if d >= 0 and not state.flags[d] & BAD_POSE:  # bad_pose detections give no rays
                    bx = np.asarray(g.boxes[d, :4], np.float64)
                    items.append((-(d + 2), c, bx, np.asarray(g.kp[d], np.float64), bx))
        item = {"pose": pose, "root": coverage.root_of(pose), "kind": int(jobs["hint_kind"][j0]),
                "distance": int(jobs["hint_frames"][j0]), "others_xyz": [x[1] for x in others],
                "others_root": [x[2] for x in others], "jobs": items}
        if not np.isfinite(item["root"]).all():
            reasons["no hint root"] = reasons.get("no hint root", 0) + 1
            continue
        result = coverage.accept_case(scene, item, geometry_rec, recipe, ranges)
        reasons[result["reason"]] = reasons.get(result["reason"], 0) + 1
        if result["reason"] != "accepted":
            continue
        per_camera = result["jobs"]
        anchors = [-(int(x) + 2) for x in per_camera if x <= -2]
        for c in range(C):
            j = int(per_camera[c])
            if j < 0:
                continue
            # each new view must itself follow the accepted pose: a pose shifted along an epipolar line agrees with
            # every other view pairwise (the projection-attach test of propose.attach, on the triangulated pose)
            cam = g.cams[c]
            agree = coverage.keypoint_agreement(cam, coverage.project(cam, result["xyz"]), keypoints[j].astype(
                np.float64), jobs["box"][j].astype(np.float64), config.JOINT_PEAK)
            if int(result["used"][c].sum()) < config.RECOVER_MIN_VIEW_JOINTS or agree < config.RECOVER_VIEW_AGREE_SHARE:
                reasons["view does not follow the pose"] = reasons.get("view does not follow the pose", 0) + 1
                continue
            kp = keypoints[j].astype(np.float32)
            score = float(np.nanmean(kp[5:17, 2]))
            out["identity"].append(who), out["t"].append(t), out["camera"].append(c)
            out["frame"].append(int(jobs["frame"][j])), out["box"].append(np.r_[boxes[j], score].astype(np.float32))
            out["keypoints"].append(kp), out["tier"].append(result["tier"]), out["case"].append(int(jobs["case"][j]))
            out["job"].append(j), out["why"].append(int(jobs["why"][j])), out["anchor"].append(anchors[0] if anchors
                                                                                               else -1)
    n = len(out["t"])
    res = {"identity": np.array(out["identity"], np.int64), "t": np.array(out["t"], np.int64),
           "camera": np.array(out["camera"], np.int16), "frame": np.array(out["frame"], np.int64),
           "box": np.array(out["box"], np.float32).reshape(n, 5),
           "keypoints": np.array(out["keypoints"], np.float32).reshape(n, 17, 3),
           "tier": np.array(out["tier"], "<U1"), "case": np.array(out["case"], np.int64),
           "job": np.array(out["job"], np.int64), "why": np.array(out["why"], np.int8),
           "anchor": np.array(out["anchor"], np.int64), "reasons": reasons}
    return res


def _members_at(state: State, g, identity: int, t: int):
    """The identity's member detection per camera at instant t (or None when it has none)."""
    p = g.positions(identity)
    k = int(np.searchsorted(p.t, t))
    if k < len(p.t) and int(p.t[k]) == t:
        return p.dets[k]
    return None


# --------------------------------------------------------------------------- 4. apply: new detections
def _pending_path(ws) -> Path:
    return Path(ws.root) / STORE_DIR / "pending.json"


def repair(workspace) -> str | None:
    """Finish the recovered store's index after an interrupted ``apply_recovered``: when the State holds the batch's
    detection change, the batch is listed in the index; else its batch file is removed. Returns what was done, or
    None. (The State's own files never need this: ``State.open`` settles them.)"""
    import sqlite3
    pending = _pending_path(workspace)
    if not pending.is_file():
        return None
    job = json.loads(pending.read_text(encoding="utf-8"))
    done = None
    if Path(workspace.db).is_file():
        conn = sqlite3.connect(f"file:{Path(workspace.db).as_posix()}?mode=ro", uri=True)
        try:
            for eid, payload in conn.execute("SELECT id, payload FROM evidence WHERE kind='detections' "
                                             "AND status='applied'"):
                if ((json.loads(payload) or {}).get("context") or {}).get("recover") == job["batch"]:
                    done = eid
        finally:
            conn.close()
    store = RecoveredStore(workspace)
    if done is not None:
        ix = store.index()
        if job["batch"] not in {b["batch"] for b in ix["batches"]}:
            ix["shared"] = ix["shared"] if ix["shared"] is not None else job["n0"]
            ix["batches"].append(dict(job["record"], detections_evidence=done))
            _atomic_json(store.index_path, ix)
        pending.unlink()
        return "finished"
    (store.root / job["record"]["file"]).unlink(missing_ok=True)
    pending.unlink()
    return "rolled_back"


def _clear(state: State, cam: int, boxes: np.ndarray, keypoints: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """The old clear-view rule on the recovered rows of one camera (overlap among themselves only)."""
    try:
        from data_engine.config import RECIPE

        from .clear_view import clear_views
        size = _inputs(state)["sizes"][cam]
    except Exception:  # no dataset.json (synthetic workspaces): not a clear view
        return np.zeros(len(boxes), bool)
    order = np.argsort(frames, kind="stable")
    out = np.zeros(len(boxes), bool)
    out[order] = clear_views(boxes[order], keypoints[order], frames[order], np.ones(len(boxes), bool),
                             (int(size[0]), int(size[1])), float(config.JOINT_PEAK), RECIPE["link_ranking"])
    return out


def _batch_id(results: dict) -> str:
    h = hashlib.sha256()
    for k in ("identity", "t", "camera", "frame", "box", "keypoints"):
        h.update(np.ascontiguousarray(results[k]).tobytes())
    return h.hexdigest()[:12]


def apply_recovered(state: State, results: dict, author: str) -> dict:
    """Accepted reads -> new detections, tracklets and one machine statement (rule ``recover``). Reads that no longer
    fit the state (identity gone, a member detection there now, two identities claiming one crop) are skipped.
    Returns ``{batch, dets, tracklets, evidence, status, skipped}``."""
    from .publish import _reconcile_in_progress
    if _reconcile_in_progress(state):
        raise RuntimeError("recording.locked: a reconcile holds the recording")
    repair(state.ws)
    batch = _batch_id(results)
    store = RecoveredStore(state.ws)
    if batch in {b["batch"] for b in store.index()["batches"]}:
        return {"batch": batch, "dets": [], "tracklets": [], "evidence": None, "status": "already_applied",
                "skipped": {}}
    skipped = {"identity_gone": 0, "member_there_now": 0, "claimed_twice": 0}
    with state.lock:
        g = _geometry(state)
        n = len(results["t"])
        keep = np.ones(n, bool)
        key = [(int(c), int(f)) for c, f in zip(results["camera"], results["frame"])]
        seen: dict = {}
        for k, kk in enumerate(key):
            seen.setdefault(kk, set()).add(int(results["identity"][k]))
        for k in range(n):
            who, c, t = int(results["identity"][k]), int(results["camera"][k]), int(results["t"][k])
            try:
                state.identity_summary(who)
            except KeyError:
                keep[k] = False
                skipped["identity_gone"] += 1
                continue
            if len(seen[key[k]]) > 1:
                keep[k] = False
                skipped["claimed_twice"] += 1
                continue
            row = _members_at(state, g, who, t)
            if row is not None and row[c] >= 0:
                keep[k] = False
                skipped["member_there_now"] += 1
        sel = np.flatnonzero(keep)
        if not len(sel):
            return {"batch": batch, "dets": [], "tracklets": [], "evidence": None, "status": "noop", "skipped": skipped}
        r = {k: np.asarray(results[k])[sel] for k in ("identity", "t", "camera", "frame", "box", "keypoints", "tier",
                                                      "anchor")}
        o = np.lexsort((r["t"], r["camera"], r["identity"]))
        r = {k: v[o] for k, v in r.items()}
        m = len(o)
        n0 = state.n_det
        new = np.arange(n0, n0 + m, dtype=np.int64)
        det = state.det
        # idx: after the recovered detections already in that (camera, frame)
        base = config.RECOVER_IDX_BASE
        taken: dict = {}
        old_rec = np.flatnonzero(det["idx"] >= base)
        for d in old_rec.tolist():
            kk = (int(det["cam"][d]), int(det["frame"][d]))
            taken[kk] = max(taken.get(kk, -1), int(det["idx"][d]) - base)
        idx = np.zeros(m, np.int32)
        for k in range(m):
            kk = (int(r["camera"][k]), int(r["frame"][k]))
            taken[kk] = taken.get(kk, -1) + 1
            idx[k] = base + taken[kk]
        clear = np.zeros(m, bool)
        for c in np.unique(r["camera"]).tolist():
            s = np.flatnonzero(r["camera"] == c)
            clear[s] = _clear(state, int(c), r["box"][s], r["keypoints"][s], r["frame"][s].astype(np.int32))
        # tracklets: one per identity, camera and run of consecutive instants; each its own identity first
        run = np.r_[True, (r["identity"][1:] != r["identity"][:-1]) | (r["camera"][1:] != r["camera"][:-1])
                    | (r["t"][1:] != r["t"][:-1] + 1)]
        run_id = np.cumsum(run) - 1
        next_tl = int(state.meta_get("next_tracklet"))
        tl_ids = next_tl + np.arange(int(run_id[-1]) + 1)
        tl_new = tl_ids[run_id].astype(np.int32)
        record = {"batch": batch, "file": f"batch_{batch}.npz", "first": int(n0), "count": int(m), "author": author,
                  "ts": _now(), "evidence": None, "tiers": {k: int((r["tier"] == k).sum()) for k in TIER_SCORE}}
        _atomic_npz(store.root / record["file"], det=new, cam=r["camera"].astype(np.int16),
                    frame=r["frame"].astype(np.int32), idx=idx, t=r["t"].astype(np.int32), box=r["box"],
                    keypoints=r["keypoints"], identity=r["identity"], tier=r["tier"])
        _atomic_json(_pending_path(state.ws), {"batch": batch, "n0": int(n0), "record": record})
        # the State's commit is the commit point (det.npz, tracklet_of, flags and the database together)
        change = state.change_detections(
            append={"cam": r["camera"], "frame": r["frame"], "idx": idx, "t": r["t"], "gen": np.zeros(m, np.int16),
                    "clear": clear, "kept": np.ones(m, bool), "store": np.full(m, STORE_RECOVERED, np.int8)},
            tracklet_of_new=tl_new, new_tracklets={int(t): f"recover:{batch}" for t in tl_ids},
            author=author, source="machine:recover", context={"recover": batch})
        assert change.changes["detections"]["appended"] == [int(n0), int(n0 + m)]
        record["detections_evidence"] = change.evidence_id
        ix = store.index()
        ix["shared"] = ix["shared"] if ix["shared"] is not None else int(n0)
        ix["batches"].append(record)
        _atomic_json(store.index_path, ix)
        _pending_path(state.ws).unlink(missing_ok=True)
        # one machine statement: each new tracklet to a member detection of its identity
        edges = []
        for k in range(len(tl_ids)):
            s = np.flatnonzero(run_id == k)
            who = int(r["identity"][s[0]])
            anchor = next((int(a) for a in r["anchor"][s] if a >= 0 and state.tracklet_of[int(a)] >= 0
                           and state.identity_of(int(state.tracklet_of[int(a)])) == who), None)
            if anchor is None:
                anchor = _nearest_member(state, who, int(r["t"][s[0]]))
            if anchor is None:
                continue
            score = min(TIER_SCORE[str(x)] for x in r["tier"][s])
            edges.append((int(new[s[0]]), anchor, score))
        outcome = state.add_machine_edges("recover", edges, author=author, checks=True)
        ix = store.index()
        for b in ix["batches"]:
            if b["batch"] == batch:
                b["evidence"] = outcome.evidence_id
        _atomic_json(store.index_path, ix)
    return {"batch": batch, "dets": new.tolist(), "tracklets": tl_ids.tolist(), "evidence": outcome.evidence_id,
            "status": outcome.status, "skipped": {**skipped, "edges": len(outcome.changes.get("skipped", []))},
            "outcome": outcome}


def _nearest_member(state: State, identity: int, t: int) -> int | None:
    best, gap = None, None
    t_all, flags = state.det["t"], state.flags
    for tl in state.tracklets_of(identity):
        d = np.asarray(state.dets_of(tl), np.int64)
        d = d[(flags[d] & OUT) == 0]
        if not len(d):
            continue
        k = int(np.argmin(np.abs(t_all[d].astype(np.int64) - t)))
        g = abs(int(t_all[d[k]]) - t)
        if gap is None or g < gap:
            best, gap = int(d[k]), g
    return best


def published_rows(state: State, store: RecoveredStore, rec: dict, c: int, frame_mask, published) -> dict | None:
    """The recovered detections of camera c that belong to an identity now, in the layout the old publish worker
    takes as ``recovered`` (sorted by identity, frame; no adoption of raw rows)."""
    if not len(rec["det"]):
        return None
    sel = np.flatnonzero(rec["cam"] == c)
    if not len(sel):
        return None
    d = rec["det"][sel]
    d_ok = d < state.n_det
    sel, d = sel[d_ok], d[d_ok]
    tl = state.tracklet_of[d]
    ok = (tl >= 0) & ((state.flags[d] & OUT) == 0)
    who = np.full(len(d), -1, np.int64)
    for k in np.flatnonzero(ok).tolist():
        i = state.identity_of(int(tl[k]))
        who[k] = -1 if i is None else i
    t = rec["t"][sel].astype(np.int64)
    use = (who >= 0) & (t >= 0) & published[np.clip(t, 0, len(published) - 1)]
    if frame_mask is not None:
        use &= frame_mask[rec["frame"][sel]]
    sel, who = sel[use], who[use]
    empty = {"adopted_rows": np.zeros(0, np.int64), "adopted_identity": np.zeros(0, np.int64), "read": int(len(sel)),
             "already_a_detection": 0, "adopted": 0}
    if not len(sel):
        return None
    o = np.lexsort((rec["frame"][sel], who))
    sel, who = sel[o], who[o]
    kp = rec["keypoints"][sel].astype(np.float64)
    return {"frame": rec["frame"][sel].astype(np.int64), "box": rec["box"][sel, :4].astype(np.float64),
            "keypoints": kp, "score": rec["box"][sel, 4].astype(np.float64), "identity": who, **empty}

"""3D positions of identities and the geometric merge check (docs/REDESIGN.md, section 6).

``Geometry.of(state)`` (one per State) reads the calibration and the detection store named in the workspace's
``source.json`` and triangulates with the old engine's gated N-view triangulation
(``data_engine.geometry.triangulate_views``: 2+ views, ray angle, reprojection residual, positive depth,
leave-one-out; nothing interpolated). Member selection per instant follows ``data_engine.solve.tracks3d``: one
detection per (camera, instant), the highest person score; a ``bad_pose`` detection keeps its slot but gives no
rays (``stages/solve.apply_image_answers``); ``not_object`` / ``mixed`` / ``retired`` detections are in no identity.

Units: metres, world z up (the calibration's inches are converted on the way in and out).

Caching. A triangulated instant depends only on which detection each camera contributes, so results are memoised
by that row of detection ids (``bad_pose`` encoded): merges, cuts and retractions re-use every instant whose
members did not change, and a merge of identities that do not overlap in time triangulates nothing. The memo is
seeded from the old round's ``tracks3d.npz`` (an old row whose detections are exactly the identity's members at
that instant is the same computation) and new rows are written to ``cache/positions/memo_*.npz``. Per identity
the assembled ``Positions`` are kept in memory and spliced over each operation's ``Outcome.changes['ranges']``
(``State.subscribe``).

``seen_apart(state, tracklets_a, tracklets_b)`` is registered with ``State.register_check``, followed by
``inconsistent``: the pooled two-view test of the old association (``two_view``: the residual of the body joints of
two detections of different cameras at one instant, with the physical vetoes) over the pairs the two groups make at
their common instants - the test that covers a group seen by one camera only, which has no 3D position for
seen_apart to compare. ``grouping.decide.looks_different`` is registered with ``State.register_warning``: a person's
join meets it as a warning; a machine join never does (owner's decision 2026-11-29).
"""
from __future__ import annotations

import atexit
import json
import logging
import os
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config
from .state import BAD_POSE, OUT, State

log = logging.getLogger(__name__)

INCH = 0.0254  # metres per inch (data_engine.solve.identity.INCH)
BODY = np.arange(5, 17)
HIPS, SHOULDERS = [11, 12], [5, 6]
MEMO_FLUSH_ROWS = 2000  # newly triangulated rows written to disk once at least this many are pending
MEMO_MAX_SHARDS = 40  # more memo shards on disk are compacted into one at open


@dataclass
class Positions:
    """Per sync instant at which the group has a member detection (sorted by t)."""
    t: np.ndarray  # (n,) int32
    root: np.ndarray  # (n, 3) float32 metres: hip centre, else mean of >= 2 torso joints; NaN unmeasured
    joints: np.ndarray  # (n, 17, 3) float32 metres, NaN where unmeasured
    n_views: np.ndarray  # (n,) int8 cameras whose rays measured at least one joint
    dets: np.ndarray  # (n, C) int64 the member detection of each camera (-1 none)

    def __len__(self) -> int:
        return len(self.t)

    @property
    def measured(self) -> np.ndarray:
        return np.isfinite(self.root[:, 0])

    def window(self, t0=None, t1=None) -> "Positions":
        if t0 is None and t1 is None:
            return self
        lo = 0 if t0 is None else int(np.searchsorted(self.t, t0, "left"))
        hi = len(self.t) if t1 is None else int(np.searchsorted(self.t, t1, "right"))
        return Positions(self.t[lo:hi], self.root[lo:hi], self.joints[lo:hi], self.n_views[lo:hi], self.dets[lo:hi])

    @staticmethod
    def empty(n_cams: int) -> "Positions":
        return Positions(np.zeros(0, np.int32), np.zeros((0, 3), np.float32), np.zeros((0, 17, 3), np.float32),
                         np.zeros(0, np.int8), np.zeros((0, n_cams), np.int64))

    @staticmethod
    def concat(parts: list, n_cams: int) -> "Positions":
        parts = [p for p in parts if len(p)]
        if not parts:
            return Positions.empty(n_cams)
        if len(parts) == 1:
            return parts[0]
        return Positions(*(np.concatenate([getattr(p, k) for p in parts]) for k in
                           ("t", "root", "joints", "n_views", "dets")))


def root_of(joints: np.ndarray) -> np.ndarray:
    """(n, 17, 3) -> (n, 3): hip centre, else the mean of >= 2 measured torso joints (solve/tracks3d)."""
    root = np.full((len(joints), 3), np.nan, np.float32)
    hips = np.isfinite(joints[:, HIPS, 0]).all(axis=1)
    root[hips] = joints[hips][:, HIPS].mean(axis=1)
    torso = joints[:, HIPS + SHOULDERS]
    count = np.isfinite(torso[:, :, 0]).sum(axis=1)
    fallback = ~hips & (count >= 2)
    if fallback.any():
        root[fallback] = np.nanmean(torso[fallback], axis=1)
    return root


def one_pose(kp_a: np.ndarray, kp_b: np.ndarray, box_a: np.ndarray, box_b: np.ndarray) -> np.ndarray:
    """Per pair: do two detections of one camera at one instant show ONE pose (a double detection)?
    Ported from data_engine.solve.pipeline.one_pose_test (vectorised): median distance of the body joints both
    are confident about, over the smaller box height, <= POSE_TOLERANCE on >= POSE_MIN_JOINTS joints; a pair that
    cannot be measured is not one pose. kp (m, 17, 3), box (m, >=4)."""
    pa, pb = kp_a[:, 5:17].astype(np.float64), kp_b[:, 5:17].astype(np.float64)
    both = (pa[:, :, 2] >= config.JOINT_PEAK) & (pb[:, :, 2] >= config.JOINT_PEAK)
    dist = np.where(both, np.linalg.norm(pa[:, :, :2] - pb[:, :, :2], axis=-1), np.nan)
    enough = both.sum(axis=1) >= config.POSE_MIN_JOINTS
    med = np.full(len(pa), np.inf)
    if enough.any():
        med[enough] = np.nanmedian(dist[enough], axis=1)
    height = np.maximum(np.minimum(box_a[:, 3] - box_a[:, 1], box_b[:, 3] - box_b[:, 1]), 1.0)
    return enough & (med / height <= config.POSE_TOLERANCE)


class _Memo:
    """Triangulated instants keyed by the row of member detections per camera (bad_pose dets as -(d + 2))."""

    def __init__(self, n_cams: int, directory: Path | None):
        self.C = n_cams
        self.dir = directory
        self.index: dict[bytes, int] = {}
        self.xyz = np.zeros((1024, 17, 3), np.float32)  # grown by doubling; rows 0..n-1 are valid
        self.views = np.zeros(1024, np.int8)
        self.pending: list = []
        self.n = 0

    def _keys(self, rows: np.ndarray) -> list:
        rows = np.ascontiguousarray(rows, np.int64)
        return rows.view(np.dtype((np.void, 8 * self.C))).ravel().tolist()

    def add(self, rows: np.ndarray, xyz: np.ndarray, views: np.ndarray, persist: bool = True) -> None:
        keys = self._keys(rows)
        index, base, fresh = self.index, self.n, []
        for i, k in enumerate(keys):
            if k not in index:
                index[k] = base + len(fresh)
                fresh.append(i)
        if not fresh:
            return
        fresh = np.asarray(fresh)
        need = self.n + len(fresh)
        if need > len(self.views):
            cap = max(need, 2 * len(self.views))
            grown_x = np.zeros((cap, 17, 3), np.float32)
            grown_v = np.zeros(cap, np.int8)
            grown_x[:self.n], grown_v[:self.n] = self.xyz[:self.n], self.views[:self.n]
            self.xyz, self.views = grown_x, grown_v
        self.xyz[self.n:need] = np.asarray(xyz, np.float32)[fresh]
        self.views[self.n:need] = np.asarray(views, np.int8)[fresh]
        if persist and self.dir is not None:
            self.pending.append((np.asarray(rows, np.int64)[fresh], self.xyz[self.n:need].copy(),
                                 self.views[self.n:need].copy()))
        self.n = need

    def lookup(self, rows: np.ndarray) -> np.ndarray:
        get = self.index.get
        return np.fromiter((get(k, -1) for k in self._keys(rows)), np.int64, count=len(rows))

    def values(self, idx: np.ndarray):
        return self.xyz[idx], self.views[idx]

    def load(self) -> int:
        if self.dir is None or not self.dir.is_dir():
            return 0
        shards = sorted(self.dir.glob("memo_*.npz"))
        rows_all, xyz_all, views_all = [], [], []
        for p in shards:
            try:
                with np.load(p) as z:
                    if z["rows"].shape[1] != self.C:
                        continue
                    rows_all.append(z["rows"]), xyz_all.append(z["xyz"]), views_all.append(z["views"])
            except Exception:  # a torn shard is recomputable data
                log.warning("unreadable memo shard %s", p)
        for r, x, v in zip(rows_all, xyz_all, views_all):
            self.add(r, x, v, persist=False)
        if len(shards) > MEMO_MAX_SHARDS and rows_all:
            stem = self._stem()
            self._write(np.concatenate(rows_all), np.concatenate(xyz_all), np.concatenate(views_all), stem)
            for p in shards:
                if p.stem != stem:
                    p.unlink(missing_ok=True)
        return sum(len(r) for r in rows_all)

    def _write(self, rows, xyz, views, stem) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / f"{stem}.tmp.npz"
        np.savez(tmp, rows=rows, xyz=xyz, views=views)
        os.replace(tmp, self.dir / f"{stem}.npz")

    def flush(self, force: bool = False) -> None:
        if not self.pending or self.dir is None:
            return
        if not force and sum(len(p[0]) for p in self.pending) < MEMO_FLUSH_ROWS:
            return
        rows = np.concatenate([p[0] for p in self.pending])
        xyz = np.concatenate([p[1] for p in self.pending])
        views = np.concatenate([p[2] for p in self.pending])
        self.pending = []
        self._write(rows, xyz, views, self._stem())

    @staticmethod
    def _stem() -> str:
        return f"memo_{os.getpid()}_{threading.get_ident()}_{int.from_bytes(os.urandom(6), 'little')}"


class Geometry:
    """3D geometry of one State. ``cams[c]``: ``data_engine.geometry.Cam`` of camera index c or None;
    ``boxes`` (N, 5) and ``keypoints`` (N, 17, 3) native pixels per detection id (arrays or memory maps)."""

    _by_state: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
    _lock_of = threading.Lock()

    def __init__(self, state: State, cams: list, boxes: np.ndarray, keypoints: np.ndarray,
                 cache_dir: Path | None = None, seed: Path | None = None, ray_cache: "RayCache | None" = None):
        self.st = state
        self.cams = list(cams)
        self.C = len(self.cams)
        self.ray_cache = ray_cache  # rays per detection computed once (de2.grouping); dropped on a detection change
        from .detstore import Column
        self.boxes = boxes if isinstance(boxes, (Column, _Given)) else _Given(state, boxes, "boxes")
        self.kp = keypoints if isinstance(keypoints, (Column, _Given)) else _Given(state, keypoints, "kp")
        self._lock = threading.RLock()
        self.memo = _Memo(self.C, cache_dir)
        self.memo_torso = _Memo(self.C, None)  # torso-only rows of the checks (memory only)
        self.stats = {"memo_loaded": self.memo.load(), "seeded": 0, "triangulated": 0, "triangulated_torso": 0}
        if seed is not None and Path(seed).is_file():
            self.stats["seeded"] = self._seed(Path(seed))
        self._pos: dict[int, Positions] = {}
        self._dirty: dict[int, list] = {}  # identity -> time ranges to re-assemble on next use
        self._followers: list = []
        self._lut, self._lut_pending, self._lut_full = None, set(), True  # seen_apart's look-up tables
        self._tpos: dict[int, Positions] = {}  # identity -> torso-only positions made for the checks
        self._summary: dict[int, dict] = {}
        self.version = 0  # bumped on every operation that changes an identity (proposers' caches)
        self._unsubscribe = state.subscribe(self._on_outcome)
        atexit.register(self.flush)

    # ------------------------------------------------------------------ construction
    @classmethod
    def of(cls, state: State) -> "Geometry":
        """The Geometry of `state` (built on first use from the workspace's source.json)."""
        with cls._lock_of:
            g = cls._by_state.get(state)
        if g is None:
            # building reads the State and subscribes to it: under the State's lock (taken first, as every
            # operation does), so that two first uses build once and nobody waits for _lock_of holding the State's
            with state.lock:
                with cls._lock_of:
                    g = cls._by_state.get(state)
                if g is None:
                    g = cls._from_source(state)
                    with cls._lock_of:
                        cls._by_state[state] = g
        register()
        return g

    @classmethod
    def install(cls, state: State, geometry: "Geometry") -> "Geometry":
        """Use `geometry` for `state` (tests, or a Geometry built from other inputs)."""
        with cls._lock_of:
            cls._by_state[state] = geometry
        register()
        return geometry

    @classmethod
    def maybe(cls, state: State) -> "Geometry | None":
        """The Geometry of `state`, or None when its inputs are not available (no calibration, no store)."""
        with cls._lock_of:
            g = cls._by_state.get(state)
            if g is not None or getattr(state, "_de2_no_geometry", False):
                return g
        try:
            return cls.of(state)
        except (FileNotFoundError, KeyError, ValueError, TypeError) as error:
            log.warning("no geometry for %s: %r", state.ws.root, error)
            state._de2_no_geometry = True
            return None

    @classmethod
    def _from_source(cls, state: State) -> "Geometry":
        from data_engine.dataset import Dataset
        from data_engine.geometry import load_calibration
        from data_engine.store import load_camera

        ws = state.ws
        src = ws.source()
        dataset = Dataset.load(Path(src["dataset_json"]["path"]))
        names = state.cameras
        widths = {dataset.cameras[c].calibration_id: float(dataset.cameras[c].width) for c in names
                  if dataset.cameras[c].calibration_id is not None}
        calib = load_calibration(Path(src["calibration"]["path"]), widths)
        cams = [calib.get(dataset.cameras[c].calibration_id) for c in names]
        from .detstore import Column, DetStore

        cache = ws.cache / "positions"
        cache.mkdir(parents=True, exist_ok=True)
        # memo rows are keyed by detections' content keys (det id, generation, store, idx, frame): they stay valid
        # across detection changes; only the calibration, the gates or the key format invalidate them
        fingerprint = {"calibration": src["calibration"], "key": MEMO_KEY_FORMAT,
                       "gates": [config.JOINT_PEAK, config.MIN_RAY_ANGLE_DEG, config.MAX_REPROJECTION_PX]}
        meta = cache / "memo.json"
        if not meta.is_file() or json.loads(meta.read_text(encoding="utf-8")) != fingerprint:
            for p in cache.glob("memo_*.npz"):
                p.unlink()
            for name in ("keypoints.npy", "boxes.npy", "detections.json"):  # caches of the earlier layout
                try:
                    (cache / name).unlink()
                except OSError:
                    pass
            meta.write_text(json.dumps(fingerprint), encoding="utf-8")
        ds = DetStore.of(ws, state)
        seed = None
        for p in (ws.imported / "tracks3d.npz", ws.imported / "tracks3d.gen0.npz"):
            if p.is_file():
                seed = p
                break
        if seed is None:
            for key in ("tracks3d", "tracks3d_gen0"):
                if src.get(key) and Path(src[key]["path"]).is_file():
                    seed = Path(src[key]["path"])
                    break
        return cls(state, cams, Column(ds, "boxes"), Column(ds, "kp"), cache_dir=cache, seed=seed)

    def _seed(self, path: Path) -> int:
        """Old rows (component, t) -> memo entries keyed by their member detections. The old rows name raw rows of
        the generation-0 store; the import's det ids are those rows camera by camera (det = camera offset + row) for
        the first N detections (N = the import's count); only detections still of generation 0 in the shared store
        (their observation unchanged) are mapped."""
        with np.load(path) as z:
            rows, xyz, used = z["rows"].astype(np.int64), z["xyz"], z["used"]
            cameras = [str(c) for c in z["cameras"]]
        if cameras != list(self.st.cameras):
            return 0
        det = self.st.det
        n0 = _import_count(self.st)
        cam = det["cam"][:n0]
        if len(cam) and (np.diff(cam) < 0).any():
            return 0
        offset = np.searchsorted(cam, np.arange(self.C + 1))
        dets = np.where(rows >= 0, rows + offset[None, :-1], -1)
        dets = np.where(rows + offset[None, :-1] < offset[None, 1:], dets, -2)  # beyond the camera: no mapping
        ok = (dets != -2).all(axis=1)
        flat = dets[dets >= 0]
        if len(flat):
            if flat.max() >= len(det["cam"]):
                return 0
            same = (det["gen"][flat] == 0) & (_store_col(det)[flat] == 0)
            good = np.ones(dets.shape, bool)
            good[dets >= 0] = same
            ok &= good.all(axis=1)
        dets, xyz, used = dets[ok], xyz[ok], used[ok]
        bits = np.bitwise_or.reduce(used, axis=1).astype(np.int64)
        views = sum(((bits >> c) & 1) for c in range(self.C)).astype(np.int8)
        key = np.where(dets >= 0, 0, -1)
        if len(dets):
            key[dets >= 0] = _content_key(det, dets[dets >= 0])
        before = self.memo.n
        self.memo.add(key, xyz.astype(np.float32) * INCH, views, persist=False)
        return self.memo.n - before

    def close(self) -> None:
        """Write pending memo rows, stop listening and release the memory-mapped detection arrays."""
        if self.kp is None:
            return
        from .state import Outcome
        self._forward(Outcome(0, "reset", {"reset": "closed"}))  # the proposers' index of this State goes too
        self.flush()
        self._unsubscribe()
        atexit.unregister(self.flush)
        with Geometry._lock_of:
            if Geometry._by_state.get(self.st) is self:
                del Geometry._by_state[self.st]
        self.kp = self.boxes = None
        self._pos.clear()

    def flush(self) -> None:
        with self._lock:
            self.memo.flush(force=True)

    # ------------------------------------------------------------------ member tables and triangulation
    def _members(self, tracklets, t0=None, t1=None):
        """Member detections of `tracklets` with a sync instant in [t0, t1]: one per (camera, instant), highest
        person score. Returns (t (n,), table (n, C) det ids)."""
        st = self.st
        t_all, flags = st.det["t"], st.flags
        parts = []
        for tl in tracklets:
            d = st.dets_of(int(tl))
            if len(d):
                parts.append(d)
        if not parts:
            return np.zeros(0, np.int32), np.zeros((0, self.C), np.int64)
        d = np.concatenate(parts).astype(np.int64)
        tt = t_all[d]
        keep = (tt >= 0) & ((flags[d] & OUT) == 0)
        if t0 is not None:
            keep &= tt >= t0
        if t1 is not None:
            keep &= tt <= t1
        d, tt = d[keep], tt[keep]
        if not len(d):
            return np.zeros(0, np.int32), np.zeros((0, self.C), np.int64)
        cam = st.det["cam"][d].astype(np.int64)
        score = np.asarray(self.boxes[d], np.float32)[:, 4]
        order = np.lexsort((-score, cam, tt))
        d, tt, cam = d[order], tt[order], cam[order]
        first = np.r_[True, (tt[1:] != tt[:-1]) | (cam[1:] != cam[:-1])]
        d, tt, cam = d[first], tt[first], cam[first]
        new_t = np.r_[True, tt[1:] != tt[:-1]]
        row = np.cumsum(new_t) - 1
        table = np.full((int(row[-1]) + 1, self.C), -1, np.int64)
        table[row, cam] = d
        return tt[new_t].astype(np.int32), table

    def _key(self, table: np.ndarray) -> np.ndarray:
        """Memo keys of a member table: each detection's content key (de2.detstore.content_key), -(key + 2) for a
        bad_pose detection (it keeps its slot, gives no rays), -1 where the camera has none."""
        present = table >= 0
        key = np.full(table.shape, -1, np.int64)
        if present.any():
            d = table[present]
            ck = _content_key(self.st.det, d)
            bad = (self.st.flags[d] & BAD_POSE) != 0
            key[present] = np.where(bad, -(ck + 2), ck)
        return key

    def _triangulate(self, key: np.ndarray, table: np.ndarray, joints=None):
        """Triangulate member tables (n, C) of det ids with their memo keys -> xyz (n, 17, 3) metres, views (n,).
        `joints`: only these joints (each joint is triangulated on its own, so they come out exactly as in a full
        triangulation; the others stay NaN)."""
        from data_engine.geometry import triangulate_views

        J = np.arange(17) if joints is None else np.asarray(joints)
        nj = len(J)
        n = len(key)
        xyz = np.full((n, 17, 3), np.nan, np.float32)
        views = np.zeros(n, np.int8)
        calibrated = [c for c in range(self.C) if self.cams[c] is not None]
        if not n or len(calibrated) < 2:
            return xyz, views
        good = key[:, calibrated] >= 0
        multi = np.flatnonzero(good.sum(axis=1) >= 2)
        cams = [self.cams[c] for c in calibrated]
        for start in range(0, len(multi), 2000):
            block = multi[start:start + 2000]
            m = len(block)
            native = np.zeros((len(cams), m * nj, 2))
            rays = np.full((len(cams), m * nj, 3), np.nan)
            usable = np.zeros((len(cams), m * nj), bool)
            for v, c in enumerate(calibrated):
                dets = table[block, c]
                present = key[block, c] >= 0  # a bad_pose detection (negative key) gives no rays
                if not present.any():
                    continue
                pts = np.asarray(self.kp[dets[present]], np.float64)[:, J]
                if self.ray_cache is not None:  # the same values, computed once per detection
                    r = self.ray_cache.get(dets[present])[:, J]
                else:
                    r = self.cams[c].rays(pts[:, :, :2]).astype(np.float32)  # float32 like the old scene's rays
                ok = np.isfinite(r).all(axis=-1) & (pts[:, :, 2] >= config.JOINT_PEAK)
                pix = np.zeros((m, nj, 2))
                pix[present] = pts[:, :, :2]
                ray = np.full((m, nj, 3), np.nan)
                ray[present] = r
                mask = np.zeros((m, nj), bool)
                mask[present] = ok
                native[v], rays[v], usable[v] = pix.reshape(-1, 2), ray.reshape(-1, 3), mask.reshape(-1)
            points, used, _ = triangulate_views(cams, native, usable, max_reprojection_px=config.MAX_REPROJECTION_PX,
                                                min_ray_angle_deg=config.MIN_RAY_ANGLE_DEG, rays=rays)
            sub = np.full((m, 17, 3), np.nan, np.float32)
            sub[:, J] = (points.reshape(m, nj, 3) * INCH).astype(np.float32)
            xyz[block] = sub
            views[block] = used.reshape(len(cams), m, nj).any(axis=2).sum(axis=0).astype(np.int8)
        self.stats["triangulated" if joints is None else "triangulated_torso"] += int(len(multi))
        return xyz, views

    def _compute_torso(self, tracklets, t0, t1) -> Positions:
        """Like _compute over [t0, t1], but where no full triangulation is memoised only the torso joints are
        triangulated (what the root - all seen_apart's 3D test uses - is made of); not memoised on disk."""
        t, table = self._members(tracklets, t0, t1)
        if not len(t):
            return Positions.empty(self.C)
        key = self._key(table)
        with self._lock:
            idx = self.memo.lookup(key)
        joints = np.full((len(t), 17, 3), np.nan, np.float32)
        views = np.zeros(len(t), np.int8)
        hit = idx >= 0
        if hit.any():
            with self._lock:
                joints[hit], views[hit] = self.memo.values(idx[hit])
        miss = np.flatnonzero(~hit)
        if len(miss):
            with self._lock:
                tidx = self.memo_torso.lookup(key[miss])
            new = miss[tidx < 0]
            if len(new):
                xyz_m, views_m = self._triangulate(key[new], table[new], joints=HIPS + SHOULDERS)
                with self._lock:
                    self.memo_torso.add(key[new], xyz_m, views_m, persist=False)
                    tidx = self.memo_torso.lookup(key[miss])
            with self._lock:
                joints[miss], views[miss] = self.memo_torso.values(tidx)
        return Positions(t, root_of(joints), joints, views, table)

    # Lock order. State operations hold the State's lock while they run the checks (seen_apart) and may hold it
    # while the listeners run. So this Geometry's lock (self._lock) is only ever held around its own dictionaries
    # and the memo - never while calling into the State and never while triangulating; State reads happen first,
    # without it. A result computed from State reads is cached only if no operation was processed in between
    # (self.version).
    def _compute(self, tracklets, t0=None, t1=None) -> Positions:
        t, table = self._members(tracklets, t0, t1)  # State reads
        if not len(t):
            return Positions.empty(self.C)
        key = self._key(table)
        with self._lock:
            idx = self.memo.lookup(key)
        miss = np.flatnonzero(idx < 0)
        if len(miss):
            xyz_m, views_m = self._triangulate(key[miss], table[miss])  # no lock held
            with self._lock:
                self.memo.add(key[miss], xyz_m, views_m)
                self.memo.flush()
                idx[miss] = self.memo.lookup(key[miss])
        with self._lock:
            joints, views = self.memo.values(idx)
        return Positions(t, root_of(joints), joints, views, table)

    # ------------------------------------------------------------------ public API
    def positions(self, identity: int, t0=None, t1=None) -> Positions:
        """3D positions of an identity per sync instant at which it has a member detection (cached)."""
        attempt = self.st.attempt_identities()
        if attempt is not None and int(identity) in attempt:  # as an edit attempt has it: computed, never kept
            return self._compute(self.st.tracklets_of(identity), t0, t1)
        while True:
            with self._lock:
                version = self.version
                p = self._pos.get(identity)
                if p is not None and identity not in self._dirty:
                    return p.window(t0, t1)
                spans = list(self._dirty.get(identity, ()))
            members = self.st.tracklets_of(identity)
            q = self._compute(members) if p is None else self._refresh(p, members, spans)
            with self._lock:
                if self.version == version:  # no outcome was processed meanwhile: `spans` is all that is dirty
                    self._pos[identity] = q
                    self._dirty.pop(identity, None)
                    return q.window(t0, t1)

    def group_positions(self, tracklets, t0=None, t1=None) -> Positions:
        """Positions of a group of tracklets (an identity's members use the identity's cache)."""
        tracklets = sorted({int(x) for x in tracklets})
        if tracklets:
            i = self.st.identity_of(tracklets[0])
            if i is not None and self.st.tracklets_of(i) == tracklets:
                return self.positions(i, t0, t1)
        return self._compute(tracklets, t0, t1)

    def summary(self, identity: int) -> dict:
        """First / last measured instant and position (median of the first / last 3 measured), measured count."""
        attempt = self.st.attempt_identities()
        keep = attempt is None or int(identity) not in attempt
        s = self._summary.get(identity) if keep else None
        if s is not None:
            return s
        version = self.version
        p = self.positions(identity)
        m = np.flatnonzero(p.measured)
        if len(m):
            s = {"t_first": int(p.t[m[0]]), "t_last": int(p.t[m[-1]]),
                 "first": np.median(p.root[m[:3]], axis=0), "last": np.median(p.root[m[-3:]], axis=0),
                 "n_measured": int(len(m))}
        else:
            s = {"t_first": None, "t_last": None, "first": None, "last": None, "n_measured": 0}
        with self._lock:
            if keep and self.version == version:
                self._summary[identity] = s
        return s

    def where(self, identity: int, t: int):
        """(instant, root) of the measured position of `identity` nearest to instant t, or None."""
        p = self.positions(identity)
        m = np.flatnonzero(p.measured)
        if not len(m):
            return None
        k = m[int(np.argmin(np.abs(p.t[m].astype(np.int64) - int(t))))]
        return int(p.t[k]), p.root[k].astype(np.float64)

    def reach(self, identity_a: int, identity_b: int) -> dict:
        """Could one object be both? Order by measured time, gap (s) between where the earlier was last measured
        and the later first, distance (m), speed needed, and whether it is within LINK_MAX_SPEED_MPS (None when
        either was never measured). Measured times that overlap give order 'overlap'."""
        a, b = self.summary(identity_a), self.summary(identity_b)
        if not a["n_measured"] or not b["n_measured"]:
            return {"order": None, "gap_s": None, "distance_m": None, "speed_mps": None, "reachable": None}
        if a["t_last"] < b["t_first"]:
            order, gap, dist = "a_then_b", b["t_first"] - a["t_last"], np.linalg.norm(b["first"] - a["last"])
        elif b["t_last"] < a["t_first"]:
            order, gap, dist = "b_then_a", a["t_first"] - b["t_last"], np.linalg.norm(a["first"] - b["last"])
        else:
            return {"order": "overlap", "gap_s": 0.0, "distance_m": None, "speed_mps": None, "reachable": None}
        gap_s = gap / config.SYNC_HZ
        dist = float(dist)
        return {"order": order, "gap_s": float(gap_s), "distance_m": dist, "speed_mps": dist / max(gap_s, 1e-9),
                "reachable": bool(dist <= config.LINK_MAX_SPEED_MPS * gap_s + config.LINK_SLACK_M)}

    # ------------------------------------------------------------------ groups of tracklets (the check's inputs)
    def _tables(self):
        """(identity of each tracklet, tracklets / t0 / t1 of each identity) as look-up arrays, kept current from
        the outcomes: the identities an outcome names are read again on next use (all after a detection change or
        a reset). Taken under the State's lock (lock order: State first). Never used inside an edit attempt (``_group``
        reads the State there): the tables hold the committed state only - an attempt is rolled back without an
        outcome, and ids it makes (identities, tracklets) are made again by later attempts for other things."""
        st = self.st
        with st.lock:
            with self._lock:
                pending, full, lut = self._lut_pending, self._lut_full, self._lut
                self._lut_pending, self._lut_full = set(), False
            if full or lut is None:
                rows = st.identities()
                members = {r["id"]: st.tracklets_of(r["id"]) for r in rows}
                n_tl = 1 + max((max(m) for m in members.values() if m), default=0)
                n_id = 1 + max(members, default=0)
                lut = {"tl": np.full(n_tl, -1, np.int64), "n": np.zeros(n_id, np.int64),
                       "t0": np.zeros(n_id, np.int64), "t1": np.full(n_id, -1, np.int64)}
                for r in rows:
                    m = members[r["id"]]
                    lut["tl"][m] = r["id"]
                    lut["n"][r["id"]], lut["t0"][r["id"]], lut["t1"][r["id"]] = len(m), r["t0"], r["t1"]
            elif pending:
                for i in sorted(pending):
                    if i < len(lut["n"]) and lut["n"][i]:
                        lut["tl"][lut["tl"] == i] = -1
                        lut["n"][i] = 0
                    try:
                        r = st.identity_summary(i)
                    except KeyError:
                        continue
                    m = st.tracklets_of(i)
                    need_tl = 1 + max(m, default=0)
                    if need_tl > len(lut["tl"]):
                        lut["tl"] = np.concatenate([lut["tl"], np.full(need_tl - len(lut["tl"]) + 1024, -1)])
                    if i >= len(lut["n"]):
                        grow = i + 1 - len(lut["n"]) + 1024
                        lut["n"] = np.concatenate([lut["n"], np.zeros(grow, np.int64)])
                        lut["t0"] = np.concatenate([lut["t0"], np.zeros(grow, np.int64)])
                        lut["t1"] = np.concatenate([lut["t1"], np.full(grow, -1, np.int64)])
                    lut["tl"][m] = i
                    lut["n"][i], lut["t0"][i], lut["t1"][i] = len(m), r["t0"], r["t1"]
            with self._lock:
                self._lut = lut
            return lut

    def _group(self, tracklets):
        """(whole identities, other tracklets, t0, t1, (t0, t1) of each whole identity) of a group of tracklets; None
        when it has no instant. A whole identity is answered from its cached positions, so inside an edit attempt
        only an identity the attempt has not changed is taken whole (read from the State, not the tables)."""
        tl = np.unique(np.fromiter((int(x) for x in tracklets), np.int64))
        if not len(tl):
            return None
        attempt = self.st.attempt_identities()
        if attempt is not None:
            st = self.st
            by: dict = {}
            for t in tl.tolist():
                by.setdefault(st.identity_of(t), []).append(t)
            whole = [i for i, ts in by.items()
                     if i is not None and i not in attempt and len(ts) == len(st.tracklets_of(i))]
            summ = [st.identity_summary(i) for i in whole]
            whole = np.asarray(whole, np.int64)
            w0 = np.asarray([s["t0"] for s in summ], np.int64)
            w1 = np.asarray([s["t1"] for s in summ], np.int64)
        else:
            lut = self._tables()
            ids = np.where(tl < len(lut["tl"]), lut["tl"][np.minimum(tl, len(lut["tl"]) - 1)], -1)
            u, cnt = np.unique(ids[ids >= 0], return_counts=True)
            whole = u[cnt == lut["n"][u]]
            w0, w1 = lut["t0"][whole], lut["t1"][whole]
        if attempt is not None:
            rest = tl[~np.isin(tl, [t for i in whole.tolist() for t in by[i]])]
        else:
            rest = tl[~np.isin(ids, whole)]
        lo, hi = [], []
        if len(whole):
            ok = w1 >= 0
            if ok.any():
                lo.append(int(w0[ok].min()))
                hi.append(int(w1[ok].max()))
        for x in rest.tolist():
            s = self.st.tracklet_summary(x)
            if s["t0"] >= 0:
                lo.append(s["t0"])
                hi.append(s["t1"])
        if not lo:
            return None
        return whole, rest, min(lo), max(hi), (w0, w1)

    def _assemble(self, group, t0, t1) -> Positions:
        """Positions rows of a group over [t0, t1]: its whole identities' cached rows (those alive then) plus one
        computed piece for the other tracklets (an instant can then appear more than once)."""
        whole, rest, _, _, (w0, w1) = group
        alive = whole[(w0 <= t1) & (w1 >= t0)] if len(whole) else whole
        parts = []
        for i in alive.tolist():
            with self._lock:
                ready = i in self._pos and i not in self._dirty
                tp, version = self._tpos.get(i), self.version
            if ready:
                parts.append(self.positions(int(i), t0, t1))
                continue
            # not assembled now (e.g. while reconcile re-adds thousands of joins, each chunk making new unions): the
            # torso is all the test needs, and each joint is triangulated on its own, so the torso-only rows are
            # exactly the full ones' (self._tpos; dropped with the identity's positions)
            if tp is None:
                tp = self._compute_torso(self.st.tracklets_of(int(i)), None, None)
                with self._lock:
                    if self.version == version:
                        self._tpos[i] = tp
            parts.append(tp.window(t0, t1))
        if len(rest):
            parts.append(self._compute_torso(rest.tolist(), t0, t1))
        return Positions.concat(parts, self.C)

    def view_gap(self, x: np.ndarray, y: np.ndarray):
        """Pairs of detections of one camera at one instant: (double detection: bool, hip-centre gap in body
        heights) - data_engine.solve.pipeline.one_pose_test and data_engine.solve.same_time.hip_centre."""
        from types import SimpleNamespace

        from data_engine.solve.same_time import hip_centre

        if not len(x):
            return np.zeros(0, bool), np.zeros(0)
        store = SimpleNamespace(boxes=self.boxes, keypoints=self.kp)
        double = one_pose(np.asarray(self.kp[x]), np.asarray(self.kp[y]), np.asarray(self.boxes[x]),
                          np.asarray(self.boxes[y]))
        ca, ha = hip_centre(store, np.asarray(x), config.JOINT_PEAK)
        cb, hb = hip_centre(store, np.asarray(y), config.JOINT_PEAK)
        return double, np.linalg.norm(ca - cb, axis=1) / np.maximum(ha, hb)

    def seen_apart(self, tracklets_a, tracklets_b) -> dict | None:
        """None, or {kind: 'seen_apart' | 'two_poses', detail} when the two groups cannot be one object:
        measured at >= APART_MIN_INSTANTS common instants with a median distance above APART_M; or one camera shows
        a detection of each at >= APART_MIN_INSTANTS instants that are not double detections, with a median
        hip-centre gap above VIEW_APART_HEIGHTS body heights."""
        st = self.st
        ga, gb = self._group(tracklets_a), self._group(tracklets_b)
        if ga is None or gb is None:
            return None
        t0, t1 = max(ga[2], gb[2]), min(ga[3], gb[3])
        if t0 > t1:  # never at the same time: nothing to compare (most pairs of a reconcile)
            return None
        pa, pb = self._assemble(ga, t0, t1), self._assemble(gb, t0, t1)
        # measured apart in 3D
        ma, mb = np.flatnonzero(pa.measured), np.flatnonzero(pb.measured)
        ia, ib = _join(pa.t[ma], pb.t[mb])
        ia, ib = ma[ia], mb[ib]
        n_common = len(np.unique(pa.t[ia]))
        if n_common >= config.APART_MIN_INSTANTS:
            d = np.linalg.norm(pa.root[ia].astype(np.float64) - pb.root[ib], axis=1)
            med = float(np.median(d))
            if med > config.APART_M:
                k = int(np.argmin(np.abs(d - med)))
                return {"kind": "seen_apart",
                        "detail": {"instants": n_common, "distance_m": round(med, 3),
                                   "instants_apart": int(len(np.unique(pa.t[ia][d > config.APART_M]))),
                                   "t": int(pa.t[ia[k]]),
                                   "example": {"a": [int(x) for x in pa.dets[ia[k]] if x >= 0],
                                               "b": [int(x) for x in pb.dets[ib[k]] if x >= 0]}}}
        # two objects in one camera at one instant
        ia, ib = _join(pa.t, pb.t)
        if not len(ia):
            return None
        da, db = pa.dets[ia], pb.dets[ib]
        r, c = np.nonzero((da >= 0) & (db >= 0))
        if not len(r):
            return None
        x, y = da[r, c], db[r, c]
        double, gap = self.view_gap(x, y)
        keep = ~double
        times = pa.t[ia[r[keep]]]
        n_inst = len(np.unique(times))
        if n_inst >= config.APART_MIN_INSTANTS:
            med = float(np.median(gap[keep]))
            if med > config.VIEW_APART_HEIGHTS:
                k = int(np.flatnonzero(keep)[np.argmin(np.abs(gap[keep] - med))])
                cams, counts = np.unique(c[keep], return_counts=True)
                return {"kind": "two_poses",
                        "detail": {"instants": n_inst, "heights": round(med, 3),
                                   "camera": st.cameras[int(cams[np.argmax(counts)])], "t": int(pa.t[ia[r[k]]]),
                                   "example": {"a": [int(x[k])], "b": [int(y[k])]},
                                   "double_detections": int(double.sum())}}
        return None

    def _room(self) -> dict | None:
        r = getattr(self, "_room_cache", None)
        if r is None:
            r = self._room_cache = room_bounds(self.cams) or {}
        return r or None

    def body_rays_of(self, c: int, dets: np.ndarray):
        """(rays (n, 12, 3), ok (n, 12)) of the body joints of detections of camera c (body_rays; the ray cache when
        there is one)."""
        dets = np.asarray(dets, np.int64)
        cache = self.ray_cache
        if cache is None:
            return body_rays(self.cams[c], np.asarray(self.kp[dets]))
        r = cache.get(dets)[:, BODY]
        ok = np.isfinite(r).all(axis=-1) & (np.asarray(self.kp[dets], np.float32)[:, BODY, 2] >= config.JOINT_PEAK)
        return np.nan_to_num(r), ok

    def inconsistent(self, tracklets_a, tracklets_b) -> dict | None:
        """None, or {kind: 'inconsistent', detail} when the two groups' detections of different cameras at their
        common instants contradict each other in two-view geometry (the module function ``_consistency``)."""
        return _consistency(self, tracklets_a, tracklets_b)

    # ------------------------------------------------------------------ invalidation
    def _on_outcome(self, outcome) -> None:
        ch = outcome.changes or {}
        if ch.get("reset") == "closed":
            self._forward(outcome)
            self.close()
            return
        if outcome.status == "reset" or "detections" in ch:
            # observations changed (a new generation, recovered detections, their retract) or a reset: the
            # positions are assembled again on next use; memo rows are keyed by content, so unchanged instants are
            # not triangulated again
            with self._lock:
                self.ray_cache = None  # keyed by detection id: computed again from the store
                self.version += 1
                self._pos.clear()
                self._dirty.clear()
                self._summary.clear()
                self._tpos.clear()
                self._lut_full = True
            self._forward(outcome)
            return
        touched = set(ch.get("identities", ())) | {i for i, _, _ in ch.get("ranges", ())}
        if not touched:
            return
        with self._lock:  # bookkeeping only: no State call here (this may run under the State's lock)
            self.version += 1
            for i in touched:
                self._tpos.pop(i, None)
            self._lut_pending |= {int(i) for i in touched}
            ranged = {int(i) for i, _, _ in ch.get("ranges", ())}
            for i in touched:
                self._summary.pop(i, None)
                if i not in ranged:  # e.g. removed: assembled again from scratch on next use
                    self._pos.pop(i, None)
                    self._dirty.pop(i, None)
            for i, t0, t1 in ch.get("ranges", ()):
                if int(i) in self._pos:
                    self._dirty.setdefault(int(i), []).append((int(t0), int(t1)))
        self._forward(outcome)

    def _forward(self, outcome) -> None:
        with self._lock:
            followers = list(self._followers)
        for fn in followers:
            fn(outcome)

    def follow(self, fn) -> None:
        """Call fn(outcome) after this Geometry has taken an outcome in (its caches are then already invalidated).
        fn must not call into the State or wait for a lock whose holder may (see the lock order above)."""
        with self._lock:
            self._followers.append(fn)

    def _refresh(self, p: Positions, members: list, spans: list) -> Positions:
        """Re-assemble the dirty time ranges of a cached identity (instants outside them are unchanged)."""
        if not members:
            return Positions.empty(self.C)
        merged: list = []
        for t0, t1 in sorted(spans):
            if merged and t0 <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], t1)
            else:
                merged.append([t0, t1])
        parts, lo_from = [], 0
        for t0, t1 in merged:
            parts.append(_slice(p, lo_from, int(np.searchsorted(p.t, t0, "left"))))
            parts.append(self._compute([x for x in members if self._overlaps(x, t0, t1)], t0, t1))
            lo_from = int(np.searchsorted(p.t, t1, "right"))
        parts.append(_slice(p, lo_from, len(p)))
        return Positions.concat(parts, self.C)

    def _overlaps(self, tracklet, t0, t1) -> bool:
        r = self.st.tracklet_summary(tracklet)
        return r["t0"] <= t1 and r["t1"] >= t0

    def warm(self, identities=None) -> int:
        """Compute (or load) the positions of every identity (or the given ones); returns how many."""
        ids = [r["id"] for r in self.st.identities()] if identities is None else list(identities)
        for i in ids:
            self.positions(i)
        self.flush()
        return len(ids)


def room_bounds(cams: list) -> dict | None:
    """The plausible volume of the two-view test (data_engine.solve.evidence.pair_samples), inches: nobody's body
    centre is above the highest camera or more than TWO_VIEW_ROOM_MARGIN_IN outside the cameras' footprint."""
    centres = np.array([c.center for c in cams if c is not None], np.float64).reshape(-1, 3)
    if not len(centres):
        return None
    m = config.TWO_VIEW_ROOM_MARGIN_IN
    return {"ceiling": float(centres[:, 2].max()), "low": centres[:, :2].min(axis=0) - m,
            "high": centres[:, :2].max(axis=0) + m}


TORSO_IN_BODY = np.isin(BODY, [5, 6, 11, 12])


def _pair_rays(origin_a, rays_a, focal_a, origin_b, rays_b, focal_b):
    """data_engine.geometry.pair_ray_evidence in float32 (the same formulas): midpoint, residual (1280-scale px, the
    larger of the two views), angle (deg), in front of both cameras."""
    w = (origin_a - origin_b).astype(np.float32)
    b = np.einsum("...k,...k->...", rays_a, rays_b)
    d = rays_a @ w
    e = rays_b @ w
    den = np.maximum(1.0 - b * b, 1e-9)
    s = (b * e - d) / den
    t = (e - b * d) / den
    pa = origin_a + s[..., None] * rays_a
    pb = origin_b + t[..., None] * rays_b
    mid = 0.5 * (pa + pb)
    half = 0.5 * np.sqrt(np.einsum("...k,...k->...", pa - pb, pa - pb))
    residual = np.maximum(half / np.maximum(s, 1.0) * focal_a, half / np.maximum(t, 1.0) * focal_b)
    angle = np.degrees(np.arccos(np.clip(b, -1.0, 1.0)))
    return mid, residual, angle, (s > 1.0) & (t > 1.0)


def _masked_median(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Row medians of x over mask (numpy's nanmedian, by sorting; rows without a value: NaN)."""
    v = np.where(mask, x, np.inf)
    v.sort(axis=1)
    n = mask.sum(axis=1)
    r = np.arange(len(v))
    lo = v[r, np.maximum((n - 1) // 2, 0)]
    hi = v[r, np.maximum(n // 2, 0)]
    out = 0.5 * (lo + hi)
    return np.where(n > 0, out, np.nan)


def two_view(cam_a, cam_b, rays_a: np.ndarray, rays_b: np.ndarray, ok_a: np.ndarray, ok_b: np.ndarray,
             height_cvat: np.ndarray, room: dict | None):
    """Two-view evidence of pairs of detections of two cameras at one instant (the old engine's pair evidence,
    data_engine.solve.evidence.pair_samples, same gates): rays (P, 12, 3) of the 12 body joints (world, unit), ok
    (P, 12) usable joints, height_cvat (P,) the smaller box height in 1280-scale pixels. Returns (u (P,) float32: the
    median two-view residual of the common joints in accept units, max(TWO_VIEW_ACCEPT_PX, TWO_VIEW_ACCEPT_REL x
    height), clipped at TWO_VIEW_U_CLIP; enough (P,) bool: >= TWO_VIEW_MIN_JOINTS common joints - only those are
    samples; plausible (P,) bool: in front of both cameras, ray angle >= MIN_RAY_ANGLE_DEG, torso not below
    TWO_VIEW_FLOOR_IN, body centre inside the room)."""
    common = ok_a & ok_b
    enough = common.sum(axis=1) >= config.TWO_VIEW_MIN_JOINTS
    p = len(common)
    u = np.full(p, config.TWO_VIEW_U_CLIP, np.float32)
    plausible = np.zeros(p, bool)
    if not enough.any():
        return u, enough, plausible
    k = np.flatnonzero(enough)
    c = common[k]
    mid, residual, angle, front = _pair_rays(np.asarray(cam_a.center, np.float32), np.nan_to_num(rays_a[k]),
                                             cam_a.focal, np.asarray(cam_b.center, np.float32),
                                             np.nan_to_num(rays_b[k]), cam_b.focal)
    cost = _masked_median(residual, c)
    gate = np.maximum(config.TWO_VIEW_ACCEPT_PX, config.TWO_VIEW_ACCEPT_REL * np.asarray(height_cvat)[k])
    u[k] = np.minimum(cost / gate, config.TWO_VIEW_U_CLIP).astype(np.float32)
    ok = _masked_median(angle, c) >= config.MIN_RAY_ANGLE_DEG
    ok &= np.where(c, front, True).mean(axis=1) >= config.TWO_VIEW_FRONT_SHARE
    torso = c & TORSO_IN_BODY[None, :]
    has = torso.any(axis=1)
    below = np.zeros(len(k), bool)
    if has.any():
        tz = np.where(torso, mid[..., 2], np.nan)
        below[has] = np.nanmax(tz[has], axis=1) < config.TWO_VIEW_FLOOR_IN
    ok &= ~below
    if room is not None:
        centre = np.nanmean(np.where(c[..., None], mid, np.nan), axis=1)
        ok &= ~(centre[:, 2] > room["ceiling"])
        ok &= ~((centre[:, :2] < room["low"]) | (centre[:, :2] > room["high"])).any(axis=1)
    plausible[k] = ok
    return u, enough, plausible


class RayCache:
    """World rays of the 17 joints of every detection (float32, the values ``Cam.rays`` gives: each point is undistorted
    on its own), computed once per detection on first use. kp: (N, 17, 3) native pixels; cam_of_det: (N,)."""

    def __init__(self, cams: list, kp, cam_of_det: np.ndarray):
        self.cams, self.kp = list(cams), kp
        self.cam = np.asarray(cam_of_det, np.int64)
        n = len(self.cam)
        self.rays = np.zeros((n, 17, 3), np.float32)
        self.done = np.zeros(n, bool)
        self._lock = threading.Lock()

    def fill(self, dets, threads: int = 8) -> None:
        from concurrent.futures import ThreadPoolExecutor

        dets = np.unique(np.asarray(dets, np.int64))
        miss = dets[~self.done[dets]]
        if not len(miss):
            return
        cams = self.cam[miss]

        def one(c):
            m = miss[cams == c]
            if not len(m) or self.cams[c] is None:
                return
            for s in range(0, len(m), 100_000):
                mm = m[s:s + 100_000]
                pts = np.asarray(self.kp[mm], np.float64)
                self.rays[mm] = self.cams[c].rays(pts[:, :, :2]).astype(np.float32)
                self.done[mm] = True

        with ThreadPoolExecutor(max_workers=max(1, min(threads, len(self.cams)))) as pool:
            list(pool.map(one, np.unique(cams).tolist()))

    def get(self, dets) -> np.ndarray:
        dets = np.asarray(dets, np.int64)
        if not self.done[dets].all():
            with self._lock:
                self.fill(dets, threads=1)
        return self.rays[dets]


def body_rays(cam, kp: np.ndarray):
    """(rays (n, 12, 3) float32 world unit rays of the body joints, ok (n, 12) bool: peak >= JOINT_PEAK and a valid
    ray) of keypoints (n, 17, 3) native pixels."""
    pts = np.asarray(kp, np.float64)[:, BODY]
    if not len(pts):
        return np.zeros((0, len(BODY), 3), np.float32), np.zeros((0, len(BODY)), bool)
    r = cam.rays(pts[:, :, :2])
    ok = np.isfinite(r).all(axis=-1) & (pts[:, :, 2] >= config.JOINT_PEAK)
    return np.nan_to_num(r).astype(np.float32), ok


def _consistency(g: "Geometry", tracklets_a, tracklets_b) -> dict | None:
    """The pooled two-view test of two groups (the old association's N-view consistency, contradiction side):
    at their common instants every pair (a detection of one group, a detection of the other, of DIFFERENT cameras)
    is a two-view sample; with >= CONSISTENT_MIN_SAMPLES samples of which at most CONSISTENT_CONTRADICT share are
    within 4 accept units and plausible, the two groups are two objects. This is what seen_apart cannot see when one
    side is measured by one camera only (no 3D position of its own): its rays miss the other group's body."""
    st = g.st
    ga, gb = g._group(tracklets_a), g._group(tracklets_b)
    if ga is None or gb is None:
        return None
    t0, t1 = max(ga[2], gb[2]), min(ga[3], gb[3])
    if t0 > t1:
        return None
    ta, tab_a = g._members(sorted({int(x) for x in tracklets_a}), t0, t1)
    tb, tab_b = g._members(sorted({int(x) for x in tracklets_b}), t0, t1)
    ia, ib = _join(ta, tb)
    if not len(ia):
        return None
    if len(ia) > config.CONSISTENT_MAX_INSTANTS:  # evenly spread instants (deterministic)
        keep = np.unique(np.linspace(0, len(ia) - 1, config.CONSISTENT_MAX_INSTANTS).round().astype(np.int64))
        ia, ib = ia[keep], ib[keep]
    da, db = tab_a[ia], tab_b[ib]
    C = da.shape[1]
    us, ns, examples = [], 0, []
    room = g._room()
    for ca in range(C):
        xa = da[:, ca]
        if g.cams[ca] is None or not (xa >= 0).any():
            continue
        for cb in range(C):
            if cb == ca or g.cams[cb] is None:
                continue
            xb = db[:, cb]
            sel = (xa >= 0) & (xb >= 0)
            if not sel.any():
                continue
            pa, pb = xa[sel], xb[sel]
            ra, oka = g.body_rays_of(ca, pa)
            rb, okb = g.body_rays_of(cb, pb)
            ba, bb = np.asarray(g.boxes[pa], np.float64), np.asarray(g.boxes[pb], np.float64)
            h = np.minimum((ba[:, 3] - ba[:, 1]) * g.cams[ca].to_cvat, (bb[:, 3] - bb[:, 1]) * g.cams[cb].to_cvat)
            u, enough, plausible = two_view(g.cams[ca], g.cams[cb], ra, rb, oka, okb, h, room)
            v = np.where(plausible, u, config.TWO_VIEW_U_CLIP)[enough]
            us.append(v)
            if len(v):
                k = int(np.argmax(v))
                examples.append((float(v[k]), int(pa[enough][k]), int(pb[enough][k])))
    if not us:
        return None
    v = np.concatenate(us)
    if len(v) < config.CONSISTENT_MIN_SAMPLES:
        return None
    within = float((v <= 4.0).mean())
    if within > config.CONSISTENT_CONTRADICT:
        return None
    _, xa, xb = max(examples)
    return {"kind": "inconsistent",
            "detail": {"samples": int(len(v)), "within_review_gate": round(float((v <= 2.0).mean()), 3),
                       "within_4": round(within, 3), "median_u": round(float(np.median(v)), 2),
                       "t": int(st.det["t"][xa]), "example": {"a": [xa], "b": [xb]}}}


def _join(ta: np.ndarray, tb: np.ndarray):
    """Index pairs (i, j) with ta[i] == tb[j] (both may repeat values)."""
    if not len(ta) or not len(tb):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    order = np.argsort(tb, kind="stable")
    tbs = tb[order]
    lo, hi = np.searchsorted(tbs, ta, "left"), np.searchsorted(tbs, ta, "right")
    cnt = hi - lo
    ia = np.repeat(np.arange(len(ta)), cnt)
    offs = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    return ia, order[np.repeat(lo, cnt) + offs]


MEMO_KEY_FORMAT = 2  # memo rows keyed by detstore.content_key (1: bare det ids)


class _Given:
    """Boxes or keypoints given as arrays (tests, a reconcile copy): used for the detections as they were when
    given; a detection changed or appended since is read through de2.detstore."""

    def __init__(self, state: State, arr, part: str):
        self.st, self.arr, self.part = state, arr, part
        n = min(len(arr), state.n_det)
        self.key = _content_key(state.det, np.arange(n))

    def __len__(self) -> int:
        return self.st.n_det

    def __getitem__(self, key):
        rest = ()
        if isinstance(key, tuple):
            key, rest = key[0], key[1:]
        if isinstance(key, slice):
            key = np.arange(*key.indices(len(self)))
        scalar = np.ndim(key) == 0
        d = np.atleast_1d(np.asarray(key, np.int64))
        n = len(self.key)
        inside = d < n
        same = inside.copy()
        if inside.any():
            same[inside] = _content_key(self.st.det, d[inside]) == self.key[d[inside]]
        out = np.asarray(self.arr[np.where(same, d, 0)], np.float32)
        if not same.all():
            from .detstore import DetStore
            b, k = DetStore.of(self.st.ws, self.st).observations(d[~same])
            out[~same] = b if self.part == "boxes" else k
        out = out[0] if scalar else out
        return out[(slice(None),) + rest] if rest and not scalar else (out[rest] if rest else out)


def _store_col(det: dict) -> np.ndarray:
    return det["store"] if "store" in det else np.zeros(len(det["cam"]), np.int8)


def _content_key(det: dict, dets) -> np.ndarray:
    from .detstore import content_key
    return content_key({**det, "store": _store_col(det)}, dets)


def _import_count(state: State) -> int:
    """How many detections the import made (they are the generation-0 store's rows, camera by camera)."""
    report = Path(state.ws.imported) / "report.json"
    try:
        return int(json.loads(report.read_text(encoding="utf-8"))["extract"]["detections"])
    except (OSError, KeyError, ValueError, TypeError):
        return int(np.sum(_store_col(state.det) == 0) if not len(state.det["gen"]) or
                   (state.det["gen"] == 0).all() else 0)


def _exists(state: State, identity: int) -> bool:
    try:
        state.identity_summary(identity)
        return True
    except KeyError:
        return False


def _slice(p: Positions, lo: int, hi: int) -> Positions:
    return Positions(p.t[lo:hi], p.root[lo:hi], p.joints[lo:hi], p.n_views[lo:hi], p.dets[lo:hi])


def check(state: State, tracklets_a, tracklets_b) -> dict | None:
    """The State check (docs/REDESIGN.md section 5): seen apart / two poses / inconsistent (the pooled two-view
    test, ``Geometry.inconsistent``); nothing when geometry is missing."""
    g = Geometry.maybe(state)
    if g is None:
        return None
    return g.seen_apart(tracklets_a, tracklets_b) or g.inconsistent(tracklets_a, tracklets_b)


def register() -> None:
    State.register_check(check)
    from .grouping.decide import looks_different  # appearance: a warning to a person's join, never a machine refusal
    State.register_warning(looks_different)


register()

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
that instant is the same computation) and new rows are written to ``cache/positions/memo_*.npz`` (the 3D row's per-camera
agreement, ``quality_rows``, likewise in ``quality<format>_*.npz``). The assembled
``Positions`` of a group of tracklets are kept by CONTENT (its usable detections, their bad_pose bits, the detection
table's epoch: the registry's ``geometry.positions``), never by identity: nothing follows the State's operations, and a
check inside an edit attempt computes from the State as it is (docs/REDESIGN.md 5a, 6).

``check(state, tracklets_a, tracklets_b)`` (= ``Geometry.seen_apart`` = ``Geometry.measure``'s verdict, docs 6.1) is
registered with ``State.register_check``: the one geometric measurement of "two people" - 3D like for like against its
own uncertainty where both groups are triangulated, two views per camera pair elsewhere, one view (two poses); any part
that measures the groups together keeps the result from "two people". ``grouping.decide.looks_different`` is registered with ``State.register_warning``: a person's
join meets it as a warning; a machine join never does (owner's decision 2026-11-29).
"""
from __future__ import annotations

import atexit
import copy
import json
import logging
import os
import hashlib
import threading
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
RAY_FLUSH_ROWS = 20_000  # newly computed detection rays written to disk once at least this many are pending
RAY_MAX_SHARDS = 40  # more ray shards on disk are compacted into one at load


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


POSITION_FIELDS = (("xyz", (17, 3), np.float32), ("views", (), np.int8))


class _Memo:
    """Values per member row, keyed by the row of member detections per camera (content keys; bad_pose dets as
    -(key + 2)). ``fields``: (name, shape per row, dtype) of the values kept (default: the triangulated joints and the
    count of cameras used); ``prefix``: the shards' file names on disk (``<prefix>_*.npz``)."""

    def __init__(self, n_cams: int, directory: Path | None, fields=POSITION_FIELDS, prefix: str = "memo"):
        self.C = n_cams
        self.dir = directory
        self.fields = tuple(fields)
        self.prefix = prefix
        self.index: dict[bytes, int] = {}
        self.data = [np.zeros((1024,) + tuple(shape), dt) for _, shape, dt in self.fields]  # grown by doubling
        self.pending: list = []
        self.n = 0

    @property
    def xyz(self) -> np.ndarray:  # the positions memo's joints (tests and the grouping stage's memo export read them)
        return self.data[0]

    @property
    def views(self) -> np.ndarray:  # the positions memo's camera counts (grouping/__init__.py's memo export)
        return self.data[1]

    def _keys(self, rows: np.ndarray) -> list:
        rows = np.ascontiguousarray(rows, np.int64)
        return rows.view(np.dtype((np.void, 8 * self.C))).ravel().tolist()

    def add(self, rows: np.ndarray, *values, persist: bool = True) -> None:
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
        if need > len(self.data[0]):
            cap = max(need, 2 * len(self.data[0]))
            grown = []
            for a in self.data:
                g = np.zeros((cap,) + a.shape[1:], a.dtype)
                g[:self.n] = a[:self.n]
                grown.append(g)
            self.data = grown
        for a, v in zip(self.data, values):
            a[self.n:need] = np.asarray(v, a.dtype)[fresh]
        if persist and self.dir is not None:
            self.pending.append((np.asarray(rows, np.int64)[fresh],) + tuple(a[self.n:need].copy() for a in self.data))
        self.n = need

    def lookup(self, rows: np.ndarray) -> np.ndarray:
        get = self.index.get
        return np.fromiter((get(k, -1) for k in self._keys(rows)), np.int64, count=len(rows))

    def values(self, idx: np.ndarray):
        return tuple(a[idx] for a in self.data)

    def load(self) -> int:
        if self.dir is None or not self.dir.is_dir():
            return 0
        shards = sorted(self.dir.glob(f"{self.prefix}_*.npz"))
        names = [f[0] for f in self.fields]
        parts = []
        for p in shards:
            try:
                with np.load(p) as z:
                    if z["rows"].shape[1] != self.C:
                        continue
                    parts.append((z["rows"],) + tuple(z[k] for k in names))
            except Exception:  # a torn shard is recomputable data
                log.warning("unreadable memo shard %s", p)
        for part in parts:
            self.add(part[0], *part[1:], persist=False)
        if len(shards) > MEMO_MAX_SHARDS and parts:
            stem = self._stem()
            self._write(*(np.concatenate([q[i] for q in parts]) for i in range(len(names) + 1)), stem=stem)
            for p in shards:
                if p.stem != stem:
                    p.unlink(missing_ok=True)
        return sum(len(q[0]) for q in parts)

    def _write(self, rows, *values, stem) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / f"{stem}.tmp.npz"
        np.savez(tmp, rows=rows, **{f[0]: v for f, v in zip(self.fields, values)})
        os.replace(tmp, self.dir / f"{stem}.npz")

    def flush(self, force: bool = False) -> None:
        if not self.pending or self.dir is None:
            return
        if not force and sum(len(p[0]) for p in self.pending) < MEMO_FLUSH_ROWS:
            return
        cols = [np.concatenate([p[i] for p in self.pending]) for i in range(len(self.fields) + 1)]
        self.pending = []
        self._write(*cols, stem=self._stem())

    def _stem(self) -> str:
        return f"{self.prefix}_{os.getpid()}_{threading.get_ident()}_{int.from_bytes(os.urandom(6), 'little')}"


class Geometry:
    """3D geometry of one State. ``cams[c]``: ``data_engine.geometry.Cam`` of camera index c or None;
    ``boxes`` (N, 5) and ``keypoints`` (N, 17, 3) native pixels per detection id (arrays or memory maps).

    Every value here is keyed by CONTENT (docs/REDESIGN.md 5a, 6): the memo by each instant's member detections, the
    positions of a group of tracklets by its usable detections, their bad_pose bits and the detection table's epoch.
    Nothing is keyed by an identity or tracklet id, so a check inside an edit attempt (a preview, a refused commit, whose
    ids later attempts make again for other things) computes from the State as it is and can alias nothing."""

    def __init__(self, state: State, cams: list, boxes: np.ndarray, keypoints: np.ndarray,
                 cache_dir: Path | None = None, seed: Path | None = None, ray_cache: "RayCache | None" = None,
                 calibration: dict | None = None):
        self.st = state
        self.cams = list(cams)
        self.C = len(self.cams)
        # the calibration descriptor this geometry was built from (source.json's, when built from it; publish asserts
        # it is the one it describes) and the key of the cameras themselves: every value kept beyond this object (the
        # registry's positions of groups) carries it, so values of another calibration are never found
        self.calibration = dict(calibration) if calibration else None
        self.cal_key = cams_key(self.cams)
        self._closed = False
        # rays per detection computed once: the grouping's (memory, dropped on a detection change) or the server's
        # (on disk in cache_dir, every entry checked by content key at use: RayCache)
        self.ray_cache = ray_cache
        self._ray_epoch = state.det_epoch()
        from .detstore import Column
        self.boxes = boxes if isinstance(boxes, (Column, _Given)) else _Given(state, boxes, "boxes")
        self.kp = keypoints if isinstance(keypoints, (Column, _Given)) else _Given(state, keypoints, "kp")
        self._lock = threading.RLock()  # the memo's (never held while calling into the State)
        self.memo = _Memo(self.C, cache_dir)
        self.memo_torso = _Memo(self.C, None)  # torso-only rows of the checks (memory only)
        # per member row and camera, how the camera agrees with the others (de2.quality, the Person page's 3D row): on
        # disk beside the positions, keyed the same way, in shards of its own format (QUALITY_MEMO_PREFIX)
        self.memo_quality = _Memo(self.C, cache_dir, quality_fields(self.C), prefix=QUALITY_MEMO_PREFIX)
        self._quality_loaded = False
        self.stats = {"memo_loaded": self.memo.load(), "seeded": 0, "triangulated": 0, "triangulated_torso": 0}
        if seed is not None and Path(seed).is_file():
            self.stats["seeded"] = self._seed(Path(seed))
        # positions of groups by content key (de2.derived: content-keyed, so valid inside an attempt too)
        self._groups = state.derived.content_cache("geometry.positions", config.POSITIONS_CACHE_ROWS,
                                                   weigh=lambda p: max(1, len(p)))
        self._measured = state.derived.content_cache("geometry.measure", config.MEASURE_CACHE_PAIRS)
        atexit.register(self.flush)

    # ------------------------------------------------------------------ construction
    @classmethod
    def of(cls, state: State) -> "Geometry":
        """The Geometry of `state` (built on first use from the workspace's source.json)."""
        g = state.derived.peek("geometry")
        if g is None:
            # building reads the State: under the State's lock (taken first, as every operation does), so that two
            # first uses build once
            with state.lock:
                g = state.derived.object("geometry", lambda: cls._from_source(state))
        register()
        return g

    @classmethod
    def install(cls, state: State, geometry: "Geometry") -> "Geometry":
        """Use `geometry` for `state` (tests, or a Geometry built from other inputs)."""
        state.derived.put("geometry", geometry)
        register()
        return geometry

    @classmethod
    def maybe(cls, state: State) -> "Geometry | None":
        """The Geometry of `state`, or None when its inputs are not available (no calibration, no store)."""
        g = state.derived.peek("geometry")
        if g is not None or state.derived.failed("geometry"):
            return g
        try:
            return cls.of(state)
        except (FileNotFoundError, KeyError, ValueError, TypeError, RuntimeError) as error:
            # RuntimeError: de2.dm_adapter.StoreError (dm.hash_mismatch / dm.unreachable / dm.unknown_version): the
            # recording's calibration version could not be read as it was recorded - no geometry, never another file
            log.warning("no geometry for %s: %r", state.ws.root, error)
            state.derived.set_failed("geometry")
            return None

    @classmethod
    def _from_source(cls, state: State) -> "Geometry":
        from .detstore import Column, DetStore

        ws = state.ws
        src = ws.source()
        cams = cameras_of(state, src)
        cache = memo_folder(ws, src)
        ds = DetStore.of(ws, state)
        kp = Column(ds, "kp")
        rays = RayCache(cams, kp, state.det["cam"], directory=cache,
                        content_key=lambda dets: _content_key(state.det, dets),
                        cam_of=lambda n: state.det["cam"][:n])
        return cls(state, cams, Column(ds, "boxes"), kp, cache_dir=cache, seed=seed_path(ws, src),
                   calibration=src["calibration"], ray_cache=rays)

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
        """Write pending memo rows and release the memory-mapped detection arrays (the State's registry forgets it)."""
        if self.kp is None:
            return
        self.flush()
        if self.ray_cache is not None and self.ray_cache.persistent:
            self.ray_cache.close()
        with self._lock:  # from now on nothing this object computes is written to the memo on disk: a thread still
            self._closed = True  # holding it (a read that began before a calibration change) must not leave rows of
        atexit.unregister(self.flush)  # the old cameras where the next Geometry of the same cache folder reads them
        self.kp = self.boxes = None
        if self.st.derived.peek("geometry") is self:
            self.st.derived.drop("geometry")

    def flush(self) -> None:
        with self._lock:
            if not self._closed:
                self.memo.flush(force=True)
                self.memo_quality.flush(force=True)
                if self.ray_cache is not None:
                    self.ray_cache.flush()

    # ------------------------------------------------------------------ member tables and triangulation
    def _read(self, tracklets, with_tracklets: bool = False):
        """One read of a group's detections, under the State's lock (one consistent state; inside an attempt, its
        thread's): (det epoch, dets with an instant and no OUT flag (tracklets in id order, each in time order), their
        instants, their bad_pose bits, content key computed from exactly what is returned). ``with_tracklets``: also
        each detection's tracklet, read in the same consistent state (appended to the tuple)."""
        st = self.st
        with st.lock:  # one consistent read (the State as it is: an attempt's own thread sees its memory); a tracklet
            e0 = st.det_epoch()  # gone since the caller listed it (a reader without the lock) is skipped
            d = st._dets_of_many(tracklets)
            if not len(d):
                out = (e0, np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros(0, np.uint8), (e0, b""))
                return out + (np.zeros(0, np.int64),) if with_tracklets else out
            tt = st._t[d]
            fl = st._flags[d]
            tl = np.asarray(st._tl_of[d], np.int64) if with_tracklets else None
        keep = (tt >= 0) & ((fl & OUT) == 0)
        d, tt = d[keep], tt[keep]
        bad = (fl[keep] & BAD_POSE).astype(np.uint8)
        h = hashlib.blake2b(d.tobytes(), digest_size=16)
        h.update(bad.tobytes())
        out = (e0, d, tt, bad, (e0, h.digest()))
        return out + (tl[keep],) if with_tracklets else out

    def _table(self, d, tt, bad, t0=None, t1=None):
        """Member table of usable detections d (instants tt, bad_pose bits bad) with an instant in [t0, t1]: one per
        (camera, instant), highest person score. Returns (t (n,), table (n, C) det ids, memo keys (n, C))."""
        keep = np.ones(len(d), bool)
        if t0 is not None:
            keep &= tt >= t0
        if t1 is not None:
            keep &= tt <= t1
        d, tt, bad = d[keep], tt[keep], bad[keep]
        if not len(d):
            return np.zeros(0, np.int32), np.zeros((0, self.C), np.int64), np.zeros((0, self.C), np.int64)
        cam = self.st.det["cam"][d].astype(np.int64)
        score = np.asarray(self.boxes[d], np.float32)[:, 4]
        order = np.lexsort((-score, cam, tt))
        d, tt, cam, bad = d[order], tt[order], cam[order], bad[order]
        first = np.r_[True, (tt[1:] != tt[:-1]) | (cam[1:] != cam[:-1])]
        d, tt, cam, bad = d[first], tt[first], cam[first], bad[first]
        new_t = np.r_[True, tt[1:] != tt[:-1]]
        row = np.cumsum(new_t) - 1
        n = int(row[-1]) + 1
        table = np.full((n, self.C), -1, np.int64)
        table[row, cam] = d
        key = np.full((n, self.C), -1, np.int64)
        ck = _content_key(self.st.det, d)
        key[row, cam] = np.where(bad != 0, -(ck + 2), ck)  # a bad_pose detection keeps its slot, gives no rays
        return tt[new_t].astype(np.int32), table, key

    def _members(self, tracklets, t0=None, t1=None):
        """(t (n,), table (n, C) det ids) of a group's member detections in [t0, t1] (see _table)."""
        _, d, tt, bad, _ = self._read(tracklets)
        t, table, _ = self._table(d, tt, bad, t0, t1)
        return t, table

    def _rays(self):
        """The ray cache: the grouping's (keyed by detection id) is dropped when the detection table changed since it
        was made; the server's is loaded from disk on first use and checks content keys itself."""
        rc = self.ray_cache
        if rc is None:
            return None
        if rc.persistent:
            if not rc.loaded:
                rc.load()
            return rc  # its entries are checked by content key at every use
        if self.st.det_epoch() != self._ray_epoch:
            self.ray_cache = None
        return self.ray_cache

    def _triangulate(self, key: np.ndarray, table: np.ndarray, joints=None):
        """Triangulate member tables (n, C) of det ids with their memo keys -> xyz (n, 17, 3) metres, views (n,).
        `joints`: only these joints (each joint is triangulated on its own, so they come out exactly as in a full
        triangulation; the others stay NaN)."""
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
        for start in range(0, len(multi), 2000):
            block = multi[start:start + 2000]
            m = len(block)
            native, rays, usable = self._views_of(key, table, block, calibrated, J)
            points, used = self._solve(calibrated, native, rays, usable)
            sub = np.full((m, 17, 3), np.nan, np.float32)
            sub[:, J] = (points.reshape(m, nj, 3) * INCH).astype(np.float32)
            xyz[block] = sub
            views[block] = used.reshape(len(calibrated), m, nj).any(axis=2).sum(axis=0).astype(np.int8)
        self.stats["triangulated" if joints is None else "triangulated_torso"] += int(len(multi))
        return xyz, views

    def _views_of(self, key, table, block, calibrated, J):
        """The triangulator's inputs for member rows `block`, joints J, cameras `calibrated`: native pixels (V, m*nj, 2),
        rays (V, m*nj, 3) and the usable mask (V, m*nj) - a keypoint >= JOINT_PEAK with a ray, of a member that gives
        rays (a bad_pose detection, negative key, gives none). The one gathering of what positions are triangulated
        from; the 3D row's quality (``_quality_rows``) uses it too, so the Person page and the export cannot drift."""
        nj, m = len(J), len(block)
        native = np.zeros((len(calibrated), m * nj, 2))
        rays = np.full((len(calibrated), m * nj, 3), np.nan)
        usable = np.zeros((len(calibrated), m * nj), bool)
        rays_cache = self._rays()
        for v, c in enumerate(calibrated):
            dets = table[block, c]
            present = key[block, c] >= 0
            if not present.any():
                continue
            pts = np.asarray(self.kp[dets[present]], np.float64)[:, J]
            if rays_cache is not None:  # the same values, computed once per detection
                r = rays_cache.get(dets[present])[:, J]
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
        return native, rays, usable

    def _solve(self, calibrated, native, rays, usable):
        """data_engine.geometry.triangulate_views with de2's gates -> (points (k, 3) calibration inches, used (V, k))."""
        from data_engine.geometry import triangulate_views
        points, used, _ = triangulate_views([self.cams[c] for c in calibrated], native, usable,
                                            max_reprojection_px=config.MAX_REPROJECTION_PX,
                                            min_ray_angle_deg=config.MIN_RAY_ANGLE_DEG, rays=rays)
        return points, used

    def _quality_rows(self, key: np.ndarray, table: np.ndarray, progress=None):
        """Per member row and camera, how its detection agrees with the others (de2.quality; config QUALITY_*), from the
        same inputs and gates as the positions (``_views_of``, ``_solve``): ``used`` (n, C) int8 joints of the camera the
        triangulator used, ``conf`` (n, C) int8 its usable joints, ``loo`` (n, C) float32 the leave-one-out distance (the
        joints triangulated without the camera, projected into it: median pixel distance over its usable joints that were
        measured, at least QUALITY_MIN_JOINTS, over its box height; NaN where not measurable: fewer than 2 other cameras
        present, too few joints). ``progress(done)`` after each block of rows."""
        n = len(key)
        used_n = np.zeros((n, self.C), np.int8)
        conf_n = np.zeros((n, self.C), np.int8)
        loo = np.full((n, self.C), np.nan, np.float32)
        calibrated = [c for c in range(self.C) if self.cams[c] is not None]
        if not n or len(calibrated) < 2:
            return used_n, conf_n, loo
        J = np.arange(17)
        cal = np.asarray(calibrated)
        good = key[:, calibrated] >= 0
        multi = np.flatnonzero(good.sum(axis=1) >= 2)
        V = len(calibrated)
        for start in range(0, len(multi), 500):
            block = multi[start:start + 500]
            m = len(block)
            native, rays, usable = self._views_of(key, table, block, calibrated, J)
            _, used = self._solve(calibrated, native, rays, usable)
            u3 = usable.reshape(V, m, 17)
            used_n[block[:, None], cal[None, :]] = used.reshape(V, m, 17).sum(axis=2).T
            conf_n[block[:, None], cal[None, :]] = u3.sum(axis=2).T
            present = good[block]  # (m, V)
            for v, c in enumerate(calibrated):
                rows = np.flatnonzero(present[:, v] & (present.sum(axis=1) >= 3)
                                      & (u3[v].sum(axis=1) >= config.QUALITY_MIN_JOINTS))
                if not len(rows):
                    continue
                sel = (rows[:, None] * 17 + J[None, :]).ravel()
                um = usable[:, sel].copy()
                um[v] = False
                pts, _ = self._solve(calibrated, native[:, sel], rays[:, sel], um)
                ok = np.isfinite(pts).all(axis=1)
                proj = np.full((len(sel), 2), np.nan)
                if ok.any():
                    proj[ok] = self.cams[c].project(pts[ok], verify=False)
                d = np.linalg.norm(proj - native[v, sel], axis=1).reshape(len(rows), 17)
                mask = u3[v][rows] & np.isfinite(d)
                cnt = mask.sum(axis=1)
                med = np.full(len(rows), np.nan)
                some = cnt > 0
                if some.any():
                    med[some] = np.nanmedian(np.where(mask[some], d[some], np.nan), axis=1)
                box = np.asarray(self.boxes[table[block[rows], c]], np.float64)
                h = np.maximum(box[:, 3] - box[:, 1], 1.0)
                loo[block[rows], c] = np.where(cnt >= config.QUALITY_MIN_JOINTS, med / h, np.nan)
            if progress is not None:
                progress(start + m)
        return used_n, conf_n, loo

    # Lock order. State operations hold the State's lock while they run the checks (seen_apart). This Geometry's lock
    # (self._lock) is only ever held around the memo - never while calling into the State and never while
    # triangulating; State reads happen first, without it.
    def _full(self, t, table, key) -> Positions:
        """Positions of member rows from the memo, triangulating (and memoising) what is missing."""
        with self._lock:
            idx = self.memo.lookup(key)
        miss = np.flatnonzero(idx < 0)
        if len(miss):
            xyz_m, views_m = self._triangulate(key[miss], table[miss])  # no lock held
            with self._lock:
                self.memo.add(key[miss], xyz_m, views_m, persist=not self._closed)
                if not self._closed:
                    self.memo.flush()
                idx[miss] = self.memo.lookup(key[miss])
        with self._lock:
            joints, views = self.memo.values(idx)
        joints = self._sane(joints)
        return Positions(t, root_of(joints), joints, views, table)

    def _sane(self, joints: np.ndarray) -> np.ndarray:
        """Joints (n, 17, 3) metres with every joint that is not finite in all coordinates, or lies more than
        POSITION_MAX_OUTSIDE_M outside the room (``room_bounds``: the cameras' footprint, floor to highest camera), set
        to NaN: not measured. Applied wherever positions are assembled from the memo, so whatever a memo row holds
        (memo shards, the import's seed) no such value reaches a position. Measured 2026-12-02: no such joint on golden
        or felix 12-23 (of 1.4 M and 8.2 M measured joints) - a guard, not a filter that changes today's values."""
        room = self._room()
        bad = ~np.isfinite(joints).all(axis=-1)
        if room is not None:
            m = config.POSITION_MAX_OUTSIDE_M
            lo = np.r_[room["low"] * INCH - m, -m]
            hi = np.r_[room["high"] * INCH + m, room["ceiling"] * INCH + m]
            with np.errstate(invalid="ignore"):
                bad |= ((joints < lo) | (joints > hi)).any(axis=-1)
        if not bad.any():
            return joints
        joints = np.array(joints, np.float32, copy=True)
        joints[bad] = np.nan
        return joints

    def _torso(self, t, table, key) -> Positions:
        """Like _full, but where no full triangulation is memoised only the torso joints are triangulated (what the
        root - all seen_apart's 3D test uses - is made of; each joint is triangulated on its own, so the root is
        exactly the full one's); kept in memory only."""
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
                    if self.memo_torso.n + len(new) > config.TORSO_MEMO_ROWS:  # bounded: dropped whole
                        self.memo_torso = _Memo(self.C, None)
                    self.memo_torso.add(key[new], xyz_m, views_m, persist=False)
                    tidx = self.memo_torso.lookup(key[miss])
            with self._lock:
                joints[miss], views[miss] = self.memo_torso.values(tidx)
        joints = self._sane(joints)
        return Positions(t, root_of(joints), joints, views, table)

    def _compute(self, tracklets, t0=None, t1=None) -> Positions:
        """Positions of a group computed now (memo only; no group cache)."""
        _, d, tt, bad, _ = self._read(tracklets)
        t, table, key = self._table(d, tt, bad, t0, t1)
        return Positions.empty(self.C) if not len(t) else self._full(t, table, key)

    def _compute_torso(self, tracklets, t0, t1) -> Positions:
        _, d, tt, bad, _ = self._read(tracklets)
        t, table, key = self._table(d, tt, bad, t0, t1)
        return Positions.empty(self.C) if not len(t) else self._torso(t, table, key)

    # ------------------------------------------------------------------ public API
    def group_positions(self, tracklets, t0=None, t1=None, torso: bool = False) -> Positions:
        """3D positions of a group of tracklets per sync instant at which it has a member detection, cached by the
        group's content (its usable detections and their bad_pose bits; the detection table's epoch). ``torso``: the
        full rows where memoised, else torso-only rows (the roots are exactly the full ones'; grouping, checks)."""
        p, _ = self._group(tracklets, torso)
        return p.window(t0, t1)

    def _group(self, tracklets, torso: bool = False):
        """(positions of the whole group, its content key) - group_positions without the window."""
        _, d, tt, bad, ck = self._read(tracklets)
        if ck is not None:
            ck = ck + (self.cal_key,)  # the cameras are part of what a position is computed from
            p = self._groups.get(ck + ("full",))
            if p is None and torso:
                p = self._groups.get(ck + ("torso",))
            if p is not None:
                return p, ck
        t, table, key = self._table(d, tt, bad)
        if not len(t):
            p = Positions.empty(self.C)
        else:
            p = self._torso(t, table, key) if torso else self._full(t, table, key)
        if ck is not None:
            self._groups.put(ck + (("torso",) if torso else ("full",)), p)
        return p, ck

    def positions(self, identity: int, t0=None, t1=None) -> Positions:
        """3D positions of an identity per sync instant at which it has a member detection (the identity's tracklets
        as the State has them now: group_positions). The group's content key is kept per identity (registry
        ``geometry.identity_key``, an identity cache: valid while the identity is not in State.changed_since, 5a), so an
        unchanged identity's positions are found without reading all its detections again; inside an attempt the group
        is read (identity-stamped caches describe committed states only)."""
        st = self.st
        keys = st.derived.identity_cache("geometry.identity_key", config.IDENTITY_CACHE_KEPT)
        with st.lock:
            committed = not st.in_attempt()
            if committed:
                held = keys.get(int(identity))
                if held is not None and held[-1] == self.cal_key:  # a key another calibration's geometry kept: unused
                    p = self._groups.get(held + ("full",))
                    if p is not None:
                        return p.window(t0, t1)
                epoch = st.epoch()  # before the read: a change after it names the identity (the key is then not used)
            tracklets = st.tracklets_of(identity)
        p, ck = self._group(tracklets)
        if committed and ck is not None:
            keys.put(int(identity), ck, epoch)
        return p.window(t0, t1)

    def person_rows(self, identity: int):
        """What the 3D row of a person is computed from, in one consistent read: (content key, t (n,), member table (n, C)
        det ids, memo keys (n, C), tracklet of each member (n, C), -1 none). The key names the members, their bad_pose
        bits, their tracklets and the cameras. KeyError: no such person."""
        st = self.st
        with st.lock:
            st.identity_summary(identity)  # KeyError when gone
            _, d, tt, bad, ck, tl = self._read(st.tracklets_of(identity), with_tracklets=True)
        t, table, key = self._table(d, tt, bad)
        tl_cell = np.full(table.shape, -1, np.int64)
        if len(d):
            order = np.argsort(d)
            pos = np.searchsorted(d[order], np.clip(table, 0, None))
            tl_cell = np.where(table >= 0, tl[order][np.clip(pos, 0, len(d) - 1)], -1)
        h = hashlib.blake2b(digest_size=16)
        h.update(repr(ck).encode())
        h.update(np.ascontiguousarray(tl_cell).tobytes())
        h.update(self.cal_key)
        return h.digest(), t, table, key, tl_cell

    def quality_known(self, key: np.ndarray) -> int:
        """How many of member rows `key` the quality memo holds (no computation)."""
        self._load_quality()
        with self._lock:
            return int((self.memo_quality.lookup(key) >= 0).sum())

    def quality_rows(self, table: np.ndarray, key: np.ndarray, progress=None):
        """(used, conf, loo) of member rows (``_quality_rows``) from the quality memo, computing and memoising what is
        missing in blocks of ``config.QUALITY_MEMO_BLOCK`` rows - with no lock held while computing (this object's own
        lock only around the memo). Each block is memoised when it is done, and rows another computation memoised
        meanwhile are not computed again: a newer version of the same person reuses them, and a computation stopped
        from ``progress`` (it raises; called after each block is memoised) loses at most the block it was in.
        ``progress(done)``: missing rows resolved so far."""
        self._load_quality()
        with self._lock:
            idx = self.memo_quality.lookup(key)
        miss = np.flatnonzero(idx < 0)
        for start in range(0, len(miss), int(config.QUALITY_MEMO_BLOCK)):
            block = miss[start:start + int(config.QUALITY_MEMO_BLOCK)]
            with self._lock:
                block = block[self.memo_quality.lookup(key[block]) < 0]  # what others memoised meanwhile is reused
            if len(block):
                u, c, l = self._quality_rows(key[block], table[block])
                with self._lock:
                    self.stats["quality_rows"] = self.stats.get("quality_rows", 0) + int(len(block))
                    self.memo_quality.add(key[block], u, c, l, persist=not self._closed)
                    if not self._closed:
                        self.memo_quality.flush()
            done = min(len(miss), start + int(config.QUALITY_MEMO_BLOCK))
            if progress is not None:
                progress(done)
        if len(miss):
            with self._lock:
                idx[miss] = self.memo_quality.lookup(key[miss])
        with self._lock:
            return self.memo_quality.values(idx)

    def _load_quality(self) -> None:
        with self._lock:
            if not self._quality_loaded:
                self._quality_loaded = True
                self.stats["quality_loaded"] = self.memo_quality.load()

    def summary(self, identity: int) -> dict:
        """First / last measured instant and position (median of the first / last 3 measured), measured count."""
        return summary_of(self.positions(identity))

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
    def _span(self, tracklets):
        """(t0, t1) over a group's tracklets (their detections with an instant), or None."""
        lo, hi = [], []
        for x in {int(t) for t in tracklets}:
            try:
                s = self.st.tracklet_summary(x)
            except KeyError:  # gone since the caller listed it
                continue
            if s["t0"] >= 0:
                lo.append(s["t0"])
                hi.append(s["t1"])
        return (min(lo), max(hi)) if lo else None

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
        """None, or {kind, detail} when the measurement (``measure``) finds the two groups to be two people: kind
        'seen_apart' (3D), 'two_poses' (one view) or 'inconsistent' (two views). The one geometric check: every use
        (the State's check, proposals, reconcile, recalibration) reads it through here or ``check``."""
        m = self.measure(tracklets_a, tracklets_b)
        return {"kind": m["kind"], "detail": m["detail"]} if m["verdict"] == "apart" else None

    def measure(self, tracklets_a, tracklets_b) -> dict:
        """Are these two groups of tracklets measurably two people? (docs/REDESIGN.md 6.1; MEASURE_VERSION.)

        At the groups' common instants every instant is measured once, by the best measurement it allows:
        * 3D (both groups triangulated there): the same torso joints on both sides (shoulders, hips: those both
          have), their centre's distance d against its own standard deviation s along the separation (each side's
          triangulation covariance from its cameras' rays, depths and keypoint noise, ``_torso_cov``);
          z = (d - APART_M) / s. With >= APART_MIN_INSTANTS such instants the median z decides: > APART_SIGMAS
          apart, < -APART_SIGMAS together, else unknown.
        * two views (the other common instants: a group not triangulated there): every pair (a detection of one
          group, one of the other, of two different cameras) is a two-view sample (``two_view``: the body joints'
          ray residual in units of their keypoint noise; pairs whose rays are too parallel measure nothing). Per
          camera pair, over >= APART_MIN_SECONDS distinct seconds: median <= APART_TOGETHER_U consistent,
          > APART_TWO_VIEW_U apart, else unknown. Any camera pair consistent: the two-view part concludes nothing
          (its camera pairs disagree among themselves); else any apart: apart. Two views measure only across the
          epipolar plane, so their agreement is consistency, never "one body": it does not overrule another part.
        * one view (``two_poses``): one camera shows a detection of each at >= APART_MIN_INSTANTS instants, not
          double detections, a median hip-centre gap above VIEW_APART_HEIGHTS body heights: apart (the same-time
          rule's measurement, section 14).
        Verdict: 'together' if the 3D part measures together (it measures all three dimensions: the one part that can
        say "one body"); else 'apart' if any part measures apart (kind: the first of seen_apart, two_poses,
        inconsistent); else None. So the parts cannot contradict each other: a pair measured as one body is never two
        people, and two-view camera pairs that disagree among themselves conclude nothing.
        Returns {verdict, kind, detail, parts}."""
        out = {"verdict": None, "kind": None, "detail": None, "parts": {}}
        sa, sb = self._span(tracklets_a), self._span(tracklets_b)
        if sa is None or sb is None:
            return out
        t0, t1 = max(sa[0], sb[0]), min(sa[1], sb[1])
        if t0 > t1:  # never at the same time: nothing to compare (most pairs of a reconcile)
            return out
        # remembered by CONTENT: both groups' usable detections and bad_pose bits (``_read``'s key, with the detection
        # table's epoch), their spans (the window), the cameras and the measurement's version - the same inputs give
        # the same verdict, so a pair tried again (a committer's next round, a re-check) is not measured again
        key = (self._read(tracklets_a)[4], self._read(tracklets_b)[4], sa, sb, self.cal_key, MEASURE_VERSION)
        hit = self._measured.get(key)
        if hit is not None:
            return copy.deepcopy(hit)
        out = self._measure(tracklets_a, tracklets_b, t0, t1, out)
        self._measured.put(key, copy.deepcopy(out))
        return out

    def _measure(self, tracklets_a, tracklets_b, t0: int, t1: int, out: dict) -> dict:
        pa, pb = self._compute_torso(tracklets_a, t0, t1), self._compute_torso(tracklets_b, t0, t1)
        three, used = _three_d(self, pa, pb)
        out["parts"]["three_d"] = three
        if three["verdict"] == "together":  # the best measurement says one body: nothing else is asked
            out["verdict"] = "together"
            return out
        view = self._one_view(pa, pb)
        out["parts"]["view"] = view
        two = _two_views(self, pa, pb, skip_t=used)
        out["parts"]["two_view"] = two
        for kind, part in (("seen_apart", three), ("two_poses", view), ("inconsistent", two)):
            if part["verdict"] == "apart":
                out.update(verdict="apart", kind=kind, detail=part["detail"])
                break
        return out

    def _one_view(self, pa: "Positions", pb: "Positions") -> dict:
        """The one-view part of ``measure`` (two objects in one camera at one instant)."""
        st = self.st
        none = {"verdict": None, "detail": None}
        ia, ib = _join(pa.t, pb.t)
        if not len(ia):
            return none
        da, db = pa.dets[ia], pb.dets[ib]
        r, c = np.nonzero((da >= 0) & (db >= 0))
        if not len(r):
            return none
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
                return {"verdict": "apart",
                        "detail": {"instants": n_inst, "heights": round(med, 3),
                                   "camera": st.cameras[int(cams[np.argmax(counts)])], "t": int(pa.t[ia[r[k]]]),
                                   "example": {"a": [int(x[k])], "b": [int(y[k])]},
                                   "double_detections": int(double.sum())}}
        return none

    def _room(self) -> dict | None:
        r = getattr(self, "_room_cache", None)
        if r is None:
            r = self._room_cache = room_bounds(self.cams) or {}
        return r or None

    def body_rays_of(self, c: int, dets: np.ndarray):
        """(rays (n, 12, 3), ok (n, 12)) of the body joints of detections of camera c (body_rays; the ray cache when
        there is one)."""
        dets = np.asarray(dets, np.int64)
        cache = self._rays()
        if cache is None:
            return body_rays(self.cams[c], np.asarray(self.kp[dets]))
        r = cache.get(dets)[:, BODY]
        ok = np.isfinite(r).all(axis=-1) & (np.asarray(self.kp[dets], np.float32)[:, BODY, 2] >= config.JOINT_PEAK)
        return np.nan_to_num(r), ok

    def inconsistent(self, tracklets_a, tracklets_b) -> dict | None:
        """``seen_apart`` when its kind is 'inconsistent' (the two-view part decided), else None."""
        c = self.seen_apart(tracklets_a, tracklets_b)
        return c if c and c["kind"] == "inconsistent" else None

    def warm(self, identities=None) -> int:
        """Compute (or load) the positions of every identity (or the given ones); returns how many."""
        ids = [r["id"] for r in self.st.identities()] if identities is None else list(identities)
        for i in ids:
            try:
                self.positions(i)
            except KeyError:  # merged away meanwhile
                pass
        self.flush()
        return len(ids)


def summary_of(p: Positions) -> dict:
    """First / last measured instant and position (median of the first / last 3 measured), measured count."""
    m = np.flatnonzero(p.measured)
    if len(m):
        return {"t_first": int(p.t[m[0]]), "t_last": int(p.t[m[-1]]),
                "first": np.median(p.root[m[:3]], axis=0), "last": np.median(p.root[m[-3:]], axis=0),
                "n_measured": int(len(m))}
    return {"t_first": None, "t_last": None, "first": None, "last": None, "n_measured": 0}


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
             height_cvat: np.ndarray, room: dict | None, steep: bool = False):
    """Two-view evidence of pairs of detections of two cameras at one instant (the old engine's pair evidence,
    data_engine.solve.evidence.pair_samples, same gates): rays (P, 12, 3) of the 12 body joints (world, unit), ok
    (P, 12) usable joints, height_cvat (P,) the smaller box height in 1280-scale pixels. Returns (u (P,) float32: the
    median two-view residual of the common joints in accept units, max(TWO_VIEW_ACCEPT_PX, TWO_VIEW_ACCEPT_REL x
    height), clipped at TWO_VIEW_U_CLIP; enough (P,) bool: >= TWO_VIEW_MIN_JOINTS common joints - only those are
    samples; plausible (P,) bool: in front of both cameras, ray angle >= MIN_RAY_ANGLE_DEG, torso not below
    TWO_VIEW_FLOOR_IN, body centre inside the room). ``steep``: also return (P,) bool, ray angle >=
    MIN_RAY_ANGLE_DEG (rays nearer parallel measure no position: the measurement's "unmeasured", not a contradiction)."""
    common = ok_a & ok_b
    enough = common.sum(axis=1) >= config.TWO_VIEW_MIN_JOINTS
    p = len(common)
    u = np.full(p, config.TWO_VIEW_U_CLIP, np.float32)
    plausible = np.zeros(p, bool)
    angled = np.zeros(p, bool)
    if not enough.any():
        return (u, enough, plausible, angled) if steep else (u, enough, plausible)
    k = np.flatnonzero(enough)
    c = common[k]
    mid, residual, angle, front = _pair_rays(np.asarray(cam_a.center, np.float32), np.nan_to_num(rays_a[k]),
                                             cam_a.focal, np.asarray(cam_b.center, np.float32),
                                             np.nan_to_num(rays_b[k]), cam_b.focal)
    cost = _masked_median(residual, c)
    gate = np.maximum(config.TWO_VIEW_ACCEPT_PX, config.TWO_VIEW_ACCEPT_REL * np.asarray(height_cvat)[k])
    u[k] = np.minimum(cost / gate, config.TWO_VIEW_U_CLIP).astype(np.float32)
    ok = _masked_median(angle, c) >= config.MIN_RAY_ANGLE_DEG
    angled[k] = ok
    ok = ok & (np.where(c, front, True).mean(axis=1) >= config.TWO_VIEW_FRONT_SHARE)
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
    return (u, enough, plausible, angled) if steep else (u, enough, plausible)


class RayCache:
    """World rays of the 17 joints of every detection (float32, the values ``Cam.rays`` gives: each point is undistorted
    on its own), computed once per detection on first use. kp: (N, 17, 3) native pixels; cam_of_det: (N,).

    With a `directory` (the web server's Geometry: ``cache/positions``, emptied with the triangulation memo when the
    calibration changes) the rays are also kept on disk, in shards like the memo's (``rays_*.npz``: content keys and
    rays, written whole and renamed), and every detection's entry is stamped with its CONTENT key (detstore.content_key:
    id, generation, store, idx, frame - what its keypoints are read from). An entry is used only while that key is the
    detection's current one (checked at every read: ``get``, ``ensure``), so a stored ray is exactly the value
    computing it again gives. A shard also records the cameras' digest (``cams_key``) and each ray's detection id and
    camera; a shard of other cameras, or a ray whose detection is now of another camera, is not taken. A closed cache
    (its Geometry closed: a calibration change) writes nothing more. Without a directory (the grouping run) it is
    memory only and dropped on a detection change."""

    def __init__(self, cams: list, kp, cam_of_det: np.ndarray, directory: Path | None = None, content_key=None,
                 cam_of=None, stamp: bytes | None = None):
        # the cameras the rays are computed with (cams_key; given by tests whose cameras are stand-ins)
        self.stamp = np.frombuffer(stamp if stamp is not None else cams_key(cams), np.uint8).copy()
        self.closed = False
        self.cams, self.kp = list(cams), kp
        self.cam = np.asarray(cam_of_det, np.int64)
        n = len(self.cam)
        self.rays = np.zeros((n, 17, 3), np.float32)
        self.done = np.zeros(n, bool)
        self.dir = Path(directory) if directory is not None else None
        self._ckey = content_key  # dets -> int64 content keys (with a directory)
        self._cam_of = cam_of  # n -> camera index of detections 0..n-1 (with a directory: after a detection change)
        self.key = np.full(n, -1, np.int64) if self.dir is not None else None
        self.pending: list = []
        self.loaded = self.dir is None
        self.stats = {"loaded": 0, "computed": 0}
        self._lock = threading.Lock()

    @property
    def persistent(self) -> bool:
        return self.dir is not None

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
        got = miss[self.done[miss]]
        self.stats["computed"] += int(len(got))
        if self.dir is not None and len(got):
            self.key[got] = np.asarray(self._ckey(got), np.int64)
            self.pending.append((got,))
            self._flush(force=False)

    def get(self, dets) -> np.ndarray:
        """The rays of these detections (computed now where not known or no longer their detection's)."""
        dets = np.asarray(dets, np.int64)
        with self._lock:
            self._ensure(dets, threads=1)
            return self.rays[dets]

    def ensure(self, dets, threads: int = 8) -> None:
        """Make the rays of these detections known (many at once: the grouping's evidence); read them with
        ``rays_of``."""
        with self._lock:
            self._ensure(np.unique(np.asarray(dets, np.int64)), threads)

    def rays_of(self, dets) -> np.ndarray:
        """A copy of the rays of detections ``ensure`` made known."""
        with self._lock:
            return self.rays[np.asarray(dets, np.int64)]

    def _ensure(self, dets: np.ndarray, threads: int) -> None:
        if self.dir is not None and len(dets):  # every entry checked against its detection's content key now
            # (inside an attempt too: a detection change being tried is seen before any epoch moves)
            if int(dets.max()) >= len(self.done):
                self._grow(int(dets.max()) + 1)
            k = np.asarray(self._ckey(dets), np.int64)
            bad = dets[self.done[dets] & (self.key[dets] != k)]
            self.done[bad] = False
        if len(dets) and not self.done[dets].all():
            self.fill(dets, threads=threads)

    def _grow(self, n: int) -> None:
        old = len(self.done)
        if n <= old:
            return
        n = max(n, old + old // 8)
        self.rays = np.concatenate([self.rays, np.zeros((n - old, 17, 3), np.float32)])
        self.done = np.concatenate([self.done, np.zeros(n - old, bool)])
        self.key = np.concatenate([self.key, np.full(n - old, -1, np.int64)])
        cam = np.full(n, -1, np.int64)
        known = np.asarray(self._cam_of(n), np.int64)
        cam[:len(known)] = known
        self.cam = cam

    # ------------------------------------------------------------------ on disk (with a directory)
    def load(self) -> int:
        """Take the rays stored on disk whose detection still has that content key; returns how many."""
        with self._lock:
            if self.loaded:
                return 0
            self.loaded = True
            shards = sorted(self.dir.glob("rays_*.npz"))
            keys_all, dets_all, cams_all, rays_all = [], [], [], []
            for p in shards:
                try:
                    with np.load(p) as z:
                        if not np.array_equal(z["stamp"], self.stamp):  # rays of other cameras
                            continue
                        keys_all.append(z["keys"].astype(np.int64))
                        dets_all.append(z["dets"].astype(np.int64))
                        cams_all.append(z["cams"].astype(np.int64))
                        rays_all.append(z["rays"].astype(np.float32))
                except Exception:  # a torn shard, or one of an earlier layout: recomputable data, removed
                    log.warning("unreadable ray shard %s (removed)", p)
                    if not self.closed:
                        p.unlink(missing_ok=True)
            if not keys_all:
                return 0
            keys, det = np.concatenate(keys_all), np.concatenate(dets_all)
            cams, rays = np.concatenate(cams_all), np.concatenate(rays_all)
            inside = np.flatnonzero((det >= 0) & (det < len(self.cam)))
            inside = inside[self.cam[det[inside]] == cams[inside]]
            good = inside[np.asarray(self._ckey(det[inside]), np.int64) == keys[inside]]
            d = det[good]
            self.rays[d], self.done[d], self.key[d] = rays[good], True, keys[good]
            u = np.unique(d)
            self.stats["loaded"] = int(len(u))
            if len(shards) > RAY_MAX_SHARDS and len(u) and not self.closed:
                stem = self._stem()
                try:
                    self._write(u, self.rays[u], stem)
                    for p in shards:
                        p.unlink(missing_ok=True)
                except OSError:
                    log.warning("could not compact ray shards in %s", self.dir)
            return int(len(u))

    def _write(self, dets, rays, stem) -> None:
        """A shard of these detections' rays (with their content keys, cameras and the cameras' digest)."""
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / f"{stem}.tmp.npz"
        np.savez(tmp, dets=dets, keys=self.key[dets], cams=self.cam[dets], rays=rays, stamp=self.stamp)
        os.replace(tmp, self.dir / f"{stem}.npz")

    def _flush(self, force: bool) -> None:
        if not self.pending or self.dir is None:
            return
        if self.closed:  # a calibration change since: nothing of the old cameras is left where the next cache reads
            self.pending = []
            return
        if not force and sum(len(p[0]) for p in self.pending) < RAY_FLUSH_ROWS:
            return
        dets = np.unique(np.concatenate([p[0] for p in self.pending]))
        self.pending = []
        dets = dets[self.done[dets]]
        try:
            self._write(dets, self.rays[dets], self._stem())
        except OSError:  # recomputable data: a later process computes them again
            log.warning("could not write a ray shard in %s", self.dir)

    def close(self) -> None:
        """Write what is pending, then nothing more (the owner Geometry is closed)."""
        with self._lock:
            self._flush(force=True)
            self.closed = True

    def flush(self) -> None:
        with self._lock:
            self._flush(force=True)

    @staticmethod
    def _stem() -> str:
        return f"rays_{os.getpid()}_{threading.get_ident()}_{int.from_bytes(os.urandom(6), 'little')}"


def body_rays(cam, kp: np.ndarray):
    """(rays (n, 12, 3) float32 world unit rays of the body joints, ok (n, 12) bool: peak >= JOINT_PEAK and a valid
    ray) of keypoints (n, 17, 3) native pixels."""
    pts = np.asarray(kp, np.float64)[:, BODY]
    if not len(pts):
        return np.zeros((0, len(BODY), 3), np.float32), np.zeros((0, len(BODY)), bool)
    r = cam.rays(pts[:, :, :2])
    ok = np.isfinite(r).all(axis=-1) & (pts[:, :, 2] >= config.JOINT_PEAK)
    return np.nan_to_num(r).astype(np.float32), ok


TORSO = np.array(SHOULDERS + HIPS)  # the joints of the 3D comparison (the torso-only rows triangulate exactly these)
_TORSO_IN_BODY = np.searchsorted(BODY, TORSO)


def keypoint_sigma_px(height_cvat) -> np.ndarray:
    """The keypoint noise of a detection, 1280-scale px: max(TWO_VIEW_ACCEPT_PX, TWO_VIEW_ACCEPT_REL x box height) -
    the unit the two-view residual is measured in (``two_view``), so both parts of ``measure`` use one noise model."""
    return np.maximum(config.TWO_VIEW_ACCEPT_PX, config.TWO_VIEW_ACCEPT_REL * np.asarray(height_cvat, np.float64))


def _torso_cov(g: "Geometry", p: "Positions", rows: np.ndarray) -> np.ndarray:
    """(n, 4, 3, 3) covariance (m^2) of the triangulated torso joints (TORSO order) of positions p at rows; NaN where
    the joint is not measured or its rays do not fix a point. Each camera with a member detection whose keypoint is
    confident (>= JOINT_PEAK) and in front contributes the information (I - r r^T) / (sigma z / f)^2 of its ray r:
    z the distance from the camera to the triangulated point, f the focal length (1280-scale px), sigma the larger
    of the detection's keypoint noise (``keypoint_sigma_px``) and the ray's own observed residual (its distance from
    the triangulated point, in px): a camera is trusted no more than it fits."""
    n = len(rows)
    X = p.joints[rows][:, TORSO].astype(np.float64)  # (n, 4, 3) metres
    fin = np.isfinite(X).all(axis=-1)  # every coordinate (a triangulated joint is all or nothing; checked anyway)
    X = np.where(fin[..., None], X, 0.0)
    info = np.zeros((n, len(TORSO), 3, 3))
    eye = np.eye(3)
    for c in range(g.C):
        cam = g.cams[c]
        if cam is None:
            continue
        dets = p.dets[rows, c]
        k = np.flatnonzero(dets >= 0)
        if not len(k):
            continue
        rays, ok = g.body_rays_of(c, dets[k])
        rays, ok = rays[:, _TORSO_IN_BODY].astype(np.float64), ok[:, _TORSO_IN_BODY] & fin[k]
        box = np.asarray(g.boxes[dets[k]], np.float64)
        sigma = keypoint_sigma_px((box[:, 3] - box[:, 1]) * cam.to_cvat)[:, None]
        v = X[k] - np.asarray(cam.center, np.float64) * INCH
        z = np.maximum(np.linalg.norm(v, axis=-1), 1e-6)
        along = np.einsum("mjk,mjk->mj", v, rays)
        residual = np.linalg.norm(v - along[..., None] * rays, axis=-1) / z * cam.focal
        sigma = np.maximum(sigma, residual)
        w = np.where(ok & (along > 0), (cam.focal / (sigma * z)) ** 2, 0.0)
        u = v / z[..., None]
        info[k] += w[..., None, None] * (eye - u[..., :, None] * u[..., None, :])
    cov = np.full(info.shape, np.nan)
    good = fin & (np.linalg.eigvalsh(info)[..., 0] > 1e-6)  # the rays fix a point (not one ray, not parallel ones)
    if good.any():
        cov[good] = np.linalg.inv(info[good])
    return cov


def _three_d(g: "Geometry", pa: "Positions", pb: "Positions"):
    """The 3D part of ``Geometry.measure``: ({verdict, detail, n, z_median}, instants it measured (int array))."""
    part = {"verdict": None, "detail": None, "n": 0}
    ia, ib = _join(pa.t, pb.t)
    if not len(ia):
        return part, np.zeros(0, np.int64)
    Xa = pa.joints[ia][:, TORSO].astype(np.float64)
    Xb = pb.joints[ib][:, TORSO].astype(np.float64)
    common = np.isfinite(Xa).all(axis=-1) & np.isfinite(Xb).all(axis=-1)
    keep = np.flatnonzero(common.sum(axis=1) >= config.APART_MIN_JOINTS)
    if not len(keep):
        return part, np.zeros(0, np.int64)
    ia, ib, Xa, Xb, common = ia[keep], ib[keep], Xa[keep], Xb[keep], common[keep]
    ca, cb = _torso_cov(g, pa, ia), _torso_cov(g, pb, ib)
    w = common.astype(np.float64)
    cnt = w.sum(axis=1)
    delta = (np.where(common[..., None], Xa - Xb, 0.0) * w[..., None]).sum(axis=1) / cnt[:, None]  # same joints
    # the centre's covariance: the mean of its joints' (errors of one detection's joints are not independent, so
    # not divided by their number) - per side, summed (the two sides are independent measurements)
    cov = ((np.where(np.isfinite(ca), ca, 0.0) + np.where(np.isfinite(cb), cb, 0.0)) * w[..., None, None]).sum(axis=1) \
        / cnt[:, None, None]
    defined = (np.isfinite(ca) & np.isfinite(cb)).all(axis=(-1, -2)) | ~common
    defined = defined.all(axis=1)
    d = np.linalg.norm(delta, axis=1)
    u = delta / np.maximum(d, 1e-9)[:, None]
    s = np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", u, cov, u), 1e-12))
    ok = defined & np.isfinite(s)
    ia, ib, d, s = ia[ok], ib[ok], d[ok], s[ok]
    t = pa.t[ia]
    part["n"] = n = int(len(np.unique(t)))
    if n < config.APART_MIN_INSTANTS:
        return part, np.zeros(0, np.int64)
    z = (d - config.APART_M) / s
    zmed = float(np.median(z))
    part["z_median"] = round(zmed, 2)
    k = int(np.argmin(np.abs(z - zmed)))
    detail = {"instants": n, "distance_m": round(float(np.median(d)), 3), "sigma_m": round(float(np.median(s)), 3),
              "z": round(zmed, 2), "instants_apart": int(len(np.unique(t[z > config.APART_SIGMAS]))),
              "t": int(t[k]), "example": {"a": [int(x) for x in pa.dets[ia[k]] if x >= 0],
                                          "b": [int(x) for x in pb.dets[ib[k]] if x >= 0]}}
    part["detail"] = detail
    if zmed > config.APART_SIGMAS:
        part["verdict"] = "apart"
    elif zmed < -config.APART_SIGMAS:
        part["verdict"] = "together"
    return part, np.unique(t).astype(np.int64)


def _two_views(g: "Geometry", pa: "Positions", pb: "Positions", skip_t=()) -> dict:
    """The two-view part of ``Geometry.measure`` over the common instants not in `skip_t` (those the 3D part measured):
    per camera pair (unordered) its samples' median residual (``two_view`` units; an implausible sample counts as
    TWO_VIEW_U_CLIP, a sample whose rays are too parallel is no sample) over its distinct seconds."""
    part = {"verdict": None, "detail": None, "pairs": {}}
    ia, ib = _join(pa.t, pb.t)
    if len(skip_t):
        free = ~np.isin(pa.t[ia], np.asarray(skip_t))
        ia, ib = ia[free], ib[free]
    if not len(ia):
        return part
    if len(ia) > config.CONSISTENT_MAX_INSTANTS:  # evenly spread instants (deterministic)
        keep = np.unique(np.linspace(0, len(ia) - 1, config.CONSISTENT_MAX_INSTANTS).round().astype(np.int64))
        ia, ib = ia[keep], ib[keep]
    da, db, tt = pa.dets[ia], pb.dets[ib], pa.t[ia]
    C = da.shape[1]
    room = g._room()
    per: dict = {}
    for ca in range(C):
        xa = da[:, ca]
        if g.cams[ca] is None or not (xa >= 0).any():
            continue
        for cb in range(C):
            if cb == ca or g.cams[cb] is None:
                continue
            sel = (xa >= 0) & (db[:, cb] >= 0)
            if not sel.any():
                continue
            xs, ys = xa[sel], db[sel, cb]
            ra, oka = g.body_rays_of(ca, xs)
            rb, okb = g.body_rays_of(cb, ys)
            ba, bb = np.asarray(g.boxes[xs], np.float64), np.asarray(g.boxes[ys], np.float64)
            h = np.minimum((ba[:, 3] - ba[:, 1]) * g.cams[ca].to_cvat, (bb[:, 3] - bb[:, 1]) * g.cams[cb].to_cvat)
            u, enough, plausible, angled = two_view(g.cams[ca], g.cams[cb], ra, rb, oka, okb, h, room, steep=True)
            s = enough & angled
            if not s.any():
                continue
            e = per.setdefault((min(ca, cb), max(ca, cb)), {"u": [], "t": [], "a": [], "b": []})
            e["u"].append(np.where(plausible, u, config.TWO_VIEW_U_CLIP)[s])
            e["t"].append(tt[sel][s])
            e["a"].append(xs[s])
            e["b"].append(ys[s])
    bucket = max(1, int(round(config.APART_BUCKET_S * config.SYNC_HZ)))
    together, apart = [], []
    for (ca, cb), e in sorted(per.items()):
        u, t = np.concatenate(e["u"]), np.concatenate(e["t"])
        seconds = int(len(np.unique(t // bucket)))
        med = float(np.median(u))
        name = f"{g.st.cameras[ca]}|{g.st.cameras[cb]}"
        verdict = None
        if seconds >= config.APART_MIN_SECONDS:
            verdict = "consistent" if med <= config.APART_TOGETHER_U else \
                "apart" if med > config.APART_TWO_VIEW_U else None
        part["pairs"][name] = {"samples": int(len(u)), "seconds": seconds, "median_u": round(med, 2),
                               "verdict": verdict}
        if verdict == "consistent":
            together.append(name)
        elif verdict == "apart":
            k = int(np.argmax(u))
            apart.append((seconds, name, int(len(u)), med, int(t[k]), int(np.concatenate(e["a"])[k]),
                          int(np.concatenate(e["b"])[k])))
    if together:  # the camera pairs disagree among themselves: no conclusion (a pair's calibration, not two people)
        part["verdict"] = "consistent"
        part["consistent_pairs"] = together
    elif apart:
        seconds, name, n, med, t, xa, xb = max(apart)
        part["verdict"] = "apart"
        part["detail"] = {"samples": n, "seconds": seconds, "median_u": round(med, 2), "cameras": name,
                          "camera_pairs_apart": len(apart), "t": t, "example": {"a": [xa], "b": [xb]}}
    return part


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
# The quality memo (Geometry.memo_quality, de2.quality): its rows' values and their computation's version. Shards of
# another version are removed when the memo folder is opened (memo_folder), so a change here recomputes the 3D rows
# once per recording and never touches the positions memo.
QUALITY_MEMO_FORMAT = 1
QUALITY_MEMO_PREFIX = f"quality{QUALITY_MEMO_FORMAT}"


def quality_fields(n_cams: int) -> tuple:
    """The quality memo's values per member row: joints used, joints usable, leave-one-out distance, per camera."""
    return ("used", (n_cams,), np.int8), ("conf", (n_cams,), np.int8), ("loo", (n_cams,), np.float32)
# The version of ``Geometry.measure`` (2: like-for-like torso joints judged against their own triangulation
# uncertainty, two views per camera pair over distinct seconds, parts that measure together veto; 1: root distance >
# APART_M, pooled two-view share). Any value derived from the measurement and kept beyond one call carries it.
MEASURE_VERSION = 2


def cams_key(cams: list) -> bytes:
    """A digest of the cameras' geometry (intrinsics, lens, pose, canvas, native width; None for an uncalibrated
    camera): what a triangulated position depends on besides the detections."""
    h = hashlib.blake2b(digest_size=12)
    for c in cams:
        if c is None:
            h.update(b"none;")
            continue
        for a in (c.K, c.D, c.rvec, c.tvec, c.padding):
            h.update(np.ascontiguousarray(np.asarray(a, np.float64)).tobytes())
        h.update(np.array([c.scale, c.native_width], np.float64).tobytes())
    return h.digest()


def cameras_of(state: State, src: dict) -> list:
    """The cameras of `state` (in its camera order; None: no calibration id) from source.json's calibration file."""
    from data_engine.dataset import Dataset
    from data_engine.geometry import load_calibration
    dataset = Dataset.load(Path(src["dataset_json"]["path"]))
    names = state.cameras
    widths = {dataset.cameras[c].calibration_id: float(dataset.cameras[c].width) for c in names
              if dataset.cameras[c].calibration_id is not None}
    calib = load_calibration(calibration_path(src, state.ws.root.parent), widths)
    return [calib.get(dataset.cameras[c].calibration_id) for c in names]


def calibration_path(src: dict, data_root=None) -> Path:
    """The recording's calibration as a verified local file: the data_management version source.json names (its
    cached copy, re-resolved through de2.dm_adapter when missing), or a de2 candidate / legacy file - its bytes must be
    the recorded sha256 (StoreError ``dm.hash_mismatch`` otherwise)."""
    from . import dm_adapter
    return dm_adapter.calibration_file(src["calibration"], data_root=data_root)


def memo_identity(src: dict) -> dict | None:
    """What the memo is keyed by: source.json's calibration descriptor - except right after the data_management
    migration (de2.dm_migrate), where the descriptor names the version of the SAME file the memo was computed with
    (``file_sha256`` = the earlier descriptor's sha256: the same bytes, or the same calibration plus the old engine's
    note): then the earlier descriptor, so a migration does not throw away positions computed with that calibration."""
    cal = src.get("calibration") or None
    before = (src.get("calibration_file_before_dm") or {}).get("calibration")
    if cal and before and cal.get("version") and cal.get("file_sha256") and cal["file_sha256"] == before.get("sha256"):
        return before
    return cal


def memo_folder(ws, src: dict) -> Path:
    """The workspace's memo folder (``cache/positions``), emptied when its fingerprint (source.json's calibration
    descriptor, the gates, the key format) is not the current one. Memo rows are keyed by detections' content keys
    (det id, generation, store, idx, frame): they stay valid across detection changes; only the calibration, the gates
    or the key format invalidate them."""
    cache = Path(ws.cache) / "positions"
    cache.mkdir(parents=True, exist_ok=True)
    fingerprint = {"calibration": memo_identity(src), "key": MEMO_KEY_FORMAT,
                   "gates": [config.JOINT_PEAK, config.MIN_RAY_ANGLE_DEG, config.MAX_REPROJECTION_PX]}
    meta = cache / "memo.json"
    if not meta.is_file() or json.loads(meta.read_text(encoding="utf-8")) != fingerprint:
        for p in [*cache.glob("memo_*.npz"), *cache.glob("rays_*.npz"), *cache.glob("quality*_*.npz")]:
            p.unlink()  # all made with the old calibration
        for name in ("keypoints.npy", "boxes.npy", "detections.json"):  # caches of the earlier layout
            try:
                (cache / name).unlink()
            except OSError:
                pass
        tmp = meta.with_name("memo.json.tmp")  # replaced, never written in place (a copy may hold a link to it)
        tmp.write_text(json.dumps(fingerprint), encoding="utf-8")
        os.replace(tmp, meta)
    for p in cache.glob("quality*_*.npz"):  # the 3D rows' memo of another version
        if not p.name.startswith(QUALITY_MEMO_PREFIX + "_"):
            p.unlink(missing_ok=True)
    return cache


def seed_path(ws, src: dict) -> Path | None:
    """The old round's triangulation (tracks3d) that seeds the memo, or None. It was computed with the calibration the
    recording was imported with: once the calibration was changed (``source.json["calibration_imported"]`` names the
    import's and differs from the one in use, de2.recalibrate) its rows are another computation and are not used."""
    imported = src.get("calibration_imported")
    if imported and (imported.get("sha256") != (src.get("calibration") or {}).get("sha256")):
        return None
    for p in (Path(ws.imported) / "tracks3d.npz", Path(ws.imported) / "tracks3d.gen0.npz"):
        if p.is_file():
            return p
    for key in ("tracks3d", "tracks3d_gen0"):
        if src.get(key) and Path(src[key]["path"]).is_file():
            return Path(src[key]["path"])
    return None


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






def check(state: State, tracklets_a, tracklets_b) -> dict | None:
    """The State check (docs/REDESIGN.md sections 5, 6.1): ``Geometry.seen_apart`` (the measurement's verdict, kind
    seen_apart / two_poses / inconsistent); nothing when geometry is missing."""
    g = Geometry.maybe(state)
    if g is None:
        return None
    # both tests look only at the two groups' COMMON instants: a tracklet of one group that does not overlap the
    # other group's span adds nothing to them - left out, the result is the same and a small group checked against a
    # very large person reads only the person's tracklets of that time (docs/REDESIGN.md 12.11)
    sa, sb = g._span(tracklets_a), g._span(tracklets_b)
    if sa is None or sb is None or max(sa[0], sb[0]) > min(sa[1], sb[1]):
        return None
    tracklets_a, tracklets_b = _overlapping_part(g, tracklets_a, sb), _overlapping_part(g, tracklets_b, sa)
    return g.seen_apart(tracklets_a, tracklets_b)


def _overlapping_part(g: "Geometry", tracklets, span) -> list:
    """The tracklets whose own span meets `span` (t0, t1)."""
    out = []
    for x in tracklets:
        try:
            s = g.st.tracklet_summary(int(x))
        except KeyError:
            continue
        if s["t0"] >= 0 and s["t0"] <= span[1] and s["t1"] >= span[0]:
            out.append(x)
    return out


check.local_in_time = True  # State may give it only the other group's tracklets that overlap this group's time


def _enough_vectors(state: State, tracklets) -> bool:
    """False when ``looks_different`` is None whatever the other group (this group has no mean, or fewer than
    DECIDE_CHECK_MIN_VECTORS vectors: its own first test): State's batch then need not read the other group, a
    10,000-tracklet person (docs/REDESIGN.md 12.11). Kept beside the registration, not in grouping/decide.py, whose
    code is the group stage's fingerprint."""
    from . import config
    from .grouping.decide import looks_of
    lk = looks_of(state)
    if lk is None:
        return False
    m, n = lk.group("recording", tracklets)
    return m is not None and n >= config.DECIDE_CHECK_MIN_VECTORS


def register() -> None:
    # the same-time rule first: one camera, two poses at once, per tracklet pair (REDESIGN 14) - the same view test as
    # the groups' one below, finer: when it fires its warning names the tracklets (and a join can take them out first,
    # 14.5); the groups' measurement (3D, and the view test over whole groups) answers when no tracklet pair does
    from . import sametime
    State.register_check(sametime.check)
    State.register_check(check)
    sametime.register()
    from .grouping.decide import looks_different  # appearance: a warning to a person's join, never a machine refusal
    looks_different.quiet_unless = _enough_vectors
    State.register_warning(looks_different)


register()

"""What each camera can see, and when it sees a person (docs/REDESIGN.md 12.5.2): the Person page's camera rows and its
floor view (``GET edit/sight?identity=``, ``person``).

**A camera's view of the floor** (``Model``) is measured from the recording's own detections, independent of who
anybody is: the floor point under each detection's ankles (the ankles' mean pixel cast as a ray onto the floor, z = 0),
for detections whose two ankle peaks are confident, inside the cameras' footprint (``room_bounds``: mirror images
beyond a wall fall outside it). Per bearing bin from the camera, the far range is a high quantile of those points'
distances: a wall that stops the camera's view beyond some distance within some angle is where its floor points stop.
A person beyond it is outside the camera's view, like a person outside its frame. Other people and things that move
hide a person only now and then, so they do not move the quantile: a person they hide is "in view, not seen". The
same points, of every camera, make the map of the floor the page draws. Thresholds and their measurement:
``config.SIGHT_*``.

**A person's rows** (``person``): at every instant the person has a member detection, per camera:
* ``seen`` (1): the person has a member detection of that camera then;
* ``out`` (2): not seen, and measured in 3D outside the camera's view (outside its frame, behind it, or beyond its
  far range at that bearing);
* ``missed`` (3): not seen, measured inside its view;
* ``unknown`` (0): not seen, and no 3D position then (one camera only, or not triangulated): nothing is assumed.
Instants without any member detection are not in the rows (the gaps of the track row). Nothing is interpolated: the
floor view draws a position only where one was measured (the page may show the nearest measured one within
``SIGHT_NEAREST_S``, marked as such).

**Copies and how they stay exact** (docs/REDESIGN.md 5a). The model is content-keyed (registry ``sight.model``): the
cameras' digest (``Geometry.cal_key``), the digest of the detection table columns it reads (which detections exist,
their camera, post-filter bit and what their keypoints are read from: generation, store, frame, index), the dataset
description's hash (frame sizes), the thresholds and ``VERSION``. A detection change, a calibration change or a restart
gives a different key or an empty registry, so a model is never used for other inputs; nothing is kept on disk (it is
computed in about 2 s: not worth a disk copy). The digest is remembered per ``State.det_epoch()``, which moves with
every change of the detection table. A person's rows are computed per request from ``Geometry.positions`` (content-
keyed there) and the model: no copy of them is kept, so after an answer or an undo the page's next read is exact.

**Waiting.** The model is computed without the State's lock, from the committed detection table, once per key (other
requests for it wait on this object's own lock, never on the State's); the page asks after it has drawn and says what it
is waiting for.
"""
from __future__ import annotations

import base64
import hashlib
import threading

import numpy as np

from . import config
from .state import State

VERSION = 1
SEEN, OUT, MISSED, UNKNOWN = 1, 2, 3, 0
ANKLES = (15, 16)


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def _thresholds() -> tuple:
    return (config.SIGHT_SAMPLE_PER_CAMERA, config.SIGHT_BIN_DEG, config.SIGHT_BIN_MIN_POINTS,
            config.SIGHT_RANGE_QUANTILE, config.SIGHT_RANGE_MARGIN_M, config.SIGHT_HEAD_M, config.SIGHT_FLOOR_CELL_M,
            config.SIGHT_FLOOR_MIN_POINTS, config.JOINT_PEAK, config.TWO_VIEW_ROOM_MARGIN_IN)


class Model:
    """The cameras' views of the floor (metres, world x/y). ``centre[c]`` (2,), ``far[c]`` (bins,) far range per bearing
    bin (0: nothing seen there), ``size[c]`` (width, height) native pixels; ``floor`` the counts of floor points per
    cell over ``origin`` with ``cell``."""

    def __init__(self, key, cams, names, sizes, centre, axis, far, floor, origin, cell):
        self.key, self.cams, self.names, self.size = key, cams, names, sizes
        self.centre, self.axis, self.far = centre, axis, far
        self.floor, self.origin, self.cell = floor, origin, cell
        self.bin = config.SIGHT_BIN_DEG

    def bins_of(self, c: int, xy: np.ndarray):
        """(bearing bin, distance) of floor points xy (n, 2) metres from camera c."""
        d = xy - self.centre[c]
        r = np.hypot(d[:, 0], d[:, 1])
        b = ((np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360.0) // self.bin).astype(np.int64) % len(self.far[c])
        return b, r

    def within_range(self, c: int, xy: np.ndarray) -> np.ndarray:
        """(n,) bool: no wall of camera c's view between it and these floor points."""
        b, r = self.bins_of(c, xy)
        far = self.far[c][b]
        return (far > 0) & (r <= far + config.SIGHT_RANGE_MARGIN_M)

    def in_frame(self, c: int, root: np.ndarray) -> np.ndarray:
        """(n,) bool: the body at these roots (n, 3) metres projects into camera c's frame - its hip centre, the floor
        under it, or a point SIGHT_HEAD_M above the hips."""
        from .geometry3d import INCH
        cam = self.cams[c]
        w, h = self.size[c]
        out = np.zeros(len(root), bool)
        if cam is None or not len(root) or not w:
            return out
        floor = root.copy()
        floor[:, 2] = 0.0
        head = root.copy()
        head[:, 2] += config.SIGHT_HEAD_M
        for pts in (root, floor, head):
            todo = ~out
            if not todo.any():
                break
            px = cam.project(pts[todo] / INCH)
            ok = np.isfinite(px).all(axis=1)
            ok[ok] = (px[ok, 0] >= 0) & (px[ok, 0] < w) & (px[ok, 1] >= 0) & (px[ok, 1] < h)
            out[np.flatnonzero(todo)[ok]] = True
        return out

    def region(self, c: int) -> list:
        """Camera c's view of the floor as a polygon [[x, y], ...] (metres): the camera, then the far range bearing by
        bearing across the bins it sees (starting after its widest blind arc)."""
        far = self.far[c]
        if self.cams[c] is None or not (far > 0).any():
            return []
        n = len(far)
        seen = far > 0
        # start just after the longest run of blind bins (the view is one arc; blind bins inside it go to the camera)
        best, best_end, run = -1, 0, 0
        for i in range(2 * n):
            if not seen[i % n]:
                run += 1
                if run > best:
                    best, best_end = run, i % n
            else:
                run = 0
        start = (best_end + 1) % n
        order = [(start + i) % n for i in range(n)]
        last = max(i for i, k in enumerate(order) if seen[k])
        first = min(i for i, k in enumerate(order) if seen[k])
        cx, cy = self.centre[c]
        pts = [[round(float(cx), 2), round(float(cy), 2)]]
        for k in order[first:last + 1]:
            r = float(far[k] + config.SIGHT_RANGE_MARGIN_M) if far[k] > 0 else 0.0
            for a in (k * self.bin, (k + 1) * self.bin):
                rad = np.radians(a)
                pts.append([round(float(cx + r * np.cos(rad)), 2), round(float(cy + r * np.sin(rad)), 2)])
        return pts

    def floor_view(self) -> dict:
        """The map of the floor for the page: cells with at least SIGHT_FLOOR_MIN_POINTS floor points, shaded by count
        (log scale, 1..255; 0 = not floor), row-major from (x0, y0)."""
        f = self.floor
        shade = np.zeros(f.shape, np.uint8)
        on = f >= config.SIGHT_FLOOR_MIN_POINTS
        if on.any():
            lg = np.log1p(f[on].astype(np.float64))
            lo, hi = lg.min(), lg.max()
            shade[on] = np.clip(1 + 254 * (lg - lo) / max(hi - lo, 1e-9), 1, 255).astype(np.uint8)
        return {"x0": round(float(self.origin[0]), 3), "y0": round(float(self.origin[1]), 3), "cell": self.cell,
                "w": int(f.shape[1]), "h": int(f.shape[0]), "shade": _b64(shade)}


class Sight:
    """The per-State holder (registry object ``sight``): the detection table's digest per det epoch and the lock under
    which a model is computed once."""

    def __init__(self, st: State):
        self.st = st
        self._lock = threading.Lock()
        self._digest = None  # (det_epoch, digest)
        self.stats = {"computed": 0, "seconds": 0.0}

    @classmethod
    def of(cls, st: State) -> "Sight":
        return st.derived.object("sight", lambda: cls(st))

    def _columns(self):
        """The committed detection table's columns this model reads, and their digest (remembered per det epoch)."""
        st = self.st
        epoch = st.det_epoch()
        det = st.det  # committed copies (no lock: never an attempt in progress)
        cols = {k: np.asarray(det[k]) for k in ("cam", "kept", "gen", "frame", "idx")}
        cols["store"] = np.asarray(det["store"]) if "store" in det else np.zeros(len(cols["cam"]), np.int8)
        held = self._digest
        if held is not None and held[0] == epoch and held[2] == len(cols["cam"]):
            return cols, held[1]
        h = hashlib.blake2b(digest_size=16)
        for k in ("cam", "kept", "gen", "store", "frame", "idx"):
            h.update(k.encode())
            h.update(np.ascontiguousarray(cols[k]).tobytes())
        digest = h.digest()
        if st.det_epoch() == epoch:  # the table did not change while it was read
            self._digest = (epoch, digest, len(cols["cam"]))
        return cols, digest

    def model(self, g) -> Model:
        """The model of geometry g's cameras and the current detection table (computed once per content key)."""
        import time
        cols, digest = self._columns()
        src = self.st.ws.source().get("dataset_json") or {}
        key = (g.cal_key, digest, src.get("sha256"), src.get("path"), _thresholds(), VERSION)
        cache = self.st.derived.content_cache("sight.model", 2)
        m = cache.get(key)
        if m is not None:
            return m
        with self._lock:
            m = cache.get(key)
            if m is None:
                started = time.perf_counter()
                m = build(self.st, g, cols, key)
                cache.put(key, m)
                self.stats["computed"] += 1
                self.stats["seconds"] = round(time.perf_counter() - started, 2)
        return m


def _sizes(st: State) -> list:
    src = st.ws.source().get("dataset_json") or {}
    try:
        from pathlib import Path

        from data_engine.dataset import Dataset
        info = Dataset.load(Path(src["path"])).cameras
        return [(int(info[n].width), int(info[n].height)) if n in info else (0, 0) for n in st.cameras]
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return [(0, 0)] * len(st.cameras)


def floor_points(cam, kp: np.ndarray, room: dict | None) -> np.ndarray:
    """Floor points (n, 2) metres under the ankles of keypoints kp (n, 17, 3) native pixels of one camera: both ankle
    peaks >= JOINT_PEAK, the ray down to z = 0, inside the room's footprint."""
    from .geometry3d import INCH
    kp = np.asarray(kp, np.float64)
    ok = (kp[:, ANKLES[0], 2] >= config.JOINT_PEAK) & (kp[:, ANKLES[1], 2] >= config.JOINT_PEAK)
    if not ok.any():
        return np.zeros((0, 2))
    ray = cam.rays(kp[ok][:, list(ANKLES), :2].mean(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = -cam.center[2] / ray[:, 2]
    good = np.isfinite(s) & (s > 0)
    p = cam.center[None, :2] + s[good, None] * ray[good, :2]
    if room is not None:
        p = p[(p >= room["low"]).all(axis=1) & (p <= room["high"]).all(axis=1)]
    return p * INCH


def far_range(p: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """(n_bins,) metres: per SIGHT_BIN_DEG bearing bin around `centre`, the SIGHT_RANGE_QUANTILE distance of a camera's
    floor points p (n, 2) metres - where its view of the floor stops (a wall, or the room's far side); 0 where the bin
    has fewer than SIGHT_BIN_MIN_POINTS points (the camera sees no floor there)."""
    n_bins = int(round(360.0 / config.SIGHT_BIN_DEG))
    far = np.zeros(n_bins)
    d = np.asarray(p, np.float64) - centre
    r = np.hypot(d[:, 0], d[:, 1])
    b = ((np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360.0) // config.SIGHT_BIN_DEG).astype(np.int64) % n_bins
    order = np.argsort(b, kind="stable")
    b, r = b[order], r[order]
    edges = np.searchsorted(b, np.arange(n_bins + 1))
    for k in range(n_bins):
        x = r[edges[k]:edges[k + 1]]
        if len(x) >= config.SIGHT_BIN_MIN_POINTS:
            far[k] = float(np.quantile(x, config.SIGHT_RANGE_QUANTILE))
    return far


def build(st: State, g, cols: dict, key) -> Model:
    """The model from the detection table columns `cols` and geometry g (its cameras and keypoints)."""
    from .geometry3d import INCH, room_bounds
    cams = g.cams
    room = room_bounds(cams)
    n_bins = int(round(360.0 / config.SIGHT_BIN_DEG))
    centre = np.zeros((len(cams), 2))
    axis = np.full(len(cams), np.nan)
    far = np.zeros((len(cams), n_bins))
    pts_all = []
    cam_col, kept = cols["cam"], cols["kept"].astype(bool)
    for c, cam in enumerate(cams):
        if cam is None:
            continue
        centre[c] = cam.center[:2] * INCH
        forward = cam.R.T @ np.array([0.0, 0.0, 1.0])  # the optical axis in world coordinates
        axis[c] = float(np.degrees(np.arctan2(forward[1], forward[0])))
        ids = np.flatnonzero((cam_col == c) & kept)
        if len(ids) > config.SIGHT_SAMPLE_PER_CAMERA:
            ids = ids[np.linspace(0, len(ids) - 1, config.SIGHT_SAMPLE_PER_CAMERA).astype(np.int64)]
        if not len(ids):
            continue
        p = floor_points(cam, np.asarray(g.kp[ids]), room)
        if not len(p):
            continue
        pts_all.append(p)
        far[c] = far_range(p, centre[c])
    cell = config.SIGHT_FLOOR_CELL_M
    if pts_all:
        p = np.concatenate(pts_all)
        lo = np.floor(p.min(axis=0) / cell) * cell
        ij = np.floor((p - lo) / cell).astype(np.int64)
        w, h = int(ij[:, 0].max()) + 1, int(ij[:, 1].max()) + 1
        floor = np.bincount(ij[:, 1] * w + ij[:, 0], minlength=w * h).reshape(h, w).astype(np.int32)
    else:
        lo, floor = np.zeros(2), np.zeros((0, 0), np.int32)
    return Model(key, list(cams), list(st.cameras), _sizes(st), centre, axis, far, floor, lo, cell)


def codes(m: Model, seen: np.ndarray, root: np.ndarray) -> np.ndarray:
    """(n, C) int8 state per instant and camera from ``seen`` (n, C) bool and the measured roots (n, 3) metres (NaN
    where unmeasured)."""
    n, C = seen.shape
    out = np.where(seen, SEEN, UNKNOWN).astype(np.int8)
    measured = np.isfinite(root[:, 0])
    for c in range(C):
        todo = np.flatnonzero(~seen[:, c] & measured)
        if not len(todo):
            continue
        if m.cams[c] is None:
            continue  # an uncalibrated camera: nothing can be said
        out[todo, c] = OUT
        near = todo[m.within_range(c, root[todo, :2])]
        if len(near):
            out[near[m.in_frame(c, root[near])], c] = MISSED
    return out


def runs(t: np.ndarray, col: np.ndarray) -> list:
    """[[t0, t1, code], ...]: runs of one code over consecutive instants (a missing instant ends a run)."""
    if not len(t):
        return []
    brk = np.flatnonzero((np.diff(t) != 1) | (np.diff(col) != 0)) + 1
    starts = np.concatenate([[0], brk])
    ends = np.concatenate([brk - 1, [len(t) - 1]])
    return [[int(t[a]), int(t[b]), int(col[a])] for a, b in zip(starts, ends)]


def spans(t: np.ndarray) -> list:
    """[[t0, t1], ...]: the runs of consecutive instants of the sorted instants t."""
    if not len(t):
        return []
    brk = np.flatnonzero(np.diff(t) != 1) + 1
    return [[int(t[a]), int(t[b])] for a, b in zip(np.concatenate([[0], brk]), np.concatenate([brk - 1, [len(t) - 1]]))]


NO_POSITION = -32768  # int16 centimetres of an instant without a measured position


def person(st: State, identity: int, have: str | None = None) -> dict:
    """A person's camera rows and floor view (``GET edit/sight``). ``key`` names exactly what the reply was computed
    from (the model's key and the person's positions: instants, member detections, roots); with ``have`` equal to it
    the reply is only ``{identity, key, same: true}``. KeyError: no such person."""
    from .geometry3d import Geometry
    st.identity_summary(identity)  # KeyError when gone
    g = Geometry.maybe(st)
    if g is None:
        return {"identity": int(identity), "available": False, "reason": "sight.no_geometry", "cameras": list(st.cameras)}
    m = Sight.of(st).model(g)
    p = g.positions(identity)
    h = hashlib.blake2b(repr(m.key).encode(), digest_size=12)
    for a in (p.t, p.dets, p.root):
        h.update(np.ascontiguousarray(a).tobytes())
    key = h.hexdigest()
    if have == key:
        return {"identity": int(identity), "key": key, "same": True}
    seen = p.dets >= 0
    root = p.root.astype(np.float64)
    code = codes(m, seen, root)
    t = p.t.astype(np.int64)
    C = seen.shape[1]
    kind = np.uint8 if C <= 8 else (np.uint16 if C <= 16 else np.uint32)
    mask = (seen.astype(np.uint64) << np.arange(C, dtype=np.uint64)).sum(axis=1).astype(kind)
    xy = np.full((len(t), 2), NO_POSITION, np.int16)
    measured = np.isfinite(root[:, 0])
    xy[measured] = np.clip(np.round(root[measured, :2] * 100), -32767, 32767).astype(np.int16)  # centimetres
    cams = []
    for c, name in enumerate(st.cameras):
        cams.append({"camera": name, "calibrated": m.cams[c] is not None,
                     "x": round(float(m.centre[c][0]), 2), "y": round(float(m.centre[c][1]), 2),
                     "axis": None if not np.isfinite(m.axis[c]) else round(float(m.axis[c]), 1),
                     "region": m.region(c), "runs": runs(t, code[:, c])})
    return {"identity": int(identity), "key": key, "available": True, "hz": config.SYNC_HZ,
            "nearest_s": config.SIGHT_NEAREST_S, "t0": int(t[0]) if len(t) else None,
            "t1": int(t[-1]) if len(t) else None, "cameras": cams, "floor": m.floor_view(),
            # every instant with a member detection (the spans expand to them, in order): the cameras that saw the
            # person (bit c = camera c; mask_bytes per value) and the measured floor position in cm (NO_POSITION: none)
            "instants": {"spans": spans(t), "mask": _b64(mask), "mask_bytes": int(np.dtype(kind).itemsize),
                         "x": _b64(xy[:, 0]), "y": _b64(xy[:, 1]), "none": NO_POSITION}}

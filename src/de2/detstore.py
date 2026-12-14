"""One reader for detections' boxes and keypoints by det id, across generations and stores (see "Detection stores"
in ``de2.state``).

A detection's observation is read at (camera, frame, idx) from ``det['store']``: 0 = the shared store of its
generation (``source.json`` ``detection_stores[gen]``, generation 0 defaulting to ``detection_store.path``; old engine
shard format, ``data_engine.store``), 1 = the workspace's recovered store (``de2.recover.RecoveredStore``, by det id).

``DetStore.of(workspace, state=None)`` (one per workspace; works without a State - it then reads ``arrays/det.npz``,
reloaded when it changes - and with one it follows the State's in-memory table):

* ``boxes(dets)`` (n, 5), ``keypoints(dets)`` (n, 17, 3), ``detection(det)`` -> (box, keypoints);
* ``frame_dets(camera, frame)`` -> det ids of one frame of one camera (live ones: not retired, not marked outside), ``frame_boxes``;
* ``content_key(dets)`` -> int64 per det that changes whenever its observation can change (det id, generation, store,
  idx and frame bits): what memoised results should be keyed on;
* ``find(camera_index, frame, idx, gen=0, store=0)`` -> det ids (-1 none), ``store_keys(camera, gen, rows)`` -> (frame,
  idx) of a generation store's raw rows (to map the old engine's row-keyed caches to det ids).

Memory: a base copy of every observation, memory-mapped from ``cache/detections/base_<id>.{boxes,keypoints}.npy``
with the table columns it was built for. A det whose columns differ from that (a new generation, a recovered one, an id
reused after a retract) is read from its store on demand and kept in a small overlay; when more than
``REBUILD_SHARE`` of the table differs the base is rebuilt (seconds; felix 2.1 M detections). With a State, outcomes
with ``changes['detections']`` and resets only mark the base for re-checking (no State call from the listener).
"""
from __future__ import annotations

import json
import os
import threading
import uuid
import weakref
from collections import OrderedDict
from pathlib import Path

import numpy as np

COLS = ("cam", "frame", "idx", "gen", "store")
REBUILD_SHARE = 0.02  # rebuild the base copy when more than this share of the table differs from it
STORES_KEPT = 4       # generation stores (one camera each) kept loaded for on-demand reads
from .state import HIDDEN, RETIRED  # noqa: E402 - the state's flag bits (one definition)


def stores(ws) -> dict[int, str]:
    """{generation: detection store directory} of a workspace."""
    src = ws.source()
    out = {int(g): p for g, p in (src.get("detection_stores") or {}).items()}
    if 0 not in out:
        if "detection_store" in src:
            out[0] = src["detection_store"]["path"]
        else:  # a source.json naming only the old workspace: its raw store
            out[0] = str(Path(src["old_workspace"]) / "detections" / "raw")
    return out


def content_key(cols: dict, dets) -> np.ndarray:
    """int64 per det: det id (22 bits), generation (6), store (1), idx (17), frame (17 low bits)."""
    d = np.asarray(dets, np.int64)
    return (d | (cols["gen"][d].astype(np.int64) & 63) << 22 | (cols["store"][d].astype(np.int64) & 1) << 28
            | (cols["idx"][d].astype(np.int64) & 0x1FFFF) << 29 | (cols["frame"][d].astype(np.int64) & 0x1FFFF) << 46)



def _store_key(ws) -> dict:
    """The stores a base copy was made from, in the workstation's form (site_paths.canonical), so the same copy serves
    a native process and the container."""
    from data_engine.site_paths import canonical
    return {str(g): canonical(str(p)) for g, p in stores(ws).items()}

class DetStore:
    _by_root: dict = {}
    _lock_of = threading.Lock()

    def __init__(self, ws, state=None):
        self.ws = ws
        self.dir = Path(ws.cache) / "detections"
        self._lock = threading.RLock()
        self._state = weakref.ref(state) if state is not None else None
        self._unsubscribe = state.subscribe(self._on_outcome) if state is not None else None
        self._table = None  # (mtime, cols, flags) when reading det.npz without a State
        self._base = None   # (boxes memmap, keypoints memmap, cols at build)
        self._check = True
        self._overlay: dict[int, tuple] = {}  # det -> (content key, box, keypoints)
        self._loaded: OrderedDict = OrderedDict()  # (camera, gen) -> CameraDetections
        self._frame_index = None
        self._dataset = None

    @classmethod
    def of(cls, ws, state=None) -> "DetStore":
        key = str(Path(ws.root).resolve())
        old = None
        with cls._lock_of:
            s = cls._by_root.get(key)
            if s is not None and state is not None and (s._state is None or s._state() is not state):
                old, s = s, None  # one made without this State (or for an earlier one): replaced
                del cls._by_root[key]
            if s is None:
                s = cls._by_root[key] = cls(ws, state)
        if old is not None:
            old.close()  # outside _lock_of (close takes it)
        return s

    def close(self) -> None:
        if self._unsubscribe is not None:
            try:
                self._unsubscribe()
            except Exception:  # noqa: BLE001 - a closed State
                pass
            self._unsubscribe = None
        with self._lock:
            self._base, self._overlay, self._loaded = None, {}, OrderedDict()
        with DetStore._lock_of:
            key = str(Path(self.ws.root).resolve())
            if DetStore._by_root.get(key) is self:
                del DetStore._by_root[key]

    def _on_outcome(self, outcome) -> None:  # the State closing (its lifecycle; nothing derived follows outcomes)
        ch = outcome.changes or {}
        if ch.get("reset") == "closed":
            threading.Thread(target=self.close, daemon=True).start()  # unsubscribing takes the State's lock

    # ------------------------------------------------------------------ the table
    def columns(self) -> tuple[dict, np.ndarray]:
        """(det columns, flags) as they are now."""
        st = self._state() if self._state is not None else None
        if st is not None:
            e = st.det_epoch()
            if e != getattr(self, "_seen_epoch", None):  # the detection table changed (or was loaded) since: the base
                with self._lock:                          # table is compared again, the frame index made again
                    self._check, self._frame_index, self._seen_epoch = True, None, e
            det = st.det
            if "store" not in det:
                det["store"] = np.zeros(len(det["cam"]), np.int8)
            return det, st.flags
        path = self.ws.det_npz
        mtime = path.stat().st_mtime_ns
        held = self._table
        if held is None or held[0] != mtime:
            with np.load(path, allow_pickle=False) as z:
                n = len(z["cam"])
                cols = {k: np.asarray(z[k]) if k in z.files else np.zeros(n, np.int16 if k == "gen" else np.int8)
                        for k in COLS}
                cols["cameras"] = [str(c) for c in z["cameras"]]
            flags = np.load(self.ws.flags_npy) if self.ws.flags_npy.is_file() else np.zeros(n, np.uint8)
            held = self._table = (mtime, cols, flags)
            with self._lock:
                self._check, self._frame_index = True, None
        return held[1], held[2]

    def content_key(self, dets) -> np.ndarray:
        return content_key(self.columns()[0], dets)

    def _dataset_info(self):
        if self._dataset is None:
            from data_engine.dataset import Dataset
            src = self.ws.source()
            path = src["dataset_json"]["path"] if src.get("dataset_json") else Path(src["old_workspace"]) / "dataset.json"
            self._dataset = Dataset.load(Path(path))
        return self._dataset

    # ------------------------------------------------------------------ stores
    def _camera_store(self, name: str, gen: int):
        key = (name, int(gen))
        with self._lock:
            hit = self._loaded.get(key)
            if hit is not None:
                self._loaded.move_to_end(key)
                return hit
        from data_engine.store import load_camera
        loaded = load_camera(Path(stores(self.ws)[int(gen)]), name, self._dataset_info().cameras[name].frame_count)
        with self._lock:
            self._loaded[key] = loaded
            while len(self._loaded) > STORES_KEPT:
                self._loaded.popitem(last=False)
        return loaded

    def _read(self, cols: dict, dets: np.ndarray):
        """Observations of `dets` from their stores."""
        n = len(dets)
        boxes = np.zeros((n, 5), np.float32)
        kps = np.zeros((n, 17, 3), np.float32)
        which = cols["store"][dets]
        rec = np.flatnonzero(which != 0)
        if len(rec):
            from .recover import RecoveredStore
            a = RecoveredStore(self.ws).arrays()
            pos = np.searchsorted(a["det"], dets[rec])
            pos = np.clip(pos, 0, max(len(a["det"]) - 1, 0))
            ok = len(a["det"]) > 0
            for k, p in zip(rec.tolist(), pos.tolist()):
                d = int(dets[k])
                if ok and int(a["det"][p]) == d and int(a["frame"][p]) == int(cols["frame"][d]) \
                        and int(a["idx"][p]) == int(cols["idx"][d]):
                    boxes[k], kps[k] = a["box"][p], a["keypoints"][p]
                else:
                    raise KeyError(d)
        shared = np.flatnonzero(which == 0)
        cam, gen = cols["cam"][dets], cols["gen"][dets]
        for c in np.unique(cam[shared]).tolist():
            for g in np.unique(gen[shared][cam[shared] == c]).tolist():
                sel = shared[(cam[shared] == c) & (gen[shared] == g)]
                store = self._camera_store(cols["cameras"][c], int(g))
                d = dets[sel]
                rows = store.start[cols["frame"][d]] + cols["idx"][d]
                boxes[sel], kps[sel] = store.boxes[rows], store.keypoints[rows]
        return boxes, kps

    def _rebuild(self, cols: dict) -> None:
        """A new base copy of every observation (memory-mapped)."""
        n = len(cols["cam"])
        self.dir.mkdir(parents=True, exist_ok=True)
        stem = f"base_{uuid.uuid4().hex[:10]}"
        bx = np.lib.format.open_memmap(self.dir / f"{stem}.tmp.boxes.npy", "w+", np.float32, (n, 5))
        kp = np.lib.format.open_memmap(self.dir / f"{stem}.tmp.keypoints.npy", "w+", np.float32, (n, 17, 3))
        groups = [np.flatnonzero(cols["store"] != 0)]
        for c in range(len(cols["cameras"])):
            sh = np.flatnonzero((cols["cam"] == c) & (cols["store"] == 0))
            for g in np.unique(cols["gen"][sh]).tolist():
                groups.append(sh[cols["gen"][sh] == g])
        for sel in groups:
            if len(sel):
                bx[sel], kp[sel] = self._read(cols, sel)
                with self._lock:
                    self._loaded.clear()  # one camera at a time in memory
        bx.flush(), kp.flush()
        del bx, kp
        for part in ("boxes", "keypoints"):
            os.replace(self.dir / f"{stem}.tmp.{part}.npy", self.dir / f"{stem}.{part}.npy")
        np.savez(self.dir / f"{stem}.cols.npz", **{k: np.asarray(cols[k]) for k in COLS})
        meta = {"base": stem, "stores": _store_key(self.ws)}
        tmp = self.dir / "base.json.tmp"
        tmp.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(tmp, self.dir / "base.json")
        self._open_base()
        for p in self.dir.glob("base_*"):  # older copies (another process may still map one: kept then)
            if not p.name.startswith(stem):
                try:
                    p.unlink()
                except OSError:
                    pass

    def _open_base(self) -> bool:
        meta_path = self.dir / "base.json"
        if not meta_path.is_file():
            return False
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("stores") != _store_key(self.ws):
            return False
        stem = meta["base"]
        try:
            bx = np.load(self.dir / f"{stem}.boxes.npy", mmap_mode="r")
            kp = np.load(self.dir / f"{stem}.keypoints.npy", mmap_mode="r")
            with np.load(self.dir / f"{stem}.cols.npz") as z:
                cols = {k: z[k] for k in COLS}
        except (OSError, KeyError, ValueError):
            return False
        with self._lock:
            self._base = (bx, kp, cols)
            self._overlay = {}
        return True

    def _ensure(self, cols: dict) -> None:
        with self._lock:
            check, base = self._check, self._base
        if base is not None and not check:
            return
        if base is None and self._open_base():
            base = self._base
        n = len(cols["cam"])
        if base is not None:
            bcols = base[2]
            m = min(n, len(bcols["cam"]))
            differ = (n - m) + int(sum((np.asarray(cols[k][:m]) != bcols[k][:m]) for k in COLS).astype(bool).sum())
            if differ <= REBUILD_SHARE * max(n, 1):
                with self._lock:
                    self._check = False
                return
        try:
            self._rebuild(cols)
        except (KeyError, FileNotFoundError, OSError):  # stores not named or not there: everything on demand
            empty = {k: np.zeros(0, np.asarray(cols[k]).dtype) for k in COLS}
            with self._lock:
                self._base = (np.zeros((0, 5), np.float32), np.zeros((0, 17, 3), np.float32), empty)
        with self._lock:
            self._check = False

    # ------------------------------------------------------------------ reads
    def observations(self, dets):
        """(boxes (n, 5), keypoints (n, 17, 3)) of detection ids (KeyError for an unknown one)."""
        cols, _ = self.columns()
        dets = np.atleast_1d(np.asarray(dets, np.int64))
        n = len(cols["cam"])
        if len(dets) and (dets.min() < 0 or dets.max() >= n):
            raise KeyError(int(dets[(dets < 0) | (dets >= n)][0]))
        self._ensure(cols)
        bx, kp, bcols = self._base
        nb = len(bcols["cam"])
        if nb:
            inside = dets < nb
            safe = np.where(inside, dets, 0)
            stale = ~inside
            for k in COLS:
                stale |= np.asarray(cols[k][dets]) != bcols[k][safe]
            boxes = np.asarray(bx[safe], np.float32)
            kps = np.asarray(kp[safe], np.float32)
        else:
            stale = np.ones(len(dets), bool)
            boxes = np.zeros((len(dets), 5), np.float32)
            kps = np.zeros((len(dets), 17, 3), np.float32)
        if stale.any():
            s = np.flatnonzero(stale)
            keys = content_key(cols, dets[s])
            todo = []
            with self._lock:
                for j, (k, key) in enumerate(zip(s.tolist(), keys.tolist())):
                    hit = self._overlay.get(int(dets[k]))
                    if hit is not None and hit[0] == key:
                        boxes[k], kps[k] = hit[1], hit[2]
                    else:
                        todo.append(j)
            if todo:
                todo = np.asarray(todo)
                rb, rk = self._read(cols, dets[s[todo]])
                boxes[s[todo]], kps[s[todo]] = rb, rk
                with self._lock:
                    for j, b, p in zip(todo.tolist(), rb, rk):
                        self._overlay[int(dets[s[j]])] = (int(keys[j]), b, p)
        return boxes, kps

    def boxes(self, dets) -> np.ndarray:
        return self.observations(dets)[0]

    def keypoints(self, dets) -> np.ndarray:
        return self.observations(dets)[1]

    def detection(self, det: int):
        b, k = self.observations([int(det)])
        return b[0], k[0]

    def frame_dets(self, camera: int | str, frame: int) -> np.ndarray:
        """Live (not retired) det ids of one frame of one camera, by idx."""
        cols, flags = self.columns()
        c = cols["cameras"].index(camera) if isinstance(camera, str) else int(camera)
        with self._lock:
            fi = self._frame_index
        if fi is None or len(fi[1]) != len(cols["cam"]):
            key = cols["cam"].astype(np.int64) << 32 | cols["frame"].astype(np.int64)
            order = np.argsort(key, kind="stable")
            fi = (key[order], order)
            with self._lock:
                self._frame_index = fi
        q = np.int64(c) << 32 | np.int64(frame)
        lo, hi = np.searchsorted(fi[0], [q, q + 1])
        d = fi[1][lo:hi]
        d = d[(flags[d] & (RETIRED | HIDDEN)) == 0] if len(flags) >= len(cols["cam"]) else d
        return d[np.argsort(cols["idx"][d], kind="stable")]

    def frame_boxes(self, camera: int | str, frame: int) -> tuple[np.ndarray, np.ndarray]:
        """(det ids, boxes) of one frame of one camera (live detections)."""
        d = self.frame_dets(camera, frame)
        return d, (self.boxes(d) if len(d) else np.zeros((0, 5), np.float32))

    def find(self, camera_index: int, frame, idx, gen: int | None = 0, store: int = 0) -> np.ndarray:
        """Det ids with these (camera, frame, idx) [and generation, store]; -1 where none."""
        cols, _ = self.columns()
        frame, idx = np.atleast_1d(np.asarray(frame, np.int64)), np.atleast_1d(np.asarray(idx, np.int64))
        sel = np.flatnonzero((cols["cam"] == camera_index) & (cols["store"] == store)
                             & ((cols["gen"] == gen) if gen is not None else True))
        key = cols["frame"][sel].astype(np.int64) << 20 | cols["idx"][sel].astype(np.int64)
        order = np.argsort(key, kind="stable")
        ks, ds = key[order], sel[order]
        q = frame << 20 | idx
        if not len(ks):
            return np.full(len(q), -1, np.int64)
        p = np.clip(np.searchsorted(ks, q), 0, len(ks) - 1)
        return np.where(ks[p] == q, ds[p], -1)

    def store_keys(self, camera: str, gen: int, rows) -> tuple[np.ndarray, np.ndarray]:
        """(frame, idx) of raw rows of one camera of a generation's store (its shards' frame counts only)."""
        root = Path(stores(self.ws)[int(gen)]) / camera
        n = self._dataset_info().cameras[camera].frame_count
        counts = np.zeros(n, np.int64)
        for path in sorted(root.glob("[0-9]*.npz")):
            if ".tmp" in path.name:
                continue
            with np.load(path) as shard:
                counts[shard["frames"]] = shard["counts"]
        start = np.concatenate(([0], np.cumsum(counts)))
        rows = np.asarray(rows, np.int64)
        frame = np.searchsorted(start, rows, side="right") - 1
        return frame, rows - start[frame]


class Column:
    """Array-like view of one DetStore column (``kp`` or ``boxes``) indexed by det id: ``col[dets]``,
    ``col[dets, ...]`` (what geometry3d and the proposers index)."""

    def __init__(self, store: DetStore, part: str):
        self.store, self.part = store, part

    def __len__(self) -> int:
        return len(self.store.columns()[0]["cam"])

    def __getitem__(self, key):
        rest = ()
        if isinstance(key, tuple):
            key, rest = key[0], key[1:]
        if isinstance(key, slice):
            key = np.arange(*key.indices(len(self)))
        scalar = np.ndim(key) == 0
        b, k = self.store.observations(np.atleast_1d(key))
        out = b if self.part == "boxes" else k
        out = out[0] if scalar else out
        return out[(slice(None),) + rest] if rest and not scalar else (out[rest] if rest else out)

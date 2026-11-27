"""The de2 state: detections, tracklets, edges, identities (docs/REDESIGN.md sections 3, 4 and 5).

Creating a workspace (the importer's entry point)
-------------------------------------------------
``State.create(workspace, det, tracklet_of, tracklets=None, machine_edges=(), source=None, flags=None, ts=None)``
returns the open ``State``.

* ``workspace``: ``de2.workspace.Workspace``; it must not hold a ``state.sqlite3`` yet (``FileExistsError``).
* ``det``: dict of equal-length 1-D arrays, index = detection id 0..N-1:
  ``cam`` (index into ``det['cameras']``), ``frame`` (native frame, 0 <= frame < 2**24), ``idx`` (row in the frame
  in the detection store, 0 <= idx < 2**16), ``t`` (sync instant, -1 if none), ``clear`` (bool); optional ``gen``
  (default 0) and ``kept`` (default True); and ``det['cameras']``: list of camera names.
* ``tracklet_of``: int array (N,), tracklet id of each detection or -1 (in no tracklet, e.g. not kept). Ids are kept
  as given (non-negative, need not be dense); a tracklet holds detections of one camera only. Tracklets made later
  get max+1.
* ``tracklets``: optional ``{tracklet id: {'origin': str}}`` (or ``{id: origin}``); default origin ``'import:<id>'``.
* ``machine_edges``: iterable of ``(rule, a_det, b_det, score)`` machine ``same`` edges. One evidence row per rule
  (source ``'machine:<rule>'``, kind ``same``, author ``'import'``); committed in bulk WITHOUT checks. Edges with a
  det in no tracklet or both dets in one tracklet are skipped (counted in that row's ``result.skipped``).
* ``source``: dict written to ``source.json``.
* ``flags``: optional uint8 (N,) initial flags; only ``RETIRED`` is accepted here. Human or machine rejections are
  replayed with ``State.reject`` so that they stay retractable.
* ``ts``: time stamp of the machine evidence rows (default now).

Identities are then computed from scratch (ids 1, 2, ... by decreasing detections). Historic human answers are then
replayed with the ordinary operations, passing ``source='import:human'`` and ``ts=<the time the answer was given>``.

Public API (all methods thread-safe; one RLock per State)
---------------------------------------------------------
``State.open(workspace)`` (process-wide instance), ``close()``, ``State.checks`` / ``State.register_check(fn)``
(``fn(state, tracklets_a, tracklets_b) -> {'kind', 'detail', 'evidence'?} | None``), ``subscribe(fn) -> unsubscribe``.
Reads: ``identity_of(tracklet)``, ``tracklets_of(identity)``, ``tracklet_of_det(det)``, ``dets_of(tracklet)``,
``tracklet_summary(tracklet)``, ``identity_summary(identity)``, ``identities(min_clear=0)``, ``tracks_of(identity)``,
``edges_between(identity_a, identity_b, kind=None)``, ``edges_of_evidence(evidence_id)``, ``det_of_key(key)``,
``key_of_det(det)``, ``evidence(id)``, ``log(limit=50, offset=0)``; properties ``det``, ``cameras``, ``tracklet_of``,
``flags``, ``n_det``.
Operations (each returns ``Outcome(evidence_id, status, changes, conflict)``; ``ts`` = when the statement was made):
``say_same(a, b, author, source='human', force=False, context=None, ts=None)``,
``say_different(a, b, author, source='human', odd=None, context=None, ts=None)``,
``cut(at, author, source='human', keep_apart=True, context=None, ts=None)``,
``reject(dets=None, tracklet=None, *, reason, author, source='human', context=None, ts=None)``,
``retract(evidence_id, author, source='human', context=None, ts=None)``,
``rename(identity, label, author, source='human', context=None, ts=None)`` (label None clears; on a merge the
survivor keeps its own label or takes the absorbed one's),
``add_machine_edges(rule, edges, ts=None, author='machine', checks=True)``, ``retry(evidence_id, author, force=False, ts=None)``
(re-attempts a statement in conflict on the same row); read ``conflicts()``. A successful retract retries every
conflict that named its target; ``changes['retried'] = [[evidence_id, status]]``.
A retract of a retract re-applies the withdrawn statement (``changes['reapplied'] = [[evidence_id, status]]``).
Questions' memory: ``asked_set(shape, anchors, state, by, evidence=None, ts=None) -> id`` (upsert per shape, anchors,
by), ``asked_update(id, state=None, evidence=None)``, ``asked_get(shape=None, by=None, state=None, asked_id=None)``,
``asked_clear(id)``. ``State.lock``: the RLock; other modules take it first.
``meta_get(key, default=None)``, ``meta_set(key, value)`` (None deletes; the engine's own keys refused).
``retract_edges(edge_ids, author, source='human', context=None, ts=None)``: machine edges off, as one statement (kind
``unlink``). ``notify_reset(reason, **detail)``: listeners get ``Outcome(0, 'reset', {..., 'reset': reason})``; close()
sends ``'closed'``.
``change_detections(update=None, retire=None, append=None, tracklet_of_new=None, new_tracklets=None,
source_update=None, author='machine', source='machine:detections', context=None, ts=None)`` (kind ``detections``):
``changes['detections'] = {n_det, appended: [first, end) | None, removed: [first, end) | None, updated: ids array,
retired: ids array, unretired: ids array, cameras: [names], frames: {camera: [first, last]}, source: bool (source.json
changed), tracklets_new: [ids], tracklets_removed: [ids]}`` besides the usual keys (the evidence row stores the arrays
as counts). Its retract restores the previous table while nothing later uses the appended detections.
Maintenance: ``rebuild() -> tracklets changed``, ``verify()`` (raises AssertionError).

Detection stores
----------------
A detection's box and keypoints are read at (camera, frame, idx) from ``det['store']``: 0 = the shared store of its
generation ``det['gen']``: ``source.json`` ``detection_stores[str(gen)]`` (gen 0 defaults to ``detection_store.path``;
``de2.redetect`` adds one generation per replacement), idx = the row within the frame, < ``config.RECOVER_IDX_BASE``
(32768); 1 = the workspace's own recovered store (``de2.recover.RecoveredStore``), idx >= ``RECOVER_IDX_BASE``, gen 0.
``change_detections`` enforces both ranges. A workspace made before the ``store`` column reads it as all 0 and writes
it on its next detection change.

Notes on interpretation
-----------------------
* Tracklet columns ``n, n_clear, t0, t1, f0, f1`` describe all its detections; identity columns count only the
  detections that belong to it (no flag ``not_object``, ``mixed`` or ``retired``). A tracklet is in an identity
  only while it has at least one such detection; ``rejected`` = every detection is flagged ``not_object``.
* Every detection id in an operation must lie in a tracklet (``reject`` excepted).
* A human ``same`` overrides machine ``different`` edges between the groups (they are deactivated, ``cut_by`` the
  statement); a machine ``same`` is blocked by any active ``different``.
* ``say_same``/``say_different`` whose identities do not change still store their edges, with status ``noop``.
* ``Outcome.changes`` of ``add_machine_edges`` also has ``skipped``: ``[[a, b, score, conflict kind]]``.
* Tracks are numbered k = 1, 2, ... in time order; tracklets without any sync instant are in no track.
* Arrays are published through ``<name>.next`` files and a generation number (``meta.arrays_gen`` and
  ``arrays/arrays.gen``) so that a crash between the SQLite commit and the renames is rolled forward at open.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config
from .graph import INF, UnionFind, min_cut
from .workspace import Workspace

log = logging.getLogger(__name__)

NOT_OBJECT, MIXED, BAD_POSE, RETIRED = 1, 2, 4, 8
OUT = NOT_OBJECT | MIXED | RETIRED  # flags that put a detection outside every identity
REASONS = {"not_object": NOT_OBJECT, "mixed": MIXED, "bad_pose": BAD_POSE}
HUMAN_SOURCES = ("human", "import:human")
DET_COLUMNS = {"cam": np.int16, "frame": np.int32, "idx": np.int32, "t": np.int32, "gen": np.int16,
               "clear": np.bool_, "kept": np.bool_, "store": np.int8}
STORE_SHARED, STORE_RECOVERED = 0, 1  # det['store']: where a detection's box and keypoints are read from
META_RESERVED = ("schema_version", "created", "arrays_gen", "next_tracklet", "next_identity")
_BIG = np.iinfo(np.int32).max

SCHEMA = """
CREATE TABLE tracklets(id INTEGER PRIMARY KEY, camera TEXT, t0 INT, t1 INT, f0 INT, f1 INT, n INT, n_clear INT,
                       identity INT, rejected INT DEFAULT 0, origin TEXT);
CREATE TABLE identities(id INTEGER PRIMARY KEY, cls TEXT DEFAULT 'person', label TEXT, n INT, n_clear INT,
                        t0 INT, t1 INT, n_tracklets INT);
CREATE TABLE edges(id INTEGER PRIMARY KEY, kind TEXT, a INT, b INT, ta INT, tb INT, source TEXT, score REAL,
                   evidence INT, active INT DEFAULT 1, cut_by INT);
CREATE TABLE evidence(id INTEGER PRIMARY KEY, ts TEXT, author TEXT, source TEXT, kind TEXT, payload TEXT,
                      status TEXT, result TEXT, retracts INT);
CREATE TABLE asked(id INTEGER PRIMARY KEY, shape TEXT, anchors TEXT, state TEXT, by TEXT, ts TEXT, evidence TEXT);
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX edges_ta ON edges(ta);
CREATE INDEX edges_tb ON edges(tb);
CREATE INDEX edges_evidence ON edges(evidence);
CREATE INDEX tracklets_identity ON tracklets(identity);
CREATE INDEX evidence_kind ON evidence(kind);
CREATE INDEX asked_key ON asked(shape, by);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def is_human(source: str) -> bool:
    return source in HUMAN_SOURCES


def _check_source(source: str) -> None:
    if not (is_human(source) or (isinstance(source, str) and source.startswith("machine:") and len(source) > 8)):
        raise ValueError(f"source must be 'human', 'import:human' or 'machine:<rule>', not {source!r}")


def _edge_source(source: str) -> str:
    return "human" if is_human(source) else source


def _atomic_save(path: Path, arr: np.ndarray, fsync: bool = True) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
        f.flush()
        if fsync:
            os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _segments(tl_of: np.ndarray, frame: np.ndarray, idx: np.ndarray):
    """Detections sorted by (tracklet, frame, idx) and the segment of each tracklet: (order, ids, starts, counts)."""
    valid = np.flatnonzero(tl_of >= 0)
    key = (tl_of[valid].astype(np.int64) << 40) | (frame[valid].astype(np.int64) << 16) | idx[valid].astype(np.int64)
    order = valid[np.argsort(key, kind="stable")]
    tls = tl_of[order]
    if len(order) == 0:
        e = np.zeros(0, np.int64)
        return order, e, e, e
    starts = np.r_[0, np.flatnonzero(np.diff(tls)) + 1].astype(np.int64)
    counts = np.diff(np.r_[starts, len(order)]).astype(np.int64)
    return order, tls[starts].astype(np.int64), starts, counts


STAT_FIELDS = ("n", "n_clear", "t0", "t1", "f0", "f1", "n_ok", "nc_ok", "t0_ok", "t1_ok", "rejected")


def _segment_stats(order, starts, counts, t, frame, clear, flags) -> dict:
    """Per-tracklet statistics for all segments at once (vectorised)."""
    if len(starts) == 0:
        return {k: np.zeros(0, np.int64) for k in STAT_FIELDS}
    ts, fr, cl, fl = t[order].astype(np.int64), frame[order].astype(np.int64), clear[order], flags[order]
    ok = (fl & OUT) == 0
    has_t = ts >= 0
    s = {"n": counts, "n_clear": np.add.reduceat(cl.astype(np.int64), starts)}
    t0 = np.minimum.reduceat(np.where(has_t, ts, _BIG), starts)
    s["t0"] = np.where(t0 == _BIG, -1, t0)
    s["t1"] = np.maximum.reduceat(np.where(has_t, ts, -1), starts)
    s["f0"] = np.minimum.reduceat(fr, starts)
    s["f1"] = np.maximum.reduceat(fr, starts)
    s["n_ok"] = np.add.reduceat(ok.astype(np.int64), starts)
    s["nc_ok"] = np.add.reduceat((ok & cl).astype(np.int64), starts)
    t0 = np.minimum.reduceat(np.where(ok & has_t, ts, _BIG), starts)
    s["t0_ok"] = np.where(t0 == _BIG, -1, t0)
    s["t1_ok"] = np.maximum.reduceat(np.where(ok & has_t, ts, -1), starts)
    s["rejected"] = (np.add.reduceat(((fl & NOT_OBJECT) != 0).astype(np.int64), starts) == counts).astype(np.int64)
    return s


def _assign_ids(comps, old_of, weight, next_id, credit=()):
    """Ids for new components: the old identity with the largest overlap (in detections) keeps its id, greedily;
    the rest get new ids (largest first). credit: (tracklet, old id, detections) of detections that moved into that
    tracklet from a tracklet of identity `old id`. Returns (ids, next_id, overlaps)."""
    cand, overlaps, sizes = [], [], []
    moved = defaultdict(list)
    for t, o, w in credit:
        moved[t].append((o, w))
    for ci, comp in enumerate(comps):
        ov: dict[int, int] = {}
        size = 0
        for t in comp:
            w = weight(t)
            size += w
            o = old_of(t)
            for o2, w2 in moved.get(t, ()):
                if o2 is not None:
                    ov[o2] = ov.get(o2, 0) + w2
                    w -= w2
            if o is not None and w > 0:
                ov[o] = ov.get(o, 0) + w
        overlaps.append(ov)
        sizes.append(size)
        cand.extend((-w, o, ci) for o, w in ov.items())
    cand.sort()
    ids: list = [None] * len(comps)
    used = set()
    for _, o, ci in cand:
        if ids[ci] is None and o not in used:
            ids[ci] = o
            used.add(o)
    for ci in sorted((ci for ci in range(len(comps)) if ids[ci] is None), key=lambda ci: (-sizes[ci], comps[ci][0])):
        ids[ci] = next_id
        next_id += 1
    return ids, next_id, overlaps


@dataclass
class Outcome:
    evidence_id: int
    status: str  # applied | conflict | noop
    changes: dict = field(default_factory=dict)
    conflict: dict | None = None


def _merge_changes(dst: dict, src: dict) -> None:
    """Fold the changes of a further statement applied in the same transaction into dst."""
    for k in ("merged", "split", "cut", "retried"):
        dst.setdefault(k, []).extend(src.get(k, []))
    dst["detached"] = sorted(set(dst["detached"]) | set(src["detached"]))
    dst["identities"] = sorted(set(dst["identities"]) | set(src["identities"]))
    dst["dets"] += src["dets"]
    ranges = {i: [a, b] for i, a, b in dst["ranges"]}
    for i, a, b in src["ranges"]:
        r = ranges.get(i)
        ranges[i] = [min(r[0], a), max(r[1], b)] if r else [a, b]
    dst["ranges"] = [[i, a, b] for i, (a, b) in sorted(ranges.items())]


def _empty_changes() -> dict:
    return {"merged": [], "split": [], "cut": [], "detached": [], "identities": [], "dets": 0, "ranges": []}


class _Tracklet:
    __slots__ = ("id", "camera", "origin", "identity") + STAT_FIELDS

    def row(self):
        return (self.id, self.camera, self.t0, self.t1, self.f0, self.f1, self.n, self.n_clear, self.identity,
                self.rejected, self.origin)


class _Identity:
    __slots__ = ("id", "cls", "label", "n", "n_clear", "t0", "t1", "n_tracklets")

    def row(self):
        return (self.id, self.cls, self.label, self.n, self.n_clear, self.t0, self.t1, self.n_tracklets)


class _Edge:
    __slots__ = ("id", "kind", "a", "b", "ta", "tb", "source", "score", "evidence", "active", "cut_by")

    def other(self, t):
        return self.tb if self.ta == t else self.ta

    def as_dict(self):
        return {k: getattr(self, k) for k in self.__slots__}


def _conflict(kind, evidence=(), detail=None) -> dict:
    return {"kind": kind, "evidence": sorted({int(e) for e in evidence if e is not None}), "detail": detail or {}}


class _Merger:
    """Union-find over groups of tracklets, used to plan merges without touching the state.

    Initial groups: `base` (tracklet -> group key) inside a recomputed region, else the tracklet's identity, else the
    tracklet alone. `skip` edges are ignored, `extra` inactive `different` edges are counted as active."""

    def __init__(self, st: "State", base: dict | None = None, skip=()):
        self.st, self.base = st, base or {}
        self.skip, self.extra = set(skip), set()
        self.uf = UnionFind()
        self.mem: dict = {}
        self._base_members = defaultdict(list)
        for t, g in self.base.items():
            self._base_members[g].append(t)

    def _key(self, t):
        g = self.base.get(t)
        if g is not None:
            k, mem = g, self._base_members[g]
        else:
            i = self.st._ident.get(t)
            k, mem = (("i", i), self.st._members[i]) if i is not None else (("t", t), [t])
        if k not in self.mem:
            self.mem[k] = list(mem)
        return k

    def find(self, t):
        return self.uf.find(self._key(t))

    def members(self, r) -> list:
        return sorted(self.mem[r])

    def union(self, r1, r2):
        if len(self.mem[r1]) < len(self.mem[r2]):
            r1, r2 = r2, r1
        self.uf.union(r1, r2)
        self.mem[r1].extend(self.mem.pop(r2))
        return r1

    def differents(self, r1, r2) -> list:
        if len(self.mem[r1]) > len(self.mem[r2]):
            r1, r2 = r2, r1
        st, out, seen = self.st, [], set()
        for t in self.mem[r1]:
            for eid in st._adj.get(t, ()):
                if eid in seen:
                    continue
                e = st._edges[eid]
                if e.kind != "different" or not ((e.active and eid not in self.skip) or eid in self.extra):
                    continue
                if self.find(e.other(t)) == r2:
                    seen.add(eid)
                    out.append(e)
        return sorted(out, key=lambda e: e.id)


class State:
    """In-memory state of one workspace, backed by its arrays and SQLite database. Use `State.open`."""

    checks: list = []  # geometric checks: fn(state, tracklets_a, tracklets_b) -> conflict dict | None
    _instances: dict = {}
    _instances_lock = threading.Lock()

    # ------------------------------------------------------------------ lifecycle
    def __init__(self, workspace: Workspace):
        self.ws = workspace
        self._lock = threading.RLock()
        self.lock = self._lock  # public: other modules take the State lock first (lock order State -> the rest)
        self._listeners: list = []
        self._conn = sqlite3.connect(str(workspace.db), isolation_level=None, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._load()

    @classmethod
    def open(cls, workspace: Workspace) -> "State":
        """The process-wide State of `workspace` (opened on first use)."""
        key = str(Path(workspace.root).resolve())
        with cls._instances_lock:
            st = cls._instances.get(key)
            if st is None:
                if not workspace.db.exists():
                    raise FileNotFoundError(workspace.db)
                st = cls(workspace)
                cls._instances[key] = st
            return st

    def meta_get(self, key: str, default=None):
        """A value of the state's ``meta`` table (text), or `default`."""
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def meta_set(self, key: str, value) -> None:
        """Store a text value in ``meta`` (None deletes it); the engine's own keys cannot be set."""
        if key in META_RESERVED:
            raise ValueError(f"meta key {key!r} belongs to the state")
        with self._lock:
            c = self._conn
            try:
                c.execute("BEGIN IMMEDIATE")
                if value is None:
                    c.execute("DELETE FROM meta WHERE key=?", (key,))
                else:
                    c.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, str(value)))
                c.execute("COMMIT")
            except BaseException:
                if c.in_transaction:
                    c.execute("ROLLBACK")
                raise

    def notify_reset(self, reason: str, **detail) -> None:
        """Tell every subscriber that what it derived from this State must be dropped: fn(Outcome(0, 'reset',
        {'reset': reason, **detail, ...the usual empty changes})). Sent by close() with reason 'closed'."""
        with self._lock:
            listeners = list(self._listeners)
        outcome = Outcome(0, "reset", _empty_changes() | {"retried": [], "reset": reason, **detail})
        for fn in listeners:
            try:
                fn(outcome)
            except Exception:
                log.exception("state listener failed")

    def close(self) -> None:
        self.notify_reset("closed")
        with self._lock:
            key = str(Path(self.ws.root).resolve())
            with State._instances_lock:
                if State._instances.get(key) is self:
                    del State._instances[key]
            self._conn.close()

    @classmethod
    def register_check(cls, fn):
        """Register a geometric check (usable as a decorator)."""
        if fn not in cls.checks:
            cls.checks.append(fn)
        return fn

    def subscribe(self, fn):
        """Call fn(outcome) after every operation. Returns a function that unsubscribes."""
        with self._lock:
            self._listeners.append(fn)

        def unsubscribe():
            with self._lock:
                if fn in self._listeners:
                    self._listeners.remove(fn)
        return unsubscribe

    @classmethod
    def create(cls, workspace: Workspace, det: dict, tracklet_of, tracklets: dict | None = None,
               machine_edges=(), source: dict | None = None, flags=None, ts: str | None = None) -> "State":
        """Initialise a workspace from arrays (see the module docstring) and return its open State."""
        if workspace.db.exists():
            raise FileExistsError(workspace.db)
        cameras = [str(c) for c in det["cameras"]]
        n = len(np.asarray(det["cam"]))
        cols = {}
        for name, dtype in DET_COLUMNS.items():
            if name in det:
                arr = np.asarray(det[name])
            elif name == "gen":
                arr = np.zeros(n, dtype)
            elif name == "kept":
                arr = np.ones(n, dtype)
            elif name == "store":
                arr = np.zeros(n, dtype)
            else:
                raise KeyError(f"det[{name!r}] is required")
            if arr.shape != (n,):
                raise ValueError(f"det[{name!r}] has shape {arr.shape}, expected ({n},)")
            cols[name] = arr.astype(dtype)
        if n and (cols["cam"].min() < 0 or cols["cam"].max() >= len(cameras)):
            raise ValueError("det['cam'] out of range of det['cameras']")
        if n and (cols["frame"].min() < 0 or cols["frame"].max() >= 2 ** 24 or cols["idx"].min() < 0
                  or cols["idx"].max() >= 2 ** 16):
            raise ValueError("frame must be in [0, 2**24) and idx in [0, 2**16)")
        tl = np.asarray(tracklet_of).astype(np.int32)
        if tl.shape != (n,) or (n and tl.min() < -1):
            raise ValueError("tracklet_of must be (N,) ints >= -1")
        fl = np.zeros(n, np.uint8) if flags is None else np.asarray(flags).astype(np.uint8)
        if fl.shape != (n,) or (fl & ~np.uint8(RETIRED)).any():
            raise ValueError("initial flags may only carry RETIRED; replay rejections with State.reject")
        ts = ts or _now()

        order, ids, starts, counts = _segments(tl, cols["frame"], cols["idx"])
        stats = _segment_stats(order, starts, counts, cols["t"], cols["frame"], cols["clear"], fl)
        if len(ids):
            cam_sorted = cols["cam"][order]
            if (np.minimum.reduceat(cam_sorted, starts) != np.maximum.reduceat(cam_sorted, starts)).any():
                raise ValueError("a tracklet holds detections of more than one camera")
            tl_cam = cam_sorted[starts]
        meta = tracklets or {}
        unknown = sorted(set(int(k) for k in meta) - set(ids.tolist()))
        if unknown:
            raise ValueError(f"tracklets metadata names tracklets absent from tracklet_of: {unknown[:10]}")

        workspace.make()
        tmp = workspace.det_npz.with_name("det.tmp.npz")
        np.savez(tmp, cameras=np.array(cameras), **cols)
        os.replace(tmp, workspace.det_npz)
        _atomic_save(workspace.tracklet_of_npy, tl)
        _atomic_save(workspace.flags_npy, fl)
        _atomic_text(workspace.source_json, json.dumps(source or {}, indent=2, sort_keys=True))
        _atomic_text(workspace.arrays / "arrays.gen", "0")

        # identities from scratch over eligible tracklets and valid machine edges
        id_list = ids.tolist()
        pos = {t: i for i, t in enumerate(id_list)}
        n_ok = stats["n_ok"]
        rules: dict[str, list] = {}
        for rule, a, b, score in machine_edges:
            rules.setdefault(str(rule), []).append((int(a), int(b), None if score is None else float(score)))
        uf = UnionFind()
        edge_rows, ev_rows = [], []
        eid = 1
        for ev, (rule, lst) in enumerate(rules.items(), start=1):
            arr = np.array([(a, b) for a, b, _ in lst], np.int64).reshape(-1, 2)
            if len(arr) and (arr.min() < 0 or arr.max() >= n):
                raise ValueError(f"machine edge det out of range (rule {rule})")
            ta, tb = tl[arr[:, 0]], tl[arr[:, 1]]
            valid = (ta >= 0) & (tb >= 0) & (ta != tb)
            for k in np.flatnonzero(valid).tolist():
                a, b, score = lst[k]
                x, y = int(ta[k]), int(tb[k])
                edge_rows.append((eid, "same", a, b, x, y, f"machine:{rule}", score, ev, 1, None))
                eid += 1
                if n_ok[pos[x]] > 0 and n_ok[pos[y]] > 0:
                    uf.union(x, y)
            ev_rows.append((ev, ts, "import", f"machine:{rule}", "same",
                            json.dumps({"rule": rule, "bulk": True, "n_edges": len(lst)}), "applied",
                            json.dumps({"edges": int(valid.sum()), "skipped": int((~valid).sum())}), None))
        groups: dict = defaultdict(list)
        for i, t in enumerate(id_list):
            if n_ok[i] > 0:
                groups[uf.find(t)].append(t)
        comps = sorted((sorted(g) for g in groups.values()), key=lambda c: c[0])
        cids, next_identity, _ = _assign_ids(comps, lambda t: None, lambda t: int(n_ok[pos[t]]), 1)
        ident_of = {t: cid for cid, comp in zip(cids, comps) for t in comp}

        tl_rows = []
        for i, t in enumerate(id_list):
            m = meta.get(t, {})
            origin = m if isinstance(m, str) else m.get("origin", f"import:{t}")
            tl_rows.append((t, cameras[int(tl_cam[i])], int(stats["t0"][i]), int(stats["t1"][i]), int(stats["f0"][i]),
                            int(stats["f1"][i]), int(stats["n"][i]), int(stats["n_clear"][i]), ident_of.get(t),
                            int(stats["rejected"][i]), origin))
        id_rows = []
        for cid, comp in zip(cids, comps):
            ii = [pos[t] for t in comp]
            t0 = [int(stats["t0_ok"][i]) for i in ii if stats["t0_ok"][i] >= 0]
            id_rows.append((cid, config.DEFAULT_CLS, None, int(sum(n_ok[i] for i in ii)),
                            int(sum(stats["nc_ok"][i] for i in ii)), min(t0) if t0 else -1,
                            max(int(stats["t1_ok"][i]) for i in ii), len(comp)))

        db_tmp = workspace.db.with_name("state.sqlite3.tmp")
        if db_tmp.exists():
            db_tmp.unlink()
        conn = sqlite3.connect(str(db_tmp))
        try:
            conn.executescript(SCHEMA)
            conn.executemany("INSERT INTO tracklets VALUES (?,?,?,?,?,?,?,?,?,?,?)", tl_rows)
            conn.executemany("INSERT INTO identities VALUES (?,?,?,?,?,?,?,?)", id_rows)
            conn.executemany("INSERT INTO evidence VALUES (?,?,?,?,?,?,?,?,?)", ev_rows)
            conn.executemany("INSERT INTO edges VALUES (?,?,?,?,?,?,?,?,?,?,?)", edge_rows)
            conn.executemany("INSERT INTO meta VALUES (?,?)", [
                ("schema_version", "1"), ("created", ts), ("arrays_gen", "0"),
                ("next_tracklet", str(int(ids.max()) + 1 if len(ids) else 0)),
                ("next_identity", str(next_identity))])
            conn.commit()
        finally:
            conn.close()
        os.replace(db_tmp, workspace.db)
        return cls.open(workspace)

    # ------------------------------------------------------------------ loading
    def _gen_file(self) -> Path:
        return self.ws.arrays / "arrays.gen"

    def _next_paths(self):
        return {"tracklet_of": self.ws.tracklet_of_npy.with_name("tracklet_of.npy.next"),
                "flags": self.ws.flags_npy.with_name("flags.npy.next"),
                "det": self.ws.det_npz.with_name("det.npz.next"),
                "source": self.ws.source_json.with_name("source.json.next")}

    def _final_paths(self):
        return {"tracklet_of": self.ws.tracklet_of_npy, "flags": self.ws.flags_npy, "det": self.ws.det_npz,
                "source": self.ws.source_json}

    def _settle_arrays(self, db_gen: int) -> None:
        """Roll array files forward to the committed generation, or drop uncommitted ones."""
        gf = self._gen_file()
        file_gen = int(gf.read_text().strip()) if gf.exists() else 0
        nexts = {k: p for k, p in self._next_paths().items() if p.exists()}
        if file_gen == db_gen:
            for p in nexts.values():
                p.unlink()
        elif file_gen == db_gen - 1:
            for k, p in nexts.items():
                os.replace(p, self._final_paths()[k])
            _atomic_text(gf, str(db_gen))
        else:
            raise RuntimeError(f"array generation {file_gen} does not match the database ({db_gen})")

    def _load(self) -> None:
        c = self._conn
        meta = dict(c.execute("SELECT key, value FROM meta"))
        self._gen = int(meta.get("arrays_gen", 0))
        self._settle_arrays(self._gen)
        self._next_tracklet = int(meta["next_tracklet"])
        self._next_identity = int(meta["next_identity"])
        with np.load(self.ws.det_npz, allow_pickle=False) as z:
            self.cameras = [str(x) for x in z["cameras"]]
            n = len(z["cam"])
            # a workspace made before the `store` column: every detection from the shared store (written on the
            # next detection change)
            self._cols = {k: (z[k] if k in z.files else np.zeros(n, dt)).astype(dt) for k, dt in DET_COLUMNS.items()}
        self._bind_cols()
        self._source_text = None
        self._tl_of = np.load(self.ws.tracklet_of_npy).astype(np.int32)
        self._flags = np.load(self.ws.flags_npy).astype(np.uint8)
        self.n_det = len(self._tl_of)
        self._cam_index = {name: i for i, name in enumerate(self.cameras)}
        self._key_sorted = None
        self._dirty: set = set()

        order, ids, starts, counts = _segments(self._tl_of, self._frame, self._idx)
        self._order = order
        self._seg = dict(zip(ids.tolist(), zip(starts.tolist(), counts.tolist())))
        self._override: dict[int, np.ndarray] = {}
        stats = _segment_stats(order, starts, counts, self._t, self._frame, self._clear, self._flags)
        pos = {t: i for i, t in enumerate(ids.tolist())}
        stat_lists = {k: v.tolist() for k, v in stats.items()}

        self._tracklets: dict[int, _Tracklet] = {}
        self._ident: dict[int, int | None] = {}
        self._members: dict[int, set] = defaultdict(set)
        for tid, camera, identity, origin in c.execute("SELECT id, camera, identity, origin FROM tracklets"):
            r = _Tracklet()
            r.id, r.camera, r.origin, r.identity = tid, camera, origin, identity
            i = pos.get(tid)
            for k in STAT_FIELDS:
                setattr(r, k, int(stat_lists[k][i]) if i is not None else (-1 if k[0] in "tf" else 0))
            self._tracklets[tid] = r
            self._ident[tid] = identity
            if identity is not None:
                self._members[identity].add(tid)
        self._identities: dict[int, _Identity] = {}
        for row in c.execute("SELECT id, cls, label, n, n_clear, t0, t1, n_tracklets FROM identities"):
            r = _Identity()
            for k, v in zip(_Identity.__slots__, row):
                setattr(r, k, v)
            self._identities[r.id] = r
        self._edges: dict[int, _Edge] = {}
        self._adj: dict[int, set] = defaultdict(set)
        self._by_ev: dict[int, list] = defaultdict(list)
        self._by_cut: dict[int, set] = defaultdict(set)
        for row in c.execute("SELECT id, kind, a, b, ta, tb, source, score, evidence, active, cut_by FROM edges"):
            e = _Edge()
            for k, v in zip(_Edge.__slots__, row):
                setattr(e, k, v)
            self._index_edge(e)
        self._next_edge = (max(self._edges) + 1) if self._edges else 1
        self._rejects: dict[int, tuple] = {}
        for eid, payload in c.execute("SELECT id, payload FROM evidence WHERE kind='reject' "
                                      "AND status IN ('applied','noop')"):
            p = json.loads(payload)
            self._rejects[eid] = (np.asarray(p["dets"], np.int64), REASONS[p["reason"]])

    def _bind_cols(self) -> None:
        c = self._cols
        self._cam, self._frame, self._idx, self._t = c["cam"], c["frame"], c["idx"], c["t"]
        self._detgen, self._clear, self._kept, self._store = c["gen"], c["clear"], c["kept"], c["store"]

    def _index_edge(self, e: _Edge) -> None:
        self._edges[e.id] = e
        self._adj[e.ta].add(e.id)
        self._adj[e.tb].add(e.id)
        self._by_ev[e.evidence].append(e.id)
        if e.cut_by is not None:
            self._by_cut[e.cut_by].add(e.id)

    # ------------------------------------------------------------------ reads
    @property
    def det(self) -> dict:
        """Read-only views of the detection table columns, plus 'cameras'."""
        out = {}
        for k, a in self._cols.items():
            v = a.view()
            v.flags.writeable = False
            out[k] = v
        out["cameras"] = list(self.cameras)
        return out

    @property
    def tracklet_of(self) -> np.ndarray:
        v = self._tl_of.view()
        v.flags.writeable = False
        return v

    @property
    def flags(self) -> np.ndarray:
        v = self._flags.view()
        v.flags.writeable = False
        return v

    def identity_of(self, tracklet: int) -> int | None:
        with self._lock:
            return self._ident[tracklet]

    def tracklets_of(self, identity: int) -> list[int]:
        with self._lock:
            return sorted(self._members.get(identity, ()))

    def tracklet_of_det(self, det: int) -> int:
        return int(self._tl_of[det])

    def dets_of(self, tracklet: int) -> np.ndarray:
        """Detection ids of a tracklet in time order (read-only)."""
        with self._lock:
            return self._dets_of(tracklet)

    def _dets_of(self, tracklet: int) -> np.ndarray:
        d = self._override.get(tracklet)
        if d is None:
            s = self._seg.get(tracklet)
            if s is None:
                if tracklet not in self._tracklets:
                    raise KeyError(tracklet)
                return np.zeros(0, np.int64)
            d = self._order[s[0]:s[0] + s[1]]
        v = d.view()
        v.flags.writeable = False
        return v

    def tracklet_summary(self, tracklet: int) -> dict:
        with self._lock:
            r = self._tracklets[tracklet]
        return {"id": r.id, "camera": r.camera, "t0": r.t0, "t1": r.t1, "f0": r.f0, "f1": r.f1, "n": r.n,
                "n_clear": r.n_clear, "identity": r.identity, "rejected": r.rejected, "origin": r.origin,
                "n_ok": r.n_ok}

    def identity_summary(self, identity: int) -> dict:
        with self._lock:
            r = self._identities[identity]
            return {k: getattr(r, k) for k in _Identity.__slots__}

    def identities(self, min_clear: int = 0) -> list[dict]:
        """Identity summaries with at least `min_clear` clear detections, largest first."""
        with self._lock:
            rs = [r for r in self._identities.values() if r.n_clear >= min_clear]
            rs.sort(key=lambda r: (-r.n, r.id))
            return [{k: getattr(r, k) for k in _Identity.__slots__} for r in rs]

    def tracks_of(self, identity: int) -> list[dict]:
        """Time-contiguous parts of an identity: [{k, t0, t1, tracklets}] in time order, k = 1, 2, ..."""
        with self._lock:
            gap = config.TRACK_GAP_S * config.SYNC_HZ
            iv = sorted((self._tracklets[t].t0_ok, self._tracklets[t].t1_ok, t) for t in self._members.get(identity, ())
                        if self._tracklets[t].t0_ok >= 0)
            tracks: list[dict] = []
            for t0, t1, t in iv:
                if tracks and t0 - tracks[-1]["t1"] <= gap:
                    tr = tracks[-1]
                    tr["t1"] = max(tr["t1"], t1)
                    tr["tracklets"].append(t)
                else:
                    tracks.append({"k": len(tracks) + 1, "t0": t0, "t1": t1, "tracklets": [t]})
            for tr in tracks:
                tr["tracklets"].sort()
            return tracks

    def edges_between(self, identity_a: int, identity_b: int, kind: str | None = None) -> list[dict]:
        """Active edges with one end in each identity (identity_a == identity_b: the edges inside it)."""
        with self._lock:
            ma, mb = self._members.get(identity_a, set()), self._members.get(identity_b, set())
            if len(ma) > len(mb):
                ma, mb = mb, ma
            out, seen = [], set()
            for t in ma:
                for eid in self._adj.get(t, ()):
                    e = self._edges[eid]
                    if eid in seen or not e.active or (kind and e.kind != kind):
                        continue
                    o = e.other(t)
                    if o in mb and (identity_a != identity_b or o != t):
                        seen.add(eid)
                        out.append(e.as_dict())
            return sorted(out, key=lambda e: e["id"])

    def edges_of_evidence(self, evidence_id: int) -> list[dict]:
        with self._lock:
            return [self._edges[i].as_dict() for i in self._by_ev.get(evidence_id, ())]

    def key_of_det(self, det: int) -> str:
        return f"{self.cameras[self._cam[det]]}/{int(self._frame[det])}/{int(self._idx[det])}"

    def _det_keys(self, cam, frame, idx):
        return (np.asarray(cam, np.int64) << 40) | (np.asarray(frame, np.int64) << 16) | np.asarray(idx, np.int64)

    def det_of_key(self, key: str) -> int | None:
        cam, frame, idx = key.rsplit("/", 2)
        ci = self._cam_index.get(cam)
        if ci is None:
            return None
        with self._lock:
            if self._key_sorted is None:
                k = self._det_keys(self._cam, self._frame, self._idx)
                o = np.argsort(k, kind="stable")
                self._key_sorted = (k[o], o)
        ks, o = self._key_sorted
        q = int(self._det_keys(ci, int(frame), int(idx)))
        i = int(np.searchsorted(ks, q))
        return int(o[i]) if i < len(ks) and ks[i] == q else None

    def _row_to_evidence(self, row) -> dict:
        d = dict(zip(("id", "ts", "author", "source", "kind", "payload", "status", "result", "retracts"), row))
        d["payload"] = json.loads(d["payload"]) if d["payload"] else None
        d["result"] = json.loads(d["result"]) if d["result"] else None
        return d

    def evidence(self, evidence_id: int) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM evidence WHERE id=?", (evidence_id,)).fetchone()
        return self._row_to_evidence(row) if row else None

    def log(self, limit: int = 50, offset: int = 0) -> list[dict]:
        """Evidence rows, newest first."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM evidence ORDER BY id DESC LIMIT ? OFFSET ?",
                                      (limit, offset)).fetchall()
        return [self._row_to_evidence(r) for r in rows]

    # ------------------------------------------------------------------ asked (questions module)
    @staticmethod
    def _asked_anchors(anchors) -> str:
        if isinstance(anchors, (list, tuple, np.ndarray)):
            anchors = sorted({int(x) for x in anchors})
        return json.dumps(anchors, sort_keys=True)

    @staticmethod
    def _asked_row(r) -> dict:
        return {"id": r[0], "shape": r[1], "anchors": json.loads(r[2]) if r[2] else None, "state": r[3], "by": r[4],
                "ts": r[5], "evidence": json.loads(r[6]) if r[6] else None}

    def _asked_tx(self, fn):
        with self._lock:
            c = self._conn
            try:
                c.execute("BEGIN IMMEDIATE")
                out = fn(c)
                c.execute("COMMIT")
                return out
            except BaseException:
                if c.in_transaction:
                    c.execute("ROLLBACK")
                raise

    def asked_set(self, shape: str, anchors, state: str, by, evidence=None, ts=None) -> int:
        """Record a question's fate; one row per (shape, anchors, by), updated in place. anchors: a list of det ids
        (stored sorted) or a dict (stored as given, keys sorted). Returns the row id."""
        a = self._asked_anchors(anchors)
        ev = None if evidence is None else json.dumps(evidence, sort_keys=True)
        ts = ts or _now()

        def write(c):
            row = c.execute("SELECT id FROM asked WHERE shape=? AND anchors=? AND by IS ?", (shape, a, by)).fetchone()
            if row:
                c.execute("UPDATE asked SET state=?, ts=?, evidence=? WHERE id=?", (state, ts, ev, row[0]))
                return row[0]
            return c.execute("INSERT INTO asked(shape, anchors, state, by, ts, evidence) VALUES (?,?,?,?,?,?)",
                             (shape, a, state, by, ts, ev)).lastrowid
        return self._asked_tx(write)

    def asked_update(self, asked_id: int, state: str | None = None, evidence=None) -> None:
        """Change the state and/or evidence of one asked row."""
        def write(c):
            if state is not None:
                c.execute("UPDATE asked SET state=? WHERE id=?", (state, asked_id))
            if evidence is not None:
                c.execute("UPDATE asked SET evidence=? WHERE id=?", (json.dumps(evidence, sort_keys=True), asked_id))
        self._asked_tx(write)

    def asked_get(self, shape=None, by=None, state=None, asked_id=None) -> list[dict]:
        """Asked rows (oldest first), filtered by any of shape, by, state, id."""
        q, args = "SELECT id, shape, anchors, state, by, ts, evidence FROM asked WHERE 1=1", []
        for col, v in (("shape", shape), ("by", by), ("state", state), ("id", asked_id)):
            if v is not None:
                q += f" AND {col}=?"
                args.append(v)
        with self._lock:
            rows = self._conn.execute(q + " ORDER BY id", args).fetchall()
        return [self._asked_row(r) for r in rows]

    def asked_clear(self, asked_id: int) -> None:
        self._asked_tx(lambda c: c.execute("DELETE FROM asked WHERE id=?", (asked_id,)))

    # ------------------------------------------------------------------ helpers
    def _eligible(self, t) -> bool:
        return self._tracklets[t].n_ok > 0

    def _dets_arg(self, x, tracked=True) -> list[int]:
        arr = np.atleast_1d(np.asarray(x, dtype=np.int64)).ravel()
        if len(arr) == 0:
            raise ValueError("no detections given")
        if arr.min() < 0 or arr.max() >= self.n_det:
            raise ValueError("detection id out of range")
        if tracked and (self._tl_of[arr] < 0).any():
            raise ValueError("a detection is in no tracklet")
        return list(dict.fromkeys(int(d) for d in arr))

    def _anchors(self, dets) -> dict:
        out: dict[int, int] = {}
        for d in dets:
            out.setdefault(int(self._tl_of[d]), d)
        return out

    def _stats_of(self, d: np.ndarray) -> dict:
        n = len(d)
        if n == 0:
            return dict.fromkeys(STAT_FIELDS, 0) | {"t0": -1, "t1": -1, "f0": -1, "f1": -1, "t0_ok": -1, "t1_ok": -1}
        t, fr, cl, fl = self._t[d], self._frame[d], self._clear[d], self._flags[d]
        ok = (fl & OUT) == 0
        tv, tok = t[t >= 0], t[ok & (t >= 0)]
        return {"n": n, "n_clear": int(cl.sum()), "t0": int(tv.min()) if len(tv) else -1,
                "t1": int(tv.max()) if len(tv) else -1, "f0": int(fr.min()), "f1": int(fr.max()),
                "n_ok": int(ok.sum()), "nc_ok": int((ok & cl).sum()),
                "t0_ok": int(tok.min()) if len(tok) else -1, "t1_ok": int(tok.max()) if len(tok) else -1,
                "rejected": int(bool(((fl & NOT_OBJECT) != 0).all()))}

    def _refresh_tracklet(self, t) -> None:
        r = self._tracklets[t]
        for k, v in self._stats_of(self.dets_of(t)).items():
            setattr(r, k, v)
        self._write_tracklet(r)

    def _write_tracklet(self, r: _Tracklet) -> None:
        self._conn.execute("INSERT OR REPLACE INTO tracklets VALUES (?,?,?,?,?,?,?,?,?,?,?)", r.row())

    def _det_identity(self, d: np.ndarray) -> np.ndarray:
        out = np.full(len(d), -1, np.int64)
        if len(d) == 0:
            return out
        tl = self._tl_of[d]
        ok = ((self._flags[d] & OUT) == 0) & (tl >= 0)
        for u in np.unique(tl[ok]).tolist():
            i = self._ident.get(u)
            if i is not None:
                out[ok & (tl == u)] = i
        return out

    def _add_edge(self, kind, a, b, source, score, evidence) -> _Edge:
        e = _Edge()
        e.id, e.kind, e.a, e.b = self._next_edge, kind, int(a), int(b)
        e.ta, e.tb = int(self._tl_of[a]), int(self._tl_of[b])
        e.source, e.score, e.evidence, e.active, e.cut_by = _edge_source(source), score, evidence, 1, None
        self._next_edge += 1
        self._index_edge(e)
        self._conn.execute("INSERT INTO edges VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           (e.id, e.kind, e.a, e.b, e.ta, e.tb, e.source, e.score, e.evidence, 1, None))
        return e

    def _set_active(self, e: _Edge, active: bool, by: int | None) -> None:
        if e.cut_by is not None:
            self._by_cut[e.cut_by].discard(e.id)
        e.active = 1 if active else 0
        e.cut_by = None if active else by
        if e.cut_by is not None:
            self._by_cut[e.cut_by].add(e.id)
        self._conn.execute("UPDATE edges SET active=?, cut_by=? WHERE id=?", (e.active, e.cut_by, e.id))

    def _set_meta(self, key, value) -> None:
        self._conn.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, str(value)))

    def _bfs(self, start) -> set:
        comp, q = {start}, [start]
        adj, edges = self._adj, self._edges
        while q:
            u = q.pop()
            for eid in adj.get(u, ()):
                e = edges[eid]
                if e.active and e.kind == "same":
                    v = e.other(u)
                    if v not in comp and self._eligible(v):
                        comp.add(v)
                        q.append(v)
        return comp

    def _identity_record(self, r: _Identity, members) -> None:
        trs = [self._tracklets[t] for t in members]
        t0 = [x.t0_ok for x in trs if x.t0_ok >= 0]
        r.n, r.n_clear = sum(x.n_ok for x in trs), sum(x.nc_ok for x in trs)
        r.t0, r.t1 = (min(t0) if t0 else -1), max((x.t1_ok for x in trs), default=-1)
        r.n_tracklets = len(trs)

    def _recompute(self, seeds, gone=(), credit=()) -> dict:
        """Recompute the identities of `seeds` (tracklets whose edges, flags or parts changed) and of every
        identity they were or become part of; assign ids; write memory and the database."""
        ident, members = self._ident, self._members
        seeds = {t for t in seeds if t in self._tracklets}
        old_ids = {ident[t] for t in seeds if ident.get(t) is not None} | {g for g in gone if g is not None}
        region = set(seeds)
        for o in old_ids:
            region |= members.get(o, set())
        visited: set = set()
        comps = []
        for t in sorted(region):
            if t in visited or not self._eligible(t):
                continue
            comp = self._bfs(t)
            visited |= comp
            comps.append(sorted(comp))
        for t in visited - region:
            o = ident.get(t)
            if o is not None and o not in old_ids:
                old_ids.add(o)
                region |= members.get(o, set())
        allt = region | visited
        comps.sort(key=lambda c: c[0])
        ids, self._next_identity, overlaps = _assign_ids(comps, ident.get, lambda t: self._tracklets[t].n_ok,
                                                         self._next_identity, credit)
        new_of = {t: cid for cid, comp in zip(ids, comps) for t in comp}
        changed = [(t, ident.get(t), new_of.get(t)) for t in sorted(allt) if ident.get(t) != new_of.get(t)]
        used = set(ids)
        merged, split = [], []
        for cid, ov in zip(ids, overlaps):
            for o in sorted(ov):
                if o != cid:
                    (split.append([o, cid]) if o in used else merged.append([cid, o]))
        cls_of = {o: self._identities[o].cls for o in old_ids if o in self._identities}
        label_of = {o: self._identities[o].label for o in old_ids if o in self._identities}
        for t in allt:
            ident[t] = new_of.get(t)
            self._tracklets[t].identity = new_of.get(t)
        for o in old_ids:
            members.pop(o, None)
        removed = sorted(old_ids - used)
        for o in removed:
            self._identities.pop(o, None)
        if removed:
            self._conn.executemany("DELETE FROM identities WHERE id=?", [(o,) for o in removed])
        rows = []
        for cid, comp, ov in zip(ids, comps, overlaps):
            members[cid] = set(comp)
            r = self._identities.get(cid)
            if r is None:
                r = _Identity()
                src = max(ov, key=lambda o: (ov[o], -o)) if ov else None
                r.id, r.cls, r.label = cid, cls_of.get(src, config.DEFAULT_CLS), None
                self._identities[cid] = r
            if r.label is None and cid in label_of:  # a merge: the survivor takes an absorbed identity's label
                named = [o for o in ov if o != cid and o not in used and label_of.get(o)]
                if named:
                    r.label = label_of[max(named, key=lambda o: (ov[o], -o))]
            self._identity_record(r, comp)
            rows.append(r.row())
        self._conn.executemany("INSERT OR REPLACE INTO identities VALUES (?,?,?,?,?,?,?,?)", rows)
        self._conn.executemany("UPDATE tracklets SET identity=? WHERE id=?", [(n, t) for t, _, n in changed])
        self._set_meta("next_identity", self._next_identity)
        return {"changed": changed, "merged": merged, "split": split, "touched": sorted(old_ids | used),
                "removed": removed}

    def _changes(self, delta, special=None, old_sid=None, cut=()) -> dict:
        ch = _empty_changes()
        if delta is None:
            return ch
        ch["merged"], ch["split"] = delta["merged"], delta["split"]
        ch["cut"] = [[int(a), int(b)] for a, b in cut]
        ranges: dict[int, list] = {}

        def add(i, t0, t1):
            if i is None or i < 0 or t0 < 0:
                return
            r = ranges.get(i)
            ranges[i] = [min(r[0], t0), max(r[1], t1)] if r else [int(t0), int(t1)]

        n = 0
        sp = special if special is not None and len(special) else None
        mask = None
        if sp is not None:
            new_sid = self._det_identity(sp)
            n += int((old_sid != new_sid).sum())
            tt = self._t[sp].astype(np.int64)
            for arr in (old_sid, new_sid):
                sel = (arr >= 0) & (tt >= 0)
                if not sel.any():
                    continue
                a, x = arr[sel], tt[sel]
                o = np.argsort(a, kind="stable")
                a, x = a[o], x[o]
                starts = np.r_[0, np.flatnonzero(np.diff(a)) + 1]
                for i, t0, t1 in zip(a[starts].tolist(), np.minimum.reduceat(x, starts).tolist(),
                                     np.maximum.reduceat(x, starts).tolist()):
                    add(int(i), int(t0), int(t1))
            mask = np.zeros(self.n_det, bool)
            mask[sp[sp < self.n_det]] = True
        for t, o, nw in delta["changed"]:
            r = self._tracklets.get(t)
            if r is None:
                continue
            d = self.dets_of(t)
            ok = (self._flags[d] & OUT) == 0
            if mask is not None:
                ok &= ~mask[d]
            n += int(ok.sum())
            add(o, r.t0_ok, r.t1_ok)
            add(nw, r.t0_ok, r.t1_ok)
        ch["dets"] = n
        ch["ranges"] = [[i, r[0], r[1]] for i, r in sorted(ranges.items())]
        ch["identities"] = sorted(set(delta["touched"]) | set(ranges))
        cand = {t for t, _, _ in delta["changed"]} | {int(c) for _, c in cut}
        ch["detached"] = sorted(t for t in cand if self._ident.get(t) is not None
                                and len(self._members[self._ident[t]]) == 1)
        return ch

    # ------------------------------------------------------------------ transaction frame
    def _run(self, kind, source, author, payload, ts, plan, retracts=None, existing=None, retry=None) -> Outcome:
        """One operation: one evidence row, one SQLite transaction, atomic array writes. `plan(eid)` returns
        (status, changes, conflict, extra_result); it decides conflicts before mutating anything. With `existing`
        (an evidence dict) no row is added: that row is re-attempted and `retry` is recorded in its result."""
        conn = self._conn
        with self._lock:
            published = False
            try:
                conn.execute("BEGIN IMMEDIATE")
                if existing is None:
                    cur = conn.execute(
                        "INSERT INTO evidence(ts, author, source, kind, payload, status, result, retracts) "
                        "VALUES (?,?,?,?,?,?,?,?)",
                        (ts or _now(), author, source, kind, json.dumps(payload), "pending", None, retracts))
                    eid = cur.lastrowid
                else:
                    eid = existing["id"]
                self._dirty = set()
                self._op_ts = (retry or {}).get("ts") or ts or _now()  # time of what re-applies inside this op
                status, changes, conflict, extra = plan(eid)
                changes.setdefault("retried", [])
                if status == "applied":
                    self._retry_freed(eid, kind, payload or {}, changes)
                self._finish_row(eid, status, changes, conflict, extra, existing, retry)
                staged = self._stage_arrays()
                conn.execute("COMMIT")
                published = True
                self._publish_arrays(staged)
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                if not published:
                    for p in self._next_paths().values():
                        if p.exists():
                            p.unlink()
                self._load()
                raise
            outcome = Outcome(eid, status, changes, conflict)
            listeners = list(self._listeners)
        for fn in listeners:
            try:
                fn(outcome)
            except Exception:  # a listener never breaks an operation that is already committed
                log.exception("state listener failed")
        return outcome

    def _finish_row(self, eid, status, changes, conflict, extra, existing=None, retry=None) -> None:
        result = dict(changes)
        if isinstance(result.get("detections"), dict):
            result["detections"] = {k: (len(v) if isinstance(v, np.ndarray) else v)
                                    for k, v in result["detections"].items()}
        if conflict:
            result["conflict"] = conflict
        result.update(extra or {})
        if existing is not None:
            result["retries"] = list((existing.get("result") or {}).get("retries", [])) + [dict(retry, status=status)]
        self._conn.execute("UPDATE evidence SET status=?, result=? WHERE id=?", (status, json.dumps(result), eid))

    def _stage_arrays(self) -> dict:
        if not self._dirty:
            return {}
        arrays = {"tracklet_of": self._tl_of, "flags": self._flags}
        nxt = self._next_paths()
        staged = {}
        for k in sorted(self._dirty):
            with open(nxt[k], "wb") as f:
                if k == "det":
                    np.savez(f, cameras=np.array(self.cameras), **self._cols)
                elif k == "source":
                    f.write(self._source_text.encode("utf-8"))
                else:
                    np.save(f, arrays[k])
                f.flush()
                os.fsync(f.fileno())
            staged[k] = nxt[k]
        self._gen += 1
        self._set_meta("arrays_gen", self._gen)
        return staged

    def _publish_arrays(self, staged: dict) -> None:
        if not staged:
            return
        for k, p in staged.items():
            os.replace(p, self._final_paths()[k])
        _atomic_text(self._gen_file(), str(self._gen))
        self._dirty = set()

    # ------------------------------------------------------------------ planning
    def _plan_merge(self, pairs, human: bool, force: bool, m: _Merger | None = None, geometric: bool = True):
        """Check merging the groups of each tracklet pair in turn. Returns (conflict, machine differents to cut)."""
        m = m or _Merger(self)
        cut = []
        for u, v in pairs:
            if not (self._eligible(u) and self._eligible(v)):
                continue
            r1, r2 = m.find(u), m.find(v)
            if r1 == r2:
                continue
            diffs = m.differents(r1, r2)
            blocking = [e for e in diffs if e.source == "human"] if human else diffs
            if blocking:
                return _conflict("said_different", [e.evidence for e in blocking],
                                 {"edges": [e.id for e in blocking]}), []
            if geometric and not (human and force):
                c = self._run_checks(m.members(r1), m.members(r2))
                if c:
                    return c, []
            cut += diffs
            m.skip.update(e.id for e in diffs)
            m.union(r1, r2)
        return None, cut

    def _run_checks(self, ta: list, tb: list) -> dict | None:
        for check in list(self.checks):
            c = check(self, ta, tb)
            if c:
                return _conflict(c.get("kind", "seen_apart"), c.get("evidence", ()), c.get("detail"))
        return None

    def _identity_graph(self, ident, split=None):
        """Nodes and active `same` edges inside one identity, as (u, v, edge). split = (tracklet, frame, node):
        that tracklet's detections from `frame` on form the separate node `node`."""
        members = self._members[ident]
        nodes = set(members)
        if split:
            nodes.add(split[2])

        def node(t, d):
            if split and t == split[0] and self._frame[d] >= split[1]:
                return split[2]
            return t

        out, seen = [], set()
        for t in members:
            for eid in self._adj.get(t, ()):
                if eid in seen:
                    continue
                e = self._edges[eid]
                if not e.active or e.kind != "same" or e.ta not in members or e.tb not in members:
                    continue
                seen.add(eid)
                u, v = node(e.ta, e.a), node(e.tb, e.b)
                if u != v:
                    out.append((u, v, e))
        return nodes, out

    @staticmethod
    def _human_path(edges, S, T):
        """Shortest path of human `same` edges from any of S to any of T (list of edges) or None."""
        hadj = defaultdict(list)
        for u, v, e in edges:
            if e.source == "human":
                hadj[u].append((v, e))
                hadj[v].append((u, e))
        prev = {s: None for s in S}
        q = deque(S)
        targets = set(T)
        while q:
            u = q.popleft()
            for v, e in hadj[u]:
                if v not in prev:
                    prev[v] = (u, e)
                    if v in targets:
                        path, x = [], v
                        while prev[x] is not None:
                            x, pe = prev[x]
                            path.append(pe)
                        return path[::-1]
                    q.append(v)
        return None

    def _min_separation(self, nodes, edges, S, T, odd=None, weights=None) -> list:
        """Machine edges of a minimum cut separating S from T (human edges are infinite; there must be no human
        path). odd: 'a' detach the S side, 'b' the T side when tied; default the cut moving fewer detections."""
        caps = [(u, v, INF if e.source == "human" else
                 max(config.MACHINE_SCORE_DEFAULT if e.score is None else e.score, config.CUT_MIN_WEIGHT))
                for u, v, e in edges]
        _, small, large = min_cut(sorted(nodes, key=lambda x: (isinstance(x, tuple), x)), caps, S, T)
        w = weights or (lambda x: self._tracklets[x].n_ok)
        wt = {x: w(x) for x in nodes}
        total = sum(wt.values())

        def minority(x):
            s = sum(wt[y] for y in x)
            return min(s, total - s)

        if odd == "a":
            side = small
        elif odd == "b":
            side = large
        else:
            side = small if minority(small) <= minority(large) else large
        cut = [e for u, v, e in edges if (u in side) != (v in side)]
        assert all(e.source != "human" for e in cut)
        return cut

    def _plan_separation(self, ident, S, T, odd=None, split=None, weights=None):
        """Minimum cut of an identity's `same` edges separating tracklets S from T. Returns (conflict, edges to cut).
        Human edges cannot be cut: a human path from S to T is a `said_same` conflict."""
        nodes, edges = self._identity_graph(ident, split)
        path = self._human_path(edges, S, T)
        if path is not None:
            return _conflict("said_same", [e.evidence for e in path], {"edges": [e.id for e in path]}), []
        return None, self._min_separation(nodes, edges, S, T, odd, weights)

    def _plan_human_same(self, tls, force):
        """A human `same` over tracklets tls (star from tls[0]). Merges the groups; every human `different` that
        then lies inside is separated by a minimum cut of machine edges, unless a path of human `same` edges joins
        its ends (conflict `said_different`). Returns (conflict, machine `same` edges to cut, machine differents)."""
        if not self._eligible(tls[0]):
            return None, [], []
        m = _Merger(self)
        merged = []
        for t in tls[1:]:
            if not self._eligible(t):
                continue
            r1, r2 = m.find(tls[0]), m.find(t)
            if r1 != r2:
                merged.append((m.members(r1), m.members(r2)))
                m.union(r1, r2)
        if not merged:
            return None, [], []
        nodes = set(m.members(m.find(tls[0])))
        edges, seen, diffs = [], set(), {}
        for t in nodes:
            for i in self._adj.get(t, ()):
                e = self._edges[i]
                if i in seen or not e.active or e.ta not in nodes or e.tb not in nodes:
                    continue
                seen.add(i)
                if e.kind == "same":
                    if e.ta != e.tb:
                        edges.append((e.ta, e.tb, e))
                else:
                    diffs[i] = e
        for t in tls[1:]:
            if t in nodes:
                v = _Edge()
                v.id, v.kind, v.source, v.score, v.evidence, v.active = None, "same", "human", None, None, 1
                edges.append((tls[0], t, v))
        cut_ids: set = set()
        cut = []

        def components():
            uf = UnionFind()
            for u, v, e in edges:
                if e.id is None or e.id not in cut_ids:
                    uf.union(u, v)
            return {x: uf.find(x) for x in nodes}

        label = components()
        for i in sorted(diffs):
            d = diffs[i]
            if d.source != "human" or label[d.ta] != label[d.tb]:
                continue  # already apart: nothing to cut, and no human path can join them
            root = label[d.ta]
            part = {x for x in nodes if label[x] == root}
            cur = [x for x in edges if x[0] in part and (x[2].id is None or x[2].id not in cut_ids)]
            path = self._human_path(cur, [d.ta], [d.tb])
            if path is not None:
                return _conflict("said_different", [d.evidence] + [e.evidence for e in path],
                                 {"different": d.id, "edges": [e.id for e in path if e.id is not None]}), [], []
            for e in self._min_separation(part, cur, [d.ta], [d.tb]):
                cut_ids.add(e.id)
                cut.append(e)
            label = components()
        if not force:
            for ta, tb in merged:
                c = self._run_checks(ta, tb)
                if c:
                    return c, [], []
        uf = UnionFind()
        for u, v, e in edges:
            if e.id is None or e.id not in cut_ids:
                uf.union(u, v)
        mdiffs = [d for i, d in sorted(diffs.items()) if d.source != "human" and uf.find(d.ta) == uf.find(d.tb)]
        return None, cut, mdiffs

    # ------------------------------------------------------------------ operations
    def say_same(self, a, b, author, source="human", force=False, context=None, ts=None) -> Outcome:
        """All detections of a and b show one object."""
        _check_source(source)
        with self._lock:
            da, db = self._dets_arg(a), self._dets_arg(b)
            payload = {"a": da, "b": db, "force": bool(force), "context": context}
            return self._run("same", source, author, payload, ts,
                             lambda eid: self._plan_same(eid, da, db, source, bool(force)))

    def _plan_same(self, eid, da, db, source, force):
        anchors = self._anchors(da + db)
        tls = list(anchors)
        if len(tls) < 2:
            return "noop", _empty_changes(), None, {}
        if is_human(source):
            conflict, cut, mdiffs = self._plan_human_same(tls, force)
            cut = cut + mdiffs
        else:
            conflict, cut = self._plan_merge([(tls[0], t) for t in tls[1:]], False, False)
        if conflict:
            return "conflict", _empty_changes(), conflict, {}
        for t in tls[1:]:
            self._add_edge("same", anchors[tls[0]], anchors[t], source, None, eid)
        for e in cut:
            self._set_active(e, False, eid)
        delta = self._recompute(set(tls) | {x for e in cut for x in (e.ta, e.tb)})
        return ("applied" if delta["changed"] else "noop"), self._changes(delta), None, {}

    def say_different(self, a, b, author, source="human", odd=None, context=None, ts=None) -> Outcome:
        """No detection of a shows the object of any detection of b."""
        _check_source(source)
        if odd not in (None, "a", "b"):
            raise ValueError("odd must be None, 'a' or 'b'")
        with self._lock:
            da, db = self._dets_arg(a), self._dets_arg(b)
            payload = {"a": da, "b": db, "odd": odd, "context": context}
            return self._run("different", source, author, payload, ts,
                             lambda eid: self._plan_different(eid, da, db, source, odd))

    def _plan_different(self, eid, da, db, source, odd):
        aa, ab = self._anchors(da), self._anchors(db)
        both = sorted(set(aa) & set(ab))
        if both:
            return "conflict", _empty_changes(), _conflict("same_tracklet", (), {"tracklet": both[0]}), {}
        pairs = [(x, y) for x in aa for y in ab][:config.DIFFERENT_MAX_PAIRS]
        cut = []
        ia = {t: self._ident[t] for t in aa if self._ident[t] is not None}
        ib = {t: self._ident[t] for t in ab if self._ident[t] is not None}
        for i in sorted(set(ia.values()) & set(ib.values())):
            S = [t for t, x in ia.items() if x == i]
            T = [t for t, x in ib.items() if x == i]
            conflict, c = self._plan_separation(i, S, T, odd)
            if conflict:
                return "conflict", _empty_changes(), conflict, {}
            cut += c
        for x, y in pairs:
            self._add_edge("different", aa[x], ab[y], source, None, eid)
        for e in cut:
            self._set_active(e, False, eid)
        delta = self._recompute(set(aa) | set(ab) | {x for e in cut for x in (e.ta, e.tb)})
        return ("applied" if delta["changed"] else "noop"), self._changes(delta), None, {}

    def cut(self, at, author, source="human", keep_apart=True, context=None, ts=None) -> Outcome:
        """The detections of at's tracklet from at's time on become a new tracklet (the earlier part keeps the id);
        with keep_apart the two parts are said to be different objects."""
        _check_source(source)
        with self._lock:
            at = self._dets_arg(at)[0]
            payload = {"at": at, "keep_apart": bool(keep_apart), "context": context}
            return self._run("cut", source, author, payload, ts,
                             lambda eid: self._plan_cut(eid, at, bool(keep_apart), source))

    def _plan_cut(self, eid, at, keep_apart, source):
        t = int(self._tl_of[at])
        d = self.dets_of(t)
        f_at = int(self._frame[at])
        later = self._frame[d] >= f_at
        if later.all():
            return "noop", _empty_changes(), None, {}
        earlier_d, later_d = d[~later].copy(), d[later].copy()
        prev = int(earlier_d[-1])
        cut_edges = []
        i = self._ident[t]
        new_node = ("new",)
        ok_e = int(((self._flags[earlier_d] & OUT) == 0).sum())
        ok_l = int(((self._flags[later_d] & OUT) == 0).sum())
        if keep_apart and i is not None and ok_e and ok_l:
            def weights(x):
                return ok_l if x == new_node else ok_e if x == t else self._tracklets[x].n_ok
            conflict, cut_edges = self._plan_separation(i, [t], [new_node], None, (t, f_at, new_node), weights)
            if conflict:
                return "conflict", _empty_changes(), conflict, {}
        old_sid = self._det_identity(later_d)
        c = self._split_tracklet(t, earlier_d, later_d)
        if keep_apart:
            self._add_edge("different", prev, at, source, None, eid)
        for e in cut_edges:
            self._set_active(e, False, eid)
        delta = self._recompute({t, c} | {x for e in cut_edges for x in (e.ta, e.tb)})
        changes = self._changes(delta, later_d, old_sid, cut=[(t, c)])
        return "applied", changes, None, {"boundary": {"parent": t, "child": c, "prev": prev, "at": at}}

    def _planner(self, row, force=False):
        """plan(eid) re-attempting a stored statement with its original payload."""
        p, src = row["payload"], row["source"]
        if row["kind"] == "same" and "a" in p:
            return lambda eid: self._plan_same(eid, p["a"], p["b"], src, bool(p.get("force")) or force)
        if row["kind"] == "different":
            return lambda eid: self._plan_different(eid, p["a"], p["b"], src, p.get("odd"))
        if row["kind"] == "cut":
            return lambda eid: self._plan_cut(eid, p["at"], bool(p.get("keep_apart", True)), src)
        if row["kind"] == "retract":
            target = self.evidence(p["target"])
            return lambda eid: self._plan_retract(eid, target)
        if row["kind"] == "reject":
            return lambda eid: self._plan_reject(eid, p["dets"], REASONS[p["reason"]])
        if row["kind"] == "rename":
            return lambda eid: self._plan_rename(eid, p["anchor"], p["label"])
        if row["kind"] == "unlink":
            return lambda eid: self._plan_unlink(eid, p["edges"])
        if row["kind"] == "same" and not is_human(src):
            if "edges" in p:
                lst = [(int(a), int(b), sc) for a, b, sc in p["edges"]]
                checks = bool(p.get("checks", True))
            else:  # a bulk import row: its own edges
                lst = sorted({(e.a, e.b, e.score) for e in (self._edges[i] for i in self._by_ev.get(row["id"], ()))})
                checks = False
            return lambda eid: self._plan_machine(eid, src, lst, checks)
        raise ValueError(f"a {row['kind']} statement cannot be re-applied")

    def retry(self, evidence_id: int, author, force=False, ts=None) -> Outcome:
        """Re-attempt a statement in `conflict` with its original payload, kind, author and time. The same evidence
        row becomes `applied` (or `noop`), or stays `conflict` with the conflict refreshed; the retry is recorded in
        its result under `retries` (with `ts`, default now). force: a human `same` despite a geometric conflict."""
        with self._lock:
            row = self.evidence(evidence_id)
            if row is None:
                raise KeyError(evidence_id)
            if row["status"] != "conflict":
                raise ValueError(f"evidence {evidence_id} is {row['status']}, not in conflict")
            plan = self._planner(row, force)
            info = {"ts": ts or _now(), "author": author, "force": bool(force)}
            return self._run(row["kind"], row["source"], row["author"], row["payload"], row["ts"], plan,
                             existing=row, retry=info)

    def conflicts(self) -> list[dict]:
        """Statements in `conflict`, newest first."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM evidence WHERE status='conflict' ORDER BY id DESC").fetchall()
        return [self._row_to_evidence(r) for r in rows]

    def _payload_dets(self, row) -> list[int]:
        """The detections a stored statement is about (a retract: those of the statement it withdraws)."""
        p = row["payload"] or {}
        if row["kind"] == "retract":
            target = self.evidence(p.get("target"))
            return self._payload_dets(target) if target and target["kind"] != "retract" else []
        out = list(p.get("a") or []) + list(p.get("b") or []) + list(p.get("dets") or [])
        out += [x for pair in (p.get("anchors") or []) for x in pair]
        out += [x for e in (p.get("edges") or []) if isinstance(e, (list, tuple)) for x in e[:2]]
        for k in ("at", "anchor"):
            if p.get(k) is not None:
                out.append(p[k])
        return [int(d) for d in out]

    def _retry_freed(self, eid, kind, payload, changes) -> None:
        """After statement `eid` applied: retry, oldest first and in the same transaction, every statement in conflict
        it could have freed - its detections lie in a tracklet or identity `changes` touched (or, after a retract, its
        conflict named the withdrawn statement). Repeats while retries apply; each statement is attempted again only
        after something else applied. Results in changes['retried']; the effect of those that applied is merged."""
        named = {payload.get("target")} if kind == "retract" else set()
        version, attempted, last = 0, {}, {}
        while True:
            progress = False
            rows = self._conn.execute("SELECT * FROM evidence WHERE status='conflict' AND id<>? ORDER BY id",
                                      (eid,)).fetchall()
            ids = set(changes["identities"])
            tls = {int(t) for pair in changes["cut"] for t in pair} | set(changes["detached"])
            for r in rows:
                row = self._row_to_evidence(r)
                if attempted.get(row["id"]) == version:
                    continue
                c = (row["result"] or {}).get("conflict") or {}
                said = set(c.get("evidence", []))
                if said & named:
                    pass
                elif c.get("kind") in ("said_same", "said_different"):  # held by human edges: one must have gone
                    if not any(not e.active or e.ta in tls or e.tb in tls
                               for ev in said for e in (self._edges[i] for i in self._by_ev.get(ev, ()))):
                        continue
                else:  # same_tracklet or geometric: its tracklets were cut or its identities changed
                    dets = self._payload_dets(row)
                    cur = {int(t) for t in self._tl_of[np.asarray(dets, np.int64)]} - {-1} if dets else set()
                    if not (cur & tls or (c.get("kind") != "same_tracklet"
                                          and {self._ident.get(t) for t in cur} & ids)):
                        continue
                attempted[row["id"]] = version
                status, ch, conflict, extra = self._planner(row)(row["id"])
                info = {"ts": self._op_ts, "author": None, "force": False, "after": eid}
                if kind == "retract":
                    info["after_retract"] = eid
                self._finish_row(row["id"], status, ch, conflict, extra, row, info)
                last[row["id"]] = status
                if status != "conflict":
                    if row["kind"] == "retract":
                        named.add(row["payload"].get("target"))
                    _merge_changes(changes, ch)
                    version += 1
                    progress = True
                    break  # the touched sets grew: rescan from the oldest
            if not progress:
                break
        changes["retried"] = changes.get("retried", []) + [[i, st] for i, st in sorted(last.items())]

    def _split_tracklet(self, t, earlier_d, later_d) -> int:
        c = self._next_tracklet
        self._next_tracklet += 1
        self._set_meta("next_tracklet", self._next_tracklet)
        self._tl_of[later_d] = c
        self._dirty.add("tracklet_of")
        self._override[t], self._override[c] = earlier_d, later_d
        p = self._tracklets[t]
        r = _Tracklet()
        r.id, r.camera, r.origin, r.identity = c, p.camera, f"cut:{t}", p.identity
        self._tracklets[c] = r
        self._ident[c] = p.identity
        if p.identity is not None:
            self._members[p.identity].add(c)
        self._refresh_tracklet(t)
        self._refresh_tracklet(c)
        moved = []
        for eid in sorted(self._adj.get(t, ())):
            e = self._edges[eid]
            if e.ta == t and self._tl_of[e.a] == c:
                e.ta = c
            if e.tb == t and self._tl_of[e.b] == c:
                e.tb = c
            if t not in (e.ta, e.tb):
                self._adj[t].discard(eid)
            if c in (e.ta, e.tb):
                self._adj[c].add(eid)
                moved.append((e.ta, e.tb, eid))
        self._conn.executemany("UPDATE edges SET ta=?, tb=? WHERE id=?", moved)
        return c

    def _rejoin(self, p, c) -> tuple:
        """Undo a cut: tracklet c (right after p) becomes part of p again. Returns (c's identity, its detections
        in that identity)."""
        dp, dc = self.dets_of(p).copy(), self.dets_of(c).copy()
        oc = self._ident.get(c)
        w = self._tracklets[c].n_ok
        if oc is not None:
            self._members[oc].discard(c)
        self._tl_of[dc] = p
        self._dirty.add("tracklet_of")
        self._override[p] = np.concatenate([dp, dc])
        self._override.pop(c, None)
        self._seg.pop(c, None)
        moved = []
        for eid in sorted(self._adj.pop(c, ())):
            e = self._edges[eid]
            if e.ta == c:
                e.ta = p
            if e.tb == c:
                e.tb = p
            self._adj[p].add(eid)
            moved.append((e.ta, e.tb, eid))
        self._conn.executemany("UPDATE edges SET ta=?, tb=? WHERE id=?", moved)
        del self._tracklets[c]
        del self._ident[c]
        self._conn.execute("DELETE FROM tracklets WHERE id=?", (c,))
        self._refresh_tracklet(p)
        return oc, w

    def reject(self, dets=None, tracklet=None, *, reason, author, source="human", context=None, ts=None) -> Outcome:
        """Flag detections (or a whole tracklet): reason 'not_object' | 'mixed' | 'bad_pose'."""
        _check_source(source)
        if reason not in REASONS:
            raise ValueError(f"reason must be one of {sorted(REASONS)}")
        if (dets is None) == (tracklet is None):
            raise ValueError("give dets or tracklet")
        bit = REASONS[reason]
        with self._lock:
            if tracklet is not None:
                d = np.array(self.dets_of(int(tracklet)), np.int64)
                if len(d) == 0:
                    raise ValueError("empty tracklet")
            else:
                d = np.asarray(self._dets_arg(dets, tracked=False), np.int64)
            d = np.unique(d)
            payload = {"dets": d.tolist(), "tracklet": None if tracklet is None else int(tracklet),
                       "reason": reason, "context": context}
            return self._run("reject", source, author, payload, ts, lambda eid: self._plan_reject(eid, d, bit))

    def _plan_reject(self, eid, d, bit):
        d = np.asarray(d, np.int64)
        self._rejects[eid] = (d, bit)
        new = self._flags[d] | np.uint8(bit)
        ch = new != self._flags[d]
        if not ch.any():
            return "noop", _empty_changes(), None, {}
        special = d[ch]
        old_sid = self._det_identity(special)
        self._flags[special] = new[ch]
        self._dirty.add("flags")
        tls = np.unique(self._tl_of[special])
        tls = tls[tls >= 0].tolist()
        for t in tls:
            self._refresh_tracklet(t)
        delta = self._recompute(tls)
        return "applied", self._changes(delta, special, old_sid), None, {}

    def add_machine_edges(self, rule: str, edges, ts=None, author="machine", checks=True, context=None) -> Outcome:
        """Commit machine `same` edges (a, b, score); each merge runs the checks (the registered geometric ones only
        with checks=True; active `different` edges always block); conflicting edges are skipped and returned in
        changes['skipped']."""
        source = f"machine:{rule}"
        _check_source(source)
        with self._lock:
            lst = [(int(a), int(b), None if s is None else float(s)) for a, b, s in edges]
            if lst:
                self._dets_arg([x for a, b, _ in lst for x in (a, b)], tracked=False)
            payload = {"rule": rule, "edges": [list(e) for e in lst], "checks": bool(checks), "context": context}
            return self._run("same", source, author, payload, ts,
                             lambda eid: self._plan_machine(eid, source, lst, bool(checks)))

    def _plan_machine(self, eid, source, lst, checks):
        m = _Merger(self)
        skipped, added, seeds = [], [], set()
        for a, b, s in lst:
            if max(a, b) >= self.n_det:
                skipped.append([a, b, s, "invalid"])
                continue
            ta, tb = int(self._tl_of[a]), int(self._tl_of[b])
            if ta < 0 or tb < 0 or ta == tb:
                skipped.append([a, b, s, "invalid"])
                continue
            conflict, _ = self._plan_merge([(ta, tb)], False, False, m, geometric=checks)
            if conflict:
                skipped.append([a, b, s, conflict["kind"]])
                continue
            added.append((a, b, s))
            seeds |= {ta, tb}
        for a, b, s in added:
            self._add_edge("same", a, b, source, s, eid)
        delta = self._recompute(seeds)
        changes = self._changes(delta)
        changes["skipped"] = skipped
        return ("applied" if delta["changed"] else "noop"), changes, None, {}

    def retract_edges(self, edge_ids, author, source="human", context=None, ts=None) -> Outcome:
        """Deactivate single MACHINE edges as one logged, retractable statement (kind ``unlink``; its retract
        re-activates them where no active `different` forbids). Human edges go only by retracting their statement."""
        _check_source(source)
        with self._lock:
            ids = sorted({int(i) for i in edge_ids})
            for i in ids:
                e = self._edges.get(i)
                if e is None:
                    raise KeyError(i)
                if e.source == "human":
                    raise ValueError(f"edge {i} is human: retract its statement ({e.evidence}) instead")
            payload = {"edges": ids, "anchors": [[self._edges[i].a, self._edges[i].b] for i in ids],
                       "context": context}
            return self._run("unlink", source, author, payload, ts, lambda eid: self._plan_unlink(eid, ids))

    def _plan_unlink(self, eid, ids):
        es = [self._edges[i] for i in ids if i in self._edges and self._edges[i].active]
        if not es:
            return "noop", _empty_changes(), None, {"deactivated": []}
        for e in es:
            self._set_active(e, False, eid)
        delta = self._recompute({x for e in es for x in (e.ta, e.tb)})
        return ("applied" if delta["changed"] else "noop"), self._changes(delta), None, \
            {"deactivated": [e.id for e in es]}

    # ------------------------------------------------------------------ the detection table
    def _history_path(self, eid) -> Path:
        return self.ws.arrays / "history" / f"detections_{eid}.npz"

    def _reindex(self) -> None:
        order, ids, starts, counts = _segments(self._tl_of, self._frame, self._idx)
        self._order = order
        self._seg = dict(zip(ids.tolist(), zip(starts.tolist(), counts.tolist())))
        self._override = {}
        self._key_sorted = None

    def _touched(self, dets: np.ndarray) -> tuple[list, dict]:
        """(camera names, {camera: [first frame, last frame]}) of some detections."""
        cams, frames = [], {}
        if len(dets):
            c, f = self._cam[dets], self._frame[dets]
            for ci in np.unique(c).tolist():
                ff = f[c == ci]
                cams.append(self.cameras[ci])
                frames[self.cameras[ci]] = [int(ff.min()), int(ff.max())]
        return cams, frames

    def change_detections(self, update=None, retire=None, append=None, tracklet_of_new=None, new_tracklets=None,
                          source_update=None, author="machine", source="machine:detections", context=None,
                          ts=None) -> Outcome:
        """Change the detection table in one atomic, crash-safe statement (evidence kind ``detections``).

        update: {'ids': det ids, and any of 'idx', 'gen', 't', 'clear', 'kept', 'store': new values}; retire: det ids
        flagged RETIRED; append: columns of new detections {'cam', 'frame', 'idx', 't'; 'gen' (0), 'clear' (False),
        'kept' (True), 'store' (0)} - they get ids n_det, n_det+1, ...; tracklet_of_new: tracklet of each appended
        detection (-1 none; an existing tracklet of its camera, or a new id >= meta next_tracklet named in
        new_tracklets = {id: origin}); source_update: top-level keys replaced in source.json (written with the arrays).
        det.npz, tracklet_of, flags and source.json are staged with the arrays generation (roll-forward at open).
        changes['detections'] tells subscribers what to drop (see the module docstring). A retract restores the
        previous table while no later statement uses the appended detections and no later change was made."""
        _check_source(source)
        with self._lock:
            n0 = self.n_det
            upd = dict(update or {})
            uids = np.asarray(upd.pop("ids", []), np.int64).ravel()
            ucols = {}
            for k, v in upd.items():
                if k not in ("idx", "gen", "t", "clear", "kept", "store"):
                    raise ValueError(f"update cannot change {k!r}")
                v = np.asarray(v).ravel()
                if v.shape != uids.shape:
                    raise ValueError(f"update[{k!r}] has {len(v)} values for {len(uids)} ids")
                ucols[k] = v.astype(DET_COLUMNS[k])
            if len(uids) and (uids.min() < 0 or uids.max() >= n0 or len(np.unique(uids)) != len(uids)):
                raise ValueError("update ids must be distinct existing detections")
            rids = np.unique(np.asarray(retire if retire is not None else [], np.int64).ravel())
            if len(rids) and (rids.min() < 0 or rids.max() >= n0):
                raise ValueError("retire: unknown detection")
            app = dict(append or {})
            m = len(np.asarray(app.get("cam", [])))
            acols = {}
            if m:
                for k, dt in DET_COLUMNS.items():
                    if k in app:
                        v = np.asarray(app[k]).ravel()
                    elif k in ("cam", "frame", "idx", "t"):
                        raise ValueError(f"append[{k!r}] is required")
                    else:
                        v = np.full(m, {"gen": 0, "clear": False, "kept": True, "store": STORE_SHARED}[k])
                    if len(v) != m:
                        raise ValueError(f"append[{k!r}] has {len(v)} values, expected {m}")
                    acols[k] = v.astype(dt)
                if acols["cam"].min() < 0 or acols["cam"].max() >= len(self.cameras):
                    raise ValueError("append: camera out of range")
            tl_new = np.full(m, -1, np.int64) if tracklet_of_new is None else np.asarray(tracklet_of_new,
                                                                                          np.int64).ravel()
            if len(tl_new) != m:
                raise ValueError("tracklet_of_new must give one tracklet per appended detection")
            made = {int(k): str(v) for k, v in (new_tracklets or {}).items()}
            for t in made:
                if t in self._tracklets or t < self._next_tracklet:
                    raise ValueError(f"new tracklet {t} must be a new id >= {self._next_tracklet}")
            for t in np.unique(tl_new[tl_new >= 0]).tolist():
                cams = np.unique(acols["cam"][tl_new == t])
                if t in made:
                    if len(cams) != 1:
                        raise ValueError(f"new tracklet {t} would hold detections of several cameras")
                elif t in self._tracklets:
                    if [self.cameras[c] for c in cams.tolist()] != [self._tracklets[t].camera]:
                        raise ValueError(f"tracklet {t} is of camera {self._tracklets[t].camera}")
                else:
                    raise ValueError(f"tracklet {t} does not exist and is not in new_tracklets")
            # keys stay unique; the two stores keep to their idx ranges
            idx = np.concatenate([self._idx, acols["idx"]]) if m else self._idx.copy()
            store = np.concatenate([self._store, acols["store"]]) if m else self._store.copy()
            if "idx" in ucols:
                idx[uids] = ucols["idx"]
            if "store" in ucols:
                store[uids] = ucols["store"]
            changed = np.r_[uids, np.arange(n0, n0 + m)]
            base = config.RECOVER_IDX_BASE
            bad = (store[changed] == STORE_SHARED) & (idx[changed] >= base) | \
                (store[changed] == STORE_RECOVERED) & (idx[changed] < base)
            if bad.any() or (idx[changed] < 0).any():
                raise ValueError(f"idx must be < {base} in the shared stores and >= {base} in the recovered store")
            cam = np.concatenate([self._cam, acols["cam"]]) if m else self._cam
            frame = np.concatenate([self._frame, acols["frame"]]) if m else self._frame
            if m and (frame[n0:].min() < 0 or frame[n0:].max() >= 2 ** 24):
                raise ValueError("frame out of range")
            if len(changed):  # a key is unique within its store and generation (retired ones keep older rows)
                gen = np.concatenate([self._detgen, acols["gen"]]) if m else self._detgen.copy()
                if "gen" in ucols:
                    gen[uids] = ucols["gen"]
                keys = self._det_keys(cam, frame, idx)
                gs = gen.astype(np.int64) * 2 + store
                o = np.lexsort((gs, keys))
                ks, gg = keys[o], gs[o]
                if ((ks[1:] == ks[:-1]) & (gg[1:] == gg[:-1])).any():
                    raise ValueError("two detections would share a (camera, frame, idx) key in one store")
            text = None
            if source_update:
                src = self.ws.source()
                src.update(source_update)
                text = json.dumps(src, indent=2, sort_keys=True)
            payload = {"updated": int(len(uids)), "retired": int(len(rids)), "appended": int(m), "n_before": int(n0),
                       "new_tracklets": sorted(made), "source_keys": sorted(source_update or {}), "context": context}
            return self._run("detections", source, author, payload, ts,
                             lambda eid: self._plan_detections(eid, uids, ucols, rids, acols, m, tl_new, made, text))

    def _plan_detections(self, eid, uids, ucols, rids, acols, m, tl_new, made, text):
        n0 = self.n_det
        hist = {"n0": np.int64(n0), "n1": np.int64(n0 + m), "upd_ids": uids, "ret_ids": rids,
                "ret_prev": (self._flags[rids] & RETIRED) != 0, "new_tl": np.array(sorted(made), np.int64),
                "source_changed": np.bool_(text is not None),
                "source_before": np.array(self.ws.source_json.read_text(encoding="utf-8")
                                          if text is not None else "")}
        for k in ucols:
            hist["upd_" + k] = self._cols[k][uids].copy()
        hp = self._history_path(eid)
        hp.parent.mkdir(parents=True, exist_ok=True)
        tmp = hp.with_name(hp.name + ".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, **hist)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, hp)
        special = np.unique(np.concatenate([uids, rids]))
        old_sid = self._det_identity(special)
        old_tl = set(np.unique(self._tl_of[special]).tolist())
        for k, v in ucols.items():
            self._cols[k][uids] = v
        if m:
            for k in DET_COLUMNS:
                self._cols[k] = np.concatenate([self._cols[k], acols[k]])
            self._tl_of = np.concatenate([self._tl_of, tl_new.astype(np.int32)])
            self._flags = np.concatenate([self._flags, np.zeros(m, np.uint8)])
        self._bind_cols()
        self._flags[rids] |= np.uint8(RETIRED)
        self.n_det = n0 + m
        self._reindex()
        for t, origin in sorted(made.items()):
            r = _Tracklet()
            d = np.flatnonzero(tl_new == t)
            r.id, r.camera, r.origin, r.identity = t, self.cameras[int(acols["cam"][d[0]])], origin, None
            self._tracklets[t] = r
            self._ident[t] = None
            self._next_tracklet = max(self._next_tracklet, t + 1)
        self._set_meta("next_tracklet", self._next_tracklet)
        affected = (old_tl | set(np.unique(tl_new).tolist()) | set(made)) - {-1}
        for t in sorted(affected):
            self._refresh_tracklet(t)
        if text is not None:
            self._source_text = text
            self._dirty.add("source")
        self._dirty |= {"det", "tracklet_of", "flags"}
        delta = self._recompute(affected)
        new = np.arange(n0, n0 + m, dtype=np.int64)
        changes = self._changes(delta, np.concatenate([special, new]),
                                np.concatenate([old_sid, np.full(m, -1, np.int64)]))
        cams, frames = self._touched(np.concatenate([special, new]))
        changes["detections"] = {"n_det": int(self.n_det), "appended": [int(n0), int(n0 + m)], "removed": None,
                                 "updated": uids, "retired": rids, "unretired": np.zeros(0, np.int64),
                                 "cameras": cams, "frames": frames, "source": text is not None,
                                 "tracklets_new": sorted(made), "tracklets_removed": []}
        return "applied", changes, None, {"history": hp.name}

    def _detections_blockers(self, row) -> list:
        """Later statements that keep a detection change from being undone: a later detection change, or any live
        statement or edge that uses a detection it appended."""
        n0 = int(row["payload"]["n_before"])
        out = set()
        for r in self._conn.execute("SELECT * FROM evidence WHERE id>? AND status<>'retracted'", (row["id"],)):
            r = self._row_to_evidence(r)
            if r["kind"] == "detections":
                out.add(r["id"])
            elif r["kind"] != "retract" and any(d >= n0 for d in self._payload_dets(r)):
                out.add(r["id"])
        for e in self._edges.values():
            if e.active and (e.a >= n0 or e.b >= n0):
                out.add(e.evidence)
        return sorted(out)

    def _plan_undetect(self, eid, row):
        """Retract of a detection change: the table, tracklet_of, flags and source.json as before it."""
        target = row["id"]
        self._conn.execute("UPDATE evidence SET status='retracted' WHERE id=?", (target,))
        with np.load(self._history_path(target), allow_pickle=False) as z:
            hist = {k: z[k] for k in z.files}
        n0, n1 = int(hist["n0"]), self.n_det
        uids, rids = hist["upd_ids"].astype(np.int64), hist["ret_ids"].astype(np.int64)
        removed = np.arange(n0, n1, dtype=np.int64)
        cand = set(np.unique(self._tl_of[removed]).tolist()) - {-1}
        special = np.unique(np.concatenate([uids, rids]))
        old_sid = self._det_identity(special)
        rem_sid = self._det_identity(removed)
        old_tl = set(np.unique(self._tl_of[special]).tolist()) - {-1}
        cams, frames = self._touched(np.concatenate([special, removed]))
        for k in DET_COLUMNS:
            self._cols[k] = self._cols[k][:n0].copy()
            if "upd_" + k in hist:
                self._cols[k][uids] = hist["upd_" + k]
        self._bind_cols()
        self._tl_of = self._tl_of[:n0].copy()
        self._flags = self._flags[:n0].copy()
        self._flags[rids] = (self._flags[rids] & np.uint8(~RETIRED & 0xFF)) | \
            np.where(hist["ret_prev"], np.uint8(RETIRED), np.uint8(0)).astype(np.uint8)
        self.n_det = n0
        self._reindex()
        # edges anchored on removed detections (only inactive ones are left: see _detections_blockers) go with them
        dead = [e for e in self._edges.values() if e.a >= n0 or e.b >= n0]
        for e in dead:
            del self._edges[e.id]
            for t in (e.ta, e.tb):
                self._adj.get(t, set()).discard(e.id)
            if e.id in self._by_ev.get(e.evidence, []):
                self._by_ev[e.evidence].remove(e.id)
            if e.cut_by is not None:
                self._by_cut[e.cut_by].discard(e.id)
        if dead:
            self._conn.executemany("DELETE FROM edges WHERE id=?", [(e.id,) for e in dead])
        gone, removed_tl = [], []
        for t in sorted(cand):
            if t in self._tracklets and len(self._dets_of(t)) == 0:
                i = self._ident.pop(t, None)
                if i is not None:
                    self._members[i].discard(t)
                    gone.append(i)
                del self._tracklets[t]
                self._adj.pop(t, None)
                self._conn.execute("DELETE FROM tracklets WHERE id=?", (t,))
                removed_tl.append(t)
        affected = (old_tl | cand) - set(removed_tl)
        for t in sorted(affected):
            self._refresh_tracklet(t)
        if bool(hist["source_changed"]):
            self._source_text = str(hist["source_before"])
            self._dirty.add("source")
        self._dirty |= {"det", "tracklet_of", "flags"}
        delta = self._recompute(affected, gone)
        changes = self._changes(delta, special, old_sid)
        changes["dets"] += int((rem_sid >= 0).sum())
        changes["identities"] = sorted(set(changes["identities"]) | {int(i) for i in rem_sid[rem_sid >= 0]})
        changes["detections"] = {"n_det": int(n0), "appended": None, "removed": [n0, n1], "updated": uids,
                                 "retired": np.zeros(0, np.int64), "unretired": rids, "cameras": cams,
                                 "frames": frames, "source": bool(hist["source_changed"]), "tracklets_new": [],
                                 "tracklets_removed": removed_tl}
        return "applied", changes, None, {}

    def _set_label(self, identity, label) -> None:
        r = self._identities[identity]
        r.label = label
        self._conn.execute("UPDATE identities SET label=? WHERE id=?", (label, identity))

    def rename(self, identity: int, label: str | None, author, source="human", context=None, ts=None) -> Outcome:
        """Name an identity (label None clears it). Logged and retractable; the statement is anchored on one of
        the identity's detections, and a retract restores the previous label if the name is still the one given."""
        _check_source(source)
        with self._lock:
            if identity not in self._identities:
                raise KeyError(identity)
            t = min(self._members[identity])
            d = self._dets_of(t)
            anchor = int(d[np.flatnonzero((self._flags[d] & OUT) == 0)[0]])
            payload = {"identity": int(identity), "label": label, "anchor": anchor, "context": context}
            return self._run("rename", source, author, payload, ts, lambda eid: self._plan_rename(eid, anchor, label))

    def _plan_rename(self, eid, anchor, label):
        t = int(self._tl_of[anchor])
        identity = self._ident.get(t) if t >= 0 else None
        ch = _empty_changes()
        if identity is None:
            return "noop", ch, None, {"previous": None}
        previous = self._identities[identity].label
        if previous == label:
            return "noop", ch, None, {"previous": previous}
        self._set_label(identity, label)
        ch["identities"] = [int(identity)]
        return "applied", ch, None, {"previous": previous}

    def retract(self, evidence_id: int, author, source="human", context=None, ts=None) -> Outcome:
        """Withdraw a statement (see docs/REDESIGN.md section 5)."""
        _check_source(source)
        with self._lock:
            row = self.evidence(evidence_id)
            if row is None:
                raise KeyError(evidence_id)
            if is_human(row["source"]) and not is_human(source):
                raise PermissionError("human evidence can only be retracted by a human")
            if row["kind"] == "detections" and row["status"] == "applied":
                blockers = self._detections_blockers(row)
                if blockers:
                    raise ValueError(f"detections.depended_on: later statements use the detections this change made "
                                     f"or changed them again: evidence {blockers[:20]}")
            if row["kind"] == "retract" and row["status"] == "applied":
                target = self.evidence(row["payload"]["target"])
                if target and target["kind"] == "detections":
                    raise ValueError("detections.not_reapplicable: make the detection change again instead")
                if target and any(d >= self.n_det for d in self._payload_dets(target)):
                    raise ValueError("detections.gone: the statement names detections that were removed")
            payload = {"target": int(evidence_id), "context": context}
            return self._run("retract", source, author, payload, ts, lambda eid: self._plan_retract(eid, row),
                             retracts=int(evidence_id))

    def _plan_unretract(self, eid, row):
        """Withdraw the retract `row`: the statement it withdrew is applied again through the retry path (its row
        becomes applied, or conflict if it no longer fits)."""
        ch = _empty_changes() | {"retried": [], "reapplied": []}
        if row["status"] == "retracted":
            return "noop", ch, None, {}
        self._conn.execute("UPDATE evidence SET status='retracted' WHERE id=?", (row["id"],))
        target = self.evidence(row["payload"]["target"])
        if row["status"] != "applied" or target is None or target["status"] != "retracted":
            return "applied", ch, None, {}
        status, tch, conflict, extra = self._planner(target)(target["id"])
        self._finish_row(target["id"], status, tch, conflict, extra, target,
                         {"ts": self._op_ts, "author": None, "force": False, "after_retract": eid})
        _merge_changes(ch, tch)
        ch["reapplied"] = [[target["id"], status]]
        return "applied", ch, None, {}

    def _plan_retract(self, eid, row):
        target = row["id"]
        if row["kind"] == "retract":
            return self._plan_unretract(eid, row)
        if row["kind"] == "detections" and row["status"] == "applied":
            return self._plan_undetect(eid, row)
        if row["status"] == "retracted":
            return "noop", _empty_changes() | {"retried": []}, None, {}

        def mark():
            self._conn.execute("UPDATE evidence SET status='retracted' WHERE id=?", (target,))

        if row["status"] not in ("applied", "noop"):
            mark()
            return "applied", _empty_changes() | {"retried": []}, None, {}
        if row["kind"] == "rename":
            mark()
            ch = _empty_changes() | {"retried": []}
            p = row["payload"]
            t = int(self._tl_of[p["anchor"]])
            i = self._ident.get(t) if t >= 0 else None
            if row["status"] == "applied" and i is not None and self._identities[i].label == p["label"]:
                self._set_label(i, (row["result"] or {}).get("previous"))
                ch["identities"] = [i]
            return "applied", ch, None, {}
        own = [self._edges[i] for i in self._by_ev.get(target, ()) if self._edges[i].active]
        own_ids = {e.id for e in own}
        cand = sorted((self._edges[i] for i in self._by_cut.get(target, ()) if not self._edges[i].active),
                      key=lambda e: e.id)
        seeds = {x for e in own + cand for x in (e.ta, e.tb)}
        elig_after = {}
        special, new_flags = None, None
        if row["kind"] == "reject":
            d = np.asarray(row["payload"]["dets"], np.int64)
            new_flags = self._flags[d] & np.uint8(RETIRED)
            for other, (od, bit) in self._rejects.items():
                if other != target:
                    new_flags[np.isin(d, od)] |= np.uint8(bit)
            special = d[new_flags != self._flags[d]]
            tmp = self._flags.copy()
            tmp[d] = new_flags
            for t in np.unique(self._tl_of[special]).tolist():
                if t >= 0:
                    seeds.add(t)
                    elig_after[t] = bool(((tmp[self.dets_of(t)] & OUT) == 0).any())
        newly = {t for t, e in elig_after.items() if e and not self._eligible(t)}

        def eligible(t):
            return elig_after.get(t, self._eligible(t))

        rejoin = None
        bnd = (row["result"] or {}).get("boundary") if row["kind"] == "cut" else None
        if bnd:
            p, c, prev, at = bnd["parent"], bnd["child"], bnd["prev"], bnd["at"]
            if p in self._tracklets and c in self._tracklets:
                seeds |= {p, c}
                dp, dc = self.dets_of(p), self.dets_of(c)
                intact = len(dp) and len(dc) and int(dp[-1]) == prev and int(dc[0]) == at
                direct = any(self._edges[i].other(c) == p and self._edges[i].active and i not in own_ids
                             for i in self._adj.get(c, ()))
                if intact and not direct and eligible(p) == eligible(c):
                    rejoin = (p, c)
        # base groups: the region's components over the edges that stay
        region = set(seeds)
        for t in list(seeds):
            i = self._ident.get(t)
            if i is not None:
                region |= self._members[i]
        base: dict = {}
        for t in sorted(region):
            if t in base:
                continue
            if not eligible(t) or t in newly:
                base[t] = ("t", t)
                continue
            comp, q = {t}, [t]
            while q:
                u = q.pop()
                for i in self._adj.get(u, ()):
                    e = self._edges[i]
                    if not e.active or e.kind != "same" or i in own_ids:
                        continue
                    v = e.other(u)
                    if v not in comp and eligible(v) and v not in newly:
                        comp.add(v)
                        q.append(v)
            for x in comp:
                base[x] = ("b", t)
        m = _Merger(self, base, skip=own_ids)
        activate, deactivate = [], []
        if rejoin and eligible(rejoin[0]):
            r1, r2 = m.find(rejoin[0]), m.find(rejoin[1])
            if r1 != r2:
                if m.differents(r1, r2):
                    rejoin = None
                else:
                    m.union(r1, r2)
        incident = sorted({i for t in newly for i in self._adj.get(t, ())
                           if self._edges[i].active and self._edges[i].kind == "same" and i not in own_ids})
        for i in incident:  # human edges that become effective again
            e = self._edges[i]
            if e.source != "human" or not (eligible(e.ta) and eligible(e.tb)):
                continue
            r1, r2 = m.find(e.ta), m.find(e.tb)
            if r1 == r2:
                continue
            diffs = m.differents(r1, r2)
            hd = [x for x in diffs if x.source == "human"]
            if hd:
                return "conflict", _empty_changes() | {"retried": []}, _conflict(
                    "said_different", [x.evidence for x in hd], {"edges": [x.id for x in hd]}), {}
            deactivate += diffs
            m.skip.update(x.id for x in diffs)
            m.union(r1, r2)
        for e in cand:  # differents this statement had overridden
            if e.kind == "different" and (not (eligible(e.ta) and eligible(e.tb)) or m.find(e.ta) != m.find(e.tb)):
                activate.append(e)
                m.extra.add(e.id)
        machine = sorted([self._edges[i] for i in incident if self._edges[i].source != "human"]
                         + [e for e in cand if e.kind == "same"], key=lambda e: e.id)
        for e in machine:
            is_cand = not e.active
            if not (eligible(e.ta) and eligible(e.tb)):
                if is_cand:
                    activate.append(e)
                continue
            r1, r2 = m.find(e.ta), m.find(e.tb)
            if r1 != r2 and m.differents(r1, r2):
                if not is_cand:
                    deactivate.append(e)
                continue
            if r1 != r2:
                m.union(r1, r2)
            if is_cand:
                activate.append(e)
        # apply
        old_sid = None
        if special is not None or rejoin:
            parts = [special] if special is not None else []
            if rejoin:
                parts.append(np.array(self.dets_of(rejoin[1]), np.int64))
            special = np.unique(np.concatenate(parts))
            old_sid = self._det_identity(special)
        mark()
        for e in own:
            self._set_active(e, False, eid)
        gone, credit = (), ()
        if row["kind"] == "reject":
            self._rejects.pop(target, None)
            self._flags[d] = new_flags
            self._dirty.add("flags")
            for t in elig_after:
                self._refresh_tracklet(t)
        if rejoin:
            oc, w = self._rejoin(*rejoin)
            gone, credit = (oc,), ((rejoin[0], oc, w),)
            seeds.discard(rejoin[1])
        for e in activate:
            self._set_active(e, True, None)
        for e in deactivate:
            self._set_active(e, False, eid)
        seeds |= {x for e in activate + deactivate for x in (e.ta, e.tb)}
        delta = self._recompute(seeds, gone, credit)
        extra = {"rejoined": list(rejoin) if rejoin else None, "reactivated": [e.id for e in activate],
                 "deactivated": sorted(e.id for e in own + deactivate)}
        changes = self._changes(delta, special, old_sid)
        return "applied", changes, None, extra

    # ------------------------------------------------------------------ rebuild / verify
    def _scratch(self):
        """Identities from scratch over eligible tracklets and active `same` edges, ids kept by overlap."""
        uf = UnionFind()
        elig = [t for t in self._tracklets if self._eligible(t)]
        for t in elig:
            uf.add(t)
        for e in self._edges.values():
            if e.active and e.kind == "same" and self._eligible(e.ta) and self._eligible(e.tb):
                uf.union(e.ta, e.tb)
        groups = defaultdict(list)
        for t in elig:
            groups[uf.find(t)].append(t)
        comps = sorted((sorted(g) for g in groups.values()), key=lambda c: c[0])
        ids, nxt, _ = _assign_ids(comps, self._ident.get, lambda t: self._tracklets[t].n_ok, self._next_identity)
        return comps, ids, nxt

    def rebuild(self) -> int:
        """Recompute identities from tracklets and active edges from scratch and store them (no evidence row).
        Returns the number of tracklets whose identity changed (0 when the incremental state was right)."""
        with self._lock:
            comps, ids, nxt = self._scratch()
            new_of = {t: cid for cid, comp in zip(ids, comps) for t in comp}
            changed = [t for t in self._tracklets if self._ident.get(t) != new_of.get(t)]
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                self._next_identity = nxt
                old = dict(self._identities)
                self._identities, self._members = {}, defaultdict(set)
                for t, r in self._tracklets.items():
                    r.identity = self._ident[t] = new_of.get(t)
                for cid, comp in zip(ids, comps):
                    r = old.get(cid) or _Identity()
                    if cid not in old:
                        r.id, r.cls, r.label = cid, config.DEFAULT_CLS, None
                    self._identity_record(r, comp)
                    self._identities[cid] = r
                    self._members[cid] = set(comp)
                self._conn.execute("DELETE FROM identities")
                self._conn.executemany("INSERT INTO identities VALUES (?,?,?,?,?,?,?,?)",
                                       [r.row() for r in self._identities.values()])
                self._conn.executemany("UPDATE tracklets SET identity=? WHERE id=?",
                                       [(new_of.get(t), t) for t in changed])
                self._set_meta("next_identity", nxt)
                self._conn.execute("COMMIT")
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                self._load()
                raise
            return len(changed)

    def verify(self) -> bool:
        """Assert that the incremental state equals a rebuild from scratch, that memory equals the files, and the
        invariants hold. Raises AssertionError listing the problems."""
        with self._lock:
            bad: list[str] = []
            comps, ids, _ = self._scratch()
            new_of = {t: cid for cid, comp in zip(ids, comps) for t in comp}
            for t in self._tracklets:
                if self._ident.get(t) != new_of.get(t):
                    bad.append(f"tracklet {t}: identity {self._ident.get(t)} != rebuilt {new_of.get(t)}")
            if set(self._identities) != set(ids):
                bad.append(f"identity ids differ from rebuild: {sorted(set(self._identities) ^ set(ids))[:10]}")
            for cid, comp in zip(ids, comps):
                if set(comp) != self._members.get(cid, set()):
                    bad.append(f"identity {cid}: members differ")
            # arrays on disk and per-tracklet statistics
            if not np.array_equal(np.load(self.ws.tracklet_of_npy), self._tl_of):
                bad.append("tracklet_of.npy differs from memory")
            if not np.array_equal(np.load(self.ws.flags_npy), self._flags):
                bad.append("flags.npy differs from memory")
            with np.load(self.ws.det_npz, allow_pickle=False) as z:
                for k, v in self._cols.items():
                    disk = z[k] if k in z.files else np.zeros(len(z["cam"]), v.dtype)
                    if not np.array_equal(disk, v):
                        bad.append(f"det.npz column {k} differs from memory")
            if not (len(self._tl_of) == len(self._flags) == self.n_det == len(self._cam)):
                bad.append("detection arrays of different lengths")
            order, sids, starts, counts = _segments(self._tl_of, self._frame, self._idx)
            stats = _segment_stats(order, starts, counts, self._t, self._frame, self._clear, self._flags)
            if set(sids.tolist()) - set(self._tracklets):
                bad.append("detections in unknown tracklets")
            for i, t in enumerate(sids.tolist()):
                r = self._tracklets.get(t)
                if r is None:
                    continue
                for k in STAT_FIELDS:
                    if getattr(r, k) != int(stats[k][i]):
                        bad.append(f"tracklet {t}: {k} {getattr(r, k)} != {int(stats[k][i])}")
                if not np.array_equal(self.dets_of(t), order[starts[i]:starts[i] + counts[i]]):
                    bad.append(f"tracklet {t}: dets_of differs from the arrays")
            # flags = retired | applied rejections
            want = self._flags & np.uint8(RETIRED)
            for od, bit in self._rejects.values():
                want[od] |= np.uint8(bit)
            if not np.array_equal(want, self._flags):
                bad.append("flags differ from the applied rejections")
            # identities cache and invariants
            for cid, r in self._identities.items():
                x = _Identity()
                self._identity_record(x, self._members.get(cid, ()))
                for k in ("n", "n_clear", "t0", "t1", "n_tracklets"):
                    if getattr(r, k) != getattr(x, k):
                        bad.append(f"identity {cid}: {k} {getattr(r, k)} != {getattr(x, k)}")
                if r.n <= 0:
                    bad.append(f"identity {cid} has no detection")
            for t, r in self._tracklets.items():
                if not self._eligible(t) and self._ident.get(t) is not None:
                    bad.append(f"tracklet {t} has no unflagged detection but identity {self._ident[t]}")
            for e in self._edges.values():
                if e.ta != self._tl_of[e.a] or e.tb != self._tl_of[e.b]:
                    bad.append(f"edge {e.id}: ta/tb do not follow their anchors")
                if e.ta == e.tb and e.active:  # an undone cut leaves its own inactive `different` inside one
                    bad.append(f"active edge {e.id} inside one tracklet")
                if e.id not in self._adj.get(e.ta, ()) or e.id not in self._adj.get(e.tb, ()):
                    bad.append(f"edge {e.id} missing from adjacency")
                if (e.active and e.kind == "different" and self._ident.get(e.ta) is not None
                        and self._ident.get(e.ta) == self._ident.get(e.tb)):
                    bad.append(f"active different edge {e.id} inside identity {self._ident[e.ta]}")
            # database equals memory
            c = self._conn
            db_tl = {r[0]: r for r in c.execute("SELECT * FROM tracklets")}
            if db_tl != {t: r.row() for t, r in self._tracklets.items()}:
                bad.append("tracklets table differs from memory")
            db_id = {r[0]: r for r in c.execute("SELECT * FROM identities")}
            if db_id != {i: r.row() for i, r in self._identities.items()}:
                bad.append("identities table differs from memory")
            db_e = {r[0]: r for r in c.execute("SELECT * FROM edges")}
            mem_e = {e.id: tuple(getattr(e, k) for k in _Edge.__slots__) for e in self._edges.values()}
            if db_e != mem_e:
                bad.append("edges table differs from memory")
            if self._tracklets and self._next_tracklet <= max(self._tracklets):
                bad.append("next_tracklet not above every tracklet id")
            if self._identities and self._next_identity <= max(self._identities):
                bad.append("next_identity not above every identity id")
            if bad:
                raise AssertionError("state verification failed:\n" + "\n".join(bad[:50]))
            return True

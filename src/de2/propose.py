"""Machine proposals over the state (docs/REDESIGN.md, section 7). Pure functions: nothing here writes, except
``auto_attach``, which commits through ``State.add_machine_edges('attach', ...)``.

* ``attach(state, tracklet)`` - identities measured in 3D during the tracklet's life whose projected pose the
  tracklet's detections match. Ported from the old engine's projection vote (``data_engine.solve.recover.
  projection_attach``): at every instant both have, the identity's measured body joints are projected into the
  tracklet's camera and compared joint by joint with the detection's keypoints, within
  max(ATTACH_PIXEL_FLOOR, ATTACH_DIAGONAL_SHARE x box diagonal) in 1280-scale pixels.
* ``links(state, identity)`` - identities that could be the same object at another time, or tracked twice at the
  same time; ranked by motion and appearance with the old ``link_ranking`` likelihood ratios.
* ``unattached(state)`` - sizeable tracklets alone in their identity, with their attach candidates.
"""
from __future__ import annotations

import json
import math
import threading
import weakref
from pathlib import Path

import numpy as np

from . import config
from .geometry3d import BODY, INCH, Geometry
from .state import BAD_POSE, OUT, State


# --------------------------------------------------------------------------- attach
# Called between the candidates an attach measures: background callers (de2.edits' follow-up) set it to wait while
# an answer is being applied (de2.edits.pause_for_answers); nothing by default.
PAUSE = None


def _tracklet_obs(state: State, tracklet: int):
    """The tracklet's usable detections: one per instant (time order), with t >= 0 and no flag."""
    d = np.asarray(state.dets_of(int(tracklet)), np.int64)
    t = state.det["t"][d]
    fl = state.flags[d]
    keep = (t >= 0) & ((fl & (OUT | BAD_POSE)) == 0)
    d, t = d[keep], t[keep]
    if len(t):
        first = np.r_[True, t[1:] != t[:-1]]
        d, t = d[first], t[first]
    return d, t.astype(np.int64)


def _human_different(state: State, tracklet: int, own: int | None, other: int) -> bool:
    if own is None:
        return False
    for e in state.edges_between(own, other, "different"):
        if e["source"] == "human" and tracklet in (e["ta"], e["tb"]):
            return True
    return False


def _overlapping(state: State, g: Geometry, t0: int, t1: int) -> list[int]:
    idx = _index(state, g, geometry=False)  # time spans only: no identity's positions are triangulated for this
    with state.lock:  # the index's updates are applied under the State's lock
        sel = idx.valid & (idx.t0 <= t1) & (idx.t1 >= t0) & (idx.n_tracklets >= 2)
        return idx.ids[sel].tolist()


def _vote(g: Geometry, c: int, d: np.ndarray, joints: np.ndarray):
    """Per instant: comparable (bool), match (bool). d (n,) detections of camera c, joints (n, 17, 3) metres."""
    cam = g.cams[c]
    projected = cam.project(joints[:, BODY].astype(np.float64) / INCH)  # (n, 12, 2) native px
    inside = np.isfinite(projected).all(axis=-1) & (projected[..., 0] >= 0) & \
        (projected[..., 0] < cam.native_width) & (projected[..., 1] >= 0)
    kp = np.asarray(g.kp[d], np.float64)[:, BODY]
    box = np.asarray(g.boxes[d], np.float64)
    common = inside & (kp[:, :, 2] >= config.JOINT_PEAK)
    distance = np.linalg.norm(np.nan_to_num(projected) - kp[:, :, :2], axis=-1) * cam.to_cvat
    diagonal = np.hypot(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]) * cam.to_cvat
    gate = np.maximum(config.ATTACH_PIXEL_FLOOR, config.ATTACH_DIAGONAL_SHARE * diagonal)
    agree = (common & (distance <= gate[:, None])).sum(axis=1)
    n_common = common.sum(axis=1)
    comparable = n_common >= config.ATTACH_MIN_JOINTS
    match = comparable & (agree >= np.maximum(config.ATTACH_MIN_JOINTS, config.ATTACH_AGREE_SHARE * n_common))
    return comparable, match


def attach(state: State, tracklet: int, limit: int = 5, candidates=None, exclude=()) -> list[dict]:
    """Identities whose projected 3D pose the tracklet's detections match:
    ``[{identity, score, n_compared, n_match, anchor: [tracklet det, identity det]}]``, best first (most matching
    instants, then score = n_match / n_compared). The tracklet's own identity is a candidate (measured without the
    tracklet) when it holds other tracklets. Excluded: identities with a detection in the tracklet's camera at
    TWO_POSES_MIN_INSTANTS instants or more that is not a double detection of the tracklet's, and identities with
    an active human ``different`` to the tracklet. ``exclude``: identities not to measure at all (de2.edits: the
    group's own identity and those a person said it is not - measuring the own one triangulates the identity without
    the tracklet, the slow part of an attach)."""
    g = Geometry.of(state)
    tracklet = int(tracklet)
    summary = state.tracklet_summary(tracklet)
    c = state.cameras.index(summary["camera"])
    if g.cams[c] is None:
        return []
    d, t = _tracklet_obs(state, tracklet)
    if not len(d):
        return []
    t0, t1 = int(t[0]), int(t[-1])
    own = state.identity_of(tracklet)
    cands = _overlapping(state, g, t0, t1) if candidates is None else list(candidates)
    skip = {int(x) for x in exclude}
    out = []
    for i in cands:
        if int(i) in skip:
            continue
        if PAUSE is not None:
            PAUSE()
        if i == own:
            rest = [x for x in state.tracklets_of(i) if x != tracklet]
            if not rest:
                continue
            p = g.group_positions(rest, t0, t1)
        else:
            p = g.positions(i, t0, t1)
        if not len(p):
            continue
        usable = np.isfinite(p.joints[:, BODY, 0]).sum(axis=1) >= config.ATTACH_MIN_BODY_JOINTS
        common, ia, ib = np.intersect1d(t, p.t, assume_unique=True, return_indices=True)
        if not len(common):
            continue
        theirs = p.dets[ib, c]
        occupied = theirs >= 0
        n_overlap = 0
        if occupied.any():
            o = np.flatnonzero(occupied)
            double, gap = g.view_gap(d[ia[o]], theirs[o])
            n_overlap = int((~double).sum())
            if n_overlap >= config.APART_MIN_INSTANTS and float(np.median(gap[~double])) > config.VIEW_APART_HEIGHTS:
                continue  # seen apart in this camera: two objects
        sel = ~occupied & usable[ib]
        if not sel.any():
            continue
        comparable, match = _vote(g, c, d[ia[sel]], p.joints[ib[sel]])
        n_compared, n_match = int(comparable.sum()), int(match.sum())
        if not n_compared:
            continue
        if _human_different(state, tracklet, own, i):
            continue
        k = np.flatnonzero(match)
        anchor = None
        if len(k):
            row = ib[sel][k[len(k) // 2]]
            other = [int(x) for x in p.dets[row] if x >= 0]
            anchor = [int(d[ia[sel]][k[len(k) // 2]]), other[0]] if other else None
        out.append({"identity": int(i), "score": round(n_match / n_compared, 4), "n_compared": n_compared,
                    "n_match": n_match, "n_overlap": n_overlap, "anchor": anchor})
    out.sort(key=lambda x: (-x["n_match"], -x["score"], x["identity"]))
    return out[:limit] if limit else out


def decisive(cands: list[dict]) -> bool:
    """Is the best attach candidate unique and clearly above the second (config ATTACH_*)?"""
    if not cands:
        return False
    best = cands[0]
    if best["n_match"] < config.ATTACH_MIN_INSTANTS or best["score"] < config.ATTACH_MIN_SCORE \
            or best["anchor"] is None or best["n_overlap"]:
        return False
    if len(cands) > 1:
        second = cands[1]
        # the runner-up's matches as a share of the best's comparisons: one that matches often is a rival even when
        # it was compared at few instants
        rival = second["n_match"] / max(best["n_compared"], 1)
        if best["score"] - max(rival, second["score"] if second["n_match"] >= config.ATTACH_MIN_INSTANTS else 0.0) \
                < config.ATTACH_MIN_MARGIN:
            return False
    return True


def auto_attach(state: State, tracklets, author: str = "machine") -> dict:
    """Attach each tracklet to its decisive candidate (one ``add_machine_edges('attach', ...)`` commit). Returns
    ``{attached: [{tracklet, identity, score}], open: [{tracklet, candidates}], skipped, outcome}``."""
    edges, attached, still = [], [], []
    for tl in sorted({int(x) for x in tracklets}):
        own = state.identity_of(tl)
        if own is None:
            continue
        cands = [x for x in attach(state, tl) if x["identity"] != own]
        if decisive(cands):
            best = cands[0]
            edges.append((best["anchor"][0], best["anchor"][1], best["score"]))
            attached.append({"tracklet": tl, "identity": best["identity"], "score": best["score"]})
        else:
            still.append({"tracklet": tl, "candidates": cands})
    outcome = state.add_machine_edges("attach", edges, author=author) if edges else None
    skipped = (outcome.changes.get("skipped", []) if outcome else [])
    if skipped:
        from .grouping.decide import raise_refused  # refused as looking different: a suspicion (grouping.decide)
        raise_refused(state, [(a, b, k) for a, b, _s, k in skipped], author)
        bad = {(a, b) for a, b, _, _ in skipped}
        keep = []
        for (a, b, _), item in zip(edges, attached):
            if (a, b) in bad:
                still.append({"tracklet": item["tracklet"], "candidates": [], "skipped": True})
            else:
                keep.append(item)
        attached = keep
    return {"attached": attached, "open": still, "skipped": skipped, "outcome": outcome}


def unattached(state: State, min_clear: int = config.UNATTACHED_MIN_CLEAR, limit: int | None = None,
               candidates: int = 5) -> list[dict]:
    """Tracklets alone in their identity with >= min_clear clear detections, largest first, each with its attach
    candidates: ``[{tracklet, identity, n_clear, candidates}]``."""
    rows = []
    for r in state.identities(min_clear=min_clear):
        if r["n_tracklets"] == 1:
            tl = state.tracklets_of(r["id"])[0]
            rows.append((r["n_clear"], tl, r["id"]))
    rows.sort(key=lambda x: (-x[0], x[1]))
    if limit is not None:
        rows = rows[:limit]
    return [{"tracklet": tl, "identity": i, "n_clear": n, "candidates": attach(state, tl, limit=candidates)}
            for n, tl, i in rows]


# --------------------------------------------------------------------------- links

class _Index:
    """Per-identity summaries for the proposers: time span, first / last measured position, and which appearance
    vectors (de2.appearance, per model) each identity holds. Built once, then updated for the identities each
    operation names (the Geometry forwards its outcomes: ``Geometry.follow``).

    Lock order: the listener only queues identity ids (under self._lock, which is never held while calling out).
    ``refresh`` warms the Geometry summaries it needs without any lock, then applies the update holding the State's
    lock (``State.lock``, taken first as every operation does) and then self._lock."""

    def __init__(self, state: State, g: Geometry):
        self.st, self.g = state, g
        self._lock = threading.Lock()
        self._pending: set = set()
        self._geo_pending: set = set()  # identities whose 3D summary is still to be read again (refresh)
        self._built = False
        self.vectors = _load_vectors(state)  # model -> (det, vec (k, D), cam, t)
        self._groups: dict = {}  # model -> (tracklet of each vector, order by tracklet, sorted tracklets)
        self._presums: dict = {}  # model -> (tracklets of the vectors, usable, tracklets, sums) read before the lock
        self.app: dict[str, dict] = {m: {} for m in self.vectors}  # model -> identity -> vector indices (time order)
        self._pooled_vec: dict[str, dict] = {m: {} for m in self.vectors}  # model -> identity -> unit pooled mean
        self._pooled_cache: dict = {}
        self._alloc(0)
        g.follow(self._on_outcome)

    # ------------------------------------------------------------------ storage
    def _alloc(self, n: int) -> None:
        self.ids = np.full(n, -1, np.int64)
        self.valid = np.zeros(n, bool)
        self.t0 = np.zeros(n, np.int64)
        self.t1 = np.full(n, -1, np.int64)
        self.n_clear = np.zeros(n, np.int64)
        self.n_tracklets = np.zeros(n, np.int64)
        self.first_t = np.full(n, -1, np.int64)
        self.last_t = np.full(n, -1, np.int64)
        self.first = np.full((n, 3), np.nan)
        self.last = np.full((n, 3), np.nan)
        self.pos_of: dict[int, int] = {}
        self._size = 0

    def _row(self, identity: int) -> int:
        k = self.pos_of.get(identity)
        if k is not None:
            return k
        if self._size == len(self.ids):  # grow by doubling
            cap = max(64, 2 * len(self.ids))
            for name in ("ids", "valid", "t0", "t1", "n_clear", "n_tracklets", "first_t", "last_t", "first", "last"):
                old = getattr(self, name)
                new = np.empty((cap,) + old.shape[1:], old.dtype)
                new[:len(old)] = old
                fill = {"ids": -1, "valid": False, "t1": -1, "first_t": -1, "last_t": -1, "first": np.nan,
                        "last": np.nan}.get(name, 0)
                new[len(old):] = fill
                setattr(self, name, new)
        k = self._size
        self._size += 1
        self.pos_of[identity] = k
        self.ids[k] = identity
        return k

    @property
    def pooled(self) -> dict:
        """model -> (positions k, unit pooled mean vectors) of every identity with vectors."""
        out = {}
        for model, vecs in self._pooled_vec.items():
            c = self._pooled_cache.get(model)
            if c is None:
                ks = [self.pos_of[i] for i in vecs if i in self.pos_of]
                mat = np.array([vecs[i] for i in vecs if i in self.pos_of], np.float32).reshape(len(ks), -1)
                c = self._pooled_cache[model] = (np.array(ks, np.int64), mat)
            out[model] = c
        return out

    # ------------------------------------------------------------------ updates
    def _on_outcome(self, outcome) -> None:
        ch = outcome.changes or {}
        if ch.get("reset") == "closed":
            with _indexes_lock:
                if _indexes.get(self.st) is self:
                    del _indexes[self.st]
            return
        if outcome.status == "reset" or "detections" in ch:  # rebuilt (vectors re-read) on next use
            with self._lock:
                self._built = False
                self._reload_vectors = True
            return
        ids = set(ch.get("identities", ())) | {i for i, _, _ in ch.get("ranges", ())}
        if ids:
            with self._lock:
                self._pending |= {int(i) for i in ids}

    def refresh(self, geometry: bool = True) -> None:
        """Bring the index up to date with the operations since. ``geometry=False`` (propose.attach: it needs only
        the identities' time spans) updates the spans now and leaves the 3D summaries of the identities touched -
        the slow part: their positions triangulated again - for the next full refresh (propose.links)."""
        with self._lock:
            pending, built = set(self._pending), self._built
            geo = set(self._geo_pending) if geometry else set()
        if built and not pending and not geo:
            return
        # the Geometry summaries (positions) first, without any lock: the slow part on first use
        for i in ((pending | geo) if built and geometry else [] if built else [r["id"] for r in self.st.identities()]):
            try:
                self.g.summary(int(i))
            except KeyError:
                pass
        if getattr(self, "_reload_vectors", False):
            self._reload_vectors = False
            vectors = _load_vectors(self.st)
            with self._lock:
                self.vectors = vectors
                self._groups = {}
                self.app = {m: {} for m in vectors}
                self._pooled_vec = {m: {} for m in vectors}
                self._pooled_cache = {}
        if not built:  # every vector read once, per tracklet, without any lock (checked again under the lock)
            for m in list(self.vectors):
                tl = self._grouping(m)[0].copy()
                usable = self._usable(m)
                self._presums[m] = (tl, usable) + self._tracklet_sums(m, usable)
        with self.st.lock:
            with self._lock:
                pending, built = self._pending, self._built
                self._pending, self._built = set(), True
                if geometry or not built:
                    pending |= self._geo_pending
                    self._geo_pending = set()
                else:
                    self._geo_pending |= pending
            if built:
                self._update(pending, initial=False, geometry=geometry)
                return
            self._alloc(0)
            for m in self.vectors:
                self.app[m], self._pooled_vec[m] = {}, {}
            every = sorted({r["id"] for r in self.st.identities()} | pending)
        # The first build reads every identity: in batches, each under the State's lock, so that page reads and
        # answers are never held up for long (felix: 13,900 identities took minutes under one lock). An identity an
        # operation touches after its batch is queued by _on_outcome and read again by the next refresh.
        import time
        for k in range(0, len(every), config.PROPOSE_BUILD_BATCH):
            a = time.perf_counter()
            with self.st.lock:
                self._update(set(every[k:k + config.PROPOSE_BUILD_BATCH]), initial=True, geometry=True)
            # threading.RLock is not fair and a woken waiter still needs the GIL: a short sleep let this thread take
            # the lock back before the waiter ran (felix: a page read waited 122 s). Rest as long as the batch held it.
            time.sleep(max(0.02, time.perf_counter() - a))
        self._presums.clear()

    def positions(self, identity: int, t0=None, t1=None):
        return self.g.positions(int(identity), t0, t1)

    def _update(self, ids: set, initial: bool = False, geometry: bool = True) -> None:
        """Re-read the given identities (holding the State's lock); without ``geometry`` their first / last measured
        positions are left as they were (refresh keeps them pending)."""
        st, g = self.st, self.g
        members = {}
        for i in sorted(ids):
            try:
                r = st.identity_summary(i)
            except KeyError:
                k = self.pos_of.pop(i, None)
                if k is not None:
                    self.valid[k] = False
                continue
            k = self._row(i)
            self.valid[k] = True
            self.t0[k], self.t1[k], self.n_clear[k], self.n_tracklets[k] = r["t0"], r["t1"], r["n_clear"], \
                r["n_tracklets"]
            members[i] = st.tracklets_of(i)
            if not geometry:
                continue
            self.first_t[k] = self.last_t[k] = -1
            self.first[k] = self.last[k] = np.nan
            if r["n_tracklets"] >= 2:  # one tracklet = one camera: never measured in 3D
                s = g.summary(i)
                if s["n_measured"]:
                    self.first_t[k], self.last_t[k] = s["t_first"], s["t_last"]
                    self.first[k], self.last[k] = s["first"], s["last"]
        for model in self.vectors:
            self._appearance(model, ids, members, initial)

    def _grouping(self, model: str):
        """The model's vectors grouped by the tracklet their detection is in now (regrouped when a cut moved one)."""
        det = self.vectors[model][0]
        tl_of = self.st.tracklet_of
        tl = np.where(det < len(tl_of), tl_of[np.minimum(det, max(len(tl_of) - 1, 0))], -1)  # ids removed since: none
        held = self._groups.get(model)
        if held is None or not np.array_equal(held[0], tl):
            order = np.argsort(tl, kind="stable")
            held = self._groups[model] = (tl, order, tl[order])
        return held

    def _rows_of(self, model: str, tracklets) -> np.ndarray:
        _, order, sorted_tl = self._groups[model]
        x = np.unique(np.asarray(list(tracklets), np.int64))
        lo, hi = np.searchsorted(sorted_tl, x, "left"), np.searchsorted(sorted_tl, x, "right")
        n = hi - lo
        if not n.sum():
            return np.zeros(0, np.int64)
        # every row of every range at once (one call per tracklet took minutes for a large identity on felix)
        starts = np.repeat(lo - np.r_[0, np.cumsum(n)[:-1]], n)
        return order[starts + np.arange(int(n.sum()))]

    def _usable(self, model: str) -> np.ndarray:
        det, _, _, t = self.vectors[model]
        fl = self.st.flags
        safe = np.minimum(det, max(len(fl) - 1, 0))
        return (t >= 0) & (det < len(fl)) & ((fl[safe] & OUT) == 0)

    def _tracklet_sums(self, model: str, usable: np.ndarray) -> tuple:
        """(tracklets, sums (n, D) float32) of the usable vectors, streamed in row order (the dense vectors are a
        memory map: read once, in blocks)."""
        _, vec, _, _ = self.vectors[model]
        tl = self._groups[model][0]
        keys = np.unique(tl[usable & (tl >= 0)])
        sums = np.zeros((len(keys), vec.shape[1]), np.float32)
        for s in range(0, len(tl), 65536):
            rows = np.arange(s, min(s + 65536, len(tl)))
            rows = rows[usable[rows] & (tl[rows] >= 0)]
            if not len(rows):
                continue
            pos = np.searchsorted(keys, tl[rows])
            order = np.argsort(pos, kind="stable")
            v = np.asarray(vec[rows[order]], np.float32)
            p = pos[order]
            first = np.flatnonzero(np.r_[True, p[1:] != p[:-1]])
            sums[p[first]] += np.add.reduceat(v, first, axis=0)
        return keys, sums

    def _appearance(self, model: str, ids: set, members: dict, initial: bool = False) -> None:
        """Vector indices (time order) and the unit pooled mean of each given identity (gone ones dropped)."""
        _, vec, _, t = self.vectors[model]
        tl = self._grouping(model)[0]
        usable = self._usable(model)
        sums = None
        if initial:
            pre = self._presums.get(model)  # kept for every batch of the first build (refresh clears it)
            sums = pre[2:] if pre is not None and np.array_equal(pre[0], tl) and np.array_equal(pre[1], usable) \
                else self._tracklet_sums(model, usable)
        for i in ids:
            tls = members.get(i)
            rows = self._rows_of(model, tls) if tls else np.zeros(0, np.int64)
            rows = rows[usable[rows]]
            if not len(rows):
                self.app[model].pop(i, None)
                self._pooled_vec[model].pop(i, None)
                continue
            rows = rows[np.argsort(t[rows], kind="stable")]
            self.app[model][i] = rows
            if sums is not None:
                keys, table = sums
                k = np.searchsorted(keys, np.asarray(sorted(tls), np.int64))
                k = k[(k < len(keys))]
                k = k[np.isin(keys[k], tls)]
                s = table[k].sum(axis=0)
            else:
                s = np.asarray(vec[rows], np.float32).sum(axis=0)
            norm = float(np.linalg.norm(s))
            if norm > 1e-9:
                self._pooled_vec[model][i] = s / norm
            else:
                self._pooled_vec[model].pop(i, None)
        self._pooled_cache.pop(model, None)

    def descriptors(self, model: str, identity: int, t0: int, t1: int) -> dict:
        """{camera index: unit mean vector} of the identity's vectors with instant in [t0, t1]
        (data_engine.solve.link_ranking.descriptors over its window)."""
        idx = self.app.get(model, {}).get(int(identity))
        if idx is None:
            return {}
        _, vec, cam, t = self.vectors[model]
        ti = t[idx]  # idx is in time order
        sel = idx[np.searchsorted(ti, t0, "left"):np.searchsorted(ti, t1, "right")]
        if not len(sel):
            return {}
        out = {}
        for c in np.unique(cam[sel]).tolist():
            s = np.asarray(vec[sel[cam[sel] == c]], np.float64).sum(axis=0)
            norm = float(np.linalg.norm(s))
            if norm > 1e-9:
                out[c] = s / norm
        return out


def _load_vectors(state: State) -> dict:
    from . import appearance

    out = {}
    for model, (det, vec) in appearance.load(state).items():
        keep = det < state.n_det  # ids removed by a retract since the cache was made
        if not keep.all():
            det, vec = det[keep], (vec.subset(keep) if hasattr(vec, "subset") else np.asarray(vec)[keep])
        if len(det):
            out[model] = (det, vec, state.det["cam"][det].astype(np.int64), state.det["t"][det].astype(np.int64))
    if not out:  # older imports: the cluster index snapshot (the recording's model)
        path = Path(state.ws.imported) / "appearance.npz"
        if path.is_file():
            with np.load(path) as z:
                det, vec = z["det"].astype(np.int64), z["vectors"].astype(np.float32)
            ok = det >= 0
            det, vec = det[ok], vec[ok] / np.maximum(np.linalg.norm(vec[ok], axis=1, keepdims=True), 1e-9)
            out["recording"] = (det, vec, state.det["cam"][det].astype(np.int64), state.det["t"][det].astype(np.int64))
    return out


_indexes: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_indexes_lock = threading.Lock()


def _index(state: State, g: Geometry, geometry: bool = True) -> _Index:
    with _indexes_lock:
        idx = _indexes.get(state)
        if idx is None or idx.g is not g:
            idx = _indexes[state] = _Index(state, g)
    idx.refresh(geometry)
    return idx


def warm(state: State) -> dict:
    """Everything the proposers need, computed once (after an import, at server start): every identity's 3D
    positions (Geometry.warm, written to the memo on disk) and the links index with its appearance vectors."""
    import time

    t = time.perf_counter()
    g = Geometry.of(state)
    n = g.warm()
    t_geometry = time.perf_counter() - t
    idx = _index(state, g)
    return {"identities": n, "geometry_s": round(t_geometry, 2), "index_s": round(time.perf_counter() - t - t_geometry, 2),
            "vectors": {m: int(len(v[0])) for m, v in idx.vectors.items()}, "triangulated": g.stats["triangulated"]}


def motion_llr(gap_s, distance_m) -> np.ndarray:
    """Log-likelihood ratio same : different object of ending distance_m from where the other begins gap_s
    earlier (vectorised port of data_engine.solve.link_ranking.motion_evidence with config.LINK_MOTION)."""
    m = config.LINK_MOTION
    room = float(m["room_m"])
    gap_s, distance_m = np.asarray(gap_s, np.float64), np.asarray(distance_m, np.float64)

    def ratio(sigma):
        sigma = np.clip(sigma, 1e-3, room)
        return room * room / (2.0 * sigma * sigma) * np.exp(-distance_m * distance_m / (2.0 * sigma * sigma))

    value = m["stay"] * ratio(np.full_like(gap_s, m["stay_m"])) + \
        (1.0 - m["stay"]) * ratio(m["walk_m"] + m["walk_mps"] * gap_s)
    return np.log(np.maximum(value, 1e-12))


FEATURES = ["motion", "motion_known", "same_time", "log_gap", "sim_recording", "known_recording",
            "samecam_recording", "sim_generic", "known_generic", "samecam_generic"]


def pair_features(state: State, identity: int, idx=None) -> tuple:
    """(Index, query position q, dict of arrays over every identity of the index): relation (``same``, ``after``,
    ``before``), ``gap_s``, ``dist`` (m, NaN unknown), ``reach_bad``, ``apart`` and the model FEATURES. ``idx``: an
    index over other groups of tracklets (``_Groups``, fit_links) in place of the identities'."""
    from data_engine.solve.link_ranking import similarity

    if idx is None:
        idx = _index(state, Geometry.of(state))
    q = idx.pos_of.get(int(identity))
    if q is None:
        return idx, None, None
    n = len(idx.ids)
    others = idx.valid & (np.arange(n) != q)
    q_t0, q_t1 = idx.t0[q], idx.t1[q]
    # tracked at the same time: the spans overlap by more than LINK_OVERLAP_S (a hand-off overlap is "after"); the
    # measured spans where both were measured in 3D (a single-camera tail does not make two tracks simultaneous)
    both = (idx.first_t >= 0) & (idx.first_t[q] >= 0)
    s0, s1 = np.where(both, idx.first_t, idx.t0), np.where(both, idx.last_t, idx.t1)
    r0, r1 = np.where(both, idx.first_t[q], q_t0), np.where(both, idx.last_t[q], q_t1)
    overlap = np.minimum(s1, r1) - np.maximum(s0, r0)
    same = others & (overlap > config.LINK_OVERLAP_S * config.SYNC_HZ)
    after = others & ~same & (s0 + s1 >= r0 + r1)
    before = others & ~same & ~after
    F = {"same": same, "after": after, "before": before, "others": others}
    motion, known = np.zeros(n), np.zeros(n)
    gap_s = np.zeros(n)
    dist = np.full(n, np.nan)
    gap_s[after] = np.maximum(idx.t0[after] - q_t1, 0) / config.SYNC_HZ
    gap_s[before] = np.maximum(q_t0 - idx.t1[before], 0) / config.SYNC_HZ
    reach_bad = np.zeros(n, bool)
    if idx.last_t[q] >= 0:  # motion between measured ends (where both were measured)
        for m, mgap, d in (
                (after & (idx.first_t >= 0), lambda m: (idx.first_t[m] - idx.last_t[q]) / config.SYNC_HZ,
                 lambda m: np.linalg.norm(idx.first[m] - idx.last[q], axis=1)),
                (before & (idx.last_t >= 0), lambda m: (idx.first_t[q] - idx.last_t[m]) / config.SYNC_HZ,
                 lambda m: np.linalg.norm(idx.first[q] - idx.last[m], axis=1))):
            gap_m, dist[m] = np.maximum(mgap(m), 0.0), d(m)
            reach_bad[m] = dist[m] > config.LINK_MAX_SPEED_MPS * gap_m + config.LINK_SLACK_M
            near = np.flatnonzero(m)[gap_m <= config.LINK_MOTION_MAX_GAP_S]
            motion[near] = motion_llr(gap_m[gap_m <= config.LINK_MOTION_MAX_GAP_S], dist[near])
            known[near] = 1.0
    # same time: median distance at common measured instants (one object tracked twice is within LINK_TWICE_M)
    same_ids = np.flatnonzero(same & (idx.first_t >= 0)) if idx.first_t[q] >= 0 else np.zeros(0, np.int64)
    apart = np.zeros(n, bool)
    if len(same_ids):
        pq = idx.positions(int(identity))
        mq = pq.measured
        tq, rq = pq.t[mq], pq.root[mq]
        for k in same_ids.tolist():
            pk = idx.positions(int(idx.ids[k]), int(q_t0), int(q_t1))
            mk = pk.measured
            common, ia, ib = np.intersect1d(tq, pk.t[mk], assume_unique=True, return_indices=True)
            if len(common) >= config.APART_MIN_INSTANTS:
                med = float(np.median(np.linalg.norm(rq[ia] - pk.root[mk][ib], axis=1)))
                dist[k] = med
                if med > config.LINK_TWICE_M:
                    apart[k] = True
                else:
                    motion[k], known[k] = float(motion_llr(0.0, med)), 1.0
    F.update(gap_s=gap_s, dist=dist, reach_bad=reach_bad, apart=apart, motion=motion, motion_known=known,
             same_time=same.astype(float), log_gap=np.log1p(gap_s))
    # appearance per model: the vectors next to the gap (LINK_WINDOW_S; the common time when at the same time) for
    # near candidates, else the whole identities' pooled means; unknown (0, known 0) without vectors on both sides
    w = int(round(config.LINK_WINDOW_S * config.SYNC_HZ))
    for model in ("recording", "generic"):
        sim, kn, sc = np.zeros(n), np.zeros(n), np.zeros(n)
        pooled = idx.pooled.get(model)
        if pooled is not None and len(pooled[0]):
            ks, mat = pooled
            row = np.flatnonzero(ks == q)
            if len(row):
                sim[ks] = mat @ mat[row[0]]
                kn[ks] = 1.0
                near = ks[~same[ks] & (gap_s[ks] <= config.LINK_MOTION_MAX_GAP_S) & others[ks]]
                mine_end = idx.descriptors(model, identity, q_t1 - w, q_t1)
                mine_start = idx.descriptors(model, identity, q_t0, q_t0 + w)
                for k in near.tolist():
                    i = int(idx.ids[k])
                    if after[k]:
                        a, b = mine_end, idx.descriptors(model, i, idx.t0[k], idx.t0[k] + w)
                    else:
                        a, b = mine_start, idx.descriptors(model, i, idx.t1[k] - w, idx.t1[k])
                    found = similarity(a, b)
                    if found is not None:
                        sim[k] = found["similarity"]
                        sc[k] = float(found["mode"] == "same_camera")
        F[f"sim_{model}"], F[f"known_{model}"], F[f"samecam_{model}"] = sim * kn, kn, sim * kn * sc
    return idx, q, F


def link_logit(F: dict, model: dict | None = None) -> np.ndarray:
    """Log-odds of 'same object' from the features (config.LINK_MODEL: a logistic model fitted on human answers)."""
    m = model or config.LINK_MODEL
    z = np.full(len(F["gap_s"]), float(m["intercept"]))
    for name, coef in m["coef"].items():
        z += float(coef) * np.asarray(F[name], np.float64)
    return z


def links(state: State, identity: int, limit: int = 8) -> list[dict]:
    """Identities that could be the same object as `identity` at another time, or tracked twice at the same time:
    ``[{identity, p, why: {gap_s, distance_m, appearance, same_time}, n_clear}]``, most probable first. Excluded:
    an active human ``different`` between the two, seen apart (``Geometry.seen_apart``), and not reachable (more
    than LINK_MAX_SPEED_MPS x gap + LINK_SLACK_M between where one ends and the other begins). ``p``: the logistic
    model config.LINK_MODEL over motion, gap and the two appearance models' similarities (pairs as people judge
    them, not a share of all candidates)."""
    g = Geometry.of(state)
    _index(state, g)  # brought up to date outside the State's lock (its slow part)
    with state.lock:  # a consistent index: its updates are applied under the State's lock
        return _links(state, identity, limit)


def _links(state: State, identity: int, limit: int) -> list[dict]:
    idx, q, F = pair_features(state, identity)
    if q is None:
        return []
    g = idx.g
    z = link_logit(F)
    ok = F["others"] & ~F["reach_bad"] & ~F["apart"]
    order = np.flatnonzero(ok)
    order = order[np.lexsort((-idx.n_clear[order], F["gap_s"][order], -z[order]))]
    out = []
    for k in order.tolist():
        if len(out) >= limit:
            break
        other = int(idx.ids[k])
        if any(e["source"] == "human" for e in state.edges_between(int(identity), other, "different")):
            continue
        is_same = bool(F["same"][k])
        if is_same and g.seen_apart(state.tracklets_of(int(identity)), state.tracklets_of(other)):
            continue
        app = F["sim_recording"][k] if F["known_recording"][k] else \
            F["sim_generic"][k] if F["known_generic"][k] else None
        out.append({"identity": other, "p": round(float(1.0 / (1.0 + np.exp(-z[k]))), 4),
                    "why": {"gap_s": round(float(F["gap_s"][k]), 1),
                            "distance_m": None if not np.isfinite(F["dist"][k]) else round(float(F["dist"][k]), 3),
                            "appearance": None if app is None else round(float(app), 4), "same_time": is_same},
                    "n_clear": int(idx.n_clear[k])})
    return out


# --------------------------------------------------------------------------- refitting the link model (CPU)

class _Groups(_Index):
    """The links index over given groups of tracklets (key -> tracklets) in place of the state's identities: the
    features as they would be if these groups were the identities (``fit_links``: before the human answers)."""

    def __init__(self, state: State, g: Geometry, groups: dict, vectors: dict):
        self.st, self.g = state, g
        self._lock = threading.Lock()
        self._pending, self._built = set(), True
        self.vectors, self._groups, self._presums = vectors, {}, {}
        self.app = {m: {} for m in vectors}
        self._pooled_vec = {m: {} for m in vectors}
        self._pooled_cache: dict = {}
        self.members = {int(k): sorted(int(t) for t in v) for k, v in groups.items()}
        self._alloc(0)
        with state.lock:
            trs = {t: state._tracklets[t] for tls in self.members.values() for t in tls}
        for key, tls in self.members.items():
            k = self._row(key)
            rs = [trs[t] for t in tls if trs[t].n_ok > 0 and trs[t].t0_ok >= 0]
            if not rs:
                continue
            self.valid[k] = True
            self.t0[k], self.t1[k] = min(r.t0_ok for r in rs), max(r.t1_ok for r in rs)
            self.n_clear[k], self.n_tracklets[k] = sum(r.nc_ok for r in rs), len(rs)
            if len(rs) >= 2:
                p = g.group_positions([r.id for r in rs])
                m = np.flatnonzero(p.measured)
                if len(m):
                    self.first_t[k], self.last_t[k] = p.t[m[0]], p.t[m[-1]]
                    self.first[k], self.last[k] = np.median(p.root[m[:3]], axis=0), np.median(p.root[m[-3:]], axis=0)
        for model in vectors:
            self._appearance(model, set(self.members), self.members, initial=True)

    def refresh(self, geometry: bool = True) -> None:
        pass

    def positions(self, key: int, t0=None, t1=None):
        return self.g.group_positions(self.members[int(key)], t0, t1)


def base_groups(state: State) -> dict:
    """{group key: tracklets}: the tracklets in identities joined by the active machine ``same`` edges only, without
    the old engine's links (``machine:import:link``) - the identities as they were before people answered."""
    with state.lock:
        edges = [(e.ta, e.tb) for e in state._edges.values()
                 if e.active and e.kind == "same" and e.source.startswith("machine:") and e.source != "machine:import:link"]
        tls = [t for t, r in state._tracklets.items() if r.identity is not None]
    parent = {t: t for t in tls}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    groups: dict = {}
    for t in tls:
        groups.setdefault(find(t), []).append(t)
    return groups


def human_pairs(state: State, group_of: dict) -> list[tuple]:
    """[(group a, group b, 1 same | 0 different)] from the human statements in force - membership statements made
    through State.commit (kind ``member``: belong / not_belong, sides = the detections they SAW) and the old same /
    different ones - whose two sides lie in one base group each, different ones (pairs given both answers are
    dropped). This is where the link model's negatives (label 0) are formed: only from a person saying "not the same";
    a detection flagged in ``state.OUT`` (an ``unusable`` image above all: still a person, never a negative) is not
    counted on either side, and verdicts never make pairs."""
    from .state import HUMAN_SOURCES

    marks = ",".join("?" * len(HUMAN_SOURCES))
    with state.lock:
        rows = state._conn.execute(
            "SELECT kind, payload FROM evidence WHERE kind IN ('same', 'different', 'member') "
            f"AND status IN ('applied', 'noop') AND source IN ({marks})", HUMAN_SOURCES).fetchall()
    tl_of, flags = state.tracklet_of, state.flags
    labels: dict = {}
    for kind, payload in rows:
        p = json.loads(payload)
        if kind == "member":
            kind = "same" if p.get("relation") == "same" else "different"
        sides = []
        for side in (p.get("a") or [], p.get("b") or []):
            if isinstance(side, dict):
                side = side.get("seen") or []
            sides.append({group_of.get(int(tl_of[int(d)])) for d in side
                          if 0 <= int(d) < len(tl_of) and tl_of[int(d)] >= 0 and not flags[int(d)] & OUT})
        if len(sides[0]) != 1 or len(sides[1]) != 1 or None in (sides[0] | sides[1]) or sides[0] == sides[1]:
            continue
        a, b = sorted((next(iter(sides[0])), next(iter(sides[1]))))
        labels.setdefault((a, b), set()).add(1 if kind == "same" else 0)
    return [(a, b, next(iter(v))) for (a, b), v in sorted(labels.items()) if len(v) == 1]


def _fit_logistic(X: np.ndarray, y: np.ndarray, ridge: float = 1.0, steps: int = 50) -> np.ndarray:
    """Weights (intercept first) of a logistic regression by Newton's method, an L2 penalty on the coefficients."""
    A = np.c_[np.ones(len(X)), X]
    w = np.zeros(A.shape[1])
    pen = np.full(A.shape[1], ridge)
    pen[0] = 0.0
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-(A @ w)))
        grad = A.T @ (p - y) + pen * w
        hess = (A * (p * (1 - p))[:, None]).T @ A + np.diag(pen) + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def fit_links(states: list, seed: int = 0, log=print) -> dict:
    """Refit config.LINK_MODEL on human answers only. Per workspace: the base groups (``base_groups``), the human
    pairs between them, each pair's features with the larger group as the query (``pair_features`` over a ``_Groups``
    index). Half of the queries (by seed) fit, the other half is held out: AUC of the pairs and top-3 / top-8 recall
    of each "same" among the candidates links offers and a question shows (>= QUESTION_MIN_CLEAR clear detections;
    other groups the query was said to be the same as are left out; a target links cannot offer is a miss), for
    config.LINK_MODEL and the refit. The model returned is refit on all pairs."""
    import time

    from data_engine.reid import roc_auc

    rows = []  # (dataset, query, target, label, features of the pair, features of every candidate, ok mask, target k)
    vectors = {}
    for st in states:
        t = time.perf_counter()
        groups = base_groups(st)
        group_of = {tl: k for k, tls in groups.items() for tl in tls}
        pairs = human_pairs(st, group_of)
        g = Geometry.of(st)
        live = _index(st, g)
        vectors[st.ws.dataset] = {m: int(len(v[0])) for m, v in live.vectors.items()}
        idx = _Groups(st, g, groups, live.vectors)
        valid = {int(idx.ids[k]) for k in range(len(idx.ids)) if idx.valid[k]}
        pairs = [x for x in pairs if x[0] in valid and x[1] in valid]
        log(f"fit-links {st.ws.dataset}: {len(groups)} base groups "
            f"({int((idx.valid & (idx.n_clear >= config.QUESTION_MIN_CLEAR)).sum())} with >= "
            f"{config.QUESTION_MIN_CLEAR} clear), {len(pairs)} human pairs ({sum(x[2] for x in pairs)} same), vectors "
            f"{vectors[st.ws.dataset]}; {time.perf_counter() - t:.1f} s")
        by_query: dict = {}
        same_of: dict = {}
        for a, b, label in pairs:
            qa, qb = (a, b) if idx.n_clear[idx.pos_of[a]] >= idx.n_clear[idx.pos_of[b]] else (b, a)
            by_query.setdefault(qa, []).append((qb, label))
            if label:
                same_of.setdefault(a, set()).add(b)
                same_of.setdefault(b, set()).add(a)
        sizes = idx.n_clear >= config.QUESTION_MIN_CLEAR
        for q, items in by_query.items():
            _, _, F = pair_features(st, q, idx=idx)
            if F is None:
                continue
            offered = F["others"] & ~F["reach_bad"] & ~F["apart"] & idx.valid  # what links can offer at all
            ok = offered & sizes  # ... and a question shows
            X = np.stack([np.asarray(F[name], np.float64) for name in FEATURES], axis=1)
            for target, label in items:
                kt = idx.pos_of[target]
                mask = ok.copy()
                mask[kt] = bool(offered[kt])  # a target links cannot offer is never ranked (a miss)
                for other in same_of.get(q, ()):
                    if other != target and other in idx.pos_of:
                        mask[idx.pos_of[other]] = False
                rows.append((st.ws.dataset, q, target, label, X[kt], X, mask, kt))
    if not rows:
        raise RuntimeError("fit_links.no_pairs: no human same / different pairs between base groups")
    rng = np.random.default_rng(seed)
    queries = sorted({(r[0], r[1]) for r in rows})
    held = {qq for qq, u in zip(queries, rng.random(len(queries))) if u < 0.5}
    test = np.array([(r[0], r[1]) in held for r in rows])
    Xp = np.stack([r[4] for r in rows])
    y = np.array([r[3] for r in rows], np.float64)

    def as_model(w) -> dict:
        return {"intercept": round(float(w[0]), 4), "coef": {n: round(float(c), 4) for n, c in zip(FEATURES, w[1:])}}

    def metrics(model: dict, sel: np.ndarray) -> dict:
        coef = np.array([float(model["coef"][f]) for f in FEATURES])
        s = Xp @ coef + float(model["intercept"])
        top3 = top8 = n = 0
        for r, use in zip(rows, sel):
            if not use or not r[3]:
                continue
            z = r[5] @ coef + float(model["intercept"])
            rank = int((z[r[6]] > z[r[7]]).sum()) + 1 if r[6][r[7]] else 10 ** 9
            n += 1
            top3 += rank <= 3
            top8 += rank <= 8
        return {"pairs": int(sel.sum()), "same": int((sel & (y == 1)).sum()),
                "auc": round(float(roc_auc(s[sel & (y == 1)], s[sel & (y == 0)])), 4),
                "top3": round(top3 / max(n, 1), 4), "top8": round(top8 / max(n, 1), 4), "queries_with_same": n}

    train = ~test
    fitted = as_model(_fit_logistic(Xp[train], y[train]))
    return {"pairs": {"total": int(len(rows)), "same": int(y.sum()), "train": int(train.sum()), "heldout": int(test.sum())},
            "vectors": vectors, "seed": seed,
            "heldout": {"config.LINK_MODEL": metrics(config.LINK_MODEL, test), "refit_on_train_half": metrics(fitted, test)},
            "train": {"config.LINK_MODEL": metrics(config.LINK_MODEL, train), "refit_on_train_half": metrics(fitted, train)},
            "model": as_model(_fit_logistic(Xp, y))}

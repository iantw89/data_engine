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
import time
from pathlib import Path

import numpy as np

from . import config
from .derived import AttemptAccess, Registry
from .geometry3d import BODY, INCH, Geometry, Positions, summary_of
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
    idx = _index(state, g)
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
    return _attach(state, tracklet, limit, candidates, exclude)[0]


def attach_cached(state: State, tracklet: int, stale_ok: bool = False):
    """``attach(state, tracklet)`` kept per tracklet (the registry's ``propose.attach``), exactly what it gives now: an
    entry stamped at epoch e is used while none of the identities it measured (and the tracklet's own) changed since,
    and no identity that changed since is alive during the tracklet's span now (it could be a candidate: candidates
    are the identities alive then). stale_ok: (entry value | None, exact now?) without measuring.

    An entry that is not exact any more is brought up to date rather than measured again whole when the tracklet's own
    identity did not change since (``_attach`` with ``prior``): a candidate's result depends on the tracklet, its
    identity and that candidate's own content only, so only the candidates that changed since and those that are new
    are measured; every other candidate's result is the one kept."""
    cache = state.derived.identity_cache("propose.attach", config.ATTACH_CACHE_KEPT)
    key = int(tracklet)

    def still(entry, changed):
        if entry.deps & changed:
            return False
        t0, t1 = entry.extra[0]
        for j in changed:
            try:
                s = state.identity_summary(j)
            except KeyError:
                continue
            if s["t0"] <= t1 and s["t1"] >= t0:
                return False
        return True

    with state.lock:
        e = cache.entry(key, still)
        if stale_ok:
            return (e.value, True) if e is not None else (cache.stale_value(key), False)
        if e is not None:
            return e.value
        epoch = state.epoch()
        prior = None
        held = cache.stale_entry(key)
        if held is not None:
            _span, own_then, found = held.extra
            changed = state.changed_since(held.epoch)
            if changed is not None and own_then not in changed and state.has_tracklet(key) \
                    and state.identity_of(key) == own_then:
                prior = (found, held.deps, changed)  # deps: every candidate measured, and the own identity
    out, measured, span, own, results = _attach(state, key, 5, prior=prior)
    if own is not None and span is not None:
        # kept: the candidates that matched (those measured without a result are the deps without one)
        cache.put(key, out, epoch, deps={own} | measured,
                  extra=(span, own, {i: r for i, r in results.items() if r is not None}))
    return out


def _attach(state: State, tracklet: int, limit: int = 5, candidates=None, exclude=(), prior=None):
    """(attach candidates, identities measured, the tracklet's span (t0, t1) or None, its identity, every measured
    candidate's result {identity: dict | None}). ``prior``: (the results of an earlier computation that matched, every
    candidate it measured, the identities changed since it began), given only when the tracklet's identity is not among
    them (so neither the tracklet nor its identity changed): a candidate neither changed nor new keeps its earlier
    result (None when it did not match), the others are measured."""
    g = Geometry.of(state)
    tracklet = int(tracklet)
    summary = state.tracklet_summary(tracklet)
    own = state.identity_of(tracklet)
    c = state.cameras.index(summary["camera"])
    if g.cams[c] is None:
        return [], set(), None, own, {}
    d, t = _tracklet_obs(state, tracklet)
    if not len(d):
        return [], set(), None, own, {}
    t0, t1 = int(t[0]), int(t[-1])
    cands = _overlapping(state, g, t0, t1) if candidates is None else list(candidates)
    skip = {int(x) for x in exclude}
    measured = {int(i) for i in cands if int(i) not in skip}
    kept, before, changed = prior if prior is not None else ({}, set(), None)
    results: dict = {}
    for i in cands:
        i = int(i)
        if i in skip:
            continue
        if changed is not None and i in before and i not in changed:
            results[i] = kept.get(i)
            continue
        if PAUSE is not None:
            PAUSE(state)
        results[i] = _measure(state, g, tracklet, own, c, d, t, t0, t1, i)
    out = sorted((r for r in results.values() if r is not None),
                 key=lambda x: (-x["n_match"], -x["score"], x["identity"]))
    return (out[:limit] if limit else out), measured, (t0, t1), own, results


def _measure(state: State, g: Geometry, tracklet: int, own, c: int, d, t, t0: int, t1: int, i: int) -> dict | None:
    """One candidate identity of an attach (None: not a candidate): its projected 3D pose against the tracklet's
    detections d (instants t, camera index c) - a function of the tracklet, its identity `own` and the candidate's own
    detections in [t0, t1] (and the human statements between the two)."""
    if i == own:
        rest = [x for x in state.tracklets_of(i) if x != tracklet]
        if not rest:
            return None
        p = g.group_positions(rest, t0, t1)
    else:
        p = g.positions(i, t0, t1)
    if not len(p):
        return None
    usable = np.isfinite(p.joints[:, BODY, 0]).sum(axis=1) >= config.ATTACH_MIN_BODY_JOINTS
    common, ia, ib = np.intersect1d(t, p.t, assume_unique=True, return_indices=True)
    if not len(common):
        return None
    theirs = p.dets[ib, c]
    occupied = theirs >= 0
    n_overlap = 0
    if occupied.any():
        o = np.flatnonzero(occupied)
        double, gap = g.view_gap(d[ia[o]], theirs[o])
        n_overlap = int((~double).sum())
        if n_overlap >= config.APART_MIN_INSTANTS and float(np.median(gap[~double])) > config.VIEW_APART_HEIGHTS:
            return None  # seen apart in this camera: two objects
    sel = ~occupied & usable[ib]
    if not sel.any():
        return None
    comparable, match = _vote(g, c, d[ia[sel]], p.joints[ib[sel]])
    n_compared, n_match = int(comparable.sum()), int(match.sum())
    if not n_compared:
        return None
    if _human_different(state, tracklet, own, i):
        return None
    k = np.flatnonzero(match)
    anchor = None
    if len(k):
        row = ib[sel][k[len(k) // 2]]
        other = [int(x) for x in p.dets[row] if x >= 0]
        anchor = [int(d[ia[sel]][k[len(k) // 2]]), other[0]] if other else None
    return {"identity": int(i), "score": round(n_match / n_compared, 4), "n_compared": n_compared,
            "n_match": n_match, "n_overlap": n_overlap, "anchor": anchor}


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
    """Per-identity rows for the proposers: time span, clear count, number of tracklets, first / last measured position,
    and the appearance vectors (de2.appearance, per model) of each identity with their unit pooled mean.

    One discipline (docs/REDESIGN.md 5a, 7): every row is ONE function of the identity's content (``_row``: the State
    and the content-keyed geometry); ``refresh`` re-reads the identities the State recorded as changed since the epoch
    the index was last brought to (``State.changed_since``), or every identity when that is not a set (the first build,
    a reload, a detection change). The first build and every update run the same function, so an index kept up to date
    equals one built from scratch (tests: test_cache_discipline). Rows are applied under the State's lock; readers
    (pair_features) hold it too."""

    def __init__(self, state: State, g: Geometry):
        self.st, self.g = state, g
        self._refreshing = threading.Lock()  # one refresh at a time (taken before the State's lock)
        self.epoch = -1  # the State's epoch the rows describe (-1: never built)
        self._gen = 0  # bumped when the rows are dropped (vectors read again)
        self._vec_key = None
        self.vectors: dict = {}
        self._groups: dict = {}  # model -> (tracklet of each vector, order by tracklet, sorted tracklets)
        self.app: dict[str, dict] = {}  # model -> identity -> vector indices (time order)
        self._pooled_vec: dict[str, dict] = {}  # model -> identity -> unit means (L, D): one per look (_set_looks)
        self._pooled_cache: dict = {}
        self._sums: dict[str, dict] = {}  # model -> identity -> its pooled sum when exact (_set_appearance)
        self.tracks: dict = {}  # identity -> (instants, roots) where it was measured in 3D
        self._alloc(0)

    def close(self) -> None:
        pass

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

    def _slot(self, identity: int) -> int:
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
        """model -> (positions k, unit mean vectors) of every identity with vectors: one row per look of the identity
        (its pooled mean when it has one look; ``_set_looks``), rows in identity order, an identity's looks in time
        order (k repeats for each of them)."""
        out = {}
        for model, vecs in self._pooled_vec.items():
            c = self._pooled_cache.get(model)
            if c is None:
                ids = sorted(i for i in vecs if i in self.pos_of)
                ks = np.array([self.pos_of[i] for i in ids for _ in range(len(vecs[i]))], np.int64)
                mat = np.concatenate([vecs[i] for i in ids]).astype(np.float32) if ids else np.zeros((0, 1), np.float32)
                c = self._pooled_cache[model] = (ks, mat)
            out[model] = c
        return out

    # ------------------------------------------------------------------ updates
    def refresh(self) -> None:
        """Bring the rows up to the State's epoch (see the class docstring). Without the State's lock the slow part
        (positions of the identities to read, from the memo) is done first, then the rows are read and applied under
        it in batches; identities changed while a batch was waiting are read again."""
        st = self.st
        if self.epoch == st.epoch():
            return
        if st.in_attempt():  # the rows describe committed states only: an attempt's memory is never read into them
            if Registry.strict:
                raise AttemptAccess("the proposers' index refreshed inside an edit attempt")
            return
        if st.lock._is_owned():  # a caller holding the State's lock never waits for another refresher (lock order:
            self._refresh()      # _refreshing, then the State's); two refreshers only repeat each other's reads
            return
        with self._refreshing:
            self._refresh()

    def _refresh(self) -> None:
        st = self.st
        while self.epoch != st.epoch():
            key = (st.det_epoch(), _vectors_key(st))
            if key != self._vec_key:  # the vectors or the detection table changed: read again, every row new
                vectors = _load_vectors(st)  # outside the State's lock (felix: 2 M rows)
                with st.lock:
                    if key == (st.det_epoch(), _vectors_key(st)):
                        self.vectors, self._vec_key = vectors, key
                        self._groups = {}
                        self.app = {m: {} for m in vectors}
                        self._pooled_vec = {m: {} for m in vectors}
                        self._pooled_cache = {}
                        self._sums = {m: {} for m in vectors}
                        self.tracks = {}
                        self._alloc(0)
                        self.epoch = -1
                        self._gen += 1
                continue
            with st.lock:
                start, gen, target = self.epoch, self._gen, st.epoch()
                changed = None if start < 0 else st.changed_since(start)
                ids = sorted({r["id"] for r in st.identities()} | set(self.pos_of)) if changed is None \
                    else sorted(changed)
            batch = config.PROPOSE_BUILD_BATCH
            for k in range(0, len(ids), batch):
                part = ids[k:k + batch]
                for i in part:  # positions first, without the State's lock (content-keyed: the read under the lock
                    if len(st.tracklets_of(i)) >= 2:  # below finds them unless the identity changed meanwhile)
                        self.g.positions(i)
                a = time.perf_counter()
                with st.lock:
                    if self._gen != gen:
                        break
                    self._read(part)
                # threading.RLock is not fair: rest as long as the batch held the lock, so a waiting page or answer
                # gets it (felix: a page read once waited 122 s behind a build under one lock)
                if len(ids) > batch and not st.lock._is_owned():
                    time.sleep(max(0.005, time.perf_counter() - a))
            with st.lock:
                # every change up to `target` is read (an identity changed after its batch is in changed_since(target),
                # read on the next turn); another refresher that got further first is not set back
                if self._gen == gen and self.epoch == start:
                    self.epoch = target

    def measured(self, key: int, t0=None, t1=None):
        """(instants, roots (n, 3) float32) where the identity was measured in 3D, within [t0, t1] (part of its row)."""
        got = self.tracks.get(int(key))
        if got is None:
            return np.zeros(0, np.int32), np.zeros((0, 3), np.float32)
        tt, rr = got
        lo = 0 if t0 is None else int(np.searchsorted(tt, t0, "left"))
        hi = len(tt) if t1 is None else int(np.searchsorted(tt, t1, "right"))
        return tt[lo:hi], rr[lo:hi]

    def _track(self, k: int, key: int, p) -> None:
        """Row k's measured track, first and last measured position from positions p."""
        m = p.measured
        self.first_t[k] = self.last_t[k] = -1
        self.first[k] = self.last[k] = np.nan
        if m.any():
            self.tracks[key] = (p.t[m].copy(), p.root[m].copy())
            s = summary_of(p)
            self.first_t[k], self.last_t[k] = s["t_first"], s["t_last"]
            self.first[k], self.last[k] = s["first"], s["last"]
        else:
            self.tracks.pop(key, None)

    def _read(self, ids) -> None:
        """Read the given identities' rows from the State as it is (holding its lock): one function for the first
        build and every update."""
        st, g = self.st, self.g
        members = {}
        for i in ids:
            try:
                r = st.identity_summary(i)
            except KeyError:
                k = self.pos_of.pop(i, None)
                if k is not None:
                    self.valid[k] = False
                self.tracks.pop(i, None)
                for m in self.vectors:
                    self.app[m].pop(i, None)
                    self._pooled_vec[m].pop(i, None)
                    self._sums.get(m, {}).pop(i, None)
                continue
            k = self._slot(i)
            self.valid[k] = True
            self.t0[k], self.t1[k], self.n_clear[k], self.n_tracklets[k] = r["t0"], r["t1"], r["n_clear"], \
                r["n_tracklets"]
            members[i] = st.tracklets_of(i)
            if r["n_tracklets"] >= 2:  # one tracklet = one camera: never measured in 3D
                self._track(k, i, g.positions(i))
            else:
                self._track(k, i, Positions.empty(g.C))
        self._set_appearance(members)

    def _set_appearance(self, members: dict) -> None:
        """Vector rows (time order) and unit pooled mean of each identity in `members` ({identity: tracklets}).

        The pooled sum is every usable vector of the identity summed in float64. Vectors stored as float16 with no
        component above 1 in size are integer multiples of 2**-24 below 2**24 of them, so any sum of fewer than 2**29 of
        them is exact in float64 whatever the order: such a sum is kept (``_sums``) and an identity that changed gets
        the kept sum plus the vectors it gained minus those it lost (``_delta_sum``) - bit for bit the sum of all its
        vectors, as the first build computes it. Otherwise (or the first time) every vector is summed, in row order."""
        sums = getattr(self, "_sums", None)
        for model in self.vectors:
            self._grouping(model)
            _, vec, _, t = self.vectors[model]
            half = np.dtype(vec.dtype) == np.float16
            kept = None if sums is None else sums.setdefault(model, {})
            for i, tls in members.items():
                rows = self._rows_of(model, tls)
                rows = np.sort(rows[self._usable(model, rows)])
                if not len(rows):
                    self.app[model].pop(i, None)
                    self._pooled_vec[model].pop(i, None)
                    if kept is not None:
                        kept.pop(i, None)
                    continue
                s = None
                if half and kept is not None:
                    s = self._delta_sum(vec, kept.get(i), self.app[model].get(i), rows)
                exact = s is not None
                if s is None:
                    x = np.asarray(vec[rows], np.float64)
                    s = x.sum(axis=0)
                    exact = half and len(rows) < 2**29 and bool(np.abs(x).max() <= 1.0)
                if kept is not None:
                    if exact:
                        kept[i] = s
                    else:
                        kept.pop(i, None)
                self.app[model][i] = rows[np.argsort(t[rows], kind="stable")]
                norm = float(np.linalg.norm(s))
                if norm > 1e-9:
                    # float32: the only reader (pooled) makes the matrix float32 from it - the same values
                    self._pooled_vec[model][i] = (s / norm).astype(np.float32)[None]
                else:
                    self._pooled_vec[model].pop(i, None)
            self._pooled_cache.pop(model, None)
        self._set_looks(members)

    def _set_looks(self, members: dict) -> None:
        """Replace the pooled mean of each identity in `members` that has looks (a change of clothes:
        ``appearance.split_looks`` over its tracklets, in the first model of LOOK_MODELS that has vectors, the one the
        person pages use) by one unit mean per look per model, over the look's core tracklets. The tracklet sums are
        float64 sums of the stored vectors (exact whatever the order), as de2.looks makes them, with the same answers
        about the person's looks (``looks.said_looks``; an answer marks the identity changed, so it is read again
        here): the same looks."""
        from .appearance import split_looks
        from .looks import said_looks
        pm = next((m for m in ("recording", "generic") if m in self.vectors), None)
        if pm is None:
            return
        det, vec, cam, t = self.vectors[pm]
        tl_of = self._groups[pm][0]
        for i in members:
            rows = self.app.get(pm, {}).get(i)
            if rows is None or not len(rows):
                continue
            tl = tl_of[rows]
            ids, counts = np.unique(tl, return_counts=True)
            if (counts >= config.LOOK_MIN_VECTORS).sum() < config.LOOKS_MIN_PERSON_TRACKLETS:
                continue
            order = np.argsort(tl, kind="stable")
            r = rows[order]
            first = np.r_[0, np.cumsum(counts)[:-1]]
            sums = np.add.reduceat(np.asarray(vec[r], np.float64), first, axis=0)
            tt = t[r]
            looks = split_looks(ids, sums, counts, np.minimum.reduceat(tt, first), np.maximum.reduceat(tt, first),
                                cam[r][first], said=said_looks(self.st, i))
            if looks is None:
                continue
            for model in self.vectors:
                mrows = self.app.get(model, {}).get(i)
                if mrows is None or not len(mrows):
                    continue
                mtl = self._groups[model][0][mrows]
                _, mvec, _, _ = self.vectors[model]
                cents = []
                for g in looks:
                    sel = mrows[np.isin(mtl, g["core"])]
                    c = np.asarray(mvec[np.sort(sel)], np.float64).sum(axis=0) if len(sel) else None
                    norm = float(np.linalg.norm(c)) if c is not None else 0.0
                    if norm > 1e-9:
                        cents.append((c / norm).astype(np.float32))
                if cents:
                    self._pooled_vec[model][i] = np.stack(cents)
                self._pooled_cache.pop(model, None)

    @staticmethod
    def _delta_sum(vec, held, old, rows):
        """The exact pooled sum over `rows` from the exact sum `held` over the rows `old` (float16 vectors, see
        _set_appearance), or None (nothing held, or as much to read as summing every row, or a vector out of range)."""
        if held is None or old is None:
            return None
        added = np.setdiff1d(rows, old, assume_unique=True)
        removed = np.setdiff1d(old, rows, assume_unique=True)
        if len(added) + len(removed) >= len(rows) or len(old) + len(added) >= 2**29:
            return None
        a = np.asarray(vec[added], np.float64)
        r = np.asarray(vec[removed], np.float64)
        if (len(a) and not np.abs(a).max() <= 1.0) or (len(r) and not np.abs(r).max() <= 1.0):
            return None
        return held + a.sum(axis=0) - r.sum(axis=0)

    def _grouping(self, model: str):
        """The model's vectors grouped by the tracklet their detection is in now (regrouped when a cut moved one).
        Read again only when the detections' tracklets changed since (``State.tracklet_epoch``): the same table, the
        same grouping."""
        held = self._groups.get(model)
        te = self.st.tracklet_epoch()
        if held is not None and held[3] == te:
            return held
        det = self.vectors[model][0]
        tl_of = self.st.tracklet_of
        # (int64 like the tracklet ids _rows_of looks up: a search of int64 ids in an int32 table casts the whole table
        # to int64 on every call - 3 ms a call on felix, most of a cold start's warm-up)
        tl = np.where(det < len(tl_of), tl_of[np.minimum(det, max(len(tl_of) - 1, 0))], -1).astype(np.int64)
        if held is None or not np.array_equal(held[0], tl):
            order = np.argsort(tl, kind="stable")
            held = (tl, order, tl[order], te)
        else:
            held = held[:3] + (te,)
        self._groups[model] = held
        return held

    def _rows_of(self, model: str, tracklets) -> np.ndarray:
        _, order, sorted_tl, _ = self._groups[model]
        x = np.unique(np.asarray(list(tracklets), np.int64))
        lo, hi = np.searchsorted(sorted_tl, x, "left"), np.searchsorted(sorted_tl, x, "right")
        n = hi - lo
        if not n.sum():
            return np.zeros(0, np.int64)
        # every row of every range at once (one call per tracklet took minutes for a large identity on felix)
        starts = np.repeat(lo - np.r_[0, np.cumsum(n)[:-1]], n)
        return order[starts + np.arange(int(n.sum()))]

    def _usable(self, model: str, rows: np.ndarray) -> np.ndarray:
        """Which of these vector rows are usable now (instant known, detection without a flag that takes it out)."""
        det, _, _, t = self.vectors[model]
        d, tt = det[rows], t[rows]
        fl = self.st.flags
        safe = np.minimum(d, max(len(fl) - 1, 0))
        return (tt >= 0) & (d < len(fl)) & ((fl[safe] & OUT) == 0)

    _MEMO = True  # descriptors kept (below); not for _Groups

    def descriptors(self, model: str, identity: int, t0: int, t1: int) -> dict:
        """{camera index: unit mean vector} of the identity's vectors with instant in [t0, t1]
        (data_engine.solve.link_ranking.descriptors over its window). Kept per identity and window (registry
        ``propose.descriptors``, an identity cache keyed by the vector set, the identity and the window, stamped with
        the epoch the rows describe: one function of the identity's content, valid while it is not in changed_since -
        every ranking and check asks for the same windows of the people who did not change)."""
        st, e, memo = self.st, self.epoch, None
        if self._MEMO and e >= 0 and not st.in_attempt():
            memo = st.derived.identity_cache("propose.descriptors", config.DESCRIPTORS_BYTES,
                                             weigh=_descriptor_bytes)
            key = (self._vec_key, model, int(identity), int(t0), int(t1))
            held = memo.get(key)
            if held is not None:
                return held
        idx = self.app.get(model, {}).get(int(identity))
        out = {}
        if idx is not None:
            _, vec, cam, t = self.vectors[model]
            ti = t[idx]  # idx is in time order
            sel = idx[np.searchsorted(ti, t0, "left"):np.searchsorted(ti, t1, "right")]
            for c in np.unique(cam[sel]).tolist():
                s = np.asarray(vec[sel[cam[sel] == c]], np.float64).sum(axis=0)
                norm = float(np.linalg.norm(s))
                if norm > 1e-9:
                    out[c] = s / norm
        if memo is not None:
            memo.put(key, out, e, deps={int(identity)})
        return out


def _descriptor_bytes(d: dict) -> int:
    """What a kept descriptors entry holds: the arrays and their headers, the dict, the key tuple, the Entry, the LRU slot
    (tracemalloc: 540 bytes per entry for the Entry, key, deps and LRU slots, ~190 for the dict, 112 per array header).
    """
    return 730 + sum(v.nbytes + 112 for v in d.values())


def _vectors_key(state: State):
    from .grouping.decide import _vectors_key as vk
    return vk(state)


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


def _index(state: State, g: Geometry) -> _Index:
    """The proposers' index of `state` (the registry's ``propose.index``), brought up to the State's epoch."""
    idx = state.derived.peek("propose.index")
    if idx is None or idx.g is not g:
        idx = _Index(state, g)
        state.derived.put("propose.index", idx)
    idx.refresh()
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


def pair_features(state: State, identity: int, idx=None, rows=None) -> tuple:
    """(Index, query position q, dict of arrays over every identity of the index): relation (``same``, ``after``,
    ``before``), ``gap_s``, ``dist`` (m, NaN unknown), ``reach_bad``, ``apart`` and the model FEATURES. ``idx``: an
    index over other groups of tracklets (``_Groups``, fit_links) in place of the identities'. Every feature of a
    candidate row depends on the query's row and that row only.

    ``rows``: only these candidate rows (index positions; ``_still_ranked``): every array is then over them alone
    (``F[name][j]`` is row ``rows[j]``), computed by the same per-row arithmetic as the full computation, so every
    value is the full computation's bit for bit (the pooled similarities too: ``pooled_similarity``)."""
    from data_engine.solve.link_ranking import similarity

    if idx is None:
        idx = _index(state, Geometry.of(state))
    q = idx.pos_of.get(int(identity))
    if q is None:
        return idx, None, None
    if rows is None:
        pos = np.arange(len(idx.ids))
        valid, t0, t1, first_t, last_t, first, last = idx.valid, idx.t0, idx.t1, idx.first_t, idx.last_t, idx.first, \
            idx.last
    else:
        pos = np.asarray(rows, np.int64)
        valid, t0, t1, first_t, last_t, first, last = (a[pos] for a in (idx.valid, idx.t0, idx.t1, idx.first_t,
                                                                         idx.last_t, idx.first, idx.last))
    n = len(pos)
    others = valid & (pos != q)
    q_t0, q_t1 = idx.t0[q], idx.t1[q]
    # tracked at the same time: the spans overlap by more than LINK_OVERLAP_S (a hand-off overlap is "after"); the
    # measured spans where both were measured in 3D (a single-camera tail does not make two tracks simultaneous)
    both = (first_t >= 0) & (idx.first_t[q] >= 0)
    s0, s1 = np.where(both, first_t, t0), np.where(both, last_t, t1)
    r0, r1 = np.where(both, idx.first_t[q], q_t0), np.where(both, idx.last_t[q], q_t1)
    overlap = np.minimum(s1, r1) - np.maximum(s0, r0)
    same = others & (overlap > config.LINK_OVERLAP_S * config.SYNC_HZ)
    after = others & ~same & (s0 + s1 >= r0 + r1)
    before = others & ~same & ~after
    F = {"same": same, "after": after, "before": before, "others": others}
    motion, known = np.zeros(n), np.zeros(n)
    gap_s = np.zeros(n)
    dist = np.full(n, np.nan)
    gap_s[after] = np.maximum(t0[after] - q_t1, 0) / config.SYNC_HZ
    gap_s[before] = np.maximum(q_t0 - t1[before], 0) / config.SYNC_HZ
    reach_bad = np.zeros(n, bool)
    if idx.last_t[q] >= 0:  # motion between measured ends (where both were measured)
        for m, mgap, d in (
                (after & (first_t >= 0), lambda m: (first_t[m] - idx.last_t[q]) / config.SYNC_HZ,
                 lambda m: np.linalg.norm(first[m] - idx.last[q], axis=1)),
                (before & (last_t >= 0), lambda m: (idx.first_t[q] - last_t[m]) / config.SYNC_HZ,
                 lambda m: np.linalg.norm(idx.first[q] - last[m], axis=1))):
            gap_m, dist[m] = np.maximum(mgap(m), 0.0), d(m)
            reach_bad[m] = dist[m] > config.LINK_MAX_SPEED_MPS * gap_m + config.LINK_SLACK_M
            near = np.flatnonzero(m)[gap_m <= config.LINK_MOTION_MAX_GAP_S]
            motion[near] = motion_llr(gap_m[gap_m <= config.LINK_MOTION_MAX_GAP_S], dist[near])
            known[near] = 1.0
    # same time: median distance at common measured instants (one object tracked twice is within LINK_TWICE_M)
    same_ids = np.flatnonzero(same & (first_t >= 0)) if idx.first_t[q] >= 0 else np.zeros(0, np.int64)
    apart = np.zeros(n, bool)
    if len(same_ids):
        tq, rq = idx.measured(int(identity))
        for j in same_ids.tolist():
            tk, rk = idx.measured(int(idx.ids[pos[j]]), int(q_t0), int(q_t1))
            common, ia, ib = np.intersect1d(tq, tk, assume_unique=True, return_indices=True)
            if len(common) >= config.APART_MIN_INSTANTS:
                med = float(np.median(np.linalg.norm(rq[ia] - rk[ib], axis=1)))
                dist[j] = med
                if med > config.LINK_TWICE_M:
                    apart[j] = True
                else:
                    motion[j], known[j] = float(motion_llr(0.0, med)), 1.0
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
                # the best pair of looks (one row per look; the pooled mean for one look); each row's value as in the
                # full product whatever the rows asked for (pooled_similarity), the max of exact values exact
                if rows is None:
                    sel = np.arange(len(ks))
                    slot = ks
                else:  # the pooled rows of these candidates
                    inv = np.full(len(idx.ids), -1, np.int64)
                    inv[pos] = np.arange(n)
                    sel = np.flatnonzero(inv[ks] >= 0)
                    slot = inv[ks[sel]]
                best = np.full(n, -np.inf)
                for r in row.tolist():
                    np.maximum.at(best, slot, pooled_similarity(mat[sel], mat[r]))
                has = np.unique(slot)
                sim[has] = best[has]
                kn[has] = 1.0
                near = has[~same[has] & (gap_s[has] <= config.LINK_MOTION_MAX_GAP_S) & others[has]]
                mine = {}  # the query's own windows (its end, its start), read when a near candidate needs one
                for j in near.tolist():
                    k = int(pos[j])
                    i = int(idx.ids[k])
                    end = bool(after[j])
                    if end not in mine:
                        mine[end] = idx.descriptors(model, identity, q_t1 - w, q_t1) if end else \
                            idx.descriptors(model, identity, q_t0, q_t0 + w)
                    if end:
                        a, b = mine[end], idx.descriptors(model, i, idx.t0[k], idx.t0[k] + w)
                    else:
                        a, b = mine[end], idx.descriptors(model, i, idx.t1[k] - w, idx.t1[k])
                    found = similarity(a, b)
                    if found is not None:
                        sim[j] = found["similarity"]
                        sc[j] = float(found["mode"] == "same_camera")
        F[f"sim_{model}"], F[f"known_{model}"], F[f"samecam_{model}"] = sim * kn, kn, sim * kn * sc
    return idx, q, F


def pooled_similarity(mat: np.ndarray, q: np.ndarray) -> np.ndarray:
    """mat @ q, each row's value computed by the same arithmetic whatever the other rows (`np.einsum` without
    optimize: a per-row loop). A BLAS product (`@`) blocks rows by how many there are, so a row's float32 value
    depended on the row set (795 of 7232 rows differed between a subset and the full product): an unchanged pair then
    scored differently at the next epoch, and checking a kept list on the changed rows alone was not exact."""
    return np.einsum("ij,j->i", mat, q)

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
    them, not a share of all candidates). Computed now (links_cached keeps them)."""
    idx = _fresh_index(state)
    with state.lock:
        if idx.epoch != state.epoch():
            idx.refresh()
        return _rank(state, idx, identity, limit)[0]


def links_cached(state: State, identity: int, limit: int = 8, stale_ok: bool = False):
    """``links`` kept per identity (the registry's ``propose.links``), exactly what ``links`` gives now: an entry
    stamped at epoch e is used when nothing changed since that could change it - ``_still_ranked``: the identity
    itself, every identity the ranking examined (the listed ones and those passed over before the last listed one), and
    no identity changed since whose new pair with it would now rank before the last listed one (or be listed at all
    when the list is short). The pair features of two identities depend on those two rows only, so this misses
    nothing; anything else (or a log that does not reach back) computes it again.

    stale_ok (a page that must answer at once): the entry as it is without bringing the index up to date ((list,
    valid)); else the list (computed when needed)."""
    cache = state.derived.identity_cache("propose.links", config.LINKS_CACHE_KEPT)
    key = (int(identity), int(limit))
    if stale_ok:
        idx = state.derived.peek("propose.index")
        with state.lock:
            if idx is not None and idx.epoch == state.epoch():
                e = cache.entry(key, lambda en, ch: _still_ranked(state, idx, int(identity), en, ch))
                if e is not None:
                    return e.value, True
        return cache.stale_value(key, None), False
    idx = _fresh_index(state)
    with state.lock:
        if idx.epoch != state.epoch():
            idx.refresh()
        e = cache.entry(key, lambda en, ch: _still_ranked(state, idx, int(identity), en, ch))
        if e is not None:
            return e.value
        epoch = state.epoch()
        out, examined, last, full = _rank(state, idx, int(identity), int(limit))
        cache.put(key, out, epoch, deps={int(identity)} | examined, extra=(last, full))
        return out


def _fresh_index(state: State) -> "_Index":
    """The proposers' index brought up to date outside the State's lock (its slow part)."""
    return _index(state, Geometry.of(state))


def _rank(state: State, idx, identity: int, limit: int):
    """(links, identities examined, sort key of the last listed (None: none), the list is full) - under the lock."""
    _, q, F = pair_features(state, identity, idx)
    if q is None:
        return [], set(), None, False
    g = idx.g
    z = link_logit(F)
    ok = F["others"] & ~F["reach_bad"] & ~F["apart"]
    order = np.flatnonzero(ok)
    order = order[np.lexsort((-idx.n_clear[order], F["gap_s"][order], -z[order]))]
    out, examined, last = [], set(), None
    for k in order.tolist():
        if len(out) >= limit:
            break
        other = int(idx.ids[k])
        examined.add(other)
        if any(e["source"] == "human" for e in state.edges_between(int(identity), other, "different")):
            continue
        is_same = bool(F["same"][k])
        if is_same and g.seen_apart(state.tracklets_of(int(identity)), state.tracklets_of(other)):
            continue
        last = _sort_key(z, F, idx, k)
        app = F["sim_recording"][k] if F["known_recording"][k] else \
            F["sim_generic"][k] if F["known_generic"][k] else None
        out.append({"identity": other, "p": round(float(1.0 / (1.0 + np.exp(-z[k]))), 4),
                    "why": {"gap_s": round(float(F["gap_s"][k]), 1),
                            "distance_m": None if not np.isfinite(F["dist"][k]) else round(float(F["dist"][k]), 3),
                            "appearance": None if app is None else round(float(app), 4), "same_time": is_same},
                    "n_clear": int(idx.n_clear[k])})
    return out, examined, last, len(out) >= limit


def _sort_key(z, F, idx, k) -> tuple:
    """The ranking's order of candidate row k (lexsort by -z, gap, -n_clear, then the row: stable)."""
    return (-float(z[k]), float(F["gap_s"][k]), -int(idx.n_clear[k]), int(k))


def _still_ranked(state: State, idx, identity: int, entry, changed: set) -> bool:
    """Is a links entry (``links_cached``) still exactly what a ranking now would give? Under the lock, the index at
    the State's epoch."""
    if identity in changed or entry.deps & changed:
        return False
    last, full = entry.extra
    rows = sorted(idx.pos_of[j] for j in changed if j in idx.pos_of and idx.valid[idx.pos_of[j]])
    if not rows:
        return True
    # the changed rows' features alone (O(changed), not O(identities)): the full computation's per-row arithmetic, bit
    # for bit (test_cache_discipline), so each row's place in the ranking is exactly the full ranking's
    _, q, F = pair_features(state, identity, idx, rows=rows)
    if q is None:
        return False
    z = link_logit(F)
    ok = F["others"] & ~F["reach_bad"] & ~F["apart"]
    for j, k in enumerate(rows):
        if not ok[j]:
            continue
        key = (-float(z[j]), float(F["gap_s"][j]), -int(idx.n_clear[k]), int(k))  # _sort_key of row k
        if not full or last is None or key < last:
            return False  # it would now be listed (or examined before the last listed one)
    return True


# --------------------------------------------------------------------------- refitting the link model (CPU)

class _Groups(_Index):
    """The links index over given groups of tracklets (key -> tracklets) in place of the state's identities: the
    features as they would be if these groups were the identities (``fit_links``: before the human answers)."""

    _MEMO = False  # its rows are groups, not the State's identities: nothing of it is kept in the registry

    def __init__(self, state: State, g: Geometry, groups: dict, vectors: dict):
        self.st, self.g = state, g
        self.epoch = state.epoch()
        self.vectors, self._groups = vectors, {}
        self.app = {m: {} for m in vectors}
        self._pooled_vec = {m: {} for m in vectors}
        self._pooled_cache: dict = {}
        self.tracks: dict = {}
        self.members = {int(k): sorted(int(t) for t in v) for k, v in groups.items()}
        self._alloc(0)
        with state.lock:
            trs = {t: state._tracklets[t] for tls in self.members.values() for t in tls}
        for key, tls in self.members.items():
            k = self._slot(key)
            rs = [trs[t] for t in tls if trs[t].n_ok > 0 and trs[t].t0_ok >= 0]
            if not rs:
                continue
            self.valid[k] = True
            self.t0[k], self.t1[k] = min(r.t0_ok for r in rs), max(r.t1_ok for r in rs)
            self.n_clear[k], self.n_tracklets[k] = sum(r.nc_ok for r in rs), len(rs)
            if len(rs) >= 2:
                self._track(k, key, g.group_positions([r.id for r in rs]))
        with state.lock:
            self._set_appearance(self.members)

    def refresh(self) -> None:
        pass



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

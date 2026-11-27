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

import math
import threading
import weakref
from pathlib import Path

import numpy as np

from . import config
from .geometry3d import BODY, INCH, Geometry
from .state import BAD_POSE, OUT, State


# --------------------------------------------------------------------------- attach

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


def attach(state: State, tracklet: int, limit: int = 5, candidates=None) -> list[dict]:
    """Identities whose projected 3D pose the tracklet's detections match:
    ``[{identity, score, n_compared, n_match, anchor: [tracklet det, identity det]}]``, best first (most matching
    instants, then score = n_match / n_compared). The tracklet's own identity is a candidate (measured without the
    tracklet) when it holds other tracklets. Excluded: identities with a detection in the tracklet's camera at
    TWO_POSES_MIN_INSTANTS instants or more that is not a double detection of the tracklet's, and identities with
    an active human ``different`` to the tracklet."""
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
    out = []
    for i in cands:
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
        self._built = False
        self.vectors = _load_vectors(state)  # model -> (det, vec (k, D), cam, t)
        self.crop_ident = {m: np.full(len(v[0]), -1, np.int64) for m, v in self.vectors.items()}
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

    def refresh(self) -> None:
        with self._lock:
            pending, built = set(self._pending), self._built
        if built and not pending:
            return
        # the Geometry summaries (positions) first, without any lock: the slow part on first use
        for i in (pending if built else [r["id"] for r in self.st.identities()]):
            try:
                self.g.summary(int(i))
            except KeyError:
                pass
        if getattr(self, "_reload_vectors", False):
            self._reload_vectors = False
            vectors = _load_vectors(self.st)
            with self._lock:
                self.vectors = vectors
                self.crop_ident = {m: np.full(len(v[0]), -1, np.int64) for m, v in vectors.items()}
                self.app = {m: {} for m in vectors}
                self._pooled_vec = {m: {} for m in vectors}
                self._pooled_cache = {}
        with self.st.lock:
            with self._lock:
                pending, built = self._pending, self._built
                self._pending, self._built = set(), True
            if not built:
                self._alloc(0)
                for m in self.vectors:
                    self.crop_ident[m][:] = -1
                    self.app[m], self._pooled_vec[m] = {}, {}
                pending = {r["id"] for r in self.st.identities()}
            self._update(pending)

    def _update(self, ids: set) -> None:
        """Re-read the given identities (holding the State's lock)."""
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
            self.first_t[k] = self.last_t[k] = -1
            self.first[k] = self.last[k] = np.nan
            if r["n_tracklets"] >= 2:  # one tracklet = one camera: never measured in 3D
                s = g.summary(i)
                if s["n_measured"]:
                    self.first_t[k], self.last_t[k] = s["t_first"], s["t_last"]
                    self.first[k], self.last[k] = s["first"], s["last"]
            members[i] = st.tracklets_of(i)
        for model in self.vectors:
            self._appearance(model, ids, members)

    def _appearance(self, model: str, ids: set, members: dict) -> None:
        det, vec, _, t = self.vectors[model]
        cid = self.crop_ident[model]
        tl_of = self.st.tracklet_of
        tl = np.where(det < len(tl_of), tl_of[np.minimum(det, len(tl_of) - 1)], -1)  # ids removed since: none
        gone = np.isin(cid, np.fromiter(ids, np.int64, len(ids)))
        affected = set(np.unique(cid[gone]).tolist()) | set(members)
        cid[gone] = -1
        tl_to_i = {x: i for i, tls in members.items() for x in tls}
        if tl_to_i:
            sel = np.flatnonzero(np.isin(tl, np.fromiter(tl_to_i, np.int64, len(tl_to_i)))
                                 & ((self.st.flags[np.minimum(det, len(tl_of) - 1)] & OUT) == 0) & (t >= 0))
            cid[sel] = [tl_to_i[x] for x in tl[sel].tolist()]
        for i in affected:
            sel = np.flatnonzero(cid == i)
            if len(sel):
                sel = sel[np.argsort(t[sel], kind="stable")]
                self.app[model][i] = sel
                s = np.asarray(vec[sel], np.float32).sum(axis=0)
                norm = float(np.linalg.norm(s))
                if norm > 1e-9:
                    self._pooled_vec[model][i] = s / norm
                else:
                    self._pooled_vec[model].pop(i, None)
            else:
                self.app[model].pop(i, None)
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
            det, vec = det[keep], np.asarray(vec)[keep]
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


def _index(state: State, g: Geometry) -> _Index:
    with _indexes_lock:
        idx = _indexes.get(state)
        if idx is None or idx.g is not g:
            idx = _indexes[state] = _Index(state, g)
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


def pair_features(state: State, identity: int) -> tuple:
    """(Index, query position q, dict of arrays over every identity of the index): relation (``same``, ``after``,
    ``before``), ``gap_s``, ``dist`` (m, NaN unknown), ``reach_bad``, ``apart`` and the model FEATURES."""
    from data_engine.solve.link_ranking import similarity

    g = Geometry.of(state)
    idx = _index(state, g)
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
        pq = g.positions(int(identity))
        mq = pq.measured
        tq, rq = pq.t[mq], pq.root[mq]
        for k in same_ids.tolist():
            pk = g.positions(int(idx.ids[k]), int(q_t0), int(q_t1))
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


def link_logit(F: dict) -> np.ndarray:
    """Log-odds of 'same object' from the features (config.LINK_MODEL: a logistic model fitted on human answers)."""
    m = config.LINK_MODEL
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

"""Reads for the edit tools' pages (docs/REDESIGN.md 12.5): what a person is shown to decide with. Pure reads over the
State and the appearance vectors (``de2.appearance``, dense per-detection unit vectors; ``suspects._vecs`` holds them
sorted by detection id); nothing here writes.

* ``thumbs(st, identity, k)`` - the person's face on a card: clear detections nearest the person's MEAN appearance
  vector, per camera, spread over time; detections in the farthest ``1 - LOOK_THUMB_KEEP`` of their camera are never
  picked (a thumbnail must look like the person the name stands for). Without vectors: clear views spread over time
  and cameras (``questions._spread``). Cached per identity until its membership or flags change.
* ``agreement(st, identity)`` - how little each tracklet agrees with the rest of its person: the cosine distance between
  the tracklet's mean vector and the mean of the rest of the person; the tracklets far above the person's own spread
  (median + LOOK_FIRST_MAD x MAD, at least LOOK_FIRST_MIN_DIST, at most LOOK_FIRST_SHARE of them) are "Look at these
  first", and for those the 3D check of ``propose.attach`` (the person measured without the tracklet) adds whether the
  pose agrees, when the recording's geometry is built. Cached like thumbs.
* ``suggest(st, tracklets, exclude)`` - where a set of tracklets may go: ``propose.attach`` (3D, measured) over the
  largest of them when the geometry is built, and appearance (the set's mean against every sizeable person's mean).
* ``people(st, ...)`` - the person chooser's pool: identities with thumbnails, filtered by name or number, by time
  overlap and by camera.
* ``gap_candidates(st, identity, t0, t1)`` - fragments (identities below ``config.PEOPLE_MIN_CLEAR``) seen during a gap
  of a person, ranked by fit: appearance, continuity (seen in the camera where the person was last seen just before,
  or first seen just after) and the person's cameras; never one seen at the same time in the same camera as the person
  (two objects) nor one a person said is not this one.
* ``unassigned(st, ...)`` - every identity below the size threshold, filtered, sorted and paged.
* ``part_suggestions(st, tracklet, at, identity)`` - for a split: which parts look alike (the same label suggested) and
  who each label likely is (this person, another person, or nobody known), from appearance and, where measured, 3D.
* ``track_instant(st, tracklets, t)`` - per camera, the first detection at or after an instant (a track split).

Every result for a labeler is free of scores; ``admin=True`` adds ``details``.
"""
from __future__ import annotations

import math
import threading
import weakref
from collections import defaultdict

import numpy as np

from . import config
from .state import OUT, State

_caches: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_lock = threading.Lock()


def _cache(st: State, name: str) -> dict:
    with _lock:
        per = _caches.get(st)
        if per is None:
            per = _caches[st] = {}
        return per.setdefault(name, {})


def _members_key(st: State, identity: int) -> tuple:
    r = st.identity_summary(int(identity))
    return tuple(sorted(st.tracklets_of(int(identity)))), r["n"], r["n_clear"]


def _cached(st: State, name: str, identity: int, compute):
    """compute() cached per identity until its membership or flags change."""
    with st.lock:
        key = _members_key(st, identity)
    c = _cache(st, name)
    held = c.get(int(identity))
    if held is not None and held[0] == key:
        return held[1]
    ready = vectors_ready(st)
    value = compute()
    if not ready:  # computed without the appearance vectors (still loading): not kept
        return value
    with _lock:
        c[int(identity)] = (key, value)
        if len(c) > config.LOOK_CACHE_KEPT:
            for k in list(c)[: len(c) - config.LOOK_CACHE_KEPT]:
                c.pop(k, None)
    return value


# --------------------------------------------------------------------------- vectors
_loading: "weakref.WeakSet" = weakref.WeakSet()


def vectors_ready(st: State) -> bool:
    """Are the appearance vectors loaded? If not, they start loading in a background thread (felix: 2.1 M rows read
    from disk once) and the reads answer without them meanwhile - a page never waits for them."""
    from . import suspects
    with suspects._lock:
        if st in suspects._vectors:
            return True
    with _lock:
        if st in _loading:
            return False
        _loading.add(st)
    threading.Thread(target=suspects._vecs, args=(st,), name="de2-vectors", daemon=True).start()
    return False


def vectors(st: State, dets) -> tuple[np.ndarray, np.ndarray]:
    """(mask of the detections that have a vector, their unit vectors float32 (k, D)); none while they load."""
    from .suspects import _vecs
    d = np.asarray(dets, np.int64)
    if not vectors_ready(st):
        return np.zeros(len(d), bool), np.zeros((0, 1), np.float32)
    v = _vecs(st)
    if v is None or not len(d):
        return np.zeros(len(d), bool), np.zeros((0, 1), np.float32)
    det_sorted, vec, order = v
    if not len(det_sorted):
        return np.zeros(len(d), bool), np.zeros((0, 1), np.float32)
    pos = np.clip(np.searchsorted(det_sorted, d), 0, len(det_sorted) - 1)
    have = det_sorted[pos] == d
    rows = pos[have] if order is None else order[pos[have]]
    if not len(rows):
        return have, np.zeros((0, 1), np.float32)
    srt = np.argsort(rows, kind="stable")  # read the memory map in row order
    x = np.empty((len(rows), vec.shape[1]), np.float32)
    x[srt] = np.asarray(vec[rows[srt]], np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    return have, x


def _unit(v) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else None


def _usable(st: State, dets: np.ndarray, clear: bool = False) -> np.ndarray:
    d = np.asarray(dets, np.int64)
    if not len(d):
        return d
    keep = ((st.flags[d] & OUT) == 0) & (st.det["t"][d] >= 0)
    if clear:
        keep &= st.det["clear"][d]
    return d[keep]


def _dets_of_identity(st: State, identity: int) -> np.ndarray:
    tls = st.tracklets_of(int(identity))
    return np.concatenate([np.asarray(st.dets_of(t), np.int64) for t in tls] or [np.zeros(0, np.int64)])


def mean_vector(st: State, identity: int) -> np.ndarray | None:
    """The unit mean appearance vector of an identity's usable detections (cached), or None."""
    def compute():
        with st.lock:
            d = _usable(st, _dets_of_identity(st, identity))
        have, x = vectors(st, d)
        return _unit(x.sum(axis=0)) if len(x) else None
    return _cached(st, "mean", identity, compute)


# --------------------------------------------------------------------------- thumbnails
def _pick_medoids(st: State, d: np.ndarray, x: np.ndarray, k: int) -> list[int]:
    """k detections nearest the mean of x, per camera, spread over time (d and x aligned, all with vectors)."""
    mean = _unit(x.sum(axis=0))
    if mean is None:
        return []
    sim = x @ mean
    cams = st.det["cam"][d]
    t = st.det["t"][d]
    per = []
    for c in np.unique(cams):
        sel = np.flatnonzero(cams == c)
        cut = np.quantile(sim[sel], 1.0 - config.LOOK_THUMB_KEEP) if len(sel) > 2 else -2.0
        sel = sel[sim[sel] >= cut]
        sel = sel[np.argsort(t[sel], kind="stable")]
        per.append((-float(np.median(sim[sel])) if len(sel) else 0.0, -len(sel), int(c), sel))
    per.sort()  # the cameras where the person looks most like themselves first
    if not per:
        return []
    alloc = defaultdict(int)
    for j in range(k):
        alloc[j % len(per)] += 1
    out = []
    for j, (_m, _n, _c, sel) in enumerate(per):
        m = alloc.get(j, 0)
        if not m or not len(sel):
            continue
        edges = np.linspace(0, len(sel), min(m, len(sel)) + 1).astype(int)
        for lo, hi in zip(edges[:-1], edges[1:]):
            if hi > lo:
                seg = sel[lo:hi]
                out.append(int(d[seg[int(np.argmax(sim[seg]))]]))
    out = list(dict.fromkeys(out))[:k]
    out.sort(key=lambda det: int(st.det["t"][det]))
    return out


def thumbs(st: State, identity: int, k: int = 3) -> list[int]:
    """Detections that look most like the person, per camera, spread over time (see the module docstring)."""
    def compute():
        from .questions import _spread
        with st.lock:
            alld = _dets_of_identity(st, identity)
            d = _usable(st, alld, clear=True)
            if len(d) < config.LOOK_THUMB_MIN_VECTORS:
                d = _usable(st, alld)
        have, x = vectors(st, d)
        if have.sum() >= config.LOOK_THUMB_MIN_VECTORS:
            got = _pick_medoids(st, d[have], x, config.LOOK_THUMBS_KEPT)
            if got:
                return got
        with st.lock:
            return _spread(st, alld, config.LOOK_THUMBS_KEPT)
    return list(_cached(st, "thumbs", identity, compute))[:k]


def _cameras(st: State, identity: int) -> list[str]:
    return sorted({st.tracklet_summary(t)["camera"] for t in st.tracklets_of(int(identity))})


def brief(st: State, identity: int, k: int = 3) -> dict:
    """What a card shows of a person: {identity, label, n, n_clear, t0, t1, cameras, tracklets, thumbs: [det]}."""
    with st.lock:
        r = st.identity_summary(int(identity))
        cams = _cameras(st, identity)
    return {"identity": r["id"], "label": r["label"], "n": r["n"], "n_clear": r["n_clear"], "t0": r["t0"], "t1": r["t1"],
            "cameras": cams, "tracklets": r["n_tracklets"], "thumbs": thumbs(st, r["id"], k)}


# --------------------------------------------------------------------------- agreement
def _tracklet_sums(st: State, tracklets) -> dict:
    """tracklet -> (sum of its usable unit vectors, count)."""
    with st.lock:
        parts = [(t, _usable(st, np.asarray(st.dets_of(t), np.int64))) for t in tracklets]
    d = np.concatenate([p for _, p in parts] or [np.zeros(0, np.int64)])
    owner = np.concatenate([np.full(len(p), t, np.int64) for t, p in parts] or [np.zeros(0, np.int64)])
    have, x = vectors(st, d)
    owner = owner[have]
    out = {}
    if len(owner):
        order = np.argsort(owner, kind="stable")
        o, xs = owner[order], x[order]
        first = np.flatnonzero(np.r_[True, o[1:] != o[:-1]])
        sums = np.add.reduceat(xs, first, axis=0)
        counts = np.diff(np.r_[first, len(o)])
        for i, f in enumerate(first):
            out[int(o[f])] = (sums[i], int(counts[i]))
    return out


def agreement(st: State, identity: int, admin: bool = False) -> dict:
    """{identity, scored: n, look_first: [{tracklet, reasons: [{code, values}]}], details?} (see the docstring)."""
    def compute():
        with st.lock:
            tls = list(st.tracklets_of(int(identity)))
            n_of = {t: st.tracklet_summary(t)["n"] for t in tls}
        sums = _tracklet_sums(st, tls)
        total = sum((s for s, _ in sums.values()), np.zeros(1, np.float32)) if sums else None
        dist = {}
        for t, (s, c) in sums.items():
            if c < config.LOOK_MIN_VECTORS:
                continue
            rest = _unit(total - s)
            mine = _unit(s)
            if rest is None or mine is None:
                continue
            dist[t] = float(1.0 - mine @ rest)
        eligible = [t for t in dist if n_of.get(t, 0) >= config.LOOK_FIRST_MIN_DETS]
        flagged = []
        if len(eligible) >= 2:
            vals = np.array([dist[t] for t in eligible])
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) or 1e-3
            bar = max(config.LOOK_FIRST_MIN_DIST, med + config.LOOK_FIRST_MAD * mad)
            flagged = sorted((t for t in eligible if dist[t] >= bar), key=lambda t: -dist[t])
            flagged = flagged[:max(1, math.ceil(config.LOOK_FIRST_SHARE * len(eligible)))]
        pose = _pose_agreement(st, identity, flagged[:config.LOOK_ATTACH_MAX]) if flagged else {}
        return {"dist": dist, "flagged": flagged, "pose": pose}
    got = _cached(st, "agreement", identity, compute)
    items = []
    for t in got["flagged"]:
        reasons = [{"code": "look.why.appearance", "values": {}}]
        p = got["pose"].get(t)
        if p is not None and p["n_compared"]:
            share = p["n_match"] / p["n_compared"]
            if share < config.SUSPECT_ATTACH_SHOWN:
                reasons.append({"code": "look.why.pose", "values": {"percent": int(round(100 * share))}})
        items.append({"tracklet": int(t), "reasons": reasons})
    out = {"identity": int(identity), "scored": len(got["dist"]), "look_first": items,
           "pending": not vectors_ready(st)}  # the vectors are still loading: ask again later
    if admin:
        out["details"] = {"dist": {str(k): round(v, 4) for k, v in got["dist"].items()},
                          "pose": {str(k): v for k, v in got["pose"].items()}}
    return out


def _pose_agreement(st: State, identity: int, tracklets) -> dict:
    """tracklet -> {n_match, n_compared} of the person (measured without it) against it, when the geometry is built."""
    from .edits import _geometry
    if _geometry(st) is None:
        return {}
    from . import propose
    out = {}
    for t in tracklets:
        try:
            with st.lock:
                if len(st.tracklets_of(int(identity))) < 2:
                    break
                cands = propose.attach(st, int(t), limit=0, candidates=[int(identity)])
        except Exception:  # a proposer failing never breaks the page
            continue
        mine = [c for c in cands if c["identity"] == int(identity)]
        out[int(t)] = {"n_match": int(mine[0]["n_match"]) if mine else 0,
                       "n_compared": int(mine[0]["n_compared"]) if mine else 0}
    return out


# --------------------------------------------------------------------------- where it may go
def _people_rows(st: State, min_clear: int) -> list[dict]:
    return st.identities(min_clear)


def _set_mean(st: State, dets) -> np.ndarray | None:
    have, x = vectors(st, _usable(st, np.asarray(dets, np.int64)))
    return _unit(x.sum(axis=0)) if len(x) else None


def suggest(st: State, tracklets, exclude=(), limit: int = config.LOOK_SUGGEST_LIMIT, admin: bool = False) -> list:
    """Where these tracklets may go, best first: [brief + why]. 3D (propose.attach over the largest tracklets, when
    the geometry is built) first, then appearance (their mean against every sizeable person's mean)."""
    from .edits import _geometry
    tls = [int(t) for t in dict.fromkeys(tracklets)]
    skip = {int(x) for x in exclude}
    with st.lock:
        own = {st.identity_of(t) for t in tls if st.has_tracklet(t)}
        skip |= {x for x in own if x is not None}
        dets = np.concatenate([np.asarray(st.dets_of(t), np.int64) for t in tls if st.has_tracklet(t)]
                              or [np.zeros(0, np.int64)])
        tmin = int(st.det["t"][dets][st.det["t"][dets] >= 0].min()) if len(dets) else -1
        tmax = int(st.det["t"][dets].max()) if len(dets) else -1
    found: dict = {}
    if _geometry(st) is not None and tls:
        from . import propose
        with st.lock:
            ranked = sorted((t for t in tls if st.has_tracklet(t)), key=lambda t: -st.tracklet_summary(t)["n_clear"])
        for t in ranked[:config.LOOK_SUGGEST_ATTACH]:
            try:
                with st.lock:
                    cands = propose.attach(st, t, limit=0, exclude=skip)
            except Exception:
                continue
            for c in cands:
                if c["n_match"] < config.LOOK_SUGGEST_MIN_MATCH:
                    continue
                a = found.setdefault(int(c["identity"]), {"match": 0, "compared": 0, "sim": None})
                a["match"] += int(c["n_match"])
                a["compared"] += int(c["n_compared"])
    mine = _set_mean(st, dets)
    if mine is not None:
        for r in _people_rows(st, config.LOOK_SUGGEST_MIN_CLEAR):
            i = r["id"]
            if i in skip:
                continue
            m = mean_vector(st, i)
            if m is None:
                continue
            sim = float(mine @ m)
            if sim >= config.LOOK_SUGGEST_MIN_SIM or i in found:
                found.setdefault(i, {"match": 0, "compared": 0, "sim": None})["sim"] = sim
    ranked = sorted(found.items(), key=lambda kv: (-kv[1]["match"], -(kv[1]["sim"] or -1.0), kv[0]))
    out = []
    for i, a in ranked[:limit]:
        try:
            b = brief(st, i)
        except KeyError:
            continue
        if a["match"]:
            b["why"] = {"code": "look.why.where", "values": {"instants": a["match"]}}
        elif b["t1"] >= 0 and tmin >= 0 and b["t1"] < tmin:
            b["why"] = {"code": "look.why.looks_before", "values": {}}
        elif b["t0"] >= 0 and tmax >= 0 and b["t0"] > tmax:
            b["why"] = {"code": "look.why.looks_after", "values": {}}
        else:
            b["why"] = {"code": "look.why.looks", "values": {}}
        if admin:
            b["details"] = a
        out.append(b)
    return out


def people(st: State, q: str | None = None, t0: int | None = None, t1: int | None = None, camera: str | None = None,
           exclude=(), offset: int = 0, limit: int = 20, min_clear: int | None = None) -> dict:
    """The chooser's pool: {total, people: [brief]} largest first; a search by name or number looks at every
    identity, otherwise those with at least ``min_clear`` (default PEOPLE_MIN_CLEAR) clear detections."""
    needle = (q or "").strip().lower().lstrip("#")
    floor = 0 if needle else (config.PEOPLE_MIN_CLEAR if min_clear is None else min_clear)
    skip = {int(x) for x in exclude}
    rows = []
    with st.lock:
        for r in st.identities(floor):
            if r["id"] in skip:
                continue
            if needle and not (str(r["id"]).startswith(needle) or needle in (r["label"] or "").lower()):
                continue
            if t0 is not None and t1 is not None and not (r["t0"] <= t1 and t0 <= r["t1"]):
                continue
            if camera and camera not in _cameras(st, r["id"]):
                continue
            rows.append(r["id"])
    if needle:  # a number typed in full comes first, then names that start with what was typed
        rows.sort(key=lambda i: (str(i) != needle, not str(i).startswith(needle)))
    return {"total": len(rows), "offset": offset, "people": [brief(st, i) for i in rows[offset:offset + limit]]}


# --------------------------------------------------------------------------- gaps of a person
def _identity_table(st: State) -> dict:
    """Per state version: {identity: (cameras, tracklets)} of every identity (cheap to rebuild, read often)."""
    c = _cache(st, "table")
    v = st.version()
    held = c.get("v")
    gen = getattr(st, "_gen", None)
    if held is not None and held[0] == (v, gen, len(st.identities(0))):
        return held[1]
    with st.lock:
        out = {}
        for r in st.identities(0):
            tls = st.tracklets_of(r["id"])
            out[r["id"]] = (tuple(sorted({st.tracklet_summary(t)["camera"] for t in tls})), tuple(tls))
    with _lock:
        c["v"] = ((v, gen, len(out)), out)
    return out


def _intervals_by_camera(st: State, tracklets) -> dict:
    out = defaultdict(list)
    for t in tracklets:
        s = st.tracklet_summary(t)
        if s["t0"] >= 0:
            out[s["camera"]].append((s["t0"], s["t1"]))
    return out


def gap_candidates(st: State, identity: int, t0: int, t1: int, limit: int = config.LOOK_GAP_LIMIT,
                   admin: bool = False) -> dict:
    """Fragments seen during [t0, t1] that may be this person, best first (see the module docstring)."""
    pad = int(config.LOOK_GAP_PAD_S * config.SYNC_HZ)
    near = config.LOOK_GAP_NEAR_S * config.SYNC_HZ
    with st.lock:
        me = st.identity_summary(int(identity))
        my_tls = st.tracklets_of(me["id"])
        mine_by_cam = _intervals_by_camera(st, my_tls)
        my_cams = set(mine_by_cam)
        before = max(((iv[1], c) for c, ivs in mine_by_cam.items() for iv in ivs if iv[1] <= t0 + pad),
                     default=None)
        after = min(((iv[0], c) for c, ivs in mine_by_cam.items() for iv in ivs if iv[0] >= t1 - pad), default=None)
        rows = [r for r in st.identities(0) if r["id"] != me["id"] and r["n_clear"] < config.PEOPLE_MIN_CLEAR
                and r["n"] > 1 and r["t0"] >= 0 and r["t0"] <= t1 + pad and r["t1"] >= t0 - pad]
    table = _identity_table(st)
    cands = []
    with st.lock:
        for r in rows:
            cams, tls = table.get(r["id"], ((), ()))
            if any(e["source"] == "human" for e in st.edges_between(me["id"], r["id"], "different")):
                continue
            theirs = _intervals_by_camera(st, tls)
            clash = False
            for c, ivs in theirs.items():
                for a0, a1 in ivs:
                    for b0, b1 in mine_by_cam.get(c, ()):
                        if min(a1, b1) - max(a0, b0) >= config.LOOK_GAP_CLASH:
                            clash = True
            if clash:
                continue
            cands.append((r, cams, tls))
    mine_mean = mean_vector(st, me["id"])
    sims = {}
    if mine_mean is not None and cands:
        with st.lock:
            parts = [(r["id"], _usable(st, _dets_of_identity(st, r["id"]))) for r, _c, _t in cands]
        d = np.concatenate([p for _, p in parts] or [np.zeros(0, np.int64)])
        owner = np.concatenate([np.full(len(p), i, np.int64) for i, p in parts] or [np.zeros(0, np.int64)])
        have, x = vectors(st, d)
        owner = owner[have]
        if len(owner):
            order = np.argsort(owner, kind="stable")
            o = owner[order]
            first = np.flatnonzero(np.r_[True, o[1:] != o[:-1]])
            sums = np.add.reduceat(x[order], first, axis=0)
            for k, f in enumerate(first):
                u = _unit(sums[k])
                if u is not None:
                    sims[int(o[f])] = float(u @ mine_mean)
    scored = []
    for r, cams, tls in cands:
        reasons, score = [], 0.0
        sim = sims.get(r["id"])
        if sim is not None:
            score += sim
            if sim >= config.LOOK_SUGGEST_MIN_SIM:
                reasons.append({"code": "look.why.looks", "values": {}})
        if before is not None and before[1] in cams and 0 <= r["t0"] - before[0] <= near:
            score += config.LOOK_GAP_CONTINUITY
            reasons.append({"code": "look.why.after_last", "values": {"camera": before[1], "t": int(before[0])}})
        if after is not None and after[1] in cams and 0 <= after[0] - r["t1"] <= near:
            score += config.LOOK_GAP_CONTINUITY
            reasons.append({"code": "look.why.before_first", "values": {"camera": after[1], "t": int(after[0])}})
        if my_cams & set(cams):
            score += config.LOOK_GAP_CAMERA
        if not reasons:
            reasons.append({"code": "look.why.seen_then", "values": {}})
        scored.append((score, r, cams, tls, reasons, sim))
    scored.sort(key=lambda x: (-x[0], -x[1]["n"], x[1]["id"]))
    out = []
    for score, r, cams, tls, reasons, sim in scored[:limit]:
        item = fragment(st, r["id"], cams, tls)
        item["reasons"] = reasons
        if admin:
            item["details"] = {"fit": round(score, 4), "appearance": None if sim is None else round(sim, 4)}
        out.append(item)
    return {"identity": me["id"], "t0": int(t0), "t1": int(t1), "total": len(scored), "candidates": out}


# --------------------------------------------------------------------------- unassigned
def _det_middle(st: State, tracklet: int) -> int | None:
    d = np.asarray(st.dets_of(int(tracklet)), np.int64)
    if not len(d):
        return None
    ok = (st.flags[d] & OUT) == 0
    good = ok & st.det["clear"][d]
    pool = d[good] if good.any() else d[ok] if ok.any() else d
    return int(pool[len(pool) // 2])


def fragment(st: State, identity: int, cams=None, tls=None) -> dict:
    """A small card: the identity, its size and time, and one image per tracklet (at most LOOK_FRAGMENT_TRACKLETS)."""
    with st.lock:
        r = st.identity_summary(int(identity))
        tls = list(tls) if tls is not None else st.tracklets_of(r["id"])
        rows = sorted((st.tracklet_summary(t) for t in tls), key=lambda s: (s["t0"], s["id"]))
        shown = []
        for s in rows[:config.LOOK_FRAGMENT_TRACKLETS]:
            d = _det_middle(st, s["id"])
            shown.append({"id": s["id"], "camera": s["camera"], "t0": s["t0"], "t1": s["t1"], "n": s["n"],
                          "det": d})
    return {"identity": r["id"], "label": r["label"], "n": r["n"], "n_clear": r["n_clear"], "t0": r["t0"],
            "t1": r["t1"], "cameras": list(cams) if cams is not None else sorted({s["camera"] for s in rows}),
            "n_tracklets": len(rows), "tracklets": shown, "all_shown": len(rows) <= config.LOOK_FRAGMENT_TRACKLETS}


def unassigned(st: State, t0: int | None = None, t1: int | None = None, camera: str | None = None,
               singles: bool = False, sort: str = "size", offset: int = 0, limit: int = 60,
               min_clear: int | None = None) -> dict:
    """Identities below the size threshold, filtered and paged: {total, singles_hidden, cameras, people: [fragment]}."""
    floor = config.PEOPLE_MIN_CLEAR if min_clear is None else min_clear
    table = _identity_table(st)
    with st.lock:
        rows = [r for r in st.identities(0) if r["n_clear"] < floor]
    cams_all = sorted({c for r in rows for c in table.get(r["id"], ((), ()))[0]})
    hidden = 0
    keep = []
    for r in rows:
        cams = table.get(r["id"], ((), ()))[0]
        if t0 is not None and t1 is not None and not (r["t0"] >= 0 and r["t0"] <= t1 and t0 <= r["t1"]):
            continue
        if camera and camera not in cams:
            continue
        if r["n"] <= 1 and not singles:
            hidden += 1
            continue
        keep.append((r, cams))
    if sort == "time":
        keep.sort(key=lambda x: (x[0]["t0"] if x[0]["t0"] >= 0 else 1 << 40, -x[0]["n"], x[0]["id"]))
    elif sort == "camera":
        keep.sort(key=lambda x: (x[1][0] if x[1] else "~", x[0]["t0"] if x[0]["t0"] >= 0 else 1 << 40, x[0]["id"]))
    else:
        keep.sort(key=lambda x: (-x[0]["n"], x[0]["id"]))
    page = [fragment(st, r["id"], cams, table.get(r["id"], ((), ()))[1]) for r, cams in keep[offset:offset + limit]]
    return {"total": len(keep), "singles_hidden": hidden, "cameras": cams_all, "min_clear": floor,
            "offset": offset, "limit": limit, "sort": sort, "people": page}


# --------------------------------------------------------------------------- splits
def split_parts(st: State, tracklet: int, at) -> list[dict]:
    """The parts a cut of `tracklet` at the detections `at` makes, in time order: [{k, dets (array), t0, t1, n}]
    (a point at the first detection, or outside the tracklet, is dropped)."""
    d = np.asarray(st.dets_of(int(tracklet)), np.int64)
    if not len(d):
        return []
    frame = st.det["frame"]
    points = sorted({int(frame[x]) for x in at if 0 <= int(x) < st.n_det and int(st.tracklet_of[int(x)]) == int(tracklet)})
    points = [f for f in points if f > int(frame[d[0]])]
    bounds = [-(1 << 62)] + points + [1 << 62]
    parts = []
    for k in range(len(bounds) - 1):
        sel = d[(frame[d] >= bounds[k]) & (frame[d] < bounds[k + 1])]
        if not len(sel):
            continue
        tt = st.det["t"][sel]
        tt = tt[tt >= 0]
        parts.append({"k": len(parts), "dets": sel, "first": int(sel[0]), "n": int(len(sel)),
                      "t0": int(tt.min()) if len(tt) else -1, "t1": int(tt.max()) if len(tt) else -1})
    return parts


def part_suggestions(st: State, tracklet: int, at, identity: int | None = None, admin: bool = False) -> dict:
    """{parts: [{k, t0, t1, n, label, thumbs}], labels: [{label, suggestion: {kind: stays|person|unknown, identity?,
    brief?}, why}]} - parts that look alike share a label (appearance, LOOK_PARTS_SAME); each label is suggested this
    person when it looks more like the rest of the person than like anyone seen then, another person when one of
    them fits (3D where measured, else appearance >= LOOK_SUGGEST_MIN_SIM), otherwise nobody known."""
    with st.lock:
        s = st.tracklet_summary(int(tracklet))
        me = s["identity"] if identity is None else int(identity)
        parts = split_parts(st, tracklet, at)
        rest_tls = [t for t in (st.tracklets_of(me) if me is not None and st.has_identity(me) else [])
                    if t != int(tracklet)]
    means = []
    for p in parts:
        means.append(_set_mean(st, p["dets"]))
    # parts that look alike: greedy grouping by the first part of each label
    labels: list[list[int]] = []
    for i, m in enumerate(means):
        placed = False
        if m is not None:
            for grp in labels:
                ref = means[grp[0]]
                if ref is not None and float(m @ ref) >= config.LOOK_PARTS_SAME:
                    grp.append(i)
                    placed = True
                    break
        if not placed:
            labels.append([i])
    rest_mean = None
    if rest_tls:
        with st.lock:
            rd = np.concatenate([np.asarray(st.dets_of(t), np.int64) for t in rest_tls])
        rest_mean = _set_mean(st, rd)
    out_labels = []
    measures = []
    for j, grp in enumerate(labels):
        dets = np.concatenate([parts[i]["dets"] for i in grp])
        m = _set_mean(st, dets)
        t0 = min(parts[i]["t0"] for i in grp)
        t1 = max(parts[i]["t1"] for i in grp)
        measured = attach_dets(st, dets, tracklet, me) if parts else []
        top = measured[0] if measured and measured[0]["n_match"] >= config.LOOK_SUGGEST_MIN_MATCH else None
        sim_me = float(m @ rest_mean) if m is not None and rest_mean is not None else None
        best = None
        if m is not None:
            win = config.LOOK_GAP_NEAR_S * config.SYNC_HZ
            for r in st.identities(config.LOOK_SUGGEST_MIN_CLEAR):
                if r["id"] == me or not (r["t0"] <= t1 + win and t0 - win <= r["t1"]):
                    continue
                mv = mean_vector(st, r["id"])
                if mv is not None and (best is None or float(m @ mv) > best[1]):
                    best = (r["id"], float(m @ mv))
        measures.append({"top": top, "sim_me": sim_me, "best": best, "n": int(sum(parts[i]["n"] for i in grp))})
    # which label is this person: one the 3D says so, else the one that looks most like the rest of the person, else
    # the largest (only a suggestion: the person paints)
    stays = None
    if me is not None and labels:
        measured_me = [j for j, x in enumerate(measures) if x["top"] is not None and x["top"]["identity"] == me]
        looks_me = [j for j, x in enumerate(measures) if x["sim_me"] is not None]
        if measured_me:
            stays = max(measured_me, key=lambda j: measures[j]["top"]["n_match"])
        elif looks_me:
            stays = max(looks_me, key=lambda j: measures[j]["sim_me"])
        else:
            stays = max(range(len(labels)), key=lambda j: measures[j]["n"])
    sugg_of = {}
    for j, x in enumerate(measures):
        top, best, sim_me = x["top"], x["best"], x["sim_me"]
        if j == stays:
            why = {"code": "look.why.stays_where", "values": {"instants": top["n_match"]}} if top is not None and                 top["identity"] == me else {"code": "look.why.stays", "values": {}}
            sugg_of[j] = ({"kind": "stays"}, why, top or sim_me)
        elif top is not None and top["identity"] != me:
            sugg_of[j] = ({"kind": "person", "identity": top["identity"], "brief": brief(st, top["identity"])},
                          {"code": "look.why.where", "values": {"instants": top["n_match"]}}, top)
        elif best is not None and best[1] >= config.LOOK_SUGGEST_MIN_SIM and (sim_me is None or best[1] > sim_me):
            sugg_of[j] = ({"kind": "person", "identity": best[0], "brief": brief(st, best[0])},
                          {"code": "look.why.looks", "values": {}}, best[1])
        else:
            sugg_of[j] = ({"kind": "unknown"}, {"code": "look.why.nobody", "values": {}}, None)
    for j, grp in enumerate(labels):
        sug, why, score = sugg_of[j]
        item = {"label": j, "parts": grp, "suggestion": sug, "why": why}
        if admin:
            item["details"] = {"score": score if isinstance(score, dict) else None if score is None else round(score, 4)}
        out_labels.append(item)
    label_of = {i: j for j, grp in enumerate(labels) for i in grp}
    from .questions import _spread
    with st.lock:
        out_parts = [{"k": p["k"], "first": p["first"], "t0": p["t0"], "t1": p["t1"], "n": p["n"],
                      "label": label_of[p["k"]], "thumbs": _spread(st, p["dets"], 3)} for p in parts]
    return {"tracklet": int(tracklet), "identity": me, "camera": s["camera"], "parts": out_parts,
            "labels": out_labels}


def attach_dets(st: State, dets, tracklet: int, own: int | None) -> list[dict]:
    """propose.attach for a set of detections of one tracklet (a part of a split): identities measured in 3D during
    their time whose projected pose they match, best first; the tracklet's own identity is measured without the
    tracklet. [] when the recording's geometry is not built (never waits for it)."""
    from . import propose
    from .edits import _geometry
    from .geometry3d import BODY
    from .state import BAD_POSE
    g = _geometry(st)
    if g is None:
        return []
    with st.lock:
        d = np.asarray(dets, np.int64)
        t = st.det["t"][d]
        keep = (t >= 0) & ((st.flags[d] & (OUT | BAD_POSE)) == 0)
        d, t = d[keep], t[keep]
        if not len(d):
            return []
        o = np.argsort(t, kind="stable")
        d, t = d[o], t[o].astype(np.int64)
        first = np.r_[True, t[1:] != t[:-1]]
        d, t = d[first], t[first]
        c = st.cameras.index(st.tracklet_summary(int(tracklet))["camera"])
        if g.cams[c] is None:
            return []
        t0, t1 = int(t[0]), int(t[-1])
        cands = propose._overlapping(st, g, t0, t1)
        if own is not None and own not in cands and len(st.tracklets_of(own)) > 1:
            cands.append(own)
        rest = [x for x in st.tracklets_of(own) if x != int(tracklet)] if own is not None else []
    out = []
    for i in cands[:config.LOOK_PARTS_CANDIDATES]:
        try:
            p = g.group_positions(rest, t0, t1) if i == own else g.positions(i, t0, t1)
        except Exception:
            continue
        if i == own and not rest:
            continue
        if not len(p):
            continue
        usable = np.isfinite(p.joints[:, BODY, 0]).sum(axis=1) >= config.ATTACH_MIN_BODY_JOINTS
        _common, ia, ib = np.intersect1d(t, p.t, assume_unique=True, return_indices=True)
        if not len(ia):
            continue
        sel = (p.dets[ib, c] < 0) & usable[ib]
        if not sel.any():
            continue
        comparable, match = propose._vote(g, c, d[ia[sel]], p.joints[ib[sel]])
        n_compared, n_match = int(comparable.sum()), int(match.sum())
        if n_compared:
            out.append({"identity": int(i), "n_match": n_match, "n_compared": n_compared})
    out.sort(key=lambda x: (-x["n_match"], -x["n_match"] / max(x["n_compared"], 1), x["identity"]))
    return out


def track_cuts(st: State, tracklets, t: int) -> dict:
    """{tracklet: det} for every tracklet that spans instant t: its first detection at or after t (a track split cuts
    each of them there; a tracklet that starts at or after t needs no cut)."""
    out = {}
    with st.lock:
        for tl in tracklets:
            if not st.has_tracklet(tl):
                continue
            d = np.asarray(st.dets_of(int(tl)), np.int64)
            k = np.flatnonzero(st.det["t"][d] >= int(t))
            if len(k) and int(k[0]) > 0 and int(st.det["t"][d[0]]) < int(t):
                out[int(tl)] = int(d[int(k[0])])
    return out


def track_instant(st: State, tracklets, t: int) -> list[dict]:
    """Per camera of these tracklets: the first detection at or after instant t, whether it starts its tracklet (no cut
    needed there) and the last detection before t in that tracklet (what the person compares across the cut):
    [{camera, det, t, tracklet, starts, before}]."""
    best: dict = {}
    with st.lock:
        for tl in tracklets:
            if not st.has_tracklet(tl):
                continue
            d = np.asarray(st.dets_of(int(tl)), np.int64)
            tt = st.det["t"][d]
            k = np.flatnonzero(tt >= int(t))
            if not len(k):
                continue
            i = int(k[0])
            cam = st.tracklet_summary(int(tl))["camera"]
            cand = (int(tt[i]), int(d[i]), int(tl), i == 0, int(d[i - 1]) if i > 0 else None)
            if cam not in best or cand[0] < best[cam][0]:
                best[cam] = cand
    return [{"camera": c, "t": v[0], "det": v[1], "tracklet": v[2], "starts": v[3], "before": v[4]}
            for c, v in sorted(best.items())]
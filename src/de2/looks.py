"""Reads for the edit tools' pages (docs/REDESIGN.md 12.5): what a person is shown to decide with. Pure reads over the
State and the appearance vectors (``de2.appearance``, dense per-detection unit vectors; ``suspects._vecs`` holds them
sorted by detection id); nothing here writes.

* ``thumbs(st, identity, k)`` - the person's face on a card: clear detections nearest the person's MEAN appearance
  vector, per camera, spread over time (with looks: ``look_thumbs`` per look, taken in turn, so even two images show
  both outfits); detections in the farthest ``1 - LOOK_THUMB_KEEP`` of their camera are never
  picked (a thumbnail must look like the person the name stands for). Without vectors: clear views spread over time
  and cameras (``questions._spread``). Kept by the identity's content key (``identity_key``: its tracklets, their
  detections and flags, the detection table's epoch, the vector set loaded; docs/REDESIGN.md 5a).
* ``appearances(st, identity)`` - the person's looks (a clothing change: ``appearance.split_looks`` with what a person
  answered about them, ``said_looks``), None for one look;
  ``similarity(st, identity, u)`` - how much a unit vector looks like the person: the best of its looks' means, or its
  mean. Every person-level appearance score here and in de2.groups is ``similarity`` (a tracklet in the second outfit
  is compared with the second outfit, not with a blend of both).
* ``said_looks(st, identity)`` - what people answered about the person's changes of clothes (State action ``looks``,
  evidence kind ``looks``: each answer holds for the identity that holds most of its images now; per change the latest
  answer within LOOKS_SAID_TOL wins): {yes: [instant], no: [instant], ids: (evidence ids)} or None. Part of the
  identity's content key (``identity_key``), so every value kept by it is read again after an answer or its undo (the
  answer's commit also marks the identity changed: the identity caches and the link ranking follow).
* ``ask(st, identity)`` - the "Did <name> change clothes?" question about a person, or None: the looks
  ``split_looks(ask=True)`` finds with the person's answers, when one of its changes is neither answered nor one the
  machine makes on its own (config.LOOKS_ASK_*, LOOKS_MAX_SAID).
* ``agreement(st, identity)`` - how little each tracklet agrees with the rest of its person: the cosine distance between
  the tracklet's mean vector and the mean of the rest of the person (with looks: the rest of the look its time falls in,
  so a tracklet on the wrong side of a change stands out); the tracklets far above the person's own spread
  (median + LOOK_FIRST_MAD x MAD, at least LOOK_FIRST_MIN_DIST, at most LOOK_FIRST_SHARE of them) are "Look at these
  first", and for those the 3D check of ``propose.attach`` (the person measured without the tracklet) adds whether the
  pose agrees, when the recording's geometry is built. Kept like thumbs. A tracklet a person's own statement holds in
  the identity (an active human `same` link: "Looks right" from the list's review bar, a purity prompt's "They are all
  this person", a move here) is left out: the person looked and said so.
* ``suggest(st, tracklets, exclude)`` - where a set of tracklets may go: ``propose.attach`` (3D, measured) over the
  largest of them when the geometry is built, and appearance (the set's mean against every sizeable person's mean).
* ``people(st, ...)`` - the person chooser's pool: identities with thumbnails, filtered by name or number, by time
  overlap and by camera.
* ``gap_candidates(st, identity, t0, t1)`` - fragments (identities below ``config.PEOPLE_MIN_CLEAR``) seen during a gap
  of a person, ranked by fit: appearance, continuity (seen in the camera where the person was last seen just before,
  or first seen just after) and the person's cameras; never one seen at the same time in the same camera as the person
  (two objects) nor one a person said is not this one. With ``held=True`` (a stretch the Person page's 3D row shows
  with too few cameras, docs/REDESIGN.md 12.5.3) it also lists ``held``: tracklets OTHER sizeable people hold there,
  in a camera where this person has nothing then (the same clash rule), that the one geometric measurement
  (``Geometry.measure``, the State's check) finds consistent with this person and never apart - seen at the person's
  place. Taking one is the edit bar's ``belongs`` (its preview says what it changes and what it opposes).
* ``unassigned(st, ...)`` - every identity below the size threshold, filtered, sorted and paged.
* ``part_suggestions(st, tracklet, at, identity)`` - for a split: which parts look alike (the same label suggested) and
  who each label likely is (this person, another person, or nobody known), from appearance and, where measured, 3D.
* ``track_instant(st, tracklets, t)`` - per camera, the first detection at or after an instant (a track split).

Every result for a labeler is free of scores; ``admin=True`` adds ``details``.
"""
from __future__ import annotations

import hashlib
import math
import threading
from collections import defaultdict

import numpy as np

from . import config
from .state import OUT, State

_lock = threading.Lock()


def identity_key(st: State, identity: int) -> tuple:
    """The CONTENT key of an identity for the values here (docs/REDESIGN.md 5a): its tracklets, each one's detections
    and their flags, the detection table's epoch, the vector set loaded (suspects.token) and the answers about its
    looks that hold for it (``said_looks``: their evidence ids) - never counts or sums. Under the State's lock."""
    from . import suspects
    # the digest is kept per identity until a commit changes that identity (State.changed_any, the record every
    # identity cache uses): hashing a large person's every detection on each call was most of the Unassigned page's
    # time, again after every commit (2026-12-03). Inside an edit attempt the cache is not used.
    c = st.derived.identity_cache("looks.identity_key", config.LOOK_IDENTITY_KEYS_KEPT)
    e = c.entry(int(identity))
    if e is not None:
        digest = e.value
    else:
        h = hashlib.blake2b(digest_size=16)
        for t in sorted(st.tracklets_of(int(identity))):
            d = np.asarray(st.dets_of(t), np.int64)
            h.update(np.int64(t).tobytes())
            h.update(d.tobytes())
            h.update(np.asarray(st.flags[d], np.uint8).tobytes())
        digest = h.digest()
        c.put(int(identity), digest, st.epoch())
    said = said_looks(st, identity)
    return (st.det_epoch(), suspects.token(st), digest, said["ids"] if said else ())


# --------------------------------------------------------------------------- answers about looks
def _said_all(st: State) -> dict:
    """identity -> {yes, no, ids} over every looks answer in force, at the State's epoch (read again after any commit:
    an answer, its undo or a move of its images changes the epoch). Under the State's lock."""
    import json
    held = st.derived.object("looks.said", dict)
    e = st.epoch()
    if held.get("epoch") == e and not st.in_attempt():
        return held["value"]
    rows = st._conn.execute("SELECT id, status, payload FROM evidence WHERE kind='looks' ORDER BY id").fetchall()
    tol = float(config.LOOKS_SAID_TOL)
    out: dict = {}
    for eid, status, payload in rows:
        if status not in ("applied", "noop"):
            continue
        p = json.loads(payload or "{}")
        votes: dict = {}
        for d in p.get("seen") or ():
            if not 0 <= int(d) < st.n_det:
                continue
            t = int(st.tracklet_of[int(d)])
            i = st.identity_of(t) if t >= 0 else None
            if i is not None:
                votes[i] = votes.get(i, 0) + 1
        if not votes:
            continue  # none of its images is in a person now: it holds for nobody
        i = max(sorted(votes), key=lambda k: votes[k])
        new = [float(b) for b in p.get("bounds") or ()]
        cur = out.setdefault(int(i), {"marks": [], "ids": []})
        # the latest answer about a change wins: earlier answers within LOOKS_SAID_TOL of one of its changes give way
        cur["marks"] = [m for m in cur["marks"] if all(abs(m[0] - b) > tol for b in new)] + \
            [(b, p.get("said")) for b in new]
        cur["ids"].append(int(eid))
    value = {i: {"yes": sorted(b for b, v in c["marks"] if v == "yes"),
                 "no": sorted(b for b, v in c["marks"] if v == "no"), "ids": tuple(c["ids"])}
             for i, c in out.items()}
    if not st.in_attempt():
        held.update(epoch=e, value=value)
    return value


def said_looks(st: State, identity: int) -> dict | None:
    """What people answered about this person's changes of clothes (see the module docstring), or None."""
    with st.lock:
        if getattr(st, "closed", False):  # a background scan that outlived the State: nothing to read
            return None
        return _said_all(st).get(int(identity))


def _cached(st: State, name: str, identity: int, compute):
    """compute() kept by the identity's content key (the registry's ``looks.<name>``); a value computed while the
    vectors load, or while the State changed meanwhile, is not kept."""
    with st.lock:
        epoch = st.epoch()
        key = identity_key(st, identity)
    c = st.derived.content_cache("looks." + name, config.LOOK_CACHE_KEPT)
    held = c.get(key)
    if held is not None:
        return held[0]
    ready = vectors_ready(st)
    value = compute()
    if ready and st.epoch() == epoch:  # computed from the content the key names
        c.put(key, (value,))
    return value


# --------------------------------------------------------------------------- vectors
def vectors_ready(st: State) -> bool:
    """Are the appearance vectors loaded (for the detection table and vector files as they are now)? If not, they
    start loading in a background thread (felix: 2.1 M rows read from disk once) and the reads answer without them
    meanwhile - a page never waits for them."""
    from . import suspects
    if suspects.loaded(st):
        return True
    flags = st.derived.object("looks.loading", dict)  # loading in progress (thread bookkeeping, not derived state)
    with _lock:
        if flags.get("loading"):
            return False
        flags["loading"] = True

    def load():
        try:
            suspects._vecs(st)
        finally:
            with _lock:
                flags["loading"] = False
    threading.Thread(target=load, name="de2-vectors", daemon=True).start()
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


def _medoid_thumbs(st: State, alld: np.ndarray, k: int) -> list[int]:
    """k detections of these that look most like their mean, per camera, spread over time; without vectors, clear
    views spread over time and cameras."""
    from .questions import _spread
    with st.lock:
        d = _usable(st, alld, clear=True)
        if len(d) < config.LOOK_THUMB_MIN_VECTORS:
            d = _usable(st, alld)
    have, x = vectors(st, d)
    if have.sum() >= config.LOOK_THUMB_MIN_VECTORS:
        got = _pick_medoids(st, d[have], x, k)
        if got:
            return got
    with st.lock:
        return _spread(st, alld, k)


def thumbs(st: State, identity: int, k: int = 3) -> list[int]:
    """Detections that look most like the person, per camera, spread over time (see the module docstring); with looks,
    the looks' images taken in turn (look 1's first, look 2's first, ...)."""
    def compute():
        got = look_thumbs(st, identity)
        if got:
            rows = [g["thumbs"] for g in got]
            return [r[j] for j in range(max(len(r) for r in rows)) for r in rows if j < len(r)]
        with st.lock:
            alld = _dets_of_identity(st, identity)
        return _medoid_thumbs(st, alld, config.LOOK_THUMBS_KEPT)
    return list(_cached(st, "thumbs", identity, compute))[:k]


# --------------------------------------------------------------------------- looks (clothing changes)
def _raw_tracklet_stats(st: State, tracklets) -> dict:
    """tracklet -> (float64 sum of its usable stored vectors, count, first instant, last instant) - the stored float16
    vectors summed as they are (exact in float64 whatever the order), as de2.propose sums them: both find the same
    looks. Empty while the vectors load."""
    from .suspects import _vecs
    if not vectors_ready(st):
        return {}
    v = _vecs(st)
    if v is None:
        return {}
    det_sorted, vec, order = v
    out = {}
    if not len(det_sorted):
        return out
    with st.lock:
        parts = [(int(t), _usable(st, np.asarray(st.dets_of(t), np.int64))) for t in tracklets]
    for t, d in parts:
        pos = np.clip(np.searchsorted(det_sorted, d), 0, len(det_sorted) - 1)
        have = det_sorted[pos] == d
        if not have.any():
            continue
        rows = pos[have] if order is None else order[pos[have]]
        rows = np.sort(rows)
        tt = st.det["t"][d[have]]
        out[t] = (np.asarray(vec[rows], np.float64).sum(axis=0), int(have.sum()), int(tt.min()), int(tt.max()))
    return out


def appearances(st: State, identity: int) -> list[dict] | None:
    """The person's looks (``appearance.split_looks`` over its tracklets), each with ``centre``: the unit mean of its
    core (float32); None for one look or while the vectors load (kept by the identity's content key)."""
    def compute():
        from .appearance import split_looks
        with st.lock:
            tls = list(st.tracklets_of(int(identity)))
            cam = {t: st.tracklet_summary(t)["camera"] for t in tls}
        stats = _raw_tracklet_stats(st, tls)
        if len(stats) < config.LOOKS_MIN_PERSON_TRACKLETS:
            return None
        ids = sorted(stats)
        got = split_looks(ids, np.stack([stats[t][0] for t in ids]), [stats[t][1] for t in ids],
                          [stats[t][2] for t in ids], [stats[t][3] for t in ids], [cam[t] for t in ids],
                          said=said_looks(st, identity))
        if got is None:
            return None
        for g in got:
            g["centre"] = _unit(sum(stats[t][0] for t in g["core"])).astype(np.float32)
        return got
    return _cached(st, "appearances", identity, compute)


def ask(st: State, identity: int) -> dict | None:
    """The "Did <name> change clothes?" question (see the module docstring): {looks: [{core, tracklets, t0, t1, share,
    bound, said, seen: [det] (LOOKS_THUMBS images of its core), n_clear}], bounds: [instant], open: [instant] (the
    changes nobody answered and the machine does not make on its own)} or None. Kept by the identity's content key
    (answers included)."""
    def compute():
        from .appearance import split_looks
        with st.lock:
            tls = list(st.tracklets_of(int(identity)))
            cam = {t: st.tracklet_summary(t)["camera"] for t in tls}
        stats = _raw_tracklet_stats(st, tls)
        if len(stats) < config.LOOKS_MIN_PERSON_TRACKLETS:
            return None
        ids = sorted(stats)
        said = said_looks(st, identity) or {}
        args = (ids, np.stack([stats[t][0] for t in ids]), [stats[t][1] for t in ids],
                [stats[t][2] for t in ids], [stats[t][3] for t in ids], [cam[t] for t in ids])
        got = split_looks(*args, said=said, ask=True)
        if got is None:
            return None
        own = [g["bound"] for g in (split_looks(*args, said=said) or [])[1:]]
        tol = float(config.LOOKS_SAID_TOL)
        answered = list(said.get("yes") or ()) + list(said.get("no") or ())
        bounds = [g["bound"] for g in got[1:]]
        open_ = [b for b in bounds if all(abs(b - m) > tol for m in answered + own)]
        if not open_:
            return None
        for g in got:  # what the question shows of each look: LOOKS_THUMBS images of its core, its clear detections
            with st.lock:
                d = np.concatenate([np.asarray(st.dets_of(t), np.int64) for t in g["core"] if st.has_tracklet(t)]
                                   or [np.zeros(0, np.int64)])
                g["n_clear"] = int((st.det["clear"][d] & ((st.flags[d] & OUT) == 0)).sum())
            g["seen"] = [int(x) for x in _medoid_thumbs(st, d, config.LOOKS_THUMBS)]
        return {"looks": got, "bounds": bounds, "open": open_}
    return _cached(st, "ask", identity, compute)


def similarity(st: State, identity: int, u) -> float | None:
    """How much the unit vector u looks like the person: the best cosine over its looks' means, or with its mean."""
    got = appearances(st, identity)
    if got:
        return max(float(g["centre"] @ u) for g in got)
    m = mean_vector(st, identity)
    return None if m is None else float(m @ u)


def look_thumbs(st: State, identity: int) -> list[dict] | None:
    """[{t0, t1, share, said, thumbs: [det]}] per look in time order (LOOKS_THUMBS images from the look's core each),
    or None for one look. What a card shows of a person who changed clothes (de2.web: one row per look; ``said``
    "yes": a person confirmed the change into this look)."""
    got = appearances(st, identity)
    if not got:
        return None

    def compute():
        out = []
        for g in got:
            with st.lock:
                d = np.concatenate([np.asarray(st.dets_of(t), np.int64) for t in g["core"] if st.has_tracklet(t)]
                                   or [np.zeros(0, np.int64)])
            out.append({"t0": g["t0"], "t1": g["t1"], "share": g["share"], "said": g.get("said"),
                        "thumbs": _medoid_thumbs(st, d, config.LOOKS_THUMBS)})
        return out
    return _cached(st, "look_thumbs", identity, compute)


def _cameras(st: State, identity: int) -> list[str]:
    return sorted({st.tracklet_summary(t)["camera"] for t in st.tracklets_of(int(identity))})


def brief(st: State, identity: int, k: int = 3) -> dict:
    """What a card shows of a person: {identity, label, n, n_clear, t0, t1, cameras, tracklets, thumbs: [det], looks:
    [{t0, t1, share, thumbs}] (empty for one look)}."""
    with st.lock:
        r = st.identity_summary(int(identity))
        cams = _cameras(st, identity)
    return {"identity": r["id"], "label": r["label"], "n": r["n"], "n_clear": r["n_clear"], "t0": r["t0"], "t1": r["t1"],
            "cameras": cams, "tracklets": r["n_tracklets"], "thumbs": thumbs(st, r["id"], k),
            "looks": look_thumbs(st, r["id"]) or []}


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
    """{identity, scored: n, look_first: [{tracklet, reasons: [{code, values}]}], vouched: n, details?} (see the
    docstring; vouched: flagged tracklets left out because a person's statement holds them in the identity)."""
    def compute():
        with st.lock:
            tls = list(st.tracklets_of(int(identity)))
            n_of = {t: st.tracklet_summary(t)["n"] for t in tls}
        sums = _tracklet_sums(st, tls)
        # the rest of the person, or with looks the rest of the look the tracklet's time falls in (a tracklet on the
        # wrong side of a clothing change is far from the rest of its look)
        groups = [set(g["tracklets"]) for g in (appearances(st, identity) or [])] or [set(sums)]
        group_of = {t: j for j, g in enumerate(groups) for t in g}
        totals = [sum((sums[t][0] for t in g if t in sums), np.zeros(1, np.float32)) for g in groups]
        dist = {}
        for t, (s, c) in sums.items():
            if c < config.LOOK_MIN_VECTORS or t not in group_of:
                continue
            rest = _unit(totals[group_of[t]] - s)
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
    vouched = _vouched(st, got["flagged"])
    for t in got["flagged"]:
        if t in vouched:
            continue
        reasons = [{"code": "look.why.appearance", "values": {}}]
        p = got["pose"].get(t)
        if p is not None and p["n_compared"]:
            share = p["n_match"] / p["n_compared"]
            if share < config.SUSPECT_ATTACH_SHOWN:
                reasons.append({"code": "look.why.pose", "values": {"percent": int(round(100 * share))}})
        items.append({"tracklet": int(t), "reasons": reasons})
    out = {"identity": int(identity), "scored": len(got["dist"]), "look_first": items, "vouched": len(vouched),
           "pending": not vectors_ready(st)}  # the vectors are still loading: ask again later
    if admin:
        out["details"] = {"dist": {str(k): round(v, 4) for k, v in got["dist"].items()},
                          "pose": {str(k): v for k, v in got["pose"].items()}}
    return out


def _vouched(st: State, tracklets) -> set:
    """The tracklets a person's own statement holds in their identity (an active human `same` link with an end in
    them: "They are all this person" from the look-first list or a purity prompt, a move here, a split's stays part):
    a person looked and said so, so the appearance measure no longer asks them to look first."""
    out = set()
    for t in tracklets:
        if any(e["source"] == "human" for e in st.edges_of_tracklet(int(t), kind="same")):
            out.add(int(t))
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
    the geometry is built) first, then appearance (their mean against every sizeable person: ``similarity``)."""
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
            sim = similarity(st, i, mine)
            if sim is None:
                continue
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
    """Per epoch: {identity: (cameras, tracklets)} of every identity (cheap to rebuild, read often)."""
    c = st.derived.epoch_cache("looks.table", 2)
    held = c.get("table")
    if held is not None:
        return held
    with st.lock:
        epoch = st.epoch()
        out = {}
        for r in st.identities(0):
            tls = st.tracklets_of(r["id"])
            out[r["id"]] = (tuple(sorted({st.tracklet_summary(t)["camera"] for t in tls})), tuple(tls))
    c.put("table", out, epoch)
    return out


def _intervals_by_camera(st: State, tracklets) -> dict:
    out = defaultdict(list)
    for t in tracklets:
        s = st.tracklet_summary(t)
        if s["t0"] >= 0:
            out[s["camera"]].append((s["t0"], s["t1"]))
    return out


def gap_candidates(st: State, identity: int, t0: int, t1: int, limit: int = config.LOOK_GAP_LIMIT,
                   admin: bool = False, held: bool = False) -> dict:
    """Fragments seen during [t0, t1] that may be this person, best first; with ``held``, also other people's
    tracklets measured at this person's place (see the module docstring)."""
    out = _fragment_candidates(st, identity, t0, t1, limit, admin)
    if held:
        out["held"] = held_candidates(st, identity, t0, t1, limit, admin)
    return out


def held_candidates(st: State, identity: int, t0: int, t1: int, limit: int = config.LOOK_GAP_LIMIT,
                    admin: bool = False) -> list:
    """Tracklets of other sizeable people seen during [t0, t1] in a camera where this person has no tracklet then (the
    gap rule's clash: LOOK_GAP_CLASH instants), that ``Geometry.measure`` (the State's check, on the two groups' common
    instants) finds consistent with this person in some camera pair and never apart. Best first: the lowest median
    two-view residual. [] without geometry. Each: {tracklet, identity, label, camera, t0, t1, n, images: [det] (the
    tracklet within the stretch), card: [det] (the holder elsewhere: what "not <holder>" is said against), reasons}."""
    from .geometry3d import Geometry, _overlapping_part
    g = Geometry.maybe(st)
    if g is None:
        return []
    pad = int(config.LOOK_GAP_PAD_S * config.SYNC_HZ)
    with st.lock:
        me = st.identity_summary(int(identity))
        my_tls = list(st.tracklets_of(me["id"]))
        mine_by_cam = _intervals_by_camera(st, my_tls)
        pool = []
        for r in st.identities(0):
            if r["id"] == me["id"] or r["n_clear"] < config.PEOPLE_MIN_CLEAR or r["t0"] > t1 or r["t1"] < t0:
                continue
            for tl in st.tracklets_of(r["id"]):
                s = st.tracklet_summary(tl)
                if s["t0"] < 0 or s["t0"] > t1 or s["t1"] < t0:
                    continue
                if any(min(s["t1"], b1) - max(s["t0"], b0) >= config.LOOK_GAP_CLASH
                       for b0, b1 in mine_by_cam.get(s["camera"], ())):
                    continue
                pool.append((r, s))
    scored = []
    for r, s in pool:
        mine = _overlapping_part(g, my_tls, (s["t0"] - pad, s["t1"] + pad))
        if not mine:
            continue
        m = g.measure(mine, [s["id"]])
        two = m["parts"].get("two_view") or {}
        if m["verdict"] == "apart" or two.get("verdict") != "consistent":
            continue
        best = min(p["median_u"] for p in two["pairs"].values() if p["verdict"] == "consistent")
        scored.append((best, r, s))
    scored.sort(key=lambda x: (x[0], x[2]["id"]))
    out = []
    for best, r, s in scored[:limit]:
        with st.lock:
            d = _usable(st, np.asarray(st.dets_of(s["id"]), np.int64))
            tt = st.det["t"][d]
            inside = d[(tt >= t0) & (tt <= t1)]
            d = inside if len(inside) else d
            images = [int(d[i]) for i in np.unique(np.linspace(0, len(d) - 1, min(4, len(d))).round().astype(int))] \
                if len(d) else []
            others = np.concatenate([np.asarray(st.dets_of(x), np.int64) for x in st.tracklets_of(r["id"])
                                     if x != s["id"]] or [np.zeros(0, np.int64)])
        # the holder as the card shows them: what "not <holder>" is said against (edits._person_side)
        card = [int(x) for x in _medoid_thumbs(st, others, 3)] if len(others) else []
        item = {"tracklet": int(s["id"]), "identity": int(r["id"]), "label": r["label"], "camera": s["camera"],
                "t0": int(s["t0"]), "t1": int(s["t1"]), "n": int(s["n"]), "images": images, "card": card,
                "reasons": [{"code": "look.why.at_place", "values": {}}]}
        if admin:
            item["details"] = {"median_u": best}
        out.append(item)
    return out


def _fragment_candidates(st: State, identity: int, t0: int, t1: int, limit: int, admin: bool) -> dict:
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
    sims = {}
    if cands:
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
                sim = similarity(st, me["id"], u) if u is not None else None
                if sim is not None:
                    sims[int(o[f])] = sim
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


def _images(st: State, identity: int, rows: list, k: int) -> list[dict]:
    """THE rule of a card's images (docs/REDESIGN.md 12.10; the collapsed card and its "More images" alike): one image
    per tracklet (``_det_middle``: a clear view near its middle; spread evenly over the tracklets in time order when
    there are more than k), the slots left spread over time and cameras among the person's other detections
    (``questions._spread``, the thumbnails' rule without vectors); in time order: [{det, camera, t, tracklet}]. Under
    the State's lock; rows = the tracklet summaries in time order."""
    from .questions import _spread
    if len(rows) > k:
        rows = [rows[j] for j in np.unique(np.linspace(0, len(rows) - 1, k).round().astype(int))]
    chosen = [d for d in (_det_middle(st, s["id"]) for s in rows) if d is not None]
    if len(chosen) < k:
        alld = _dets_of_identity(st, int(identity))
        chosen += _spread(st, alld[~np.isin(alld, np.asarray(chosen, np.int64))], k - len(chosen))
    tcol, cam = st.det["t"], st.det["cam"]
    chosen = sorted(dict.fromkeys(int(x) for x in chosen), key=lambda x: (int(tcol[x]), x))
    return [{"det": x, "camera": st.cameras[int(cam[x])], "t": int(tcol[x]), "tracklet": int(st.tracklet_of[x])}
            for x in chosen]


def fragment(st: State, identity: int, cams=None, tls=None) -> dict:
    """A small card: the identity, its size and time, its tracklets (the first LOOK_FRAGMENT_TRACKLETS in time order,
    each with its middle image) and LOOK_FRAGMENT_IMAGES images by the cards' rule (``_images``); ``all_shown``: every
    tracklet has an image among them."""
    with st.lock:
        r = st.identity_summary(int(identity))
        tls = list(tls) if tls is not None else st.tracklets_of(r["id"])
        rows = sorted((st.tracklet_summary(t) for t in tls), key=lambda s: (s["t0"], s["id"]))
        shown = [{"id": s["id"], "camera": s["camera"], "t0": s["t0"], "t1": s["t1"], "n": s["n"],
                  "det": _det_middle(st, s["id"])} for s in rows[:config.LOOK_FRAGMENT_TRACKLETS]]
        images = _images(st, r["id"], rows, config.LOOK_FRAGMENT_IMAGES)
    return {"identity": r["id"], "label": r["label"], "n": r["n"], "n_clear": r["n_clear"], "t0": r["t0"],
            "t1": r["t1"], "cameras": list(cams) if cams is not None else sorted({s["camera"] for s in rows}),
            "n_tracklets": len(rows), "tracklets": shown, "images": images,
            "all_shown": len({x["tracklet"] for x in images}) >= len(rows)}


def more_images(st: State, identity: int, k: int | None = None) -> dict:
    """More images of one (small) person, for LOOKING (a card's "More images", docs/REDESIGN.md 12.10): the cards' rule
    (``_images``) with LOOK_MORE_IMAGES slots. ``{identity, n, n_tracklets, tracklets_shown, images: [{det, camera, t,
    tracklet}], more}`` (``more``: its detections not shown). KeyError for an unknown person."""
    k = int(k or config.LOOK_MORE_IMAGES)
    with st.lock:
        r = st.identity_summary(int(identity))
        rows = sorted((st.tracklet_summary(t) for t in st.tracklets_of(r["id"])), key=lambda s: (s["t0"], s["id"]))
        images = _images(st, r["id"], rows, k)
    return {"identity": r["id"], "n": r["n"], "n_tracklets": len(rows),
            "tracklets_shown": len({x["tracklet"] for x in images}), "images": images,
            "more": max(0, int(r["n"]) - len(images))}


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
    # the rest of the person without this tracklet: its looks' cores (or all of it) - a part in the second outfit is
    # compared with the second outfit
    rest_means = []
    if rest_tls:
        groups = [[t for t in g["core"] if t != int(tracklet)] for g in (appearances(st, me) or [])] or [rest_tls]
        for g in groups:
            if not g:
                continue
            with st.lock:
                rd = np.concatenate([np.asarray(st.dets_of(t), np.int64) for t in g if st.has_tracklet(t)]
                                    or [np.zeros(0, np.int64)])
            m_ = _set_mean(st, rd)
            if m_ is not None:
                rest_means.append(m_)
    out_labels = []
    measures = []
    for j, grp in enumerate(labels):
        dets = np.concatenate([parts[i]["dets"] for i in grp])
        m = _set_mean(st, dets)
        t0 = min(parts[i]["t0"] for i in grp)
        t1 = max(parts[i]["t1"] for i in grp)
        measured = attach_dets(st, dets, tracklet, me) if parts else []
        top = measured[0] if measured and measured[0]["n_match"] >= config.LOOK_SUGGEST_MIN_MATCH else None
        sim_me = max(float(m @ r) for r in rest_means) if m is not None and rest_means else None
        best = None
        if m is not None:
            win = config.LOOK_GAP_NEAR_S * config.SYNC_HZ
            for r in st.identities(config.LOOK_SUGGEST_MIN_CLEAR):
                if r["id"] == me or not (r["t0"] <= t1 + win and t0 - win <= r["t1"]):
                    continue
                sim = similarity(st, r["id"], m)
                if sim is not None and (best is None or sim > best[1]):
                    best = (r["id"], sim)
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


# --------------------------------------------------------------------------- suggested selections (docs/REDESIGN.md 13)
# One human flag, generalised by the machine as a pre-selection the person confirms inside the tool already open.
# The suggestion is never stored and never evidence; only what the person confirms is.
def _identity_sums(st: State, identity: int) -> dict:
    """tracklet -> (sum of its usable unit vectors, count) over a whole identity (cached until it changes)."""
    def compute():
        with st.lock:
            tls = list(st.tracklets_of(int(identity)))
        return _tracklet_sums(st, tls)
    return _cached(st, "identity_sums", identity, compute)


def warm_person(st: State, identity: int) -> None:
    """Start computing a person's tracklet appearance sums in the background (the person's view just opened): the
    first "Not this person" then finds its look-alikes from memory (felix: 2-5 s cold for a big person, ~50 ms warm).
    Only once the vectors are loaded; one thread per person at a time."""
    if not vectors_ready(st):
        return
    key = int(identity)
    _warming = st.derived.object("looks.warming", set)  # threads running (bookkeeping, not derived state)
    with _lock:
        if key in _warming:
            return
        _warming.add(key)

    def run():
        try:
            _identity_sums(st, int(identity))
        except Exception:  # the person changed meanwhile: the next read computes it
            pass
        finally:
            with _lock:
                _warming.discard(key)
    threading.Thread(target=run, name="de2-looks-warm", daemon=True).start()


def _row_brief(st: State, t: int) -> dict:
    s = st.tracklet_summary(int(t))
    return {"tracklet": int(t), "n": s["n"], "camera": s["camera"], "t0": s["t0"], "t1": s["t1"]}


def lookalikes(st: State, tracklet: int, admin: bool = False) -> dict:
    """The other tracklets of the same person that look like `tracklet` (B, "Not this person" on a tracklet).

    Strict: cos(mean, the tracklet's mean) >= LOOKALIKE_PRE_COS, at least LOOKALIKE_PRE_REL closer to it than to the
    rest of the person, at least LOOK_MIN_VECTORS vectors. Pre-ticked (``pre``): the most similar strict ones, never
    more than half the person's vectors (with the tracklet) and at most LOOKALIKE_PRE_MAX tracklets /
    LOOKALIKE_PRE_MAX_DETS detections; the strict ones beyond (``more``) are listed unticked - ticking them all is the
    person's deliberate choice. Looser band (``listed``, unticked): cos >= LOOKALIKE_LIST_COS and closer to it than to
    the rest, at most LOOKALIKE_LIST_MAX. The tracklet without vectors: nothing (``no_vectors``)."""
    t = int(tracklet)
    with st.lock:
        identity = st.identity_of(t)
    empty = {"tracklet": t, "identity": identity, "pre": [], "more": [], "listed": [], "no_vectors": False,
             "strict_total": 0, "strict_dets": 0, "caps": {"tracklets": config.LOOKALIKE_PRE_MAX,
                                                          "dets": config.LOOKALIKE_PRE_MAX_DETS},
             "half": False, "pending": not vectors_ready(st)}
    if identity is None:
        return empty
    sums = _identity_sums(st, identity)
    mine = sums.get(t)
    if mine is None or mine[1] < config.LOOK_MIN_VECTORS:
        return {**empty, "no_vectors": not empty["pending"]}
    mw = _unit(mine[0])
    total = sum((s for s, _ in sums.values()), np.zeros_like(mine[0]))
    whole = sum(c for _, c in sums.values())
    strict, band, score = [], [], {}
    for o, (s, c) in sums.items():
        if o == t or c < 1:
            continue
        mo = _unit(s)
        rest = _unit(total - mine[0] - s)
        if mo is None or mw is None:
            continue
        cos = float(mo @ mw)
        rel = cos - (float(mo @ rest) if rest is not None else 0.0)
        score[o] = (round(cos, 3), round(rel, 3))
        if cos >= config.LOOKALIKE_PRE_COS and rel >= config.LOOKALIKE_PRE_REL and c >= config.LOOK_MIN_VECTORS:
            strict.append((cos, o, c))
        elif cos >= config.LOOKALIKE_LIST_COS and rel >= 0.0:
            band.append((cos, o, c))
    strict.sort(reverse=True)
    band.sort(reverse=True)
    with st.lock:
        briefs = {o: _row_brief(st, o) for _, o, _ in strict + band[:config.LOOKALIKE_LIST_MAX]}
    pre, more = [], []
    vec_budget = 0.5 * whole - mine[1]
    n_det = 0
    half = False
    for cos, o, c in strict:
        # best first; one that would pass the detection cap or half the person is left unticked and the next most
        # similar is tried (a single 7,000-detection look-alike must not leave nothing ticked)
        b = briefs[o]
        fits = len(pre) < config.LOOKALIKE_PRE_MAX and n_det + b["n"] <= config.LOOKALIKE_PRE_MAX_DETS
        if fits and vec_budget - c < 0:
            half = True
        if fits and vec_budget - c >= 0:
            pre.append(b)
            n_det += b["n"]
            vec_budget -= c
        else:
            more.append(b)
    out = {**empty, "pre": pre, "more": more, "listed": [briefs[o] for _, o, _ in band[:config.LOOKALIKE_LIST_MAX]],
           "strict_total": len(strict), "strict_dets": int(sum(briefs[o]["n"] for _, o, _ in strict)), "half": half}
    if admin:
        out["details"] = {"score": {str(k): v for k, v in score.items()}}
    return out


def purity(st: State, identity: int, admin: bool = False) -> dict:
    """Does this person look like two? (A, imported recordings' old links) Never for a person with looks (a change of
    clothes in time, ``appearances``: its wrong-side tracklets are in agreement's "Look at these first"). The two-group
    split of its tracklet mean vectors (each with at least LOOK_MIN_VECTORS); score = separation x min(1, minority share / PURITY_MIN_SHARE); the
    tracklets of the smaller group are the ``suspects`` when the score >= PURITY_SCORE. ``similar``: the cosine
    between the two groups' mean appearance (what the "these look different" line says)."""
    def compute():
        from .appearance import two_groups
        blank = {"score": 0.0, "suspects": [], "similar": None, "share": 0.0}
        if appearances(st, identity):  # two looks in time (a clothing change) explain the split: no suspects
            return blank
        sums = _identity_sums(st, identity)
        ok = [(t, s, c) for t, (s, c) in sums.items() if c >= config.LOOK_MIN_VECTORS]
        if len(ok) < 2:
            return blank
        x = np.stack([_unit(s) for _, s, _ in ok]).astype(np.float64)
        w = np.array([c for _, _, c in ok], np.float64)
        got = two_groups(x, w)
        if got is None:
            return blank
        lab, _centres, sep, share = got
        score = sep * min(1.0, share / config.PURITY_MIN_SHARE)
        sus = sorted(int(t) for (t, _, _), g in zip(ok, lab) if g == 1)
        return {"score": round(score, 3), "suspects": sus if score >= config.PURITY_SCORE else [],
                "similar": round(1.0 - sep, 2), "share": round(share, 3)}
    got = dict(_cached(st, "purity", identity, compute))
    got["identity"] = int(identity)
    if not admin:
        got.pop("score", None)
    return got


def _box_iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def neighbours(st: State, det: int, verdict: str) -> dict:
    """C: after a detection verdict on one image, the contiguous run of its tracklet around it whose images look like
    it - the suggested STRETCH, which the split view opens marked and painted with the verdict:
    * mixed: the image overlaps another detection (IoU >= NEIGH_MIXED_IOU) and keeps the flagged image's box height
      (+/- NEIGH_HEIGHT_TOL) - on the owner's hand-marked runs (golden, Person 17) the box height was the signal;
    * not_object: the same box (IoU with the flagged box >= NEIGH_SAME_BOX_IOU, height +/- tol), the same appearance
      where both have a vector (cos >= NEIGH_SAME_COS), the same pose where both show enough joints (mean joint
      distance / box height <= NEIGH_POSE_DIST); never "standing still", never the whole tracklet by default;
    * unusable: small (< NEIGH_SMALL_SHARE x the tracklet's median height) or few confident joints
      (<= NEIGH_FEW_JOINTS), like the flagged image, with a box of about its size.
    The run goes as far as the neighbours keep looking the same; ``preselect`` only up to NEIGH_PRESELECT_MAX images
    (a longer one is offered, never pre-selected); n == 1: none looks the same (the verdict applies at once)."""
    from .detstore import DetStore
    det = int(det)
    with st.lock:
        if not 0 <= det < st.n_det or int(st.tracklet_of[det]) < 0:
            return {"det": det, "tracklet": None, "i": 0, "lo": 0, "hi": 0, "n": 1, "length": 1, "preselect": False,
                    "whole": False, "marks": [], "reason": None}
        t = int(st.tracklet_of[det])
        d = np.asarray(st.dets_of(t), np.int64)
        identity = st.identity_of(t)
    j = int(np.flatnonzero(d == det)[0])
    ds = DetStore.of(st.ws, st)
    bx, kp = ds.observations(d)
    bx = np.asarray(bx, np.float64)
    kp = np.asarray(kp, np.float64)
    h = bx[:, 3] - bx[:, 1]
    nj = (kp[:, :, 2] >= config.JOINT_PEAK).sum(1)
    hs = max(float(h[j]), 1.0)
    tol = config.NEIGH_HEIGHT_TOL
    cols = st.det
    if verdict == "mixed":
        def ok(k):
            if abs(h[k] - hs) > tol * hs:
                return False
            others = ds.frame_dets(int(cols["cam"][d[k]]), int(cols["frame"][d[k]]))
            others = others[others != d[k]]
            if not len(others):
                return False
            ob = np.asarray(ds.boxes(others), np.float64)
            return max(_box_iou(bx[k], b) for b in ob) >= config.NEIGH_MIXED_IOU
    elif verdict == "not_object":
        have, x = vectors(st, d)
        vec = {int(k): x[r] for r, k in enumerate(np.flatnonzero(have))}

        def ok(k):
            if abs(h[k] - hs) > tol * hs or _box_iou(bx[j], bx[k]) < config.NEIGH_SAME_BOX_IOU:
                return False
            if j in vec and k in vec and float(vec[j] @ vec[k]) < config.NEIGH_SAME_COS:
                return False
            m = (kp[j, :, 2] >= config.JOINT_PEAK) & (kp[k, :, 2] >= config.JOINT_PEAK)
            if m.sum() >= 5:
                a = (kp[j, m, :2] - bx[j, :2]) / hs
                b = (kp[k, m, :2] - bx[k, :2]) / max(float(h[k]), 1.0)
                if float(np.mean(np.linalg.norm(a - b, axis=1))) > config.NEIGH_POSE_DIST:
                    return False
            return True
    else:  # unusable
        med = float(np.median(h)) if len(h) else 0.0

        def ok(k):
            bad = h[k] < config.NEIGH_SMALL_SHARE * med or nj[k] <= config.NEIGH_FEW_JOINTS
            return bool(bad) and abs(h[k] - hs) <= 2 * tol * hs
    lo = j
    while lo - 1 >= 0 and ok(lo - 1):
        lo -= 1
    hi = j
    while hi + 1 < len(d) and ok(hi + 1):
        hi += 1
    n = hi - lo + 1
    marks = []
    if n > 1:
        if lo > 0:
            marks.append({"det": int(d[lo]), "i": lo, "t": int(cols["t"][d[lo]]), "kind": "start"})
        if hi + 1 < len(d):
            marks.append({"det": int(d[hi + 1]), "i": hi + 1, "t": int(cols["t"][d[hi + 1]]), "kind": "after"})
    return {"det": det, "tracklet": t, "identity": identity, "i": j, "lo": lo, "hi": hi, "n": n, "length": len(d),
            "first": int(d[lo]), "last": int(d[hi]), "t0": int(cols["t"][d[lo]]), "t1": int(cols["t"][d[hi]]),
            "preselect": 1 < n <= config.NEIGH_PRESELECT_MAX, "whole": 1 < n == len(d), "marks": marks,
            "reason": {"code": f"look.neighbours.{verdict}", "values": {"count": n}} if n > 1 else None}

"""The Person page's "Add look-alike pieces" (owner's decision 2026-12-11): the machine's fragments that look like the
person a labeler is reviewing, found by appearance, and joined to that person when the labeler presses the button
(pressing it is the labeler's check that the person is one person). The amplification of an answer: a labeler
checks a person, and the pieces nobody reviewed that look exactly like them follow.

* ``find(st, identity)`` - the fragments that would join: identities with fewer than
  ``config.LOOKALIKE_FRAGMENT_MAX_DETS`` usable detections and no human `same` link, whose closest PERSON (an
  identity at least that large) by appearance is ``identity``, at cosine >= ``LOOKALIKE_MIN_COS``, among the persons
  the fragment is never seen together with (one camera, one instant: two objects); never one a person said is not
  this person. Looks are compared on STRICT views
  only (``strict``: the clear-view rule - not cut, tall enough, no other kept box covering more than 20% of it - plus a
  full pose, every one of ``LOOKALIKE_MIN_JOINTS`` joints at peak >= ``LOOKALIKE_JOINT_PEAK``) with vectors of the
  ``LOOKALIKE_MODEL`` (generic: pretrained, so the measured thresholds hold on every recording). A person's look is
  the mean over the strict views of its LOOK TRACKLETS (``_look_tracklets``): every tracklet a labeler's `same`
  holds, and every other tracklet of the person whose own look is within ``LOOKALIKE_TRACKLET_MIN_COS`` of the
  person's (so a tracklet of someone else inside the person does not shape the look); a person with fewer than
  ``LOOKALIKE_MIN_VIEWS`` strict views has no look. A fragment's look is the mean of its strict views (>=
  ``LOOKALIKE_MIN_VIEWS``). Measured on golden @refix (config: at 10 / 25 / 50% of the answers, none of 7,185 joined
  detections on a wrong person).
* ``edges(st, identity, fragments)`` - the machine links that join them: one per fragment, from its strict view
  nearest the person's look to the person's view nearest it; committed through the edit path
  (``edits`` action ``identity.lookalikes`` -> State action ``lookalikes``): one answer of the labeler that carries the
  links as its machine follow-up (rule ``lookalike``), so Undo in Recent answers takes them all back, and the State's
  checks refuse a link a human "not the same" or a measured conflict stands against.

The whole assignment (every fragment's closest person) is computed once per State version and vector set and kept in
the derived registry: a second person's page reads it.
"""
from __future__ import annotations

import threading

import numpy as np

from . import config
from .state import OUT, State

_lock = threading.Lock()


# --------------------------------------------------------------------------- vectors and strict views
def _vectors(st: State):
    """(det sorted, vectors, order) of the LOOKALIKE_MODEL, or None; kept per detection table and vector files."""
    from .grouping.decide import _vectors_key
    key = (st.det_epoch(), _vectors_key(st))
    held = st.derived.peek("lookalikes.vectors")
    if held is not None and held[0] == key:
        return held[1]
    found = None
    try:
        from . import appearance
        models = appearance.load(st)
        if config.LOOKALIKE_MODEL in models and len(models[config.LOOKALIKE_MODEL][0]):
            det, vec = models[config.LOOKALIKE_MODEL]
            det = np.asarray(det, np.int64)
            order = np.argsort(det, kind="stable") if len(det) > 1 and (np.diff(det) < 0).any() else None
            found = (det if order is None else det[order], vec, order)
            # vectors of too few of the clear views (missing, or void after the detections changed): none at all,
            # so the page says appearance is not ready instead of finding too few views of every person
            want = np.flatnonzero(np.asarray(st.det["clear"], bool) & (np.asarray(st.tracklet_of) >= 0)
                                  & ((st.flags & OUT) == 0) & (st.det["t"] >= 0))
            if len(want) and _rows(found, want)[0].mean() < config.LOOKALIKE_MIN_VECTOR_SHARE:
                found = None
    except Exception:  # no vectors: nothing looks alike
        found = None
    st.derived.put("lookalikes.vectors", (key, found))
    return found


def _rows(v, dets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(mask of dets with a vector, their vector rows)."""
    det_sorted, _, order = v
    if not len(det_sorted) or not len(dets):
        return np.zeros(len(dets), bool), np.zeros(0, np.int64)
    pos = np.clip(np.searchsorted(det_sorted, dets), 0, len(det_sorted) - 1)
    have = det_sorted[pos] == dets
    rows = pos[have] if order is None else order[pos[have]]
    return have, rows


def _unit_mean(v, rows: np.ndarray) -> np.ndarray | None:
    if not len(rows):
        return None
    srt = np.sort(rows)
    x = np.asarray(v[1][srt], np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    m = x.sum(axis=0)
    n = float(np.linalg.norm(m))
    return m / n if n > 1e-9 else None


def _full_pose(st: State, dets: np.ndarray) -> np.ndarray:
    """Per detection: every joint at peak >= LOOKALIKE_JOINT_PEAK (read from the detection store once per detection
    table, kept as a per-detection cache: -1 unknown, 0 / 1)."""
    from .detstore import DetStore
    epoch = st.det_epoch()
    held = st.derived.peek("lookalikes.full_pose")
    if held is None or held[0] != epoch or len(held[1]) != st.n_det:
        held = (epoch, np.full(st.n_det, -1, np.int8))
        st.derived.put("lookalikes.full_pose", held)
    cache = held[1]
    d = np.asarray(dets, np.int64)
    todo = d[cache[d] < 0]
    if len(todo):
        kp = DetStore.of(st.ws, st).keypoints(todo)
        n = (np.asarray(kp[:, :, 2]) >= config.LOOKALIKE_JOINT_PEAK).sum(axis=1)
        cache[todo] = (n >= config.LOOKALIKE_MIN_JOINTS).astype(np.int8)
    return cache[d] == 1


def strict(st: State, dets) -> np.ndarray:
    """The strict views among `dets` (usable, clear, a full pose), in the given order."""
    d = np.asarray(dets, np.int64)
    if not len(d):
        return d
    keep = ((st.flags[d] & OUT) == 0) & (st.det["t"][d] >= 0) & np.asarray(st.det["clear"][d], bool)
    d = d[keep]
    return d[_full_pose(st, d)] if len(d) else d


# --------------------------------------------------------------------------- the assignment
def _held_tracklets(st: State, tracklets) -> list[int]:
    """The tracklets a labeler's `same` statement holds (an active human `same` link with an end in them)."""
    return [int(t) for t in tracklets
            if any(e["source"] == "human" for e in st.edges_of_tracklet(int(t), kind="same"))]


def _look_tracklets(st: State, v, tracklets) -> list[int]:
    """The tracklets a person's look is made from: those a labeler's `same` holds, and every other one whose own
    look (mean of its strict views, >= LOOKALIKE_MIN_VIEWS of them) is within LOOKALIKE_TRACKLET_MIN_COS of the
    person's look (the views-weighted mean of the tracklets kept, settled in two rounds)."""
    held = set(_held_tracklets(st, tracklets))
    own = []
    for t in tracklets:
        d = np.asarray(st.dets_of(int(t)), np.int64)
        d = d[(st.flags[d] & OUT) == 0]
        have, _ = _rows(v, d)
        sv = _spread(strict(st, _spread(d[have], config.LOOKALIKE_TRACKLET_VIEWS * 3)), config.LOOKALIKE_TRACKLET_VIEWS)
        if len(sv) >= config.LOOKALIKE_MIN_VIEWS:
            m = _unit_mean(v, _rows(v, sv)[1])
            if m is not None:
                own.append((int(t), m, len(sv)))
    keep = own
    for _ in range(2):
        if not keep:
            break
        look = np.sum([m * n for _, m, n in keep], axis=0)
        look = look / (np.linalg.norm(look) or 1.0)
        keep = [x for x in own if x[0] in held or float(x[1] @ look) >= config.LOOKALIKE_TRACKLET_MIN_COS]
    return sorted(held | {t for t, _, _ in keep})


def _said_apart(st: State, tracklets, person_tracklets) -> bool:
    """Does a person's "not the same" stand between these tracklets and the person's? (never offered, never linked)"""
    mine = {int(t) for t in person_tracklets}
    return any(e["source"] == "human" and int(e["other"]) in mine
               for t in tracklets for e in st.edges_of_tracklet(int(t), kind="different"))


def _instants(st: State, dets: np.ndarray) -> np.ndarray:
    """Sorted unique (camera, instant) keys of the detections."""
    d = dets[st.det["t"][dets] >= 0]
    return np.unique(st.det["cam"][d].astype(np.int64) << 32 | st.det["t"][d].astype(np.int64))


def _spread(d: np.ndarray, k: int) -> np.ndarray:
    return d if len(d) <= k else d[np.linspace(0, len(d) - 1, k).round().astype(np.int64)]


def assignment(st: State) -> dict:
    """{"persons": {identity: look (unit vector) or None}, "fragments": {fragment identity: {"to": person | None,
    "cos": best cosine, "second": runner-up, "views": strict views}}} for the State as it is now (cached per
    version and vector set; computed under no lock but the module's: a few seconds on a large recording)."""
    v = _vectors(st)
    key = (st.version(), id(v))
    held = st.derived.peek("lookalikes.assignment")
    if held is not None and held[0] == key:
        return held[1]
    with _lock:
        held = st.derived.peek("lookalikes.assignment")
        if held is not None and held[0] == key:
            return held[1]
        out = _assign(st, v)
        st.derived.put("lookalikes.assignment", (key, out))
        return out


def _assign(st: State, v) -> dict:
    persons, fragments = {}, {}
    if v is None:
        return {"persons": persons, "fragments": fragments, "vectors": False}
    with st.lock:
        rows = st.identities()
        members = {r["id"]: st.tracklets_of(r["id"]) for r in rows}
    big = [r["id"] for r in rows if r["n"] >= config.LOOKALIKE_FRAGMENT_MAX_DETS]
    small = [r["id"] for r in rows if 0 < r["n"] < config.LOOKALIKE_FRAGMENT_MAX_DETS]
    looks, inst = [], []
    for p in big:
        held = _look_tracklets(st, v, members[p])
        d = np.concatenate([np.asarray(st.dets_of(t), np.int64) for t in held] or [np.zeros(0, np.int64)])
        d = np.sort(d)
        have, _ = _rows(v, d)
        d = _spread(d[have], config.LOOKALIKE_PERSON_VIEWS * 3)
        d = _spread(strict(st, d), config.LOOKALIKE_PERSON_VIEWS)
        look = _unit_mean(v, _rows(v, d)[1]) if len(d) >= config.LOOKALIKE_MIN_VIEWS else None
        persons[p] = look
        if look is not None:
            looks.append((p, look))
            alld = np.concatenate([np.asarray(st.dets_of(t), np.int64) for t in members[p]])
            alld = alld[(st.flags[alld] & OUT) == 0]
            inst.append(_instants(st, alld))
    if not looks:
        return {"persons": persons, "fragments": fragments, "vectors": True}
    P = np.stack([x for _, x in looks]).astype(np.float32)
    ids = [p for p, _ in looks]
    for f in small:
        tls = members[f]
        if _held_tracklets(st, tls):  # a labeler placed it: never moved by look
            continue
        d = np.sort(np.concatenate([np.asarray(st.dets_of(t), np.int64) for t in tls]))
        d = d[(st.flags[d] & OUT) == 0]
        have, _ = _rows(v, d)
        sv = strict(st, d[have])
        if len(sv) < config.LOOKALIKE_MIN_VIEWS:
            continue
        look = _unit_mean(v, _rows(v, sv)[1])
        if look is None:
            continue
        s = P @ look
        fi = _instants(st, d)
        for k in range(len(ids)):
            if len(fi) and np.isin(fi, inst[k], assume_unique=True).any():
                s[k] = -2.0  # seen together in one camera at one instant: two objects
        o = np.argsort(-s)
        best = float(s[o[0]])
        second = float(s[o[1]]) if len(o) > 1 else -2.0
        fragments[f] = {"to": ids[int(o[0])] if best >= config.LOOKALIKE_MIN_COS else None, "cos": best,
                        "second": second, "views": int(len(sv)), "dets": int(len(d))}
    return {"persons": persons, "fragments": fragments, "vectors": True}


# --------------------------------------------------------------------------- the page's reads
def find(st: State, identity: int, admin: bool = False) -> dict:
    """What the button would join to `identity`: {"identity", "ready": vectors and a look for this person, "reason"
    when not, "fragments": [{identity, label, n, n_tracklets, cameras, t0, t1, images: [{det, tracklet}], all_shown}]
    (the shape of the pages' fragment cards), "dets": total}; ``admin`` adds
    each fragment's cosine and runner-up."""
    a = assignment(st)
    identity = int(identity)
    out = {"identity": identity, "ready": False, "fragments": [], "dets": 0}
    if not a.get("vectors"):
        out["reason"] = "no_vectors"
        return out
    if identity not in a["persons"]:
        out["reason"] = "not_a_person"
        return out
    if a["persons"][identity] is None:
        out["reason"] = "few_views"
        return out
    out["ready"] = True
    found = sorted(((f, x) for f, x in a["fragments"].items() if x["to"] == identity), key=lambda fx: -fx[1]["cos"])
    v = _vectors(st)
    for f, x in found:
        with st.lock:
            tls = st.tracklets_of(f)
            if not tls:
                continue  # joined or split since the assignment
            summ = st.identity_summary(f)
        if _said_apart(st, tls, st.tracklets_of(identity)):
            continue
        d = np.sort(np.concatenate([np.asarray(st.dets_of(t), np.int64) for t in tls]))
        sv = strict(st, d[_rows(v, d)[0]])
        shown = [int(z) for z in _spread(sv, config.LOOKALIKE_THUMBS)]
        images = [{"det": z, "tracklet": int(st.tracklet_of[z])} for z in shown]
        item = {"identity": f, "label": summ.get("label"), "n": int(summ["n"]), "n_tracklets": len(tls),
                "t0": summ["t0"], "t1": summ["t1"],
                "cameras": sorted({st.cameras[int(c)] for c in np.unique(st.det["cam"][d])}),
                "images": images, "all_shown": len({x["tracklet"] for x in images}) >= len(tls)}
        if admin:
            item["details"] = {"cos": round(x["cos"], 3), "second": round(x["second"], 3), "views": x["views"]}
        out["fragments"].append(item)
        out["dets"] += item["n"]
    return out


def edges(st: State, identity: int, fragments) -> list[list]:
    """[[fragment det, person det, cosine], ...]: one link per fragment that still qualifies (``find``), from its
    strict view nearest the person's look to the person's strict view nearest the fragment's look. A fragment that
    no longer qualifies (joined, split, answered since the page was drawn) is left out."""
    a = assignment(st)
    v = _vectors(st)
    want = {int(f) for f in fragments}
    look = a["persons"].get(int(identity))
    if v is None or look is None:
        return []
    with st.lock:
        mine = np.sort(np.concatenate([np.asarray(st.dets_of(t), np.int64) for t in st.tracklets_of(int(identity))]
                                      or [np.zeros(0, np.int64)]))
    pv = _spread(strict(st, mine[_rows(v, mine)[0]]), config.LOOKALIKE_PERSON_VIEWS)
    if not len(pv):
        return []
    px = np.asarray(v[1][_rows(v, pv)[1]], np.float32)
    px /= np.maximum(np.linalg.norm(px, axis=1, keepdims=True), 1e-9)
    out = []
    for f, x in a["fragments"].items():
        if f not in want or x["to"] != int(identity):
            continue
        with st.lock:
            tls = st.tracklets_of(f)
        if not tls or _said_apart(st, tls, st.tracklets_of(int(identity))):
            continue
        d = np.sort(np.concatenate([np.asarray(st.dets_of(t), np.int64) for t in tls]))
        sv = strict(st, d[_rows(v, d)[0]])
        if not len(sv):
            continue
        fx = np.asarray(v[1][_rows(v, sv)[1]], np.float32)
        fx /= np.maximum(np.linalg.norm(fx, axis=1, keepdims=True), 1e-9)
        fa = int(sv[int(np.argmax(fx @ look))])
        fm = fx.mean(axis=0)
        pb = int(pv[int(np.argmax(px @ fm))])
        out.append([fa, pb, round(float(x["cos"]), 4)])
    return out

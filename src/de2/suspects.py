"""Which tracklet to look at first when two answers are both right (the Work page's "both are right" choices).

Pure reads; nothing here writes. Computed lazily, for the tracklets listed only.

``switch_rank(state, tracklets, sides=())`` - evidence that a tracklet switches person INSIDE: the largest change of
appearance along it (unit vectors per detection, ``de2.appearance.load``: the best split point maximising the cosine
distance between the mean before and the mean after, both sides with >= ``config.SUSPECT_MIN_SIDE`` vectors), the
largest jump of its box between consecutive detections (centre shift in box heights plus the log height ratio),
and whether both statements' sides name it. Each entry: ``{tracklet, score, at (index along the tracklet of the
suggested change, or None), reasons: [{code, values}]}``, best first.

``wrong_rank(state, tracklets, sides=())`` - evidence that a whole tracklet sits in the wrong person: its identity's
3D pose measured without it agrees with it at few instants (``propose.attach`` scores its own identity that way;
none at all = no agreement measured), and both statements' sides name it. Same entry shape (``at`` is None).

Scores (config ``SUSPECT_*``): switch = appearance change (1 - cosine) + SUSPECT_JUMP_WEIGHT x min(1, jump / 2) +
SUSPECT_BOTH_SIDES (named by both sides); wrong = (1 - own attach score) + SUSPECT_BOTH_SIDES. The 3D position test
before vs after a time inside the tracklet is not done here (expensive; left for later).
"""
from __future__ import annotations

import threading
import weakref

import numpy as np

from . import config
from .state import OUT, State

_vectors: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_lock = threading.Lock()


def _vecs(st: State):
    """(det sorted, vectors) of the preferred appearance model, or None."""
    with _lock:
        if st in _vectors:
            return _vectors[st]
    found = None
    try:
        from . import appearance
        models = appearance.load(st)
        for m in ("recording", "generic"):
            if m in models and len(models[m][0]):
                det, vec = models[m]
                det = np.asarray(det, np.int64)
                order = np.argsort(det, kind="stable") if len(det) > 1 and (np.diff(det) < 0).any() else None
                found = (det if order is None else det[order], vec, order)
                break
    except Exception:  # no vectors: the other signals still rank
        found = None
    with _lock:
        _vectors[st] = found
    return found


def _named(st: State, sides) -> dict:
    """tracklet -> number of statement sides naming one of its detections."""
    out: dict = {}
    for side in sides:
        for t in {int(st.tracklet_of[int(d)]) for d in side if 0 <= int(d) < st.n_det} - {-1}:
            out[t] = out.get(t, 0) + 1
    return out


def _appearance_change(st: State, dets: np.ndarray):
    """(1 - cosine at the best split, index of the first detection after it) or (0, None)."""
    v = _vecs(st)
    if v is None:
        return 0.0, None
    det_sorted, vec, order = v
    pos = np.searchsorted(det_sorted, dets)
    pos = np.clip(pos, 0, max(0, len(det_sorted) - 1))
    have = (len(det_sorted) > 0) & (det_sorted[pos] == dets)
    k = np.flatnonzero(have)
    m = config.SUSPECT_MIN_SIDE
    if len(k) < 2 * m:
        return 0.0, None
    rows = pos[k] if order is None else order[pos[k]]
    x = np.asarray(vec[rows], np.float64)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    c = np.cumsum(x, axis=0)
    total = c[-1]
    best, at = 0.0, None
    for j in range(m, len(k) - m + 1):
        a, b = c[j - 1], total - c[j - 1]
        cos = float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))
        if 1 - cos > best:
            best, at = 1 - cos, int(k[j])
    return best, at


def _box_jump(st: State, dets: np.ndarray):
    """(largest jump between consecutive detections, index after it) or (0, None)."""
    if len(dets) < 2:
        return 0.0, None
    try:
        from .detstore import DetStore
        boxes = np.asarray(DetStore.of(st.ws, st).boxes(dets), np.float64)
    except Exception:
        return 0.0, None
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    hgt = np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)
    shift = np.hypot(np.diff(cx), np.diff(cy)) / np.minimum(hgt[1:], hgt[:-1])
    jump = shift + np.abs(np.log(hgt[1:] / hgt[:-1]))
    i = int(np.argmax(jump))
    return float(jump[i]), i + 1


def _usable(st: State, tracklet: int) -> np.ndarray:
    d = np.asarray(st.dets_of(int(tracklet)), np.int64)
    return d[(st.flags[d] & OUT) == 0] if len(d) else d


def switch_rank(st: State, tracklets, sides=()) -> list[dict]:
    named = _named(st, sides)
    out = []
    for t in dict.fromkeys(int(x) for x in tracklets):
        try:
            all_d = np.asarray(st.dets_of(t), np.int64)
        except KeyError:
            continue
        d = _usable(st, t)
        app, at_a = _appearance_change(st, d)
        jump, at_j = _box_jump(st, d)
        both = named.get(t, 0) >= 2
        reasons = []
        if app >= config.SUSPECT_APPEARANCE_SHOWN and at_a is not None:
            reasons.append({"code": "suspect.appearance", "values": {"t": int(st.det["t"][d[at_a]])}})
        if jump >= config.SUSPECT_JUMP_SHOWN and at_j is not None:
            reasons.append({"code": "suspect.jump", "values": {"t": int(st.det["t"][d[at_j]])}})
        if both:
            reasons.append({"code": "suspect.both_sides", "values": {}})
        at_det = None
        if app >= config.SUSPECT_APPEARANCE_SHOWN and at_a is not None:
            at_det = int(d[at_a])
        elif jump >= config.SUSPECT_JUMP_SHOWN and at_j is not None:
            at_det = int(d[at_j])
        index = int(np.flatnonzero(all_d == at_det)[0]) if at_det is not None else None
        score = app + config.SUSPECT_JUMP_WEIGHT * min(1.0, jump / 2) + (config.SUSPECT_BOTH_SIDES if both else 0.0)
        out.append({"tracklet": t, "score": round(score, 3), "at": index, "reasons": reasons})
    out.sort(key=lambda x: -x["score"])
    return out


def wrong_rank(st: State, tracklets, sides=()) -> list[dict]:
    named = _named(st, sides)
    out = []
    for t in dict.fromkeys(int(x) for x in tracklets):
        try:
            own = st.identity_of(t)
        except KeyError:
            continue
        if own is None:
            continue
        score_own = None
        if len(st.tracklets_of(own)) > 1:
            try:
                from . import questions
                if questions._geometry(st) is not None:
                    from . import propose
                    with st.lock:
                        cands = propose.attach(st, t, limit=0)
                    mine = [c for c in cands if c["identity"] == own]
                    score_own = float(mine[0]["score"]) if mine else 0.0
            except Exception:
                score_own = None
        both = named.get(t, 0) >= 2
        reasons = []
        if score_own is not None and score_own < config.SUSPECT_ATTACH_SHOWN:
            reasons.append({"code": "suspect.pose_disagrees", "values": {"percent": int(round(100 * score_own))}})
        if both:
            reasons.append({"code": "suspect.both_sides", "values": {}})
        score = (1.0 - score_own if score_own is not None else 0.0) + (config.SUSPECT_BOTH_SIDES if both else 0.0)
        out.append({"tracklet": t, "score": round(score, 3), "at": None, "reasons": reasons})
    out.sort(key=lambda x: -x["score"])
    return out

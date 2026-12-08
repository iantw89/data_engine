"""Small fragments: a lone tracklet of at most FRAGMENT_MAX_DETS detections (an unassigned person of one tracklet) is
joined to the person whose 3D pose it fits at every one of its instants, when nothing else could own it (owner,
2026-12-06: "only allow cases with 0 IoU overlap"; measured in docs/REDESIGN.md 20).

The gate, all of it required:

* **3D fit** (``propose._attach``, the attach rule's own measurement): the person P's projected 3D pose (from its
  other cameras) matches the fragment at EVERY instant of it (at most 4, so ``ATTACH_MIN_INSTANTS`` cannot apply),
  score >= ``ATTACH_MIN_SCORE``, with ``ATTACH_MIN_MARGIN`` over the runner-up;
* **no rival**: no other person matches it at any instant;
* **P is not already there**: P has no detection of its own in that camera at the fragment's instants;
* **a single detection** also: not crowded in its frame (``groups.crowded``), and the single-camera tracker does not
  hand it to another person (a sizeable person on the same tracker id within ``FRAGMENT_TRACKER_GAP_S`` and a box jump
  of at most ``FRAGMENT_TRACKER_JUMP`` heights on either side);
* **nobody stacked**: P's projected body box overlaps no other person's projected body box in that camera at any of
  the fragment's instants (IoU <= ``FRAGMENT_STACK_IOU``, 0: no overlap at all). On cameras that look down a row of
  machines, two people one behind the other are in nearly the same pose, so the 3D fit alone passes for the wrong
  body; and the person behind is often in no other camera (no 3D pose to compare with).

Joins are machine links (``State.add_machine_edges('fragment')``, source ``machine:fragment``): every State check
runs, a human statement always wins, and a person undoes one with "not this person" like any other.
"""
from __future__ import annotations

import logging

import numpy as np

from .. import config

log = logging.getLogger(__name__)

RULE = "fragment"


def _box(points):
    ok = np.isfinite(points).all(axis=-1)
    if ok.sum() < 4:
        return None
    p = points[ok]
    return np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / union


def _projected(g, cam, q, t0, t1, instants) -> dict:
    """{instant: P's projected body box} for person q at these instants (a usable 3D pose)."""
    from ..geometry3d import BODY, INCH
    pos = g.positions(q, t0, t1)
    out = {}
    if pos is None or not len(pos):
        return out
    for k, tt in enumerate(pos.t):
        if int(tt) in instants and np.isfinite(pos.joints[k, BODY, 0]).sum() >= config.ATTACH_MIN_BODY_JOINTS:
            b = _box(cam.project(pos.joints[k:k + 1, BODY].astype(np.float64) / INCH)[0])
            if b is not None:
                out[int(tt)] = b
    return out


def stacked(state, g, c: int, p: int, t0: int, t1: int, instants: set) -> float:
    """The largest IoU of P's projected body box with any other person's, in camera c at these instants."""
    from .. import propose
    cam = g.cams[c]
    mine = _projected(g, cam, p, t0, t1, instants)
    worst = 0.0
    for q in propose._overlapping(state, g, t0, t1):
        if q == p:
            continue
        for tt, b in _projected(g, cam, q, t0, t1, instants).items():
            if tt in mine:
                worst = max(worst, _iou(b, mine[tt]))
    return worst


def _tracker_against(state, d, t0, t1, p, keys, order, korder, big) -> bool:
    """The single-camera tracker hands this fragment to another sizeable person right before or after it."""
    from .. import groups
    if keys is None:
        return False
    T = np.asarray(state.det["t"])
    kk = keys[d]
    kk = kk[kk >= 0]
    if not len(kk):
        return False
    k = int(np.bincount(kk - kk.min()).argmax() + kk.min())
    lo, hi = np.searchsorted(korder, k, "left"), np.searchsorted(korder, k, "right")
    seq = order[lo:hi]
    tl = int(state.tracklet_of[d[0]])
    tl_of = np.asarray(state.tracklet_of)
    seq = seq[(tl_of[seq] >= 0) & (tl_of[seq] != tl) & (T[seq] >= 0)]
    ends = groups._boxes(state, d[[0, -1]])
    for side, pick, ref in (("prev", seq[T[seq] < t0], 0), ("next", seq[T[seq] > t1], 1)):
        if not len(pick):
            continue
        x = pick[np.argmax(T[pick])] if side == "prev" else pick[np.argmin(T[pick])]
        gap = abs(int(T[x]) - (t0 if side == "prev" else t1)) / config.SYNC_HZ
        if gap > config.FRAGMENT_TRACKER_GAP_S:
            continue
        other = state.identity_of(int(tl_of[x]))
        if other is None or other == p or other not in big:
            continue
        bx = groups._boxes(state, np.asarray([x], np.int64))
        if bx is not None and ends is not None:
            a, b = bx[0], ends[ref]
            hgt = max(a[3] - a[1], b[3] - b[1], 1.0)
            jump = float(np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2) / hgt)
            if jump > config.FRAGMENT_TRACKER_JUMP:
                continue
        return True
    return False


def decide(state, g, tracklet: int, big: set, tracker=None) -> dict:
    """The gate for one lone fragment: {join: identity | None, why: reason, edge: (a, b, score) | None}."""
    from .. import groups, propose
    tracklet = int(tracklet)
    d, t = propose._tracklet_obs(state, tracklet)
    n = len(d)
    if not n or n > config.FRAGMENT_MAX_DETS:
        return {"join": None, "why": "size", "edge": None}
    t0, t1 = int(t[0]), int(t[-1])
    c = state.cameras.index(state.tracklet_summary(tracklet)["camera"])
    _cands, _measured, _span, _own, results = propose._attach(state, tracklet, limit=0)
    rows = []
    for i, r in results.items():
        if r is None or int(i) not in big:
            continue
        # P already in this camera at one of these instants (also a double: the person is there already)
        pos = g.positions(int(i), t0, t1)
        common, _ia, ib = np.intersect1d(t, pos.t, assume_unique=True, return_indices=True) if len(pos) else ([], [], [])
        if len(common) and (pos.dets[ib, c] >= 0).any():
            continue
        if r["n_overlap"]:
            continue
        rows.append({"identity": int(i), **r})
    rows.sort(key=lambda x: (-x["n_match"], -x["score"], x["identity"]))
    if not rows:
        return {"join": None, "why": "no_fit", "edge": None}
    best = rows[0]
    if best["n_match"] < n or best["score"] < config.ATTACH_MIN_SCORE:
        return {"join": None, "why": "no_fit", "edge": None}
    if any(x["n_match"] for x in rows[1:]):
        return {"join": None, "why": "rival", "edge": None}
    p = best["identity"]
    if n == 1:
        if groups.crowded(state, d).any():
            return {"join": None, "why": "crowded", "edge": None}
        if tracker is not None and _tracker_against(state, d, t0, t1, p, *tracker, big):
            return {"join": None, "why": "tracker", "edge": None}
    if stacked(state, g, c, p, t0, t1, set(int(x) for x in t)) > config.FRAGMENT_STACK_IOU:
        return {"join": None, "why": "stacked", "edge": None}
    if not best.get("anchor"):
        return {"join": None, "why": "no_fit", "edge": None}
    a, b = best["anchor"]
    return {"join": p, "why": "join", "edge": (int(a), int(b), float(best["score"]))}


def lone_fragments(state, big: set) -> list[int]:
    """Tracklets of at most FRAGMENT_MAX_DETS detections that are an unassigned person on their own."""
    out = []
    for r in state.identities():
        if r["id"] in big:
            continue
        tls = state.tracklets_of(r["id"])
        if len(tls) == 1 and state.tracklet_summary(tls[0])["n"] <= config.FRAGMENT_MAX_DETS:
            out.append(int(tls[0]))
    return out


def tracker(state):
    """The single-camera tracker's keys in the form ``decide`` takes (None: no tracker ids in this workspace)."""
    from .. import groups
    tk = groups.tracker_keys(state)
    return None if tk is None or tk[0] is None else (tk[0], tk[1], tk[0][tk[1]])


def run(state, author: str = "fragments", apply: bool = True, context=None, log_fn=lambda *a: None) -> dict:
    """The gate over every lone fragment; the joins committed as one machine commit (apply=False: counted only)."""
    from ..geometry3d import Geometry
    g = Geometry.of(state)
    with state.lock:
        big = {r["id"] for r in state.identities() if r["n_clear"] >= config.PEOPLE_MIN_CLEAR}
        frags = lone_fragments(state, big)
    tk = tracker(state)
    why: dict = {}
    edges = []
    for k, tl in enumerate(frags):
        with state.lock:
            out = decide(state, g, tl, big, tk)
        why[out["why"]] = why.get(out["why"], 0) + 1
        if out["edge"] is not None:
            edges.append(out["edge"])
        if k and k % 500 == 0:
            log_fn(f"fragments: {k}/{len(frags)} {why}")
    report = {"fragments": len(frags), "why": why, "proposed": len(edges), "committed": 0, "skipped": 0}
    if apply and edges:
        o = state.add_machine_edges(RULE, edges, author=author, context=context, no_bridge=True)
        skipped = len(o.changes.get("skipped") or [])
        report.update(status=o.status, skipped=skipped, committed=len(edges) - skipped)
    log_fn(f"fragments: {report}")
    return report

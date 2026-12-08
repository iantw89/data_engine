"""Trims: a tracklet is cut only where a conflict shows it holds two people (owner, 2026-12-04: "don't cut rather
than link"; docs/REDESIGN.md, the partition note of 2026-12-04).

The partition (``partition.py``) cuts a raw tracklet only where Autofit says the person changed (or, where Autofit is
silent, at a gap or a box jump). Every other gap and jump of the single-camera tracker is REMEMBERED as a possible cut
point (``grouping/cut_points.npy``: the detections at which a piece may start). A tracklet is thus one run of PIECES;
a piece is cut out of it - a machine cut, ``State.cut`` with source ``machine:trim``, keep_apart - only when a
conflict needs it:

* a CONFLICT is two detections of one camera at one sync instant that are not a double detection (``one_pose``) in
  two tracklets that are, or would be, one person;
* at the grouping: a candidate link refused because its two groups conflict (``commit``'s ``clash``); after an answer
  (``enforce``): a conflict inside one identity;
* the conflicting detections of each side are looked up in their pieces; a side can be cleared when each of them
  lies in a piece of at most ``GROUP_TRIM_MAX_PIECE`` detections that is not its whole tracklet, at a cost (the
  pieces' detections) of at most ``GROUP_TRIM_SHARE`` of that side; the cheaper side is cleared. A longer conflicting
  stretch is two people side by side, not a moment the tracker took the neighbour: nothing is cut (the same-time rule
  and the person decide). Typical case (felix 12-22, stacked rowers): the tracker takes the rower behind for a moment
  and Autofit follows with the same id; those few detections conflict with the neighbour's own tracklets.

A trim never links. A human ``same`` that saw both sides as one object refuses it (``State.cut``'s ``said_same``);
the trim is then not made. Undoing it is undoing a statement like any other.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .. import config
from ..geometry3d import one_pose

log = logging.getLogger(__name__)

SOURCE = "machine:trim"
AUTHOR = "trim"
FILE = "cut_points.npy"


def cut_points_path(workspace) -> Path:
    return Path(workspace.root) / "grouping" / FILE


def load_cut_points(state) -> np.ndarray | None:
    """The remembered cut points of a natively grouped workspace (None: none stored, e.g. an imported recording)."""
    p = cut_points_path(state.ws)
    if not p.is_file():
        return None
    return np.load(p)


def _pieces(state, cut_points: np.ndarray):
    """(piece id per detection (-1 outside tracklets), first detection of each piece, piece sizes, tracklet sizes)."""
    tl_of = np.asarray(state.tracklet_of, np.int64)
    n = len(tl_of)
    frame = np.asarray(state.det["frame"], np.int64)
    idx = np.asarray(state.det["idx"], np.int64)
    rows = np.flatnonzero(tl_of >= 0)
    rows = rows[np.lexsort((idx[rows], frame[rows], tl_of[rows]))]
    mark = np.zeros(n, bool)
    mark[np.asarray(cut_points, np.int64)] = True
    start = np.r_[True, tl_of[rows][1:] != tl_of[rows][:-1]] | mark[rows]
    piece = np.full(n, -1, np.int64)
    piece[rows] = np.cumsum(start) - 1
    first = rows[start]
    size = np.bincount(piece[rows])
    tl_size = np.bincount(tl_of[rows])
    return piece, first, size, tl_size


def _choose(sides, piece, first, size, tl_size, tl_of):
    """sides: [(conflicting detections, side size)]. The pieces to cut out (cheapest side that can be cleared within
    the limits), or None with the reason."""
    best, why = None, "not_in_pieces"
    for hits, side_size in sides:
        pcs = np.unique(piece[hits])
        if (pcs < 0).any():
            continue
        tls = tl_of[first[pcs]]
        if (size[pcs] >= tl_size[tls]).any():
            continue  # a conflicting piece is a whole tracklet: no remembered point clears it
        if (size[pcs] > config.GROUP_TRIM_MAX_PIECE).any():
            why = "long" if why == "not_in_pieces" else why
            continue
        cost = int(size[pcs].sum())
        if cost > config.GROUP_TRIM_SHARE * side_size:
            why = "too_costly"
            continue
        if best is None or cost < best[0]:
            best = (cost, pcs)
    return (best[1], None) if best is not None else (None, why)


def _cut_dets(pcs, piece, first, tl_of) -> set:
    """Where to cut so that pieces `pcs` leave their tracklets: each piece's first detection and the first detection
    of the next piece of the same tracklet."""
    out = set()
    for pc in pcs.tolist():
        out.add(int(first[pc]))
        if pc + 1 < len(first) and tl_of[first[pc + 1]] == tl_of[first[pc]]:
            out.add(int(first[pc + 1]))
    return out


def _conflicts(key, da, db, kp, boxes):
    """Conflicting detection pairs between detection sets da and db (one per (camera, instant), not a double)."""
    ua, ia = np.unique(key[da], return_index=True)
    ub, ib = np.unique(key[db], return_index=True)
    _, ca, cb = np.intersect1d(ua, ub, assume_unique=True, return_indices=True)
    if not len(ca):
        return da[:0], db[:0]
    ha, hb = da[ia[ca]], db[ib[cb]]
    apart = ~one_pose(np.asarray(kp[ha]), np.asarray(kp[hb]), np.asarray(boxes[ha]), np.asarray(boxes[hb]))
    return ha[apart], hb[apart]


def _key(state):
    cam = np.asarray(state.det["cam"], np.int64)
    t = np.asarray(state.det["t"], np.int64)
    return cam * (1 << 32) + t, t


def _stats():
    return {"pairs": 0, "cleared": 0, "not_in_pieces": 0, "long": 0, "too_costly": 0, "pieces": 0, "detections": 0}


def for_refused(state, refused, cut_points, kp, boxes) -> tuple[set, dict]:
    """The cuts for the clash-refused candidates [(tracklet a, tracklet b)] of a grouping pass (groups as they are
    at the end of the pass)."""
    from .commit import group_ids
    tl_of = np.asarray(state.tracklet_of, np.int64)
    n_tl = max(int(tl_of.max(initial=-1)) + 1, state.next_tracklet_id())
    gid = group_ids(state, n_tl)
    pairs = {(min(int(gid[a]), int(gid[b])), max(int(gid[a]), int(gid[b]))) for a, b in refused
             if gid[a] >= 0 and gid[b] >= 0 and gid[a] != gid[b]}
    st = _stats()
    st["pairs"] = len(pairs)
    if not pairs:
        return set(), st
    key, t = _key(state)
    piece, first, size, tl_size = _pieces(state, cut_points)
    did = np.where(tl_of >= 0, gid[np.maximum(tl_of, 0)], -1)
    did[t < 0] = -1
    wanted = sorted({g for p in pairs for g in p})
    sel = np.flatnonzero(np.isin(did, wanted))
    sel = sel[np.argsort(did[sel], kind="stable")]
    gs, starts = np.unique(did[sel], return_index=True)
    members = {int(g): sel[s:e] for g, s, e in zip(gs, starts, np.r_[starts[1:], len(sel)])}
    out: set = set()
    for x, y in sorted(pairs):
        dx, dy = members[x], members[y]
        hx, hy = _conflicts(key, dx, dy, kp, boxes)
        if not len(hx):
            continue
        pcs, why = _choose([(hx, len(dx)), (hy, len(dy))], piece, first, size, tl_size, tl_of)
        if pcs is None:
            st[why] += 1
            continue
        st["cleared"] += 1
        st["pieces"] += len(pcs)
        st["detections"] += int(size[pcs].sum())
        out |= _cut_dets(pcs, piece, first, tl_of)
    return out, st


def for_identities(state, identities, cut_points, kp, boxes) -> tuple[set, dict]:
    """The cuts for conflicts inside identities (None: every identity): per pair of tracklets of one identity that
    conflict, the cheaper side."""
    from .commit import group_ids
    from ..state import OUT
    tl_of = np.asarray(state.tracklet_of, np.int64)
    n_tl = max(int(tl_of.max(initial=-1)) + 1, state.next_tracklet_id())
    gid = group_ids(state, n_tl)
    key, t = _key(state)
    flags = np.asarray(state.flags)
    use = (tl_of >= 0) & (t >= 0) & ((flags & OUT) == 0)
    did = np.where(use, gid[np.maximum(tl_of, 0)], -1)
    if identities is not None:
        did[~np.isin(did, list(identities))] = -1
    sel = np.flatnonzero(did >= 0)
    st = _stats()
    if not len(sel):
        return set(), st
    # same (identity, camera, instant), different tracklets
    k2 = did[sel] * (1 << 50) + key[sel]
    o = np.argsort(k2, kind="stable")
    sel, k2 = sel[o], k2[o]
    dup = np.flatnonzero(k2[1:] == k2[:-1])
    if not len(dup):
        return set(), st
    a, b = sel[dup], sel[dup + 1]
    keep = tl_of[a] != tl_of[b]
    a, b = a[keep], b[keep]
    if not len(a):
        return set(), st
    apart = ~one_pose(np.asarray(kp[a]), np.asarray(kp[b]), np.asarray(boxes[a]), np.asarray(boxes[b]))
    a, b = a[apart], b[apart]
    piece, first, size, tl_size = _pieces(state, cut_points)
    tsize = np.bincount(tl_of[sel], minlength=n_tl)
    lo, hi = np.minimum(tl_of[a], tl_of[b]), np.maximum(tl_of[a], tl_of[b])
    swap = tl_of[a] != lo
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    out: set = set()
    for (ta, tb) in sorted(set(zip(lo.tolist(), hi.tolist()))):
        m = (lo == ta) & (hi == tb)
        st["pairs"] += 1
        pcs, why = _choose([(a[m], int(tsize[ta])), (b[m], int(tsize[tb]))], piece, first, size, tl_size, tl_of)
        if pcs is None:
            st[why] += 1
            continue
        st["cleared"] += 1
        st["pieces"] += len(pcs)
        st["detections"] += int(size[pcs].sum())
        out |= _cut_dets(pcs, piece, first, tl_of)
    return out, st


def apply(state, cut_at, author: str = AUTHOR, context=None) -> dict:
    """Make the trims: one machine cut (keep_apart) per detection, in order. A cut a human statement refuses is
    skipped."""
    made, refused = 0, 0
    for d in sorted(int(x) for x in cut_at):
        out = state.cut(d, author, source=SOURCE, keep_apart=True, context=context)
        if out.status == "applied":
            made += 1
        elif out.status == "conflict":
            refused += 1
    return {"cuts": made, "refused_by_statements": refused}


def enforce(state, identities=None, author: str = AUTHOR) -> dict:
    """Trim the conflicts inside these identities (after an answer: the identities it changed). Nothing without
    remembered cut points or geometry."""
    from ..geometry3d import Geometry
    cp = load_cut_points(state)
    if cp is None:
        return {"cuts": 0}
    g = Geometry.maybe(state)
    if g is None:
        return {"cuts": 0}
    with state.lock:
        cut_at, st = for_identities(state, identities, cp, g.kp, g.boxes)
        if not cut_at:
            return {"cuts": 0, **st}
        return {**apply(state, cut_at, author=author), **st}

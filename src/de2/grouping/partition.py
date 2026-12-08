"""The stored tracklets: raw tracklets cut wherever evidence says the single-camera tracker may have changed person.

Rule (one pass over each raw tracklet in frame order; thresholds in config ``GROUP_CUT_*``). A new tracklet starts at
a detection when, against the previous detection of its raw tracklet,

* EITHER Autofit pass changes its track id (``combined_ids``: the evidence id is the pair (forward track, backward
  track); compared with the previous detection that has one, ids carried over detections without one);
* or, only where Autofit is SILENT (one of the two detections has no Autofit id: Autofit never tracked that body,
  dropped it for a moment, or the box is a stray, and cannot say whether the person continues):
  - the tracker bridged a gap: more than ``GROUP_CUT_GAP_S`` between their sync instants;
  - the box jumped: centre shift in box heights + |log height ratio| above ``GROUP_CUT_JUMP``.

Where Autofit gives the SAME id on both sides it vouches for one person and a gap or a jump does not cut there; it is
REMEMBERED as a possible cut point (``piece_of``: the pieces cut at every gap and jump). Autofit can be wrong - it
follows the tracker when the tracker takes a neighbour for a moment (felix 12-22, stacked rowers) - and then a piece is
cut out where a conflict shows it is needed (``trim.py``), at the grouping and after an answer.
Until 2026-12-04 those two rules cut everywhere: on golden, scored against its published people, they cut one verified
person 1,322 times and added no needed cut (every switch they caught there was also an Autofit change), and the pieces
of 1-4 detections they left can never be rejoined by a machine rule (each needs 5+ instants). They are kept where
Autofit is silent because a switch onto a body Autofit does not track is invisible to Autofit (its id just stops).
Owner, 2026-12-04. Measured on golden: unneeded cuts 1,488 -> 426, pieces of 1-4 detections 2,460 -> 1,936, the same
switches cut. Without trims a regroup of felix 12-22 split 10 people in two: each time a tracklet kept a few detections
of a neighbour, which conflict with that neighbour and block every join.
"""
from __future__ import annotations

import numpy as np

from .. import config



def combined_ids(forward: np.ndarray, backward: np.ndarray) -> np.ndarray:
    """One id per detection that two detections share only when BOTH passes have them in one track (-1: a pass did
    not track it). Without a backward pass (all -1) the forward ids alone."""
    forward, backward = np.asarray(forward, np.int64), np.asarray(backward, np.int64)
    if not (backward >= 0).any():
        return np.where(forward >= 0, forward, -1)
    both = (forward >= 0) & (backward >= 0)
    span = int(backward.max()) + 2
    code = np.where(both, forward * span + backward, -1)
    known = np.unique(code[code >= 0])
    return np.where(code >= 0, np.searchsorted(known, code), -1).astype(np.int64)


def jump(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Centre shift in box heights + |log height ratio| between consecutive boxes (x1, y1, x2, y2)."""
    ha = np.maximum(boxes_a[:, 3] - boxes_a[:, 1], 1.0)
    hb = np.maximum(boxes_b[:, 3] - boxes_b[:, 1], 1.0)
    ca = 0.5 * (boxes_a[:, :2] + boxes_a[:, 2:4])
    cb = 0.5 * (boxes_b[:, :2] + boxes_b[:, 2:4])
    return np.linalg.norm(cb - ca, axis=1) / np.maximum(ha, hb) + np.abs(np.log(hb / ha))


def partition(det: dict, raw: np.ndarray, forward: np.ndarray, backward: np.ndarray, boxes: np.ndarray) -> dict:
    """``{tracklet_of (N,) int32, piece_of (N,) int64, cut_points (K,) int64, origins {id: origin}, stats}``.
    Tracklet ids are dense, by (camera, first frame). ``piece_of``: the finer pieces cut at EVERY gap and jump (-1
    outside tracklets); ``cut_points``: the detections that start a piece but not a tracklet (``trim.py``)."""
    n = len(raw)
    cam = np.asarray(det["cam"], np.int64)
    frame = np.asarray(det["frame"], np.int64)
    raw = np.asarray(raw, np.int64)
    code = combined_ids(forward, backward)
    rows = np.flatnonzero(raw >= 0)
    order = rows[np.lexsort((np.asarray(det["idx"])[rows], frame[rows], raw[rows], cam[rows]))]
    t = np.asarray(det["t"], np.int64)
    r_cam, r_raw, r_t, r_code = cam[order], raw[order], t[order], code[order]
    m = len(order)
    start = np.ones(m, bool)
    reason = {"raw_tracklet": 0, "gap": 0, "jump": 0, "autofit": 0}
    if m:
        same = (r_cam[1:] == r_cam[:-1]) & (r_raw[1:] == r_raw[:-1])
        start[1:] = ~same
        reason["raw_tracklet"] = int(start.sum())
        silent = same & ((r_code[1:] < 0) | (r_code[:-1] < 0))  # Autofit cannot say whether the person continues
        gap_limit = config.GROUP_CUT_GAP_S * config.SYNC_HZ
        gap = silent & (r_t[1:] >= 0) & (r_t[:-1] >= 0) & ((r_t[1:] - r_t[:-1]) > gap_limit)
        dt = np.where((r_t[1:] >= 0) & (r_t[:-1] >= 0), r_t[1:] - r_t[:-1], 0)
        jumped = same & (jump(boxes[order[:-1]], boxes[order[1:]]) > config.GROUP_CUT_JUMP)
        jmp = jumped & silent
        gap_any = same & (dt > gap_limit)
        # Autofit: compare with the previous detection of the raw tracklet that HAS an id (ids carried forward)
        labelled = r_code >= 0
        idx = np.where(labelled, np.arange(m), -1)
        # last labelled index at or before each position, within the raw tracklet
        seg = np.cumsum(start) - 1
        carried = np.maximum.accumulate(np.where(labelled, np.arange(m), -1))
        seg_first = np.flatnonzero(start)[seg]
        carried = np.where(carried >= seg_first, carried, -1)
        prev = np.r_[-1, carried[:-1]]
        prev = np.where(prev >= seg_first, prev, -1)
        af = labelled & (prev >= 0) & (r_code != r_code[np.maximum(prev, 0)])
        af[0] = False
        cut = af & ~start
        reason["autofit"] = int(cut.sum())
        cut[1:] |= gap | jmp
        reason["gap"] = int((gap & ~af[1:]).sum())
        reason["jump"] = int((jmp & ~gap & ~af[1:]).sum())
        start |= cut
        del idx
    fine = start.copy()
    if m:
        fine[1:] |= gap_any | jumped
    fine_id = np.full(n, -1, np.int64)
    fine_id[order] = np.cumsum(fine) - 1
    piece = np.cumsum(start) - 1
    # dense ids by (camera, first frame of the piece)
    firsts = np.flatnonzero(start)
    rank = np.lexsort((frame[order[firsts]], cam[order[firsts]]))
    new_id = np.empty(len(firsts), np.int64)
    new_id[rank] = np.arange(len(firsts))
    tracklet_of = np.full(n, -1, np.int32)
    tracklet_of[order] = new_id[piece]
    origins = {}
    k_of_raw: dict = {}
    for f in firsts[rank].tolist():
        key = (int(r_cam[f]), int(r_raw[f]))
        k = k_of_raw.get(key, 0)
        k_of_raw[key] = k + 1
        origins[int(new_id[piece[f]])] = f"raw:{det['cameras'][key[0]]}:{key[1]}:{k}"
    return {"tracklet_of": tracklet_of, "piece_of": fine_id, "cut_points": order[fine & ~start].astype(np.int64),
            "origins": origins,
            "stats": {"raw_tracklets": reason["raw_tracklet"], "tracklets": int(len(firsts)),
                      "cuts": {"gap": reason["gap"], "jump": reason["jump"], "autofit": reason["autofit"]},
                      "pieces": int(fine.sum()),
                      "detections_in_tracklets": int(m), "autofit_ids": int(len(np.unique(code[code >= 0])))}}

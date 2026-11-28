"""The stored tracklets: raw tracklets cut wherever evidence says the single-camera tracker may have changed person.

Rule (one pass over each raw tracklet in frame order; thresholds in config ``GROUP_CUT_*``). A new tracklet starts at
a detection when, against the previous detection of its raw tracklet,

* the tracker bridged a gap: more than ``GROUP_CUT_GAP_S`` between their sync instants (the raw tracker bridges
  drop-outs of up to 5 s when the box reappears in place; whoever reappears there may be somebody else);
* the box jumped: centre shift in box heights + |log height ratio| above ``GROUP_CUT_JUMP`` (the raw tracker's own
  split measure, old RECIPE tracklets.split_jump_heights);
* EITHER Autofit pass changes its track id (``autofit_hints.combine``: the evidence id is the pair (forward track,
  backward track); a detection a pass did not track has no id and stays with the tracklet it is in).

Cutting too often costs nothing the machine links do not give back (they rejoin); a missed switch puts two people
into every identity the tracklet joins.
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
    """``{tracklet_of (N,) int32, origins {id: origin}, stats}``. Tracklet ids are dense, by (camera, first frame)."""
    n = len(raw)
    cam = np.asarray(det["cam"], np.int64)
    frame = np.asarray(det["frame"], np.int64)
    t = np.asarray(det["t"], np.int64)
    raw = np.asarray(raw, np.int64)
    code = combined_ids(forward, backward)
    rows = np.flatnonzero(raw >= 0)
    order = rows[np.lexsort((np.asarray(det["idx"])[rows], frame[rows], raw[rows], cam[rows]))]
    r_cam, r_raw, r_t, r_code = cam[order], raw[order], t[order], code[order]
    m = len(order)
    start = np.ones(m, bool)
    reason = {"raw_tracklet": 0, "gap": 0, "jump": 0, "autofit": 0}
    if m:
        same = (r_cam[1:] == r_cam[:-1]) & (r_raw[1:] == r_raw[:-1])
        start[1:] = ~same
        reason["raw_tracklet"] = int(start.sum())
        gap_limit = config.GROUP_CUT_GAP_S * config.SYNC_HZ
        gap = same & (r_t[1:] >= 0) & (r_t[:-1] >= 0) & ((r_t[1:] - r_t[:-1]) > gap_limit)
        jmp = same & (jump(boxes[order[:-1]], boxes[order[1:]]) > config.GROUP_CUT_JUMP)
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
        cut = np.zeros(m, bool)
        cut[1:] = gap | jmp
        cut |= af & ~start
        reason["gap"] = int(gap.sum())
        reason["jump"] = int((jmp & ~gap).sum())
        reason["autofit"] = int((af & ~start & ~np.r_[False, gap | jmp]).sum())
        start |= cut
        del idx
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
    return {"tracklet_of": tracklet_of, "origins": origins,
            "stats": {"raw_tracklets": reason["raw_tracklet"], "tracklets": int(len(firsts)),
                      "cuts": {"gap": reason["gap"], "jump": reason["jump"], "autofit": reason["autofit"]},
                      "detections_in_tracklets": int(m), "autofit_ids": int(len(np.unique(code[code >= 0])))}}

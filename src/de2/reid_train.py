"""The recording's own re-identification model, trained from the de2 state (``python -m de2 reid-finetune``; GPU, queue
only) and evaluated on the CPU afterwards (``python -m de2 reid-eval``).

What it learns from - the old ``data_engine.reid_finetune.sample`` ported onto the state, under the owner's rule "a
machine join is never feedback: only human answers and measured geometry are" (no label is invented):

* **parts** (one class each): tracklets joined by active ``same`` edges that geometry or a person vouches for -
  human statements and the machine rules that declare themselves simultaneous (``grouping.rules.simultaneous``:
  autofit, geometry, colocated, attach, import:assoc, recover). Links across time (handoff, continuation, the old
  engine's linked-track chains import:link) do not join parts:
  an identity is cut back into its parts, which are unknown to each other - neither positives nor negatives. A part
  counts only when it spans two cameras or more and is measured in 3D at ``config.APART_MIN_INSTANTS`` instants or
  more (``Geometry.group_positions``).
* **positives** = detections of one part (every ``REID_RECIPE['step_frames']``-th sync instant, kept, no flag in
  ``state.OUT`` and no ``bad_pose`` - what the old sampler left out as a reviewer's report - and through the old
  sampler's gate: joints found, little overlap with another kept box, tall enough; a box cut by the border is kept),
  at most ``max_crops``;
* **negatives** = parts SEEN APART at the same time (``Geometry.seen_apart``) and parts a human said are different
  (active human ``different`` edges between them);
* everything else unknown.

``config.REID_HOLDOUT_SHARE`` of the parts (by seed) are held out of training for ``reid-eval``.

Crops are cut exactly as ``de2.embed`` cuts the recording model's input (``reid_finetune.regions.crop_and_mask``
over ``embed.prepare_context``'s FrameContext: the other people blanked), on the CPU in ``embed._cutter`` processes,
and kept in the data root's media store (``de2.media``: ``_media/reid_crops/<store id>/<crops id>/``, one
directory per chunk, written whole and renamed into place) so that a resume, a later re-train or ANOTHER RECORDING
on the same detections does not decode again. ``--prepare`` stops there (CPU: no queue needed).

Training is ``data_engine.reid_finetune.train.finetune``'s loop step for step (same recipe: the old
``RECIPE['reid_finetune']``), split into epochs of ``REID_EPOCH_STEPS`` steps with an atomic checkpoint after each
(and every ``REID_CHECKPOINT_MINUTES``), resumed from the newest loadable checkpoint of the same run (same sample,
base model and recipe) with the same command. The trained model is moved into the media store under its train id
(``_media/reid_models/<train id>/``: the sample in media keys, the crops, base weights, recipe, steps, seed) and the
recording's ``cache/reid/model.json`` references it (``media``); the checkpoints are then deleted (they only serve
a resume). A recording whose sample, crops and recipe give a train id the store already holds references that
model and trains nothing (``reused_from``). ``de2.embed`` reads the model through ``model_file`` and prefers it to
the old workspace's as its ``recording`` model. Recordings trained before the store keep their own
``cache/reid/model.pt``, read as before.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import config
from .state import BAD_POSE, HUMAN_SOURCES, OUT, RETIRED

INPUT_HW = (384, 128)


def reid_dir(ws) -> Path:
    return Path(ws.cache) / "reid"


def recipe() -> dict:
    """The old engine's fine-tuning recipe (``data_engine.config.RECIPE['reid_finetune']``) with de2's overrides."""
    from data_engine.config import RECIPE

    return {**RECIPE["reid_finetune"], **config.REID_RECIPE_OVERRIDES}


def _write_json(path: Path, value) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- the sample
def vouching(edge: dict) -> bool:
    """Does this ``same`` edge say "one person" on the strength of geometry or a person? Human statements, and the
    machine rules declared simultaneous (``grouping.rules.simultaneous``); a rule nobody declared raises, so that a new
    rule cannot silently fall out of the sample."""
    from .grouping.rules import simultaneous

    src = str(edge["source"])
    if src in HUMAN_SOURCES or src.startswith("human"):
        return True
    if not src.startswith("machine:"):
        return False
    nature = simultaneous(src[len("machine:"):])
    if nature is None:
        raise RuntimeError(f"reid.undeclared_rule: links of {src}: declare whether the rule is simultaneous "
                           f"(de2.grouping.rules.SIMULTANEOUS or its module's RULE_SIMULTANEOUS)")
    return nature


def parts(state) -> list[list[int]]:
    """Tracklets (in identities) grouped by the active vouching ``same`` edges; every group, sorted, largest first."""
    with state.lock:
        tls = [t for t, r in state._tracklets.items() if r.identity is not None]
        same = [(e.ta, e.tb, e.source) for e in state._edges.values() if e.active and e.kind == "same"]
    nature = {src: vouching({"source": src}) for src in {s for _, _, s in same}}
    edges = [(a, b) for a, b, s in same if nature[s]]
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
        groups.setdefault(find(t), []).append(int(t))
    return sorted((sorted(g) for g in groups.values()), key=lambda g: (-len(g), g[0]))


def _sizes(ws, cameras) -> list[tuple[int, int]]:
    from .embed import _dataset

    d = _dataset(ws)
    return [(int(d.cameras[c].width), int(d.cameras[c].height)) for c in cameras]


def _pairs_at_same_t(ta: np.ndarray, tb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every (i, j) with ta[i] == tb[j]; ta and tb sorted."""
    lo = np.searchsorted(tb, ta, "left")
    hi = np.searchsorted(tb, ta, "right")
    cnt = hi - lo
    i = np.repeat(np.arange(len(ta)), cnt)
    start = np.repeat(lo, cnt)
    within = np.arange(len(i)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    return i, start + within


def _triangulate(ca, cb, ra, rb, ka, kb, cam_a, cam_b, mask_joints: int, chunk: int = 200_000) -> dict:
    """Two-view midpoint triangulation of every joint of each pair (rays ra, rb (P, 17, 3) unit, centres ca, cb (3,)),
    joints used where both keypoints have confidence >= JOINT_PEAK. Per pair: common joints, median and
    REID_RESIDUAL_HIGH_Q residual (1280-scale px, both views), ray angle at the hips (deg; NaN without both hips),
    in front of both cameras, hip centre (inches)."""
    P = len(ra)
    out = {k: np.full(P, np.nan) for k in ("res", "q", "angle", "hz")}
    out["n"] = np.zeros(P, np.int64)
    out["front"] = np.zeros(P, bool)
    out["root"] = np.full((P, 3), np.nan)
    for s in range(0, P, chunk):
        sl = slice(s, min(s + chunk, P))
        d1, d2 = ra[sl].astype(np.float64), rb[sl].astype(np.float64)
        w0 = (ca - cb)[None, None, :]
        b = np.sum(d1 * d2, axis=-1)
        dd, ee = np.sum(d1 * w0, axis=-1), np.sum(d2 * w0, axis=-1)
        den = np.maximum(1.0 - b * b, 1e-12)
        sa = (b * ee - dd) / den
        sb = (ee - b * dd) / den
        X = 0.5 * (ca + sa[..., None] * d1 + cb + sb[..., None] * d2)
        use = (ka[sl, :, 2] >= config.JOINT_PEAK) & (kb[sl, :, 2] >= config.JOINT_PEAK) & np.isfinite(X).all(-1)
        pa = cam_a.project(X, verify=False)
        pb = cam_b.project(X, verify=False)
        ea = np.linalg.norm(pa - ka[sl, :, :2], axis=-1) * cam_a.to_cvat
        eb = np.linalg.norm(pb - kb[sl, :, :2], axis=-1) * cam_b.to_cvat
        e = np.where(use & np.isfinite(ea) & np.isfinite(eb), np.maximum(ea, eb), np.nan)
        n = np.isfinite(e).sum(axis=1)
        out["n"][sl] = n
        has = n > 0
        if has.any():
            ee_ = e[has]
            out["res"][np.flatnonzero(has) + s] = np.nanmedian(ee_, axis=1)
            out["q"][np.flatnonzero(has) + s] = np.nanquantile(ee_, config.REID_RESIDUAL_HIGH_Q, axis=1)
        front = (sa > 0) & (sb > 0)
        out["front"][sl] = np.where(use, front, True).all(axis=1) & (n > 0)
        hips = use[:, 11] & use[:, 12]
        root = 0.5 * (X[:, 11] + X[:, 12])
        out["root"][sl] = np.where(hips[:, None], root, np.nan)
        out["hz"][sl] = np.where(hips, root[:, 2], np.nan)
        cosang = np.clip(0.5 * (b[:, 11] + b[:, 12]), -1, 1)
        out["angle"][sl] = np.where(hips, np.degrees(np.arccos(cosang)), np.nan)
    return out


def _hip_residual(cam_a, cam_b, ra, rb, ka, kb, chunk: int = 1_000_000) -> np.ndarray:
    """Largest reprojection residual (1280-scale px) of the two hips triangulated from two views; NaN without both."""
    out = np.full(len(ra), np.nan)
    ca, cb = cam_a.center, cam_b.center
    for s in range(0, len(ra), chunk):
        sl = slice(s, min(s + chunk, len(ra)))
        d1, d2 = ra[sl].astype(np.float64), rb[sl].astype(np.float64)
        w0 = (ca - cb)[None, None, :]
        b = np.sum(d1 * d2, axis=-1)
        dd, ee = np.sum(d1 * w0, axis=-1), np.sum(d2 * w0, axis=-1)
        den = np.maximum(1.0 - b * b, 1e-12)
        X = 0.5 * (ca + ((b * ee - dd) / den)[..., None] * d1 + cb + ((ee - b * dd) / den)[..., None] * d2)
        ea = np.linalg.norm(cam_a.project(X, verify=False) - ka[sl, :, :2], axis=-1) * cam_a.to_cvat
        eb = np.linalg.norm(cam_b.project(X, verify=False) - kb[sl, :, :2], axis=-1) * cam_b.to_cvat
        ok = (ka[sl, :, 2] >= config.JOINT_PEAK).all(1) & (kb[sl, :, 2] >= config.JOINT_PEAK).all(1)
        out[sl] = np.where(ok, np.maximum(ea, eb).max(axis=1), np.nan)
    return out


def _runs(key: np.ndarray, t: np.ndarray, max_gap: int) -> np.ndarray:
    """Run id per row (rows sorted by key then t): a new run where the key changes or t jumps by more than max_gap+1."""
    if not len(key):
        return np.zeros(0, np.int64)
    new = np.r_[True, (key[1:] != key[:-1]) | (np.diff(t) > max_gap + 1)]
    return np.cumsum(new) - 1


def strict_pairs(state, generic: dict | None = None, reference: np.ndarray | None = None, log=print) -> dict:
    """The cross-camera positive pairs that can hardly be a mis-association (config REID_*), with the cascade of
    filters counted. ``generic``: {det: unit generic vector} source for the veto (a callable dets -> (n, D) array) or
    None (veto not applied). ``reference``: reference person per det (-1 unknown; golden) to measure contamination.
    Returns {pairs: dict of arrays over the kept pairs, cascade: [...], veto: {...}, obs: per-detection arrays}."""
    from .geometry3d import Geometry

    g = Geometry.of(state)
    det, flags = state.det, state.flags
    obs = np.flatnonzero(det["kept"].astype(bool) & ((flags & RETIRED) == 0) & (det["t"] >= 0))
    boxes, kps = np.asarray(g.boxes[obs], np.float32), np.asarray(g.kp[obs], np.float32)  # the geometry's own reads
    cam = det["cam"][obs].astype(np.int64)
    t = det["t"][obs].astype(np.int64)
    tl = state.tracklet_of[obs].astype(np.int64)
    groups = parts(state)
    part_of_tl = np.full(int(max(tl.max(initial=0), max((max(x) for x in groups), default=0))) + 1, -1, np.int64)
    for k, grp in enumerate(groups):
        part_of_tl[grp] = k
    part = np.where(tl >= 0, part_of_tl[np.maximum(tl, 0)], -1)
    sizes = np.array(_sizes(state.ws, state.cameras), np.float64)
    W, H = sizes[cam, 0], sizes[cam, 1]
    h = boxes[:, 3] - boxes[:, 1]
    cut = (boxes[:, 0] <= config.REID_BORDER_PX) | (boxes[:, 1] <= config.REID_BORDER_PX) | \
        (boxes[:, 2] >= W - config.REID_BORDER_PX) | (boxes[:, 3] >= H - config.REID_BORDER_PX)
    conf = kps[:, :, 2] >= config.JOINT_PEAK
    inside = (kps[:, :, 0] >= 0) & (kps[:, :, 0] < W[:, None]) & (kps[:, :, 1] >= 0) & (kps[:, :, 1] < H[:, None])
    nj = (conf & inside).sum(axis=1)
    # overlapped by any other kept box of the same camera and frame
    fkey = cam << 32 | det["frame"][obs].astype(np.int64)
    order = np.argsort(fkey, kind="stable")
    i1, j1 = _pairs_at_same_t(fkey[order], fkey[order])
    i1, j1 = order[i1], order[j1]
    keep = i1 != j1
    i1, j1 = i1[keep], j1[keep]
    iw = np.minimum(boxes[i1, 2], boxes[j1, 2]) - np.maximum(boxes[i1, 0], boxes[j1, 0])
    ih = np.minimum(boxes[i1, 3], boxes[j1, 3]) - np.maximum(boxes[i1, 1], boxes[j1, 1])
    overlapped = np.zeros(len(obs), bool)
    overlapped[i1[(iw > 0) & (ih > 0)]] = True
    flagged = (flags[obs] & (OUT | BAD_POSE)) != 0
    # rays per detection
    rays = np.full(kps.shape[:2] + (3,), np.nan, np.float32)
    for c, cm in enumerate(g.cams):
        sel = np.flatnonzero(cam == c)
        if cm is not None and len(sel):
            for s in range(0, len(sel), 200_000):
                q = sel[s:s + 200_000]
                rays[q] = cm.rays(kps[q, :, :2].astype(np.float64)).astype(np.float32)
    log(f"reid pairs: {len(obs)} detections, {len(groups)} vouched parts, rays done")
    # box jumps along each tracklet and tracklet ends
    o = np.lexsort((t, tl))
    cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
    cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
    same_tl = np.r_[False, tl[o][1:] == tl[o][:-1]] & (tl[o] >= 0)
    shift = np.r_[0.0, np.hypot(np.diff(cx[o]), np.diff(cy[o])) / np.maximum(h[o][1:], 1.0)]
    ratio = np.r_[0.0, np.abs(np.log(np.maximum(h[o][1:], 1.0) / np.maximum(h[o][:-1], 1.0)))]
    jump_here = same_tl & (shift + ratio > config.REID_JUMP_MAX)
    jt = np.where(jump_here, t[o], -10 ** 9).astype(np.int64)
    # previous / next jump time in the same tracklet
    seg = np.cumsum(~same_tl) - 1
    prev_j = np.maximum.accumulate(np.where(jump_here, np.arange(len(o)), -1))
    prev_jt = np.where((prev_j >= 0) & (seg[np.maximum(prev_j, 0)] == seg), jt[np.maximum(prev_j, 0)], -10 ** 9)
    rev = np.arange(len(o))[::-1]
    next_j = np.minimum.accumulate(np.where(jump_here[::-1], rev, len(o)))[::-1]
    nj_ok = next_j < len(o)
    next_jt = np.where(nj_ok & (seg[np.minimum(next_j, len(o) - 1)] == seg), t[o][np.minimum(next_j, len(o) - 1)], 10 ** 9)
    near_jump = np.zeros(len(obs), np.int64)
    near_jump[o] = np.minimum(t[o] - prev_jt, next_jt - t[o])
    with state.lock:
        ends = {k: (r.t0_ok, r.t1_ok) for k, r in state._tracklets.items()}
    t0 = np.array([ends.get(int(x), (-1, -1))[0] for x in tl], np.int64)
    t1 = np.array([ends.get(int(x), (-1, -1))[1] for x in tl], np.int64)
    # ---- every pair of detections of two calibrated cameras at one instant
    A, B, res, q, n, ang, front, hz, root = ([] for _ in range(9))
    for ci in range(len(g.cams)):
        for cj in range(ci + 1, len(g.cams)):
            if g.cams[ci] is None or g.cams[cj] is None:
                continue
            ia = np.flatnonzero(cam == ci)
            ib = np.flatnonzero(cam == cj)
            ia, ib = ia[np.argsort(t[ia], kind="stable")], ib[np.argsort(t[ib], kind="stable")]
            x, y = _pairs_at_same_t(t[ia], t[ib])
            a, b = ia[x], ib[y]
            if not len(a):
                continue
            # only to save time: a pair whose hips do not meet within REID_PREFILTER_PX can be no competitor (the
            # candidates of one part are always kept; pairs without both hips are kept too)
            hr = _hip_residual(g.cams[ci], g.cams[cj], rays[a][:, 11:13], rays[b][:, 11:13], kps[a][:, 11:13],
                               kps[b][:, 11:13])
            keep_ab = ((part[a] >= 0) & (part[a] == part[b])) | (hr <= config.REID_PREFILTER_PX) | np.isnan(hr)
            a, b = a[keep_ab], b[keep_ab]
            log(f"reid pairs: cameras {ci}-{cj}: {len(x)} pairs at one instant, {len(a)} kept for the full test")
            tri = _triangulate(g.cams[ci].center, g.cams[cj].center, rays[a], rays[b], kps[a], kps[b], g.cams[ci],
                               g.cams[cj], config.REID_MIN_JOINTS)
            A.append(a), B.append(b), res.append(tri["res"]), q.append(tri["q"]), n.append(tri["n"])
            ang.append(tri["angle"]), front.append(tri["front"]), hz.append(tri["hz"]), root.append(tri["root"])
    cat = (lambda v, dt=None: np.concatenate(v) if v else np.zeros(0, dt))
    A, B = cat(A, np.int64), cat(B, np.int64)
    res, q, n, ang, front, hz = cat(res), cat(q), cat(n, np.int64), cat(ang), cat(front, bool), cat(hz)
    root = np.concatenate(root) if root else np.zeros((0, 3))
    T = t[A]
    gate = config.MAX_REPROJECTION_PX
    zlo, zhi = config.RECOVER_ROOT_Z_RANGE_IN
    # competitors: the best other pairing of a (of b) in the same two cameras at that instant
    plausible = (n >= config.REID_COMPETITOR_MIN_JOINTS) & np.isfinite(res)
    score = np.where(plausible, res, np.inf)
    alt = np.full(len(A), np.inf)
    for side, other in ((A, B), (B, A)):
        k = side * 8 + cam[other]  # one detection's pairings with one other camera
        o2 = np.lexsort((score, k))
        ks, ss = k[o2], score[o2]
        first = np.r_[True, ks[1:] != ks[:-1]]
        grp = np.cumsum(first) - 1
        start = np.flatnonzero(first)
        best, idx_best = ss[start], o2[start]
        second = np.full(len(start), np.inf)
        has2 = np.r_[np.diff(start) > 1, (len(ks) - start[-1]) > 1] if len(start) else np.zeros(0, bool)
        second[has2] = ss[start[has2] + 1]
        g_of = np.empty(len(A), np.int64)
        g_of[o2] = grp
        mine_is_best = idx_best[g_of] == np.arange(len(A))
        alt = np.minimum(alt, np.where(mine_is_best, second[g_of], best[g_of]))
    good_geom = (n >= config.REID_MIN_JOINTS) & (res <= config.REID_RESIDUAL_SHARE * gate) & (q <= gate) & \
        (ang >= config.REID_MIN_ANGLE_DEG) & front & (hz >= zlo) & (hz <= zhi)
    no_comp = alt > np.maximum(gate, config.REID_COMPETITOR_RATIO * res)
    # other parts' triangulated hip centres at the same instant, projected near either detection
    cand = (part[A] >= 0) & (part[A] == part[B])
    near_other = np.zeros(len(A), bool)
    sel_c = np.flatnonzero(cand & good_geom & no_comp)
    roots_ok = plausible & (res <= gate) & np.isfinite(root).all(axis=1) & (part[A] >= 0) & (part[A] == part[B])
    ro = np.flatnonzero(roots_ok)
    if len(sel_c) and len(ro):
        ro = ro[np.argsort(T[ro], kind="stable")]
        sc = sel_c[np.argsort(T[sel_c], kind="stable")]
        x, y = _pairs_at_same_t(T[sc], T[ro])
        pc, pr = sc[x], ro[y]
        other_part = part[A[pr]] != part[A[pc]]
        pc, pr = pc[other_part], pr[other_part]
        for side in (A, B):
            d = side[pc]
            for c in np.unique(cam[d]).tolist():
                m = cam[d] == c
                px = g.cams[c].project(root[pr[m]], verify=False)
                bx = boxes[d[m]]
                mh = config.REID_PROJECTED_MARGIN_H * (bx[:, 3] - bx[:, 1])
                inside_box = (px[:, 0] >= bx[:, 0] - mh) & (px[:, 0] <= bx[:, 2] + mh) & \
                    (px[:, 1] >= bx[:, 1] - mh) & (px[:, 1] <= bx[:, 3] + mh)
                near_other[pc[m][inside_box]] = True
    # ---- the cascade over the candidate pairs
    stages = [("same vouched part, two cameras, one instant", cand),
              ("not flagged (out, bad pose)", ~flagged[A] & ~flagged[B]),
              ("clear views: not cut, tall enough", ~cut[A] & ~cut[B] & (h[A] >= config.REID_MIN_HEIGHT_PX)
               & (h[B] >= config.REID_MIN_HEIGHT_PX)),
              ("no other kept box overlapping", ~overlapped[A] & ~overlapped[B]),
              (f">= {config.REID_MIN_JOINTS} confident joints each and in common",
               (nj[A] >= config.REID_MIN_JOINTS) & (nj[B] >= config.REID_MIN_JOINTS) & (n >= config.REID_MIN_JOINTS)),
              ("residual well inside the gate", (res <= config.REID_RESIDUAL_SHARE * gate) & (q <= gate)),
              ("angle, in front, hip height", (ang >= config.REID_MIN_ANGLE_DEG) & front & (hz >= zlo) & (hz <= zhi)),
              ("no competing pairing", no_comp),
              ("no other person projected near", ~near_other)]
    alive = np.ones(len(A), bool)
    cascade = []

    def record(name, mask):
        nonlocal alive
        before = int(alive.sum())
        alive = alive & mask
        cascade.append(_stage(name, before, alive, A, B, part, cam, T, reference, obs))

    diag = None
    for name, mask in stages:
        if name == "residual well inside the gate":  # what the residual sees (for choosing its threshold)
            m = np.flatnonzero(alive)
            diag = {"A": obs[A[m]], "B": obs[B[m]], "res": res[m], "q": q[m]}
        record(name, mask)
    # ---- stability: runs of the same two tracklets, no flip, margins
    s1 = np.flatnonzero(alive)
    key = tl[A[s1]] * (1 << 32) + tl[B[s1]]
    o3 = np.lexsort((T[s1], key))
    s1 = s1[o3]
    run = _runs(key[o3], T[s1], config.REID_RUN_MAX_GAP)
    stable = np.zeros(len(A), bool)
    run_of = np.full(len(A), -1, np.int64)
    # good geometry of any pair, by (tracklet, other camera): what a flip would be
    gg = np.flatnonzero(good_geom & (tl[A] >= 0) & (tl[B] >= 0))
    side_tl = np.r_[tl[A[gg]], tl[B[gg]]]
    side_t = np.r_[T[gg], T[gg]]
    partner = np.r_[tl[B[gg]], tl[A[gg]]]
    pcam = np.r_[cam[B[gg]], cam[A[gg]]]
    so = np.lexsort((side_t, side_tl))
    side_tl, side_t, partner, pcam = side_tl[so], side_t[so], partner[so], pcam[so]
    M = int(config.REID_MARGIN_INSTANTS)
    if len(s1):
        starts = np.r_[0, np.flatnonzero(np.diff(run)) + 1]
        stops = np.r_[starts[1:], len(s1)]
        for r, (u, v) in enumerate(zip(starts.tolist(), stops.tolist())):
            rows = s1[u:v]
            f, l_ = int(T[rows[0]]), int(T[rows[-1]])
            if l_ - f + 1 < config.REID_RUN_MIN_INSTANTS:
                continue
            flip = False
            for mine, other, oc in ((tl[A[rows[0]]], tl[B[rows[0]]], cam[B[rows[0]]]),
                                    (tl[B[rows[0]]], tl[A[rows[0]]], cam[A[rows[0]]])):
                lo = np.searchsorted(side_tl, mine, "left")
                hi = np.searchsorted(side_tl, mine, "right")
                a2 = lo + np.searchsorted(side_t[lo:hi], f, "left")
                b2 = lo + np.searchsorted(side_t[lo:hi], l_, "right")
                if ((partner[a2:b2] != other) & (pcam[a2:b2] == oc)).any():
                    flip = True
                    break
            if flip:
                continue
            inner = rows[(T[rows] >= f + M) & (T[rows] <= l_ - M)]
            stable[inner] = True
            run_of[rows] = r
    record("stable run (>= %d instants), no flip, away from its ends" % config.REID_RUN_MIN_INSTANTS, stable)
    margins = (T - t0[A] >= M) & (t1[A] - T >= M) & (T - t0[B] >= M) & (t1[B] - T >= M) & \
        (near_jump[A] >= M) & (near_jump[B] >= M)
    record("away from tracklet ends and box jumps", margins)
    # ---- the generic model's veto (far tail only)
    veto = {"applied": False}
    if generic is not None and config.REID_VETO_PERCENTILE > 0:
        s2 = np.flatnonzero(alive)
        va, vb = generic(det_of := obs[A[s2]]), generic(obs[B[s2]])
        have = np.isfinite(va).all(axis=1) & np.isfinite(vb).all(axis=1)
        sim = np.where(have, np.sum(np.nan_to_num(va) * np.nan_to_num(vb), axis=1), np.nan)
        cut_at = {}
        drop = np.zeros(len(A), bool)
        pair_cam = cam[A[s2]] * 8 + cam[B[s2]]
        for pc in np.unique(pair_cam).tolist():
            m = (pair_cam == pc) & have
            if m.sum() >= 100:
                thr = float(np.percentile(sim[m], config.REID_VETO_PERCENTILE))
                cut_at[int(pc)] = round(thr, 4)
                drop[s2[m & (sim < thr)]] = True
        dropped = np.flatnonzero(drop)
        veto = {"applied": True, "without_vector": int((~have).sum()), "thresholds": cut_at, "dropped_n": int(len(dropped)),
                "dropped_pairs": np.stack([obs[A[dropped]], obs[B[dropped]], T[dropped]], axis=1),
                "similarity_kept": sim[have & ~drop[s2]], "similarity_dropped": sim[have & drop[s2]]}
        record("generic-model veto (far tail)", ~drop)
    else:
        cascade.append({"stage": "generic-model veto (far tail)",
                        "note": "not applied: " + ("off (REID_VETO_PERCENTILE 0)" if generic is not None
                                                   else "no dense generic vectors")})
    keep = np.flatnonzero(alive)
    return {"cascade": cascade, "veto": veto, "A": A[keep], "B": B[keep], "t": T[keep], "run": run_of[keep],
            "root": root[keep], "obs": obs, "cam": cam, "tl": tl, "part": part, "groups": groups, "diag": diag}


def _stage(name, before, alive, A, B, part, cam, T, reference, obs) -> dict:
    s = np.flatnonzero(alive)
    camp = cam[A[s]] * 8 + cam[B[s]]
    row = {"stage": name, "pairs_before": before, "pairs": int(len(s)), "removed": int(before - len(s)),
           "parts": int(len(np.unique(part[A[s]]))), "camera_pairs": int(len(np.unique(camp))),
           "cameras": int(len(np.unique(np.r_[cam[A[s]], cam[B[s]]])))}
    if reference is not None:
        ra, rb = reference[obs[A[s]]], reference[obs[B[s]]]
        both = (ra >= 0) & (rb >= 0)
        row["reference_pairs"] = int(both.sum())
        row["reference_people"] = int(len(np.unique(ra[both])))
        row["different_people"] = int((ra[both] != rb[both]).sum())
        row["contamination"] = round(float((ra[both] != rb[both]).mean()), 5) if both.any() else None
    return row


def build_sample(state, seed: int = 0, holdout: float | None = None, generic=None, reference=None, log=print) -> dict:
    """The training sample from ``strict_pairs``: classes = windows of stable runs (joined where they share a
    detection: 3+ views), crops = their detections every REID_STEP_INSTANTS, negatives = classes measured apart at
    the same time or a human "different" between their tracklets; parts of REID_HOLDOUT_SHARE (by seed) held out."""
    sp = strict_pairs(state, generic=generic, reference=reference, log=log)
    rc = recipe()
    holdout = config.REID_HOLDOUT_SHARE if holdout is None else float(holdout)
    A, B, T, run = sp["A"], sp["B"], sp["t"], sp["run"]
    obs, cam, tl, part = sp["obs"], sp["cam"], sp["tl"], sp["part"]
    groups = sp["groups"]
    rng = np.random.default_rng(seed)
    # nodes = (run, window); union where pairs share a detection
    win = np.zeros(len(A), np.int64)
    if len(A):
        first = {}
        for r, tt in zip(run.tolist(), T.tolist()):
            first[r] = min(first.get(r, tt), tt)
        win = (T - np.array([first[r] for r in run.tolist()])) // int(config.REID_CLASS_WINDOW_INSTANTS)
    node = run * 100000 + win
    uniq, node_ix = np.unique(node, return_inverse=True)
    parent = np.arange(len(uniq))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for side in (A, B):
        o = np.argsort(side, kind="stable")
        s, nx = side[o], node_ix[o]
        for k in np.flatnonzero(s[1:] == s[:-1]):
            ra, rb = find(nx[k]), find(nx[k + 1])
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    comp = np.array([find(x) for x in range(len(uniq))], np.int64)
    cls_raw = comp[node_ix] if len(A) else np.zeros(0, np.int64)
    cls_ids, cls = np.unique(cls_raw, return_inverse=True)
    C = len(cls_ids)
    cls_part = np.full(C, -1, np.int64)
    cls_part[cls] = part[A]
    # held out: whole parts, drawn at random among those with classes until they hold >= holdout of the classes
    held_part = np.zeros(len(groups), bool)
    present, per_part = np.unique(cls_part, return_counts=True) if C else (np.zeros(0, np.int64), np.zeros(0, np.int64))
    target, got = holdout * C, 0
    for k in rng.permutation(len(present)).tolist():
        if got >= target or len(present) < 2:
            break
        held_part[present[k]] = True
        got += int(per_part[k])
    cls_held = held_part[cls_part] if C else np.zeros(0, bool)
    # per-class views, tracklets, root track
    views = np.zeros(C, np.int64)
    for c in range(C):
        m = cls == c
        views[c] = len(np.unique(np.r_[cam[A[m]], cam[B[m]]]))
    # crops: the pairs' detections every REID_STEP_INSTANTS, unique, of training classes
    grid = (T % int(config.REID_STEP_INSTANTS) == 0) & ~cls_held[cls] if C else np.zeros(0, bool)
    rows = np.r_[A[grid], B[grid]]
    lab = np.r_[cls[grid], cls[grid]]
    rows, first_ix = np.unique(rows, return_index=True)
    lab = lab[first_ix]
    if len(rows) > int(rc["max_crops"]):  # round-robin over the classes (every class keeps crops); 3+ views first
        shuffle = rng.permutation(len(rows))
        order = shuffle[np.argsort(lab[shuffle], kind="stable")]
        first = np.r_[True, lab[order][1:] != lab[order][:-1]]
        start = np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
        rank = np.empty(len(rows), np.int64)
        rank[order] = np.arange(len(order)) - start
        keep = np.lexsort((rng.random(len(rows)), -(views[lab] >= 3).astype(int), rank))[:int(rc["max_crops"])]
        keep = np.sort(keep)
        rows, lab = rows[keep], lab[keep]
    d = obs[rows]
    order = np.lexsort((d, state.det["frame"][d], state.det["cam"][d]))
    d, lab = d[order], lab[order]
    # negatives
    different = np.zeros((C, C), bool)
    apart_in = config.APART_M / 0.0254
    roots = {}
    for c in range(C):
        m = np.flatnonzero(cls == c)
        tt = T[m]
        ut, inv = np.unique(tt, return_inverse=True)
        acc = np.zeros((len(ut), 3))
        np.add.at(acc, inv, sp["root"][m])
        roots[c] = (ut, acc / np.bincount(inv)[:, None])
    span = np.array([[roots[c][0][0], roots[c][0][-1]] for c in range(C)]) if C else np.zeros((0, 2), np.int64)
    by_start = np.argsort(span[:, 0]) if C else np.zeros(0, np.int64)
    for x, i in enumerate(by_start.tolist()):
        for j in by_start[x + 1:].tolist():
            if span[j, 0] > span[i, 1]:
                break
            ti, ri = roots[i]
            tj, rj = roots[j]
            common, ia, ib = np.intersect1d(ti, tj, return_indices=True)
            if len(common) >= config.APART_MIN_INSTANTS and \
                    float(np.median(np.linalg.norm(ri[ia] - rj[ib], axis=1))) > apart_in:
                different[i, j] = different[j, i] = True
    measured_apart = int(different.sum() // 2)
    tls_of = [set() for _ in range(C)]
    for c, a, b in zip(cls.tolist(), tl[A].tolist(), tl[B].tolist()):
        tls_of[c].update((a, b))
    cls_of_tl: dict = {}
    for c, s in enumerate(tls_of):
        for x in s:
            cls_of_tl.setdefault(x, []).append(c)
    with state.lock:
        human_diff = [(e.ta, e.tb) for e in state._edges.values()
                      if e.active and e.kind == "different" and (e.source in HUMAN_SOURCES or e.source.startswith("human"))]
    for a, b in human_diff:
        for i in cls_of_tl.get(a, ()):
            for j in cls_of_tl.get(b, ()):
                if i != j:
                    different[i, j] = different[j, i] = True
    np.fill_diagonal(different, False)
    # part-level negatives for reid-eval
    part_diff = set()
    for i, j in zip(*np.nonzero(np.triu(different))):
        if cls_part[i] != cls_part[j]:
            part_diff.add((int(min(cls_part[i], cls_part[j])), int(max(cls_part[i], cls_part[j]))))
    counts = {"pairs_kept": int(len(A)), "classes": int(C), "classes_held_out": int(cls_held.sum()),
              "classes_3plus_views": int((views >= 3).sum()), "crops": int(len(d)),
              "classes_with_crops": int(len(np.unique(lab))),
              "classes_usable": int((np.bincount(lab, minlength=C) >= 2).sum()) if C else 0,
              "parts": int(len(np.unique(cls_part))) if C else 0, "class_pairs_measured_apart": measured_apart,
              "class_pairs_known_different": int(different.sum() // 2), "max_crops": int(rc["max_crops"])}
    h = hashlib.sha256()
    for a in (d, lab, different):
        h.update(np.ascontiguousarray(a).tobytes())
    sample = {"det": d, "cam": state.det["cam"][d].astype(np.int64), "frame": state.det["frame"][d].astype(np.int64),
              "t": state.det["t"][d].astype(np.int64), "label": lab, "different": different,
              "holdout": held_part, "classes": groups, "part_different": sorted(part_diff),
              "class_part": cls_part, "counts": counts, "cascade": sp["cascade"],
              "veto": {k: v for k, v in sp["veto"].items() if not isinstance(v, np.ndarray)},
              "fingerprint": h.hexdigest()[:20], "seed": seed, "_pairs": sp}
    log(f"reid sample {state.ws.dataset}: {json.dumps(counts)}")
    return sample


def check_sample(sample: dict) -> None:
    """An empty or tiny sample is a failure, naming the stage of the cascade that removed (nearly) everything."""
    c = sample["counts"]
    if c["classes_usable"] >= config.REID_MIN_CLASSES and c["crops"] >= config.REID_MIN_CROPS:
        return
    rows = [r for r in sample["cascade"] if "pairs" in r and r.get("pairs") is not None]
    worst = None
    for r in rows:
        if r["pairs"] == 0:
            worst = r
            break
    if worst is None and rows:
        worst = max(rows, key=lambda r: r["removed"] / max(r["pairs_before"], 1))
    where = (f"stage '{worst['stage']}' left {worst['pairs']} of {worst['pairs_before']} pairs" if worst else
             "no stage ran")
    raise RuntimeError(f"reid.sample_too_small: {c['classes_usable']} usable classes, {c['crops']} crops (at least "
                       f"{config.REID_MIN_CLASSES} and {config.REID_MIN_CROPS}); {where}; parts {c['parts']}; "
                       f"cascade {[(r['stage'], r.get('pairs')) for r in sample['cascade']]}")


def save_sample(path: Path, s: dict) -> None:
    tmp = path.with_name("sample.tmp.npz")
    np.savez(tmp, det=s["det"], cam=s["cam"], frame=s["frame"], t=s["t"], label=s["label"], different=s["different"],
             holdout=s["holdout"], class_part=s["class_part"],
             meta=json.dumps({"classes": s["classes"], "counts": s["counts"], "cascade": s["cascade"],
                              "veto": s["veto"], "part_different": s["part_different"],
                              "fingerprint": s["fingerprint"], "seed": s["seed"],
                              "det_table": s.get("det_table")}, default=str))
    os.replace(tmp, path)


def load_sample(path: Path) -> dict | None:
    if not Path(path).is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        s = {k: z[k] for k in z.files if k != "meta"}
        s.update(json.loads(str(z["meta"])))
    return s


# --------------------------------------------------------------------------- crops (CPU, kept)
class CropCache:
    """Cut crops by key: ``<dir>/<chunk>/{det,key,images,others,valid}.npy`` + ``done.json`` (a chunk without it is
    not trusted and is cut again). The cache lives in the data root's media store (``crop_cache``): ``det`` and
    ``key`` both hold the detections' media keys (``media.gdk``), so every recording on the same detections finds
    the same crops. A chunk is written whole under a temp name and renamed into place only if absent
    (``media.put_dir``); its name is a digest of its rows, so two writers of the same rows make one chunk."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)

    def chunks(self) -> list[Path]:
        return sorted(p for p in self.dir.glob("c*") if (p / "done.json").is_file()) if self.dir.is_dir() else []

    def index(self) -> dict:
        """{det: (chunk dir, row, key)} of every trusted crop (the newest chunk wins)."""
        out = {}
        for c in self.chunks():
            dets, keys = np.load(c / "det.npy"), np.load(c / "key.npy")
            for r, (d, k) in enumerate(zip(dets.tolist(), keys.tolist())):
                out[int(d)] = (c, r, int(k))
        return out

    def add(self, dets, keys, images, others, valid) -> Path:
        from . import media

        dets, keys = np.asarray(dets, np.int64), np.asarray(keys, np.int64)
        c = self.dir / ("c" + hashlib.sha256(dets.tobytes() + keys.tobytes()).hexdigest()[:16])

        def fill(tmp: Path) -> None:
            for name, value in (("det", dets), ("key", keys), ("images", images), ("others", others),
                                ("valid", np.asarray(valid, bool))):
                np.save(tmp / f"{name}.npy", value)
            _write_json(tmp / "done.json", {"crops": int(len(dets))})

        media.put_dir(c, fill)  # False: the chunk was already there (the same rows give the same crops)
        return c

    def gather(self, dets, keys) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(images, others, valid, held) for these dets; held False where the cache has no crop with that key."""
        idx = self.index()
        n = len(dets)
        images = np.zeros((n, INPUT_HW[0], INPUT_HW[1], 3), np.uint8)
        others = np.zeros((n, INPUT_HW[0], INPUT_HW[1]), np.uint8)
        valid, held = np.zeros(n, bool), np.zeros(n, bool)
        maps: dict = {}
        for i, (d, k) in enumerate(zip(np.asarray(dets).tolist(), np.asarray(keys).tolist())):
            hit = idx.get(int(d))
            if hit is None or hit[2] != int(k):
                continue
            c, r, _ = hit
            if c not in maps:
                maps[c] = (np.load(c / "images.npy", mmap_mode="r"), np.load(c / "others.npy", mmap_mode="r"),
                           np.load(c / "valid.npy"))
            im, ot, va = maps[c]
            images[i], others[i], valid[i], held[i] = im[r], ot[r], va[r], True
        return images, others, valid, held

    def size_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.dir.rglob("*.npy")) if self.dir.is_dir() else 0


def crop_cache(ws, keys=None) -> CropCache:
    """The shared crop cache of this recording's media as its table is now:
    ``_media/reid_crops/<store id>/<crops id>/``, crops id = the cut recipe and the other people of every frame
    (``media.Keys.context``: a crop blanks them)."""
    from . import media

    mk = keys or media.Keys(ws)
    return CropCache(media.root(ws) / "reid_crops" / mk.base / media.digest([media.cut_recipe(), mk.context(),
                                                                             mk.videos()]))


def prepare_crops(ws, sample: dict, processes: int | None = None, log=print, keys=None) -> dict:
    """Cut the sample's crops that the shared cache does not hold (CPU: ``embed._cutter`` processes, frames in
    (camera, frame) order, chunks of REID_CROP_CHUNK). Returns counts."""
    import multiprocessing
    import queue
    from multiprocessing import shared_memory

    from . import embed, media
    from .detstore import content_key

    mk = keys or media.Keys(ws)
    cache = crop_cache(ws, mk)
    cols = mk.cols
    gdks = mk.gdk(sample["det"]) if len(sample["det"]) else np.zeros(0, np.int64)
    keys = content_key(cols, sample["det"]) if len(sample["det"]) else np.zeros(0, np.int64)
    idx = cache.index()
    need = np.array([int(g) not in idx for g in gdks.tolist()], bool) if len(gdks) else np.zeros(0, bool)
    todo = np.flatnonzero(need)
    started = time.perf_counter()
    out = {"crops": int(len(sample["det"])), "held": int(len(todo) == 0 and len(keys)) and int(len(keys)), "cut": 0}
    out["held"] = int(len(keys) - len(todo))
    if not len(todo):
        out["cache_gb"] = round(cache.size_bytes() / 1e9, 2)
        return out
    det = sample["det"][todo]
    p = {"det": det, "key": keys[todo], "gdk": gdks[todo], "cam": cols["cam"][det].astype(np.int64),
         "frame": cols["frame"][det].astype(np.int64), "cameras": cols["cameras"], "n_det": len(cols["cam"])}
    ctx = reid_dir(ws) / "_context"
    local = embed.prepare_context(ws, p, ctx, log)
    dataset = embed._dataset(ws)
    # chunks: consecutive rows of one camera, at most REID_CROP_CHUNK
    chunks = []
    for c in np.unique(p["cam"]).tolist():
        lo, hi = np.searchsorted(p["cam"], [c, c + 1])
        for r0 in range(int(lo), int(hi), int(config.REID_CROP_CHUNK)):
            chunks.append((len(chunks), r0, min(r0 + int(config.REID_CROP_CHUNK), int(hi))))
    processes = max(1, min(int(processes or config.EMBED_PROCESSES), len(chunks) * 8))
    spawn = multiprocessing.get_context("spawn")
    blocks = [shared_memory.SharedMemory(create=True, size=embed.BLOCK_BYTES) for _ in range(processes + 4)]
    views = [embed._views(b.buf) for b in blocks]
    tasks, results, free = spawn.Queue(), spawn.Queue(), spawn.Queue()
    for i in range(len(blocks)):
        free.put(i)
    state = {}
    for k, r0, r1 in chunks:
        t = embed.make_tasks(p, local, dataset, k, r0, r1)
        state[k] = {"r0": r0, "r1": r1, "tasks": len(t), "images": np.zeros((r1 - r0, *INPUT_HW, 3), np.uint8),
                    "others": np.zeros((r1 - r0, *INPUT_HW), np.uint8), "valid": np.zeros(r1 - r0, bool)}
        for task in t:
            tasks.put(task)
    for _ in range(processes):
        tasks.put(None)
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    before = {n: os.environ.get(n) for n in names}
    os.environ.update({n: "1" for n in names})
    workers = [spawn.Process(target=embed._cutter, daemon=True, args=(
        tasks, results, free, [b.name for b in blocks], embed.index_dirs(ws, ctx), str(ctx))) for _ in range(processes)]
    try:
        for w in workers:
            w.start()
    finally:
        for n, v in before.items():
            if v is None:
                os.environ.pop(n, None)
            else:
                os.environ[n] = v

    def finish(k):
        s = state.pop(k)
        sel = slice(s["r0"], s["r1"])
        cache.add(p["gdk"][sel], p["gdk"][sel], s["images"], s["others"], s["valid"])
        out["cut"] += s["r1"] - s["r0"]
        log(f"reid crops: chunk {k + 1}/{len(chunks)} written ({out['cut']} of {len(todo)} crops, "
            f"{time.perf_counter() - started:.0f} s)")

    failed = True
    try:
        for k in [k for k in state if state[k]["tasks"] == 0]:
            finish(k)
        last = time.perf_counter()
        while state:
            try:
                msg = results.get(timeout=5)
            except queue.Empty:
                if not any(w.is_alive() for w in workers):
                    raise RuntimeError("reid.cutters_died") from None
                if time.perf_counter() - last > 60 * config.EMBED_STALL_MINUTES:
                    raise RuntimeError(f"reid.stalled: no crops for {config.EMBED_STALL_MINUTES:g} min") from None
                continue
            last = time.perf_counter()
            if msg[0] == "error":
                raise RuntimeError(f"reid.cutting_failed: {msg[1]}")
            if msg[0] == "task":  # crops of undecodable frames stay invalid (no crop, never trained on)
                state[msg[1]]["tasks"] -= 1
                if msg[4]:
                    out["undecodable"] = out.get("undecodable", 0) + len(msg[4])
            else:
                _, k, index, slots, ok_rec, _ok_gen, _small = msg
                if index is not None:
                    s = state[k]
                    rows = np.asarray(slots, np.int64) - s["r0"]
                    rec, mask, _ = views[index]
                    s["images"][rows] = rec[:len(rows)]
                    s["others"][rows] = mask[:len(rows)]
                    s["valid"][rows] = ok_rec
                    free.put(index)
            for k in [k for k in state if state[k]["tasks"] == 0]:
                finish(k)
        failed = False
    finally:  # as embed.run: no waiting on workers or queue feeder threads after an error
        for w in workers:
            if w.is_alive() and not failed:
                w.join(timeout=10)
            if w.is_alive():
                w.terminate()
        for w in workers:
            w.join(timeout=5)
        for q in (tasks, results, free):
            q.cancel_join_thread()
            q.close()
        del views
        for b in blocks:
            try:
                b.close()
                b.unlink()
            except (OSError, BufferError):
                pass
    import shutil
    shutil.rmtree(ctx, ignore_errors=True)
    out["seconds"] = round(time.perf_counter() - started, 1)
    out["cache_gb"] = round(cache.size_bytes() / 1e9, 2)
    return out


# --------------------------------------------------------------------------- training (GPU; resumable)
def base_identity() -> dict:
    from data_engine.appearance import MODEL_NAME

    from .embed import model_paths, sha256_file

    weights = Path(model_paths_base()["weights"])
    return {"base": MODEL_NAME, "base_weights_sha256": sha256_file(weights)}


def model_paths_base() -> dict:
    from data_engine.config import load_site

    site = load_site()
    return {"repo": Path(site.repo("fast_reid")), "weights": Path(site.model("reid_fastreid"))}


def load_base(device: str):
    from data_engine.appearance import build_model

    p = model_paths_base()
    return build_model(p["repo"], p["weights"], device=device)


def _ckpts(run_dir: Path) -> list[Path]:
    return sorted(run_dir.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[1]), reverse=True)


def _load_ckpt(run_dir: Path, fingerprint: str, log) -> dict | None:
    """The newest checkpoint that loads and belongs to this run (a torn or foreign file is skipped)."""
    import torch

    for p in _ckpts(run_dir):
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as exc:  # noqa: BLE001 - a damaged file is not trusted
            log(f"reid: checkpoint {p.name} not usable ({type(exc).__name__}); trying an older one")
            continue
        if isinstance(ck, dict) and ck.get("fingerprint") == fingerprint and "step" in ck:
            return ck
    return None


def _save_ckpt(run_dir: Path, ck: dict) -> None:
    import torch

    run_dir.mkdir(parents=True, exist_ok=True)
    final = run_dir / f"ckpt_{ck['step']:06d}.pt"
    tmp = run_dir / f"ckpt_{ck['step']:06d}.tmp"
    torch.save(ck, tmp)
    os.replace(tmp, final)
    for old in _ckpts(run_dir)[2:]:  # keep the two newest
        old.unlink(missing_ok=True)


def train(ws, sample: dict, images: np.ndarray, others: np.ndarray, *, epochs: int | None = None, limit: int | None = None,
          device: str = "cuda", max_gpu_gb: float | None = None, seed: int = 0, net=None, base: dict | None = None,
          log: Callable[[str], None] = print, stop_after_epochs: int | None = None) -> dict:
    """``data_engine.reid_finetune.train.finetune``'s loop, epoch by epoch with checkpoints (see the module
    docstring). ``limit``: a trial of that many steps (nothing written but ``trial.json``). ``net``/``base``: a model
    and its identity in place of the base fast-reid (tests). ``stop_after_epochs``: return after that many epochs of
    this call (tests: a kill). Returns what happened."""
    import torch

    from data_engine.reid_finetune.train import TRAINED

    rc = recipe()
    cuda = device.startswith("cuda")
    if cuda and not os.environ.get("GPUQ_JOB_ID"):
        raise RuntimeError("reid.not_in_queue: training runs on the GPU and starts only under 'gpuq run'")
    if cuda:
        gb = float(max_gpu_gb or config.REID_MAX_GPU_GB)
        index = torch.device(device).index
        index = torch.cuda.current_device() if index is None else index
        total = torch.cuda.get_device_properties(index).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, gb * 1e9 / total), index)
        torch.backends.cudnn.benchmark = False
    epoch_steps = int(config.REID_EPOCH_STEPS)
    epochs = int(epochs or -(-int(rc["steps"]) // epoch_steps))
    steps = epochs * epoch_steps
    trial = limit is not None
    batch, per_linked_track = int(rc["batch"]), int(rc["crops_per_identity"])
    lr, temperature, near = float(rc["lr"]), float(rc["temperature"]), int(rc["near_frames"])
    blank_share = float(rc["blank_share"])
    height, width = INPUT_HW
    label, t = sample["label_train"], sample["t_train"]
    different = np.asarray(sample["different"], bool)
    classes = int(different.shape[0])
    by_label = [np.flatnonzero(label == k) for k in range(classes)]
    usable = np.array([len(m) >= 2 for m in by_label]) if classes else np.zeros(0, bool)
    if usable.sum() < max(2, config.REID_MIN_CLASSES) or len(label) < config.REID_MIN_CROPS:
        raise ValueError(f"reid.sample_too_small: {int(usable.sum())} usable classes, {len(label)} crops (at least "
                         f"{config.REID_MIN_CLASSES} and {config.REID_MIN_CROPS}): not trained")
    span = np.array([[t[m].min(), t[m].max()] if len(m) else [0, -1] for m in by_label])
    base = base or base_identity()
    fingerprint = hashlib.sha256(json.dumps({"sample": sample["fingerprint"], "crops": int(len(label)),
                                             "base": base["base_weights_sha256"], "recipe": rc, "steps": steps,
                                             "seed": seed}, sort_keys=True, default=str).encode()).hexdigest()[:20]
    run_dir = reid_dir(ws) / "train" / fingerprint
    model = net if net is not None else load_base("cpu")
    model = model.to(device)
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith(TRAINED)
    model.eval()  # the batch-norm statistics stay those of the pretrained model
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=5e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=cuda)
    mean = torch.tensor([123.675, 116.28, 103.53], device=device).view(1, 3, 1, 1)
    different_t = torch.from_numpy(different).to(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    curve, start = [], 0
    ck = None if trial else _load_ckpt(run_dir, fingerprint, log)
    if ck is not None:
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        schedule.load_state_dict(ck["schedule"])
        scaler.load_state_dict(ck["scaler"])
        rng.bit_generator.state = ck["np_rng"]
        torch.set_rng_state(ck["torch_rng"])
        if cuda and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        curve, start = list(ck["curve"]), int(ck["step"])
        log(f"reid: resuming at step {start} of {steps} ({run_dir.name})")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    last_ck = time.perf_counter()
    warm_peak, t_warm = None, None
    end = min(steps, start + int(limit)) if trial else steps
    epochs_done_here = 0

    def checkpoint(step):
        _save_ckpt(run_dir, {"step": step, "fingerprint": fingerprint, "model": model.state_dict(),
                             "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                             "scaler": scaler.state_dict(), "np_rng": rng.bit_generator.state,
                             "torch_rng": torch.get_rng_state(),
                             "cuda_rng": torch.cuda.get_rng_state_all() if cuda else None, "curve": curve})

    for step in range(start, end):
        # ---- one step of finetune(), unchanged
        anchor = int(rng.choice(np.flatnonzero(usable)))
        alive = np.flatnonzero(usable & (span[:, 0] <= span[anchor, 1] + near) & (span[:, 1] >= span[anchor, 0] - near))
        chosen = rng.choice(alive, min(len(alive), batch // per_linked_track), replace=False)
        if anchor not in chosen:
            chosen[0] = anchor
        index = np.concatenate([rng.choice(by_label[k], per_linked_track, replace=len(by_label[k]) < per_linked_track)
                                for k in chosen])
        index.sort()
        x = torch.from_numpy(images[index]).to(device).flip(3).permute(0, 3, 1, 2).float()  # BGR -> RGB, NCHW
        m = torch.from_numpy(others[index]).to(device)[:, None].float() / 255.0
        blank = (torch.rand(len(index), 1, 1, 1, device=device) < blank_share).float() * m
        x = x * (1 - blank) + mean * blank
        mirrored = torch.rand(len(index), device=device) < 0.5
        x = torch.where(mirrored[:, None, None, None], x.flip(3), x)
        for i in range(len(index)):  # random erasing: a rectangle of 5-40% of the crop
            if rng.random() < 0.5:
                eh, ew = int(height * rng.uniform(0.15, 0.5)), int(width * rng.uniform(0.3, 0.8))
                ey, ex = int(rng.integers(0, height - eh)), int(rng.integers(0, width - ew))
                x[i, :, ey:ey + eh, ex:ex + ew] = mean[0]
        y = torch.from_numpy(label[index]).to(device)
        with torch.autocast("cuda" if cuda else "cpu", enabled=cuda):
            z = model(x).float()
        z = torch.nn.functional.normalize(z, dim=1)
        sim = z @ z.T / temperature
        positive = (y[:, None] == y[None, :]) & ~torch.eye(len(y), dtype=torch.bool, device=device)
        negative = different_t[y][:, y]
        against = torch.logsumexp(torch.where(negative, sim, torch.full_like(sim, -1e9)), dim=1, keepdim=True)
        loss = ((torch.logaddexp(sim, against) - sim) * positive).sum() / positive.sum().clamp(min=1)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        curve.append(float(loss.detach()))
        # ---- bookkeeping
        if warm_peak is None:
            warm_peak = torch.cuda.max_memory_allocated() / 1e9 if cuda else 0.0
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            t_warm = time.perf_counter()
        done = step + 1
        if step % 250 == 0 or done == end:
            log(f"reid fine-tune: step {done} of {steps}, loss {np.mean(curve[-100:]):.3f} "
                f"({time.perf_counter() - started:.0f} s, GPU peak "
                f"{(torch.cuda.max_memory_allocated() / 1e9) if cuda else 0.0:.2f} GB)")
        if not trial and (done % epoch_steps == 0 or done == steps
                          or time.perf_counter() - last_ck > 60 * config.REID_CHECKPOINT_MINUTES):
            checkpoint(done)
            last_ck = time.perf_counter()
            if done % epoch_steps == 0:
                epochs_done_here += 1
                log(f"reid: epoch {done // epoch_steps} of {epochs} done, checkpoint written")
                if stop_after_epochs is not None and epochs_done_here >= stop_after_epochs and done < steps:
                    return {"stopped_at": done, "steps": steps, "run": run_dir.name}
    seconds = time.perf_counter() - started
    steady = time.perf_counter() - (t_warm or started)
    n_steady = max(end - start - 1, 1)
    result = {"steps": steps, "epochs": epochs, "seed": seed, "fingerprint": fingerprint, "start_step": start,
              "steps_run": end - start, "seconds": round(seconds, 1),
              "samples_per_second": round(n_steady * batch / max(steady, 1e-9), 1),
              "gpu_peak_first_step_gb": round(warm_peak or 0.0, 3),
              "gpu_peak_steady_gb": round(torch.cuda.max_memory_allocated() / 1e9 if cuda else 0.0, 3),
              "gpu_cap_gb": float(max_gpu_gb or config.REID_MAX_GPU_GB), "cudnn_benchmark": False,
              "loss_first_100": float(np.mean(curve[:100])) if curve else None,
              "loss_last_100": float(np.mean(curve[-100:])) if curve else None,
              "identities_trained": int(usable.sum()), "crops": int(len(label)),
              "loss_curve": [round(float(np.mean(curve[i:i + 100])), 4) for i in range(0, len(curve), 100)]}
    if trial:
        per_step = steady / n_steady
        result["extrapolated_minutes"] = round((seconds - steady + steps * per_step) / 60.0, 1)
        log(f"reid trial: {end - start} steps in {seconds:.1f} s; {result['samples_per_second']:.0f} samples/s; GPU peak "
            f"{result['gpu_peak_first_step_gb']:.2f} GB first step, {result['gpu_peak_steady_gb']:.2f} GB steady (cap "
            f"{result['gpu_cap_gb']:g}); {steps} steps: about {result['extrapolated_minutes']} min")
        reid_dir(ws).mkdir(parents=True, exist_ok=True)
        _write_json(reid_dir(ws) / "trial.json", {**result, "dataset": ws.dataset, "limit": int(limit),
                                                   "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        return result
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    result["model"] = save_model(ws, model, {**base, "sample": sample["counts"], "sample_fingerprint": sample["fingerprint"],
                                             "run": fingerprint, "recipe": rc, **{k: result[k] for k in (
                                                 "steps", "epochs", "seed", "loss_first_100", "loss_last_100",
                                                 "identities_trained", "crops", "loss_curve")},
                                             "det_table": sample.get("det_table")})
    return result


def save_model(ws, model, manifest: dict) -> str:
    """``cache/reid/model.pt`` (temp name + rename) and ``model.json`` (atomic, after it). Returns the sha256."""
    import torch

    from data_engine.reid_finetune.train import NAME

    d = reid_dir(ws)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "model.tmp.pt"
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, tmp)
    sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
    os.replace(tmp, d / "model.pt")
    _write_json(d / "model.json", {"name": NAME, "weights_sha256": sha, **manifest,
                                   "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    return sha


# --------------------------------------------------------------------------- a reference (golden), for measuring only
def reference_people(state, store_root: Path, dataset: str, tag: str = "cvat_identity") -> np.ndarray:
    """Reference person per det (-1: none) from a data_management label-set pair, matched as the old engine's
    ``evaluation.load_reference`` matches (box IoU on the same native frame) - read-only, used to MEASURE the sample's
    contamination; nothing from it enters the sample."""
    from types import SimpleNamespace

    from data_engine.evaluation import load_reference
    from data_engine.store import load_camera

    from . import embed
    from .detstore import stores

    cols = embed.read_table(state.ws)[0]
    dataset_obj = embed._dataset(state.ws)
    store0 = Path(stores(state.ws)[0])
    cams, loaded = [], []
    for c, name in enumerate(state.cameras):
        det = load_camera(store0, name, dataset_obj.cameras[name].frame_count)
        loaded.append(det)
        cams.append(SimpleNamespace(camera=name, index=c, kept=np.ones(int(det.start[-1]), bool), detections=det))
    ref = load_reference(SimpleNamespace(cameras=cams), store_root, dataset, tag)
    out = np.full(len(cols["cam"]), -1, np.int64)
    for c, det in enumerate(loaded):
        m = np.flatnonzero((cols["cam"] == c) & (cols["gen"] == 0) & (cols["store"] == 0))
        rows = det.start[cols["frame"][m]] + cols["idx"][m]
        out[m] = ref.person[c][rows]
    return out


# --------------------------------------------------------------------------- the generic vectors (the veto's source)
def generic_source(ws, cols, out: Path | None = None):
    """``dets -> (n, 2048)`` unit generic vectors from the dense pass (NaN rows where a det has none), or None when
    the generic pass is not complete (then the veto is not applied)."""
    from . import embed

    found = embed.load_dense(ws, cols, out=out, reduced=False).get("generic")
    if found is None:
        return None
    det, vec = found
    order = np.argsort(det, kind="stable")
    ds = det[order]

    def get(dets):
        dets = np.asarray(dets, np.int64)
        pos = np.clip(np.searchsorted(ds, dets), 0, max(len(ds) - 1, 0))
        hit = (ds[pos] == dets) if len(ds) else np.zeros(len(dets), bool)
        outv = np.full((len(dets), vec.shape[1]), np.nan, np.float32)
        if hit.any():
            rows = order[pos[hit]]
            srt = np.argsort(rows)
            got = np.asarray(vec[rows[srt]], np.float32)
            tmp = np.empty_like(got)
            tmp[srt] = got
            outv[hit] = tmp
        return outv

    return get


# --------------------------------------------------------------------------- the media store (shared, write once)
def model_file(ws) -> Path | None:
    """The recording's fine-tuned weights: the media store's entry its ``model.json`` references (``media``), else
    its own ``cache/reid/model.pt`` (recordings trained before the store), else None (the old workspace's model is
    then ``embed.model_paths``' business)."""
    from . import media

    d = reid_dir(ws)
    info = media.read_json(d / "model.json") or {}
    if info.get("media"):
        path = media.resolve(ws, info["media"]) / "model.pt"
        if not path.is_file():
            raise FileNotFoundError(f"media.entry_missing: {ws.dataset} references the re-id model {info['media']} "
                                    f"but {path} is not there; delete cache/reid/model.json and run reid-finetune "
                                    f"again to make it")
        return path
    own = d / "model.pt"
    return own if own.is_file() else None


def media_identity(ws, sample: dict, keys=None, *, epochs=None, seed: int = 0, base: dict | None = None) -> dict:
    """The keys of this recording's sample, crops and model in the media store, from its table as it is now:
    sample id = what the training reads of the sample, in media keys (each crop's gdk, class and sync instant, and
    the classes known to be different people); crops id = ``crop_cache``; train id = everything the training reads
    (sample id, crops id, base weights, recipe, steps, seed). The held-out split of the parts is not in the key:
    held-out classes are already absent from the crops, and the split is only read by ``reid-eval`` from the
    recording's own ``sample.npz`` (measured: a recording after ``decide`` has more parts and so a longer split
    array, with the same crops, classes and negatives - the same training)."""
    from . import media

    mk = keys or media.Keys(ws)
    det = np.asarray(sample["det"], np.int64)
    h = hashlib.sha256()
    h.update(mk.rows(det).encode())
    for a in (np.asarray(sample["label"], np.int64), np.asarray(sample["different"], bool),
              np.asarray(sample["t"], np.int64)):
        h.update(np.ascontiguousarray(a).tobytes())
    sample_id = h.hexdigest()[:20]
    cache = crop_cache(ws, mk)
    rc = recipe()
    steps = int(epochs or -(-int(rc["steps"]) // int(config.REID_EPOCH_STEPS))) * int(config.REID_EPOCH_STEPS)
    base = base or base_identity()
    train_id = media.digest({"sample": sample_id, "crops": cache.dir.name, "base": base["base_weights_sha256"],
                             "recipe": rc, "steps": steps, "seed": int(seed), "media": media.VERSION})
    root = media.root(ws)
    return {"sample_id": sample_id, "train_id": train_id, "base": base,
            "sample": f"reid_samples/{sample_id}.npz", "crops": media.rel(ws, cache.dir),
            "model": f"reid_models/{train_id}", "entry": root / "reid_models" / train_id}


def publish_sample(ws, sample: dict, ident: dict, keys) -> None:
    """The training's part of the sample in media keys, once per sample id (what a model in the store was trained
    on, readable by any recording on the same detections). The recording keeps ``cache/reid/sample.npz`` in its own
    det ids, with its own held-out split for ``reid-eval``."""
    from . import media

    def write(tmp: Path) -> None:
        with open(tmp, "wb") as f:
            np.savez(f, gdk=keys.gdk(sample["det"]), label=sample["label"], different=sample["different"],
                     t=sample["t"],
                     meta=json.dumps({"counts": sample["counts"], "seed": sample.get("seed"),
                                      "stores": keys.stores, "first_made_by": ws.dataset}, default=str))

    media.put_file(media.root(ws) / ident["sample"], write)


def use_model(ws, ident: dict, reused: bool, log=print) -> dict:
    """Make this recording reference the store's model ``ident['entry']``: its ``model.json`` becomes the entry's
    plus ``media`` (the reference), ``media_inputs`` and, when the model was not trained for this recording,
    ``reused_from``. Its own ``model.pt`` and checkpoints, if any, are removed: they are replaced by the reference
    (checkpoints only serve a resume)."""
    import shutil

    from . import media

    entry = Path(ident["entry"])
    info = media.read_json(entry / "model.json") or {}
    made = media.read_json(entry / "done.json") or {}
    value = {**info, "media": ident["model"], "media_inputs": {"sample": ident["sample"], "crops": ident["crops"]},
             "referenced_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if reused:
        value["reused_from"] = {"model": ident["model"], "made_by": made.get("made_by"), "made_at": made.get("at")}
    d = reid_dir(ws)
    d.mkdir(parents=True, exist_ok=True)
    _write_json(d / "model.json", value)
    try:
        (d / "model.pt").unlink(missing_ok=True)
    except OSError as exc:
        log(f"reid: the recording's old model.pt could not be removed ({exc}); it is no longer read")
    shutil.rmtree(d / "train", ignore_errors=True)
    return value


def publish_model(ws, ident: dict, log=print) -> dict:
    """After training: move the recording's ``model.pt`` into the store under its train id (only if absent; another
    recording that trained the same inputs first wins and ours is dropped), then reference it."""
    from . import media

    d = reid_dir(ws)
    info = media.read_json(d / "model.json") or {}

    def fill(tmp: Path) -> None:
        media.write_json_file(tmp / "model.json", {**info, "train_id": ident["train_id"],
                                                   "inputs": {"sample": ident["sample"], "crops": ident["crops"]}})
        media.write_json_file(tmp / "done.json", {"made_by": ws.dataset, "at": media.stamp(),
                                                  "job": os.environ.get("GPUQ_JOB_ID")})
        media.move_in(d / "model.pt", tmp / "model.pt")  # last: nothing after it can fail and lose the weights

    def rescue(tmp: Path) -> None:  # the rename failed: the weights go back, the model stays the recording's own
        if (tmp / "model.pt").is_file() and not (d / "model.pt").exists():
            os.replace(tmp / "model.pt", d / "model.pt")

    created = media.put_dir(Path(ident["entry"]), fill, rescue=rescue)
    log(f"reid: model {'stored as' if created else 'already in the store as'} {ident['model']}")
    return use_model(ws, ident, reused=not created, log=log)


# --------------------------------------------------------------------------- the command
def run(ws, state, *, epochs=None, limit=None, prepare_only=False, device="cuda", max_gpu_gb=None, processes=None,
        seed: int = 0, log=print, net=None, base: dict | None = None) -> dict:
    """``python -m de2 reid-finetune``: the sample (kept as ``cache/reid/sample.npz`` and reused by reruns), then -
    unless the data root's media store already holds the model trained from exactly these inputs, which is then
    referenced and nothing is cut or trained (``reused_from`` in the result) - the crops (cut once per media, kept
    in the store) and the training; the trained model goes into the store and the checkpoints are deleted. The
    sample is rebuilt only when it does not exist (a resume trains on the same sample); delete ``sample.npz`` to
    retrain on today's state. ``net``/``base``: a model and its identity in place of the base fast-reid (tests)."""
    from . import media

    d = reid_dir(ws)
    d.mkdir(parents=True, exist_ok=True)
    sample = load_sample(d / "sample.npz")
    if sample is not None:
        try:
            check_sample(sample)
        except RuntimeError as exc:  # e.g. an empty sample saved before this check existed
            log(f"reid: the saved sample is not usable ({exc}); building it again")
            sample = None
    if sample is None:
        sample = build_sample(state, seed=seed, generic=generic_source(ws, state.det), log=log)
        check_sample(sample)  # a failure is not saved: a rerun builds it again
        sample["det_table"] = {"n_det": int(state.n_det), "state_version": int(state.version())}
        save_sample(d / "sample.npz", sample)
    trial = limit is not None
    keys = media.Keys(ws)
    ident = media_identity(ws, sample, keys, epochs=epochs, seed=seed, base=base)
    shared = {k: ident[k] for k in ("sample", "crops", "model")}
    if not trial:
        publish_sample(ws, sample, ident, keys)
        if (Path(ident["entry"]) / "done.json").is_file():
            held = media.read_json(d / "model.json") or {}  # ours already (a rerun), or another recording's work
            mine = held.get("media") == ident["model"] and not held.get("reused_from")
            info = use_model(ws, ident, reused=not mine, log=log)
            log(f"reid: the media store holds the model of this sample ({ident['model']}); nothing cut or trained")
            return {"sample": sample["counts"], "media": shared, "from_store": True,
                    "reused_from": info.get("reused_from"), "model": info.get("weights_sha256")}
    crops = prepare_crops(ws, sample, processes=processes, log=log, keys=keys)
    log(f"reid crops: {json.dumps(crops)}")
    if prepare_only:
        return {"sample": sample["counts"], "crops": crops, "media": shared}
    gdks = keys.gdk(sample["det"])
    images, others, valid, held = crop_cache(ws, keys).gather(gdks, gdks)
    ok = valid & held
    if (~held).any():
        raise RuntimeError(f"reid.crops_missing: {int((~held).sum())} crops are not in the cache; run with --prepare")
    sample = {**sample, "label_train": sample["label"][ok], "t_train": sample["t"][ok]}
    result = train(ws, sample, images[ok], others[ok], epochs=epochs, limit=limit, device=device, max_gpu_gb=max_gpu_gb,
                   seed=seed, log=log, net=net, base=base)
    if not trial and "model" in result:
        publish_model(ws, ident, log=log)
    return {"sample": sample["counts"], "crops": crops, "train": result, "media": shared}


# --------------------------------------------------------------------------- evaluation (CPU, after the GPU jobs)
def evaluate(ws, state, pairs_per_bin: int | None = None, seed: int = 0, log=print) -> dict:
    """AUC of same-vs-different over the held-out parts, per time gap, for the dense vectors of both models (de2.embed's
    output: which recording model made them is reported); and fit-links' metrics where human pairs exist.

    same: two detections of one held-out part; different: a detection of a held-out part and one of a part known to be
    another person (seen apart, or a human "different"). Gaps: config.REID_EVAL_GAPS_S."""
    from data_engine.reid import roc_auc

    from . import embed, propose

    sample = load_sample(reid_dir(ws) / "sample.npz")
    if sample is None:
        raise RuntimeError("reid.no_sample: run reid-finetune first")
    pairs_per_bin = int(pairs_per_bin or config.REID_EVAL_PAIRS)
    dense = embed.load_dense(ws, state.det, reduced=False)
    manifest = embed.read_manifest(embed.default_out(ws)) or {}
    classes, held = sample["classes"], np.asarray(sample["holdout"], bool)
    diff = np.zeros((len(classes), len(classes)), bool)
    for i, j in sample["part_different"]:
        diff[i, j] = diff[j, i] = True
    tl_of = state.tracklet_of
    rng = np.random.default_rng(seed)
    out = {"held_out_parts": int(held.sum()), "models": {m: (manifest.get("models") or {}).get(m) for m in dense},
           "gaps_s": config.REID_EVAL_GAPS_S, "auc": {}}
    part_of_tl = {t: k for k, g in enumerate(classes) for t in g}
    for m, (det, vec) in dense.items():
        part = np.array([part_of_tl.get(int(tl_of[d]), -1) for d in det.tolist()], np.int64)
        t = state.det["t"][det].astype(np.int64)
        res = {}
        bins = list(config.REID_EVAL_GAPS_S) + [float("inf")]
        for b0, b1 in zip(bins[:-1], bins[1:]):
            same, other = [], []
            for k in np.flatnonzero(held).tolist():
                mine = np.flatnonzero(part == k)
                if len(mine) < 2:
                    continue
                theirs = np.flatnonzero(np.isin(part, np.flatnonzero(diff[k])))
                for _ in range(max(1, pairs_per_bin // max(int(held.sum()), 1))):
                    a = int(rng.choice(mine))
                    gap_ok = np.abs(t[mine] - t[a]) / config.SYNC_HZ
                    cand = mine[(gap_ok >= b0) & (gap_ok < b1)]
                    if len(cand):
                        same.append((a, int(rng.choice(cand))))
                    if len(theirs):
                        g2 = np.abs(t[theirs] - t[a]) / config.SYNC_HZ
                        cand = theirs[(g2 >= b0) & (g2 < b1)]
                        if len(cand):
                            other.append((a, int(rng.choice(cand))))

            def sims(pp):
                if not pp:
                    return np.zeros(0)
                a = np.asarray(vec[np.array([x for x, _ in pp])], np.float32)
                b = np.asarray(vec[np.array([y for _, y in pp])], np.float32)
                return np.sum(a * b, axis=1)

            s, o = sims(same), sims(other)
            res[f"{b0:g}-{b1:g}s"] = {"same": len(s), "different": len(o),
                                      "auc": round(float(roc_auc(s, o)), 4) if len(s) and len(o) else None}
        out["auc"][m] = res
    try:
        r = propose.fit_links([state], log=log)
        out["links"] = {k: r[k] for k in ("pairs", "heldout")}
    except RuntimeError as exc:
        out["links"] = str(exc)
    return out

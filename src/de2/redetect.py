"""Replacing detections with better ones without invalidating the detection state (docs/REDESIGN.md section 3).

The owner: "We should have a way to replace detections over time with better approximations (as we improve pose
detection for example) without invalidating the detection state."

``plan_replace(state, new_store_dir) -> ReplacePlan`` (reads only). ``new_store_dir`` is a detection store in the old
engine's shard format (``<camera>/<first frame>.npz`` with ``frames``, ``counts``, ``boxes``, ``keypoints``;
``data_engine.store``). Per camera and frame the new detections are matched one-to-one to the current live ones
(not retired): box IoU >= ``REDETECT_MIN_IOU`` and keypoint agreement >= ``REDETECT_MIN_KP_AGREE`` where both poses
are measurable; score IoU + agreement; the Hungarian method per frame where a detection has more than one candidate.
Result:

* matched: the current detection keeps its id; its observation becomes the new row (``gen`` + 1, new ``idx``);
* retired: current detections without a counterpart get flag 8 (``RETIRED``): they stay in their tracklet records but
  leave every identity; a human statement that names one stays valid as history; ``retired_named`` lists them;
* new: new rows without a counterpart get new ids (unattached in the plan).

``apply_replace(state, plan, author) -> report`` under the reconcile lock (``reconcile.hold``):

* the detection table's new generation: ``det.npz`` columns for the new store (``clear`` by the old clear-view rule
  and ``kept`` by the old post-filter, ``cvat_labeling``'s ``keep_indices`` + ``pose_gate`` exactly as the old
  tracklets stage runs them), new detections appended; tracklet membership of matched detections kept;
* a new detection kept by the post-filter joins the tracklet of its camera that it continues (IoU >=
  ``REDETECT_LINK_IOU`` with that tracklet's detection at the previous covered frame, and at the next one if the
  tracklet goes on; the unique best), else it is a one-detection tracklet (origin ``redetect:<id>``);
* ``source.json``: ``detection_store`` points at the new store, ``detection_stores`` maps every generation to its
  store (a detection's observation is read from ``detection_stores[gen]`` at (camera, frame, idx): retired ones keep
  theirs); the old round's ``tracks3d`` seed is set aside (its rows were triangulated from the old observations);
* caches: the geometry's keypoint / box arrays are rewritten for the new table and memoised triangulations that use
  a changed detection are dropped; the sparse appearance cache's vectors of retired detections and of matched ones
  whose box moved (IoU < ``REDETECT_KEEP_VECTOR_IOU``) are dropped; the dense pass (``de2.embed``) is keyed by
  observation, so every matched detection's vector is void: when that leaves the pass void, a re-embed is requested
  (``embed.request``; the record's ``appearance``) and ``embed.status`` calls the recording's appearance stale until
  it has run;
* written by ``State.change_detections`` (one atomic statement, kind ``detections``, source ``machine:redetect``,
  author ``replace:<id>``: det.npz, tracklet_of, flags and source.json staged together and rolled forward at open), and
  the report carries the time ranges to reconcile (``reconcile_scope``).

Only detections read from the shared stores (``det['store'] == 0``) are matched; recovered ones (``de2.recover``,
store 1, idx >= ``RECOVER_IDX_BASE``) are left as they are. See the "Detection stores" section of ``de2.state``.

Rollback: ``rollback_replace(state, ident)`` retracts that statement (State restores the previous table and
source.json), after the same-time statements the replace caused (``follow_ups`` in its record), while nothing else
has been stated since; the caches it rewrote are kept in ``arrays/gen<G>/`` and put back. The state is verified
after the replace is written: when that fails, the replace is undone the same way at once and the error raised.

The valid area's mark (de2.valid_area) does not lock the recording: inside the hold it is lifted (an automatic undo)
after the fingerprint check and stated again by ``valid_area.settle`` (a refresh) at the end of the replace and of its
rollback (the record's ``valid_area``); its statements do not count as stated since. A failure midway leaves the
recording unmarked (the error says so).
What cannot be undone: once anything else was stated after the replace (it may name new detections), the
generation is kept and only a further replace can change it.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config, valid_area
from .reconcile import Stale, fingerprint, hold
from .state import OUT, RETIRED, State

SOURCE = "machine:redetect"
AUTHOR_PREFIX = "replace:"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


# --------------------------------------------------------------------------- stores
def stores(ws) -> dict[int, str]:
    """{generation: detection store directory} of a workspace."""
    src = ws.source()
    out = {int(g): p for g, p in (src.get("detection_stores") or {}).items()}
    if not out:
        out[0] = src["detection_store"]["path"]
    return out


def _dataset(ws):
    from data_engine.dataset import Dataset
    return Dataset.load(Path(ws.source()["dataset_json"]["path"]))


def _load(root, camera, frame_count):
    from data_engine.store import load_camera
    return load_camera(Path(root), camera, frame_count)


def observations(ws, det: dict, dets: np.ndarray, cache: dict | None = None):
    """(boxes (n, 5), keypoints (n, 17, 3)) of the given detections, each from its generation's store."""
    dets = np.asarray(dets, np.int64)
    dataset = _dataset(ws)
    gens = stores(ws)
    boxes = np.zeros((len(dets), 5), np.float32)
    kps = np.zeros((len(dets), 17, 3), np.float32)
    cache = {} if cache is None else cache
    cam, gen = det["cam"][dets], det["gen"][dets]
    which = det["store"][dets] if "store" in det else np.zeros(len(dets), np.int8)
    rec = np.flatnonzero(which != 0)
    if len(rec):
        from .recover import RecoveredStore
        rs = RecoveredStore(ws)
        for k in rec.tolist():
            d = int(dets[k])
            boxes[k], kps[k] = rs.detection(int(det["cam"][d]), int(det["frame"][d]), int(det["idx"][d]))
    for c in np.unique(cam).tolist():
        name = det["cameras"][c]
        for g in np.unique(gen[(cam == c) & (which == 0)]).tolist():
            sel = np.flatnonzero((cam == c) & (gen == g) & (which == 0))
            key = (name, int(g))
            if key not in cache:
                cache[key] = _load(gens[int(g)], name, dataset.cameras[name].frame_count)
            store = cache[key]
            rows = store.start[det["frame"][dets[sel]]] + det["idx"][dets[sel]]
            boxes[sel], kps[sel] = store.boxes[rows], store.keypoints[rows]
    return boxes, kps


def _postfilter(store) -> np.ndarray:
    """The old post-filter (stages/tracklets.track_camera): keep_indices with the adopted policy, then pose_gate."""
    from data_engine.config import RECIPE, load_site
    from data_engine.stages.tracklets import adopted_policy, pose_gate

    cvat = Path(load_site().repo("cvat_labeling"))
    if str(cvat) not in sys.path:
        sys.path.insert(0, str(cvat))
    from cvat_workflow.detection_postprocess import keep_indices

    policy, _, _ = adopted_policy(cvat)
    kept = np.zeros(len(store.boxes), bool)
    gate = policy["pose_suppression"]["min_raw_peak"]
    joints = RECIPE["tracklets"].get("min_pose_joints", 0)
    counts = np.diff(store.start)
    for frame in np.flatnonzero(store.covered & (counts > 0)).tolist():
        rows = store.rows(frame)
        boxes = store.boxes[rows]
        keep = keep_indices(boxes, list(store.keypoints[rows]), policy)
        keep = pose_gate(keep, store.keypoints[rows], gate, joints)
        kept[rows.start + np.asarray(keep, np.int64)] = True
    return kept


def _sync_of_frame(ws, cameras, dataset) -> dict:
    with np.load(Path(ws.source()["sync_table"]["path"])) as table:
        names = [str(c) for c in table["cameras"]]
        native = table["native"].astype(np.int64)
    out = {}
    for c, name in enumerate(cameras):
        n = dataset.cameras[name].frame_count
        sync = np.full(n, -1, np.int32)
        col = native[:, names.index(name)]
        shown = np.flatnonzero(col >= 0)
        frames = col[shown]
        ok = frames < n
        sync[frames[ok][::-1]] = shown[ok][::-1].astype(np.int32)  # the first instant showing the frame
        out[name] = sync
    return out


# --------------------------------------------------------------------------- matching
def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w = np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0])
    h = np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1])
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    area = lambda x: np.clip(x[:, 2] - x[:, 0], 0, None) * np.clip(x[:, 3] - x[:, 1], 0, None)  # noqa: E731
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)


def pair_scores(bo, ko, bn, kn):
    """Per pair: (gated: bool, score). Box IoU and keypoint agreement (config REDETECT_*)."""
    iou = _iou(bo.astype(np.float64), bn.astype(np.float64))
    both = (ko[:, :, 2] >= config.JOINT_PEAK) & (kn[:, :, 2] >= config.JOINT_PEAK)
    height = np.maximum(np.minimum(bo[:, 3] - bo[:, 1], bn[:, 3] - bn[:, 1]), 1.0)
    dist = np.linalg.norm(ko[:, :, :2].astype(np.float64) - kn[:, :, :2], axis=-1)
    close = both & (dist <= config.REDETECT_KP_TOLERANCE * height[:, None])
    n_both = both.sum(axis=1)
    measurable = n_both >= config.REDETECT_KP_MIN_JOINTS
    agree = np.where(measurable, close.sum(axis=1) / np.maximum(n_both, 1), 0.5)
    gated = (iou >= config.REDETECT_MIN_IOU) & (~measurable | (agree >= config.REDETECT_MIN_KP_AGREE))
    return gated, iou + agree


def match_frames(old_frame, bo, ko, store):
    """One-to-one matches of current detections (frame, box, keypoints) to the rows of `store` (same camera).
    Returns (old index, new row, score, ambiguous) arrays."""
    from scipy.optimize import linear_sum_assignment

    old_frame = np.asarray(old_frame, np.int64)
    ok = old_frame < len(store.start) - 1
    idx_old = np.flatnonzero(ok)
    start = store.start
    cnt = (start[old_frame[idx_old] + 1] - start[old_frame[idx_old]]).astype(np.int64)
    ia = np.repeat(idx_old, cnt)
    offs = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    jb = start[old_frame[ia]] + offs
    e = np.zeros(0, np.int64)
    if not len(ia):
        return e, e, np.zeros(0), np.zeros(0, bool)
    gated, score = pair_scores(bo[ia], ko[ia], store.boxes[jb], store.keypoints[jb])
    ia, jb, score = ia[gated], jb[gated], score[gated]
    if not len(ia):
        return e, e, np.zeros(0), np.zeros(0, bool)
    # frames where some detection has two candidates: Hungarian; elsewhere the single pair
    n_old = np.bincount(ia, minlength=len(old_frame))
    n_new = np.bincount(jb, minlength=len(store.boxes))
    multi = (n_old[ia] > 1) | (n_new[jb] > 1)
    frames_multi = np.unique(old_frame[ia[multi]])
    simple = ~np.isin(old_frame[ia], frames_multi)
    mo, mn, ms = [ia[simple]], [jb[simple]], [score[simple]]
    order = np.argsort(old_frame[ia], kind="stable")
    fs = old_frame[ia][order]
    for f in frames_multi.tolist():
        lo, hi = np.searchsorted(fs, [f, f + 1])
        sel = order[lo:hi]
        uo, io = np.unique(ia[sel], return_inverse=True)
        un, jn = np.unique(jb[sel], return_inverse=True)
        m = np.full((len(uo), len(un)), -1e6)
        m[io, jn] = score[sel]
        r, c = linear_sum_assignment(-m)
        good = m[r, c] > -1e5
        mo.append(uo[r[good]]), mn.append(un[c[good]]), ms.append(m[r[good], c[good]])
    mo, mn, ms = np.concatenate(mo), np.concatenate(mn), np.concatenate(ms)
    # ambiguous: a runner-up for either side scores within REDETECT_MARGIN
    runner = np.full(len(mo), -np.inf)
    for side, mine in ((ia, mo), (jb, mn)):
        best2 = {}
        for k in np.flatnonzero(np.bincount(side)[side] > 1).tolist():
            best2.setdefault(int(side[k]), []).append(float(score[k]))
        for q, x in enumerate(mine.tolist()):
            s = best2.get(int(x))
            if s and len(s) > 1:
                s = sorted(s, reverse=True)
                other = s[1] if abs(s[0] - ms[q]) < 1e-12 else s[0]
                runner[q] = max(runner[q], other)
    ambiguous = runner >= ms - config.REDETECT_MARGIN
    return mo.astype(np.int64), mn.astype(np.int64), ms, ambiguous


# --------------------------------------------------------------------------- plan
@dataclass
class ReplacePlan:
    dataset: str
    new_store: str
    generation: int
    fingerprint: str
    cameras: dict = field(default_factory=dict)  # name -> arrays (see plan_replace)
    counts: dict = field(default_factory=dict)
    retired_named: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {"dataset": self.dataset, "new_store": self.new_store, "generation": self.generation,
                "counts": self.counts, "retired_named": len(self.retired_named), "timings": self.timings}


def _named(state: State) -> dict:
    """{det: 'active' | 'withdrawn'} for every detection a human statement names."""
    out: dict = {}
    for r in state.log(limit=1 << 40):
        if r["source"] not in ("human", "import:human") or r["kind"] not in ("same", "different", "cut", "reject"):
            continue
        p = r["payload"] or {}
        dets = list(p.get("a") or []) + list(p.get("b") or []) + list(p.get("dets") or [])
        if p.get("at") is not None:
            dets.append(p["at"])
        state_ = "withdrawn" if r["status"] == "retracted" else "active"
        for d in dets:
            if out.get(int(d)) != "active":
                out[int(d)] = state_
    return out


def plan_replace(state: State, new_store_dir, progress=None) -> ReplacePlan:
    """Match the new store's detections to the current ones (see the module docstring); nothing is written."""
    started = time.perf_counter()
    report = progress or (lambda *a: None)
    ws = state.ws
    new_store_dir = Path(new_store_dir)
    if not new_store_dir.is_dir():
        raise FileNotFoundError(new_store_dir)
    dataset = _dataset(ws)
    with state.lock:
        fp = fingerprint(state)
        det = {k: np.array(v) for k, v in state.det.items() if k != "cameras"}
        det["cameras"] = state.cameras
        flags = np.array(state.flags)
        named = _named(state)
    gen = int(det["gen"][(flags & RETIRED) == 0].max(initial=0)) + 1
    sync = _sync_of_frame(ws, state.cameras, dataset)
    cache: dict = {}
    cams, totals = {}, {"current": 0, "matched": 0, "retired": 0, "new": 0, "new_kept": 0, "ambiguous": 0,
                         "new_rows": 0}
    from .clear_view import clear_views
    from data_engine.config import RECIPE
    for c, name in enumerate(state.cameras):
        report("camera", c, len(state.cameras))
        info = dataset.cameras[name]
        live = np.flatnonzero((det["cam"] == c) & ((flags & RETIRED) == 0) & (det["store"] == 0))
        bo, ko = observations(ws, det, live, cache)
        new = _load(new_store_dir, name, info.frame_count)
        mo, mn, ms, amb = match_frames(det["frame"][live], bo, ko, new)
        kept = _postfilter(new) if len(new.boxes) else np.zeros(0, bool)
        frame_of_row = new.frame_of_row
        clear = clear_views(new.boxes, new.keypoints, frame_of_row, kept, (int(info.width), int(info.height)),
                            float(RECIPE["geometry"]["joint_peak"]), RECIPE["link_ranking"]) \
            if len(new.boxes) else np.zeros(0, bool)
        matched_row = np.full(len(new.boxes), False)
        matched_row[mn] = True
        retired = np.setdiff1d(live, live[mo])
        cams[name] = {"cam": c, "match_det": live[mo], "match_row": mn, "score": ms, "ambiguous": amb,
                      "move_iou": _iou(bo[mo].astype(np.float64), new.boxes[mn].astype(np.float64)),
                      "retired": retired, "new_rows": np.flatnonzero(~matched_row),
                      "frame": frame_of_row.astype(np.int32),
                      "idx": (np.arange(len(new.boxes)) - new.start[frame_of_row]).astype(np.int32),
                      "t": sync[name][frame_of_row] if len(new.boxes) else np.zeros(0, np.int32),
                      "clear": np.asarray(clear, bool), "kept": kept, "boxes": new.boxes, "covered": new.covered}
        totals["current"] += len(live)
        totals["matched"] += len(mo)
        totals["retired"] += len(retired)
        totals["new"] += int((~matched_row).sum())
        totals["new_kept"] += int(((~matched_row) & kept).sum())
        totals["ambiguous"] += int(amb.sum())
        totals["new_rows"] += len(new.boxes)
    retired_all = np.concatenate([v["retired"] for v in cams.values()]) if cams else np.zeros(0, np.int64)
    retired_named = [{"det": int(d), "key": state.key_of_det(int(d)), "statement": named[int(d)],
                      "tracklet": int(state.tracklet_of[d])} for d in retired_all.tolist() if int(d) in named]
    totals["retired_named_active"] = sum(1 for x in retired_named if x["statement"] == "active")
    totals["retired_named_withdrawn"] = sum(1 for x in retired_named if x["statement"] == "withdrawn")
    totals["retired_in_tracklets"] = int((state.tracklet_of[retired_all] >= 0).sum()) if len(retired_all) else 0
    return ReplacePlan(ws.dataset, str(new_store_dir), gen, fp, cams, totals, retired_named,
                       {"plan_s": round(time.perf_counter() - started, 3)})


# --------------------------------------------------------------------------- new detections into tracklets
def _join_new(c, cam_plan, det_cols, tl_of, flags, new_ids, boxes_of):
    """Tracklet of each new detection of one camera (kept ones only): the tracklet it continues, else -1 (a
    tracklet of its own is made by the caller). boxes_of(dets) -> boxes in the new table.

    A new detection continues a tracklet only through usable neighbours (no ``OUT`` flag): one beside detections a
    verdict put out (not an object, mixed, unusable) or retired is left to a tracklet of its own. So the replace never
    revives a tracklet that has no usable detection: such a tracklet is in no identity and its `same` edges join
    nothing, and one usable detection in it would let them join identities a human said are different (felix 12-22,
    2026-12-09)."""
    rows = cam_plan["new_rows"]
    kept = cam_plan["kept"][rows]
    out = np.full(len(rows), -1, np.int64)
    if not kept.any():
        return out, kept
    member = np.flatnonzero((det_cols["cam"] == c) & (tl_of >= 0) & ((flags & OUT) == 0))
    frames = det_cols["frame"][member]
    order = np.argsort(frames, kind="stable")
    member, frames = member[order], frames[order]
    mboxes = boxes_of(member)
    covered = np.flatnonzero(cam_plan["covered"])
    by_frame_tl = {(int(f), int(tl_of[d])) for d, f in zip(member.tolist(), frames.tolist())}

    def at(f):
        lo, hi = np.searchsorted(frames, [f, f + 1])
        return member[lo:hi], mboxes[lo:hi]

    taken = set()
    for k in np.flatnonzero(kept).tolist():
        r = int(rows[k])
        f = int(cam_plan["frame"][r])
        box = cam_plan["boxes"][r][None, :4].astype(np.float64)
        p = int(np.searchsorted(covered, f))
        prev_f = int(covered[p - 1]) if p > 0 else None
        nxt = p + 1 if p < len(covered) and covered[p] == f else p
        next_f = int(covered[nxt]) if nxt < len(covered) else None
        cands = {}
        for nb, other in ((prev_f, next_f), (next_f, prev_f)):
            if nb is None:
                continue
            d, b = at(nb)
            if not len(d):
                continue
            iou = _iou(np.repeat(box, len(d), 0), b.astype(np.float64))
            for x, s in zip(d.tolist(), iou.tolist()):
                t = int(tl_of[x])
                if s < config.REDETECT_LINK_IOU or (f, t) in by_frame_tl or (f, t) in taken:
                    continue
                if other is not None and (other, t) in by_frame_tl:
                    d2, b2 = at(other)
                    same = [i for i, y in enumerate(d2.tolist()) if int(tl_of[y]) == t]
                    s2 = float(_iou(box, b2[same[0]][None, :4].astype(np.float64))[0])
                    if s2 < config.REDETECT_LINK_IOU:
                        continue
                    s = min(s, s2)
                cands[t] = max(cands.get(t, 0.0), s)
        if cands:
            best = sorted(cands.items(), key=lambda kv: -kv[1])
            if len(best) == 1 or best[0][1] > best[1][1]:
                out[k] = best[0][0]
                taken.add((f, best[0][0]))
    return out, kept


# --------------------------------------------------------------------------- apply
def apply_replace(state: State, plan: ReplacePlan, author: str, ident: str | None = None) -> dict:
    """Write the new detection generation (see the module docstring). Raises Stale when the state changed since the
    plan, reconcile.Locked while another locked operation runs."""
    started = time.perf_counter()
    ws = state.ws
    ident = ident or uuid.uuid4().hex[:12]
    with valid_area.lifting(state, author, "replace") as va:
        with hold(state, author, "replace", ident, lock=False):
            # the marker only: State.lock is taken for the write below and let go before the valid area is settled
            # (its plan measures positions in worker threads)
            with state.lock:
                if fingerprint(state) != plan.fingerprint:
                    raise Stale()
                # the detections change: the valid area's mark goes first and is stated again at the end (settle)
                va.lift()
                old = {k: np.array(v) for k, v in state.det.items() if k != "cameras"}
                old["cameras"] = list(state.cameras)
                n = len(old["cam"])
                tl_of = np.array(state.tracklet_of).astype(np.int32)
                flags = np.array(state.flags).astype(np.uint8)
                cols = {k: old[k].copy() for k in ("cam", "frame", "idx", "t", "gen", "clear", "kept", "store")}
                G = plan.generation
                changed = []
                keep_vec = []
                appended = {k: [] for k in cols}
                for name, cp in plan.cameras.items():
                    d, r = cp["match_det"], cp["match_row"]
                    cols["idx"][d], cols["gen"][d] = cp["idx"][r], G
                    cols["clear"][d], cols["kept"][d], cols["t"][d] = cp["clear"][r], cp["kept"][r], cp["t"][r]
                    flags[cp["retired"]] |= np.uint8(RETIRED)
                    changed += [d, cp["retired"]]
                    keep_vec.append(d[cp["move_iou"] >= config.REDETECT_KEEP_VECTOR_IOU])
                    rows = cp["new_rows"]
                    for k, v in (("cam", np.full(len(rows), cp["cam"])), ("frame", cp["frame"][rows]),
                                 ("idx", cp["idx"][rows]), ("t", cp["t"][rows]), ("gen", np.full(len(rows), G)),
                                 ("clear", cp["clear"][rows]), ("kept", cp["kept"][rows]),
                                 ("store", np.zeros(len(rows), np.int8))):
                        appended[k].append(v)
                for k in cols:
                    cols[k] = np.concatenate([cols[k]] + appended[k]).astype(cols[k].dtype)
                n_new = len(cols["cam"]) - n
                tl_new = np.concatenate([tl_of, np.full(n_new, -1, np.int32)])
                flags_new = np.concatenate([flags, np.zeros(n_new, np.uint8)])
                # boxes of the new table, per camera (matched and new from the new store, retired from theirs)
                det_new = dict(cols, cameras=old["cameras"])
                stores_ = {**stores(ws), G: plan.new_store}
                src_cache: dict = {}
                tmp_ws = _GenView(ws, stores_)
                dets_all = np.arange(len(cols["cam"]))
                new_boxes, new_kps = observations(tmp_ws, det_new, dets_all, src_cache)
                # new detections into tracklets
                next_tl = max(int(tl_of.max(initial=-1)) + 1, int(state.meta_get("next_tracklet", 0)))
                made = {}
                offset = n
                joined = 0
                for name, cp in plan.cameras.items():
                    rows = cp["new_rows"]
                    ids = np.arange(offset, offset + len(rows))
                    target, kept = _join_new(cp["cam"], cp, det_new, tl_new, flags_new, ids, lambda x: new_boxes[x])
                    for k in np.flatnonzero(kept).tolist():
                        if target[k] >= 0:
                            tl_new[ids[k]] = target[k]
                            joined += 1
                        else:
                            tl_new[ids[k]] = next_tl
                            made[next_tl] = (name, f"redetect:{ident}")
                            next_tl += 1
                    offset += len(rows)
                changed = np.unique(np.concatenate(changed)) if changed else np.zeros(0, np.int64)
                # the caches this rewrites, kept for a rollback (State keeps what it needs to undo the table itself)
                back = ws.arrays / f"gen{G - 1}"
                if back.exists():
                    shutil.rmtree(back)
                back.mkdir(parents=True)
                for sub in ("positions", "appearance"):
                    for p in (Path(ws.cache) / sub).glob("*.npy") if (Path(ws.cache) / sub).is_dir() else ():
                        (back / sub).mkdir(exist_ok=True)
                        shutil.copyfile(p, back / sub / p.name)
                src = ws.source()
                source_update = {"detection_stores": {str(g): str(p) for g, p in sorted(stores_.items())},
                                 "detection_store": {"path": plan.new_store, "generation": G, "replaced_at": _now(),
                                                     "replace": ident}}
                if src.get("tracks3d"):
                    source_update["tracks3d_gen0"], source_update["tracks3d"] = src["tracks3d"], None
                counts = dict(plan.counts, joined_tracklets=joined, new_tracklets=len(made), generation=G)
                match_d = np.concatenate([cp["match_det"] for cp in plan.cameras.values()]) if plan.cameras else changed[:0]
                update = {"ids": match_d}
                for k in ("idx", "gen", "t", "clear", "kept"):
                    update[k] = cols[k][match_d]
                retired = np.concatenate([cp["retired"] for cp in plan.cameras.values()]) if plan.cameras else changed[:0]
                append = {k: cols[k][n:] for k in cols}
                outcome = state.change_detections(
                    update=update, retire=retired, append=append, tracklet_of_new=tl_new[n:],
                    new_tracklets={t: origin for t, (_, origin) in made.items()}, source_update=source_update,
                    author=AUTHOR_PREFIX + ident, source=SOURCE,
                    context={"replace": ident, "store": plan.new_store, "generation": G, "counts": counts}, ts=_now())
                tracks3d = Path(ws.imported) / "tracks3d.npz"
                if tracks3d.is_file():
                    os.replace(tracks3d, tracks3d.with_name("tracks3d.gen0.npz"))
                _rewrite_caches(state, new_boxes, new_kps, changed, np.concatenate(keep_vec) if keep_vec else changed[:0])
                # new observations change what a camera shows: the same-time rule over every person (docs/REDESIGN.md 14)
                from . import sametime
                try:
                    sametime.enforce(state, None, author=sametime.AUTHOR)
                    follow = _follow_ups(state, outcome.evidence_id)
                    state.verify()
                except BaseException:
                    # the statement is written before it can be checked: a replace that leaves the state inconsistent (or
                    # fails after writing) is undone at once, the same-time statements it caused first
                    _undo(state, outcome.evidence_id, _follow_ups(state, outcome.evidence_id), back,
                          {"replace": ident, "rollback": "failed_apply"})
                    raise
                ranges = _ranges(cols["t"], np.concatenate([changed, np.arange(n, len(cols["cam"]))]))
                record = {"id": ident, "author": author, "ts": _now(), "evidence": outcome.evidence_id, "follow_ups": follow,
                          "counts": counts, "previous": str(back), "reconcile_scope": ranges,
                          "appearance": _request_embed(ws, ident),
                          "apply_s": round(time.perf_counter() - started, 3)}
            # still inside the recording lock: the mark stated again on the new detections (never raises; a failure
            # leaves the recording unmarked and says so)
            record["valid_area"] = va.settle(ident)
            rec = Path(ws.root) / "replace" / f"{ident}.json"
            rec.parent.mkdir(exist_ok=True)
            rec.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
            return record


def _request_embed(ws, ident: str) -> dict | None:
    """The dense pass after a replace: its vectors are keyed by observation, so the matched detections' are void.
    When that leaves the pass void (``embed.plan_share`` below ``EMBED_MIN_CURRENT_SHARE``) a re-embed is requested
    (``embed.request``: the queue lines; its job sets the void pass aside). A recording without a pass keeps having
    none (``embed.status`` says so). A rollback makes the pass current again: the requested job then finds nothing to
    do and the request goes."""
    from . import embed
    try:
        share = embed.plan_share(ws)
        if share is None or share >= config.EMBED_MIN_CURRENT_SHARE:
            return None if share is None else {"share": round(share, 4)}
        embed.request(ws, f"replace {ident}", SOURCE)
        return {"share": round(share, 4), "requested": True}
    except Exception as exc:  # the replace is written: an unreadable pass is reported, embed.status still judges it
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}


def _follow_ups(state: State, eid: int) -> list:
    """The live statements after the replace `eid`, oldest first. Only the same-time rule's (what the replace itself
    causes) can be undone with it: ``_undo`` refuses (``Stale``) when another is among them. The valid area's own
    statements are not among them: a rollback lifts the mark and states it again (``valid_area.lifting``)."""
    rows = [r for r in state.log(limit=10_000) if r["id"] > eid and r["status"] != "retracted"
            and r["source"] != valid_area.SOURCE]
    return sorted(int(r["id"]) for r in rows)


def _undo(state: State, eid: int, follow: list, back: Path, context: dict, author: str = SOURCE) -> None:
    """Retract the replace `eid` after its follow-up statements (newest first) and put back the caches it rewrote."""
    from . import sametime
    ws = state.ws
    for f in sorted(follow, reverse=True):
        row = state.evidence(f) or {}
        if row.get("author") != sametime.AUTHOR:
            raise Stale()
        state.retract(f, author, source=SOURCE, context=context)
    state.retract(eid, author, source=SOURCE, context=context)
    seed = Path(ws.imported) / "tracks3d.gen0.npz"
    if seed.is_file():
        os.replace(seed, Path(ws.imported) / "tracks3d.npz")
    for sub in ("positions", "appearance"):
        for p in (back / sub).glob("*.npy") if (back / sub).is_dir() else ():
            shutil.copyfile(p, Path(ws.cache) / sub / p.name)
    pos = Path(ws.cache) / "positions" / "detections.json"
    if pos.is_file():
        pos.unlink()  # rebuilt from the previous generation's store on next use


class _GenView:
    """A workspace whose generation stores include one not yet written to source.json."""

    def __init__(self, ws, gens: dict):
        self._ws, self._gens = ws, gens

    def source(self):
        s = dict(self._ws.source())
        s["detection_stores"] = {str(g): str(p) for g, p in self._gens.items()}
        return s


def _ranges(t: np.ndarray, dets: np.ndarray, gap: int = 50) -> list:
    """Merged [t0, t1] ranges of the detections' instants (gaps <= `gap` instants joined)."""
    tt = np.unique(t[dets][t[dets] >= 0]) if len(dets) else np.zeros(0)
    out = []
    for x in tt.tolist():
        if out and x - out[-1][1] <= gap:
            out[-1][1] = x
        else:
            out.append([x, x])
    return out


def _rewrite_caches(state: State, boxes, kps, changed: np.ndarray, keep_vectors: np.ndarray) -> None:
    """Geometry: keypoints / boxes of every detection of the new table and the fingerprint geometry3d checks; memo
    rows that use a changed detection dropped. Appearance: vectors of changed detections dropped unless kept."""
    ws = state.ws
    pos = Path(ws.cache) / "positions"
    if (pos / "detections.json").is_file():
        src = ws.source()
        fp = {"store": src["detection_store"], "n": state.n_det, "calibration": src["calibration"],
              "gates": [config.JOINT_PEAK, config.MIN_RAY_ANGLE_DEG, config.MAX_REPROJECTION_PX]}
        for name, arr in (("keypoints", kps), ("boxes", boxes)):
            tmp = pos / f"{name}.tmp.npy"
            np.save(tmp, np.asarray(arr, np.float32))
            os.replace(tmp, pos / f"{name}.npy")
        (pos / "detections.json").write_text(json.dumps(fp), encoding="utf-8")
        bad = np.zeros(state.n_det + 2, bool)
        bad[changed] = True
        for p in sorted(pos.glob("memo_*.npz")):
            with np.load(p) as z:
                rows, xyz, views = z["rows"], z["xyz"], z["views"]
            d = np.where(rows >= 0, rows, -rows - 2)
            drop = ((rows != -1) & bad[np.clip(d, 0, len(bad) - 1)]).any(axis=1)
            if drop.all():
                p.unlink()
            elif drop.any():
                tmp = p.with_name(p.stem + ".tmp.npz")
                np.savez(tmp, rows=rows[~drop], xyz=xyz[~drop], views=views[~drop])
                os.replace(tmp, p)
    app = Path(ws.cache) / "appearance"
    if app.is_dir():
        drop = np.setdiff1d(changed, keep_vectors)
        for p in app.glob("*.det.npy"):
            det = np.load(p)
            vec_path = p.with_name(p.name.replace(".det.npy", ".vec.npy"))
            vec = np.load(vec_path)
            ok = ~np.isin(det, drop)
            if ok.all():
                continue
            for path, arr in ((p, det[ok]), (vec_path, vec[ok])):
                tmp = path.with_name(path.name.replace(".npy", ".tmp.npy"))
                np.save(tmp, arr)
                os.replace(tmp, path)


def rollback_replace(state: State, ident: str, author: str) -> dict:
    """Restore the generation before replace `ident`, while nothing has been stated since it (the valid area's own
    statements aside: the mark is lifted first and stated again at the end, as in ``apply_replace``)."""
    ws = state.ws
    rec = json.loads((Path(ws.root) / "replace" / f"{ident}.json").read_text(encoding="utf-8"))
    hold_id = uuid.uuid4().hex[:12]
    with valid_area.lifting(state, author, "replace-rollback") as va, \
            hold(state, author, "replace-rollback", hold_id, lock=False):
        with state.lock:
            follow = [int(x) for x in rec.get("follow_ups", [])]
            newest = next(r for r in state.log(limit=10_000) if r["source"] != valid_area.SOURCE)
            if newest["id"] != (follow[-1] if follow else rec["evidence"]) or \
                    _follow_ups(state, rec["evidence"]) != follow:
                raise Stale()
            va.lift()
            _undo(state, rec["evidence"], follow, Path(rec["previous"]), {"replace": ident, "rollback": True}, author)
            state.verify()
        rec["rolled_back"] = {"by": author, "ts": _now()}
        rec["rolled_back"]["valid_area"] = va.settle(hold_id)
        (Path(ws.root) / "replace" / f"{ident}.json").write_text(json.dumps(rec, indent=1, default=str),
                                                                   encoding="utf-8")
        return rec


__all__ = ["plan_replace", "apply_replace", "rollback_replace", "stores", "observations", "ReplacePlan", "OUT"]

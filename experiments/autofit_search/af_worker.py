"""Autofit's PYTHON tracker with settings and fusions passed in from outside (experiments/autofit_search).

Run with the AUTOFIT interpreter from the Autofit repository root. It is ``experiments/reid_tracking/autofit_worker.py``
(the engine's worker plus appearance vectors) with one more argument:

    --overrides FILE.json   {"config": {...}, "constants": {...}, "alpha": 0.9, "fusion": {...}}

``config``     keys of Autofit's ``configs/trackers/botsort_3d.yaml`` (track_high_thresh, track_low_thresh,
               new_track_thresh, track_buffer, match_thresh, proximity_thresh, with_reid, fuse_score).
``constants``  values the Python tracker has as constants: ``match_keypoint_confidence`` (0.3),
               ``cluster_distance_threshold`` (4.0), ``cluster_features`` (false: the grouping of
               detections into new tracks does not see the vectors) and the ray-net re-initialisation settings
               ``reinit_*``.
``alpha``      smoothing of a track's appearance vector (Autofit: 0.9).
``memory``     "frozen" (Autofit as it is: with the ray net a track keeps the vectors it was born with) or "refresh"
               (a matched track takes the vectors of its detections, as ``BOTrack.update`` would).
``fusion``     how distance and appearance become one cost - REPLACES ``CentroidBotSort.get_dists`` from outside (the
               Autofit repository is not changed). Without it the tracker's own fusion runs. Keys, all optional:
    scale         cosine distance at which appearance stops counting (Autofit: 0.5); cost_app = min(1, emb / scale)
    prox_tracked  appearance may LOWER the cost of a pair at most this far apart (inches, mean joint-to-ray distance),
                  for tracks seen in the previous frame. Unlike Autofit's gate it is applied to the real distance, so
                  it can be wider than ``match_thresh``.
    prox_lost     the same for lost tracks; ``lost_growth`` inches are added per frame the track has been lost.
    veto          cosine distance from which a pair inside the matching range is FORBIDDEN (cost 1): it looks like
                  somebody else. ``veto_min`` vectors the track must have seen before it may veto (default 5).
    weight        0..1: inside the matching range, cost = (1 - weight) * distance cost + weight * cost_app
                  (appearance can then raise a cost as well as lower it). Applied before the minimum.
    lost_after    frames: a track lost for longer cannot be matched by distance any more, only by appearance in its gate
                  (makes a long ``track_buffer`` safe)
    lost_max_dist cosine distance a lost track's candidate may have at most; ``lost_offset`` is added to a lost
                  track's appearance cost (it then takes only detections no live track explains well)
    rebirth       {"max_dist", "margin", "reach", "speed"}: a NEW track that looks like a lost one takes its id (see
                  below). Needs a ``track_buffer`` long enough to keep the lost tracks.
    feature       "combined" (Autofit: the mean of the track's smoothed vectors over cameras) or "same_camera" (the
                  track's smoothed vector of the detection's own camera where it has one, else the mean)
    stats         true: counters of what appearance did are written to ``fusion_stats.json`` next to the labels
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reid_tracking"))

overrides = {}
if "--overrides" in sys.argv:
    at = sys.argv.index("--overrides")
    overrides = json.loads(Path(sys.argv[at + 1]).read_text(encoding="utf-8"))
    del sys.argv[at:at + 2]

import numpy as np  # noqa: E402

import autofit_worker  # noqa: E402  (sets CUDA_VISIBLE_DEVICES, imports Autofit from the current directory)
import trackers.human_bot_sort as hbs  # noqa: E402
from trackers.basetrack import TrackState  # noqa: E402
from trackers.bot_sort import BOTrack  # noqa: E402
from trackers.centroid_bot_sort import CentroidBotSort  # noqa: E402

CONFIG = dict(overrides.get("config") or {})
CONSTANTS = dict(overrides.get("constants") or {})
FUSION = overrides.get("fusion")
ALPHA = overrides.get("alpha")
STATS = {"calls": 0, "cells": 0, "cells_in_range": 0, "cells_with_vectors": 0, "cells_in_gate": 0, "cells_lowered": 0,
         "cells_raised": 0, "cells_vetoed": 0, "calls_assignment_changed": 0, "rows_two_candidates_in_gate": 0}

# ---------------------------------------------------------------- constants of the Python tracker
if "match_keypoint_confidence" in CONSTANTS:
    value = float(CONSTANTS["match_keypoint_confidence"])
    hbs.SingleCameraHumanTrack.TRACKABLE_PTS_CONF_THRESH = value
    # the default argument of trackable_pt_vectors was bound at definition: wrap it
    original_vectors = hbs.SingleCameraHumanTrack.trackable_pt_vectors

    def trackable_pt_vectors(self, conf_threshold=None):
        return original_vectors(self, value if conf_threshold is None else conf_threshold)

    hbs.SingleCameraHumanTrack.trackable_pt_vectors = trackable_pt_vectors
if "cluster_distance_threshold" in CONSTANTS or CONSTANTS.get("cluster_features") is False:
    # new tracks start from detections of several cameras that lie within this distance (Autofit: 4.0); the grouping
    # also averages in an appearance score when the detections carry vectors ("cluster_features": false hides them)
    import trackers.byte_tracker as bt

    original_sets = bt.find_projected_sets_distance

    def find_projected_sets_distance(det_list, *args, **kwargs):
        if "cluster_distance_threshold" in CONSTANTS:
            kwargs.setdefault("distance_threshold", float(CONSTANTS["cluster_distance_threshold"]))
        if CONSTANTS.get("cluster_features") is False:
            import copy
            bare = []
            for camera, dets in det_list:
                if dets is not None and getattr(dets, "features", None) is not None:
                    dets = copy.copy(dets)
                    dets.features = None
                bare.append((camera, dets))
            det_list = bare
        return original_sets(det_list, *args, **kwargs)

    bt.find_projected_sets_distance = find_projected_sets_distance
for name in ("reinit_enabled", "reinit_min_age", "reinit_window", "reinit_min_multi_cam_frames", "reinit_multi_cam_min_dets",
             "reinit_buffer_size"):
    if name in CONSTANTS:
        setattr(hbs, "RAY_NET_GRU_" + name.upper(), CONSTANTS[name])

if ALPHA is not None:
    def update_features(self, feats):
        for i, feat in enumerate(feats):
            if feat is None:
                continue
            feat /= np.linalg.norm(feat)
            self._curr_feat[i] = feat
            if self._smooth_feat[i] is None:
                self._smooth_feat[i] = feat
            else:
                self._smooth_feat[i] = self._smooth_feat[i] * ALPHA + feat * (1 - ALPHA)
            self._features[i].append(feat)
            self._smooth_feat[i] /= np.linalg.norm(self._smooth_feat[i])

    BOTrack.update_features = update_features

# how many vectors a track has taken (for the veto)
_plain_update_features = BOTrack.update_features


def counted_update_features(self, feats):
    self._vectors_seen = getattr(self, "_vectors_seen", 0) + sum(f is not None for f in feats)
    return _plain_update_features(self, feats)


BOTrack.update_features = counted_update_features


# ---------------------------------------------------------------- the appearance memory of a track
# Autofit's HumanKeypointsTrack.update / re_activate return on their ray-net path without BOTrack.update, the only
# place a live track takes the vectors of the detections it was matched with: a track's appearance memory stays the
# detections it was born from (diagnosis of the "reid-check" fork: autofit_handover.md in its scratch directory
# reid_check). "memory": "refresh" does what BOTrack.update would; "frozen" is Autofit as it is.
if overrides.get("memory", "frozen") == "refresh":
    _update, _re_activate = hbs.HumanKeypointsTrack.update, hbs.HumanKeypointsTrack.re_activate

    def _take(self, new_track):
        if hbs.HumanKeypointsTrack.shared_ray_net is not None and new_track._model_state is not None                 and any(f is not None for f in new_track._curr_feat):
            self.update_features([None if f is None else f.copy() for f in new_track._curr_feat])

    def update(self, new_track, frame_id):
        _take(self, new_track)
        return _update(self, new_track, frame_id)

    def re_activate(self, new_track, frame_id, new_id=False):
        _take(self, new_track)
        return _re_activate(self, new_track, frame_id, new_id)

    hbs.HumanKeypointsTrack.update, hbs.HumanKeypointsTrack.re_activate = update, re_activate

# ---------------------------------------------------------------- a new track that is a lost one come back
# Tracks break while the person stays in view (a few frames without a match), and a NEW track is born from the
# person's detections at once - so a lost track never gets them back by matching. "rebirth": when a new track is
# activated, it is compared with the lost tracks; if one looks alike (and is within reach of where it was last
# seen), the new track takes its id and its appearance memory, and the lost one is retired. Keys: ``max_dist``
# (cosine distance, own-camera memories where both have one), ``margin`` (the next most alike lost track must be
# this much less alike), ``reach`` + ``speed`` * frames lost (inches from where the lost track was last seen).
REBIRTH = (FUSION or {}).get("rebirth")
TRACKER = None


def _center(track) -> np.ndarray:
    return np.nanmean(np.asarray(track.tracked_points, float)[:, :3], axis=0)


def _alike(a, b) -> float | None:
    sims = [float(np.dot(x, y)) for x, y in zip(a._smooth_feat, b._smooth_feat) if x is not None and y is not None]
    if not sims:
        x, y = a.combined_smooth_feat, b.combined_smooth_feat
        if x is None or y is None:
            return None
        sims = [float(np.dot(x, y) / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-12))]
    return 1.0 - float(np.mean(sims))


def _adopt(track, frame_id: int) -> None:
    r = REBIRTH
    here, found = _center(track), []
    for lost in TRACKER.lost_stracks:
        if lost.state != TrackState.Lost or not lost.is_activated or getattr(lost, "_adopted", False):
            continue
        gap = frame_id - lost.end_frame
        seen = getattr(lost, "_seen_xyz", None)
        if gap < 1 or seen is None or np.linalg.norm(here - seen) > float(r.get("reach", 40)) + float(r.get("speed", 6)) * gap:
            continue
        dist = _alike(track, lost)
        if dist is not None:
            found.append((dist, lost))
    found.sort(key=lambda item: item[0])
    STATS["births_with_candidates"] = STATS.get("births_with_candidates", 0) + bool(found)
    if not found or found[0][0] > float(r.get("max_dist", 0.25)):
        return
    if len(found) > 1 and found[1][0] - found[0][0] < float(r.get("margin", 0.05)):
        STATS["rebirths_ambiguous"] = STATS.get("rebirths_ambiguous", 0) + 1
        return
    lost = found[0][1]
    track.track_id = lost.track_id
    for i, old in enumerate(lost._smooth_feat):
        if old is None:
            continue
        if track._smooth_feat[i] is None:
            track._smooth_feat[i] = old.copy()
        else:
            mixed = old + track._smooth_feat[i]
            track._smooth_feat[i] = mixed / max(np.linalg.norm(mixed), 1e-12)
    track._vectors_seen = getattr(track, "_vectors_seen", 0) + getattr(lost, "_vectors_seen", 0)
    lost._adopted = True
    STATS["rebirths"] = STATS.get("rebirths", 0) + 1


_activate, _update_seen, _re_activate_seen = hbs.HumanKeypointsTrack.activate, hbs.HumanKeypointsTrack.update, hbs.HumanKeypointsTrack.re_activate


def activate(self, kalman_filter, frame_id):
    _activate(self, kalman_filter, frame_id)
    self._seen_xyz = _center(self)
    if REBIRTH and TRACKER is not None:
        _adopt(self, frame_id)


def update_seen(self, new_track, frame_id):
    result = _update_seen(self, new_track, frame_id)
    self._seen_xyz = _center(self)
    return result


def re_activate_seen(self, new_track, frame_id, new_id=False):
    result = _re_activate_seen(self, new_track, frame_id, new_id)
    self._seen_xyz = _center(self)
    return result


hbs.HumanKeypointsTrack.activate = activate
hbs.HumanKeypointsTrack.update, hbs.HumanKeypointsTrack.re_activate = update_seen, re_activate_seen

# ---------------------------------------------------------------- the fusion
def raw_distances(tracker, tracks, detections) -> np.ndarray:
    """Autofit's own distances (inches), not clipped: its ``get_dists`` with the matching range taken away."""
    args = tracker.args
    kept = args.match_thresh, args.with_reid, args.fuse_score
    args.match_thresh, args.with_reid, args.fuse_score = 1.0e6, False, False
    try:
        return np.asarray(CentroidBotSort.get_dists(tracker, tracks, detections), np.float64) * 1.0e6
    finally:
        args.match_thresh, args.with_reid, args.fuse_score = kept


def appearance_distances(tracks, detections, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """(cosine distance, known) for every track x detection; ``known`` False where either has no vector."""
    emb = np.ones((len(tracks), len(detections)))
    known = np.zeros((len(tracks), len(detections)), bool)
    det_feat, det_cam = [], []
    for det in detections:
        cam = next((i for i, f in enumerate(det._curr_feat) if f is not None), None)
        det_cam.append(cam)
        det_feat.append(None if cam is None else det._curr_feat[cam])
    for i, track in enumerate(tracks):
        combined = track.combined_smooth_feat
        if combined is None:
            continue
        combined = combined / max(np.linalg.norm(combined), 1e-12)
        for j, feat in enumerate(det_feat):
            if feat is None:
                continue
            mine = combined
            if mode == "same_camera" and track._smooth_feat[det_cam[j]] is not None:
                mine = track._smooth_feat[det_cam[j]]
            emb[i, j] = 1.0 - float(np.dot(mine, feat) / max(np.linalg.norm(feat), 1e-12))
            known[i, j] = True
    return emb, known


def fused(tracker, tracks, detections):
    n, m = len(tracks), len(detections)
    if not n or not m:
        return np.zeros((n, m), np.float32)
    f = FUSION
    match = float(tracker.args.match_thresh)
    raw = raw_distances(tracker, tracks, detections)
    cost = np.where(raw > match, 1.0, raw / match)
    spatial = cost.copy()
    emb, known = appearance_distances(tracks, detections, f.get("feature", "combined"))
    app = np.minimum(1.0, emb / float(f.get("scale", 0.5)))
    in_range = raw <= match
    if f.get("weight"):
        w = float(f["weight"])
        both = in_range & known
        cost[both] = (1 - w) * cost[both] + w * app[both]
    if f.get("veto") is not None:
        seen = np.array([getattr(t, "_vectors_seen", 0) >= int(f.get("veto_min", 5)) for t in tracks])
        vetoed = in_range & known & (emb >= float(f["veto"])) & seen[:, None]
        cost[vetoed] = 1.0
        STATS["cells_vetoed"] += int(vetoed.sum())
    retired = np.array([getattr(t, "_adopted", False) for t in tracks])
    cost[retired] = 1.0  # a lost track whose id a new track has taken (rebirth) is never matched again
    gone = np.array([getattr(d, "_adopted", False) for d in detections])
    cost[:, gone] = 1.0
    lost = np.array([t.state == TrackState.Lost for t in tracks])
    age = np.array([max(0, tracker.frame_id - t.end_frame) if t.state == TrackState.Lost else 0 for t in tracks], float)
    gate = np.where(lost, float(f.get("prox_lost", f.get("prox_tracked", 0.0))) + float(f.get("lost_growth", 0.0)) * age,
                    float(f.get("prox_tracked", 0.0)))
    in_gate = known & (raw <= gate[:, None]) & ~retired[:, None] & ~gone[None, :]
    if f.get("lost_after") is not None:
        # a track lost for longer than this is not where it was predicted any more: distance alone cannot bring it
        # back, only appearance inside its (growing) gate
        old = lost & (age > float(f["lost_after"]))
        cost[old] = 1.0
        STATS["old_lost_rows"] = STATS.get("old_lost_rows", 0) + int(old.sum())
    if f.get("lost_max_dist") is not None or f.get("lost_offset"):
        # stricter terms for a lost track: it must look alike (cosine distance at most lost_max_dist), and its
        # appearance cost is raised by lost_offset so that it does not take a detection a live track explains well
        mine = lost[:, None] & in_gate
        if f.get("lost_max_dist") is not None:
            in_gate &= ~(mine & (emb > float(f["lost_max_dist"])))
        app = np.where(lost[:, None], np.minimum(1.0, app + float(f.get("lost_offset", 0.0))), app)
    lowered = in_gate & (app < cost)
    cost[lowered] = app[lowered]
    STATS["lost_cells_lowered"] = STATS.get("lost_cells_lowered", 0) + int((lowered & lost[:, None]).sum())
    if f.get("stats"):
        from trackers.utils import matching

        STATS["calls"] += 1
        STATS["cells"] += n * m
        STATS["cells_in_range"] += int(in_range.sum())
        STATS["cells_with_vectors"] += int(known.sum())
        STATS["cells_in_gate"] += int(in_gate.sum())
        STATS["cells_lowered"] += int(lowered.sum())
        STATS["cells_raised"] += int((cost > spatial + 1e-9).sum())
        STATS["rows_two_candidates_in_gate"] += int((in_gate.sum(axis=1) >= 2).sum())
        a = matching.linear_assignment(spatial.astype(np.float32), thresh=0.99)[0]
        b = matching.linear_assignment(cost.astype(np.float32), thresh=0.99)[0]
        STATS["calls_assignment_changed"] += int({tuple(x) for x in a} != {tuple(x) for x in b})
    return cost.astype(np.float32)


class Tracker(hbs.HumanBotSort):
    def __init__(self, args, cameras, frame_rate=30, **kwargs):
        for key, value in CONFIG.items():
            setattr(args, key, value)
        if "cluster_keypoint_confidence" in CONSTANTS:
            kwargs["cluster_keypoint_confidence"] = float(CONSTANTS["cluster_keypoint_confidence"])
        super().__init__(args, cameras=cameras, frame_rate=frame_rate, **kwargs)
        global TRACKER
        TRACKER = self

    def get_dists(self, tracks, detections):
        if FUSION is None:
            return super().get_dists(tracks, detections)
        return fused(self, tracks, detections)


autofit_worker.HumanBotSort = Tracker

if __name__ == "__main__":
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
    code = autofit_worker.main()
    if out is not None:
        (out / "overrides.json").write_text(json.dumps(overrides, indent=1), encoding="utf-8")
        if FUSION and FUSION.get("stats"):
            (out / "fusion_stats.json").write_text(json.dumps(STATS, indent=1), encoding="utf-8")
    raise SystemExit(code)

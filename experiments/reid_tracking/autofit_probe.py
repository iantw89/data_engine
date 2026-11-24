"""``autofit_worker.py`` with Autofit's tracker watched - and optionally altered - from outside (2026-11-23 check).

The owner: "something is wrong if re-id changes no assignment among 132,680 in Autofit". This runs the same replay
and records what happens to the vectors inside Autofit, without changing the Autofit repository (everything is a
monkeypatch in this process).

Run like the worker (Autofit's interpreter, from the Autofit repository root), with the worker's arguments, and:

    PROBE_OUT      directory: ``probe.json`` (counts) and ``cells.npz`` (every track-detection cell in matching range)
    PROBE_PERSON   (slots,) reference person of every vector slot, -1 unknown (``check_export.py``)
    PROBE_REFRESH  "1": a matched track takes the appearance of the detections it was matched with (Autofit's
                   ``BOTrack.update`` does that; ``HumanKeypointsTrack.update`` skips it on its ray-net path)
    PROBE_FUSION   JSON: how appearance enters the matching cost
        {"kind": "none"}                          spatial cost only (vectors are still handed over and watched)
        {"kind": "autofit", "proximity": 6}       Autofit's: min(spatial, cosine distance / 0.5) inside the gate
        {"kind": "sum", "w": 0.5, "scale": 0.5}   (1 - w) * spatial + w * min(1, cosine distance / scale), any range
        {"kind": "veto", "below": 0.3}            a pair whose similarity is below this cannot match
        {"kind": "sumveto", ...}                  both
      and "emb": "combined" (Autofit's: mean over the track's cameras) or "camera" (the track's memory of the
      detection's own camera, falling back to the mean).

Always pass ``--embeddings`` (the probe needs the slot of every detection); the kind decides whether they are used.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("autofit_worker", Path(__file__).with_name("autofit_worker.py"))
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)

import trackers.bot_sort as bot_sort  # noqa: E402
import trackers.byte_tracker as byte_tracker  # noqa: E402
import trackers.centroid_bot_sort as centroid  # noqa: E402
import trackers.human_bot_sort as human  # noqa: E402
from trackers.utils import matching  # noqa: E402

OUT = Path(os.environ["PROBE_OUT"])
PERSON = np.load(os.environ["PROBE_PERSON"]) if os.environ.get("PROBE_PERSON") else None
REFRESH = os.environ.get("PROBE_REFRESH") == "1"
FUSION = json.loads(os.environ.get("PROBE_FUSION") or '{"kind": "autofit", "proximity": 6}')
KIND, EMB = FUSION["kind"], FUSION.get("emb", "combined")
LOST = byte_tracker.TrackState.Lost

S = Counter()
frame = {}
votes: dict = defaultdict(Counter)  # track uuid -> reference persons of the detections it was matched with
cells = []  # one row per (track, detection) inside the matching range of a matching call
sims_matched = []  # (similarity combined, similarity own camera, age in frames, right 1/0/-1) of matched pairs
state = {"in_match": False, "call": 0, "step": 0, "last": None, "fidelity": 0.0}


def hook(t, used, sources, slot_of):
    frame.update(t=t, used=used, sources=sources, slot_of=slot_of)
    state["step"] = 0
    S["frames"] += 1


worker.PROBE_HOOK = hook


def person_of(det) -> int:
    if PERSON is None or not frame:
        return -1
    k = det.camera_idx
    box = det._dets[k].bounding_boxes[0].box_id
    slot = frame["slot_of"][frame["used"][k]][frame["sources"][k][box]]
    return int(PERSON[slot]) if slot >= 0 else -1


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def similarities(tracks, detections):
    """(combined, own camera): cosine similarity of every track's memory and every detection's vector; nan where
    either has none."""
    n, m = len(tracks), len(detections)
    combined, camera = np.full((n, m), np.nan, np.float32), np.full((n, m), np.nan, np.float32)
    det = [next((f for f in d._curr_feat if f is not None), None) for d in detections]
    have = [j for j, f in enumerate(det) if f is not None]
    if not have:
        return combined, camera
    D = np.stack([unit(det[j]) for j in have])
    for i, track in enumerate(tracks):
        mean = track.combined_smooth_feat
        if mean is None:
            continue
        combined[i, have] = D @ unit(mean)
        for col, j in enumerate(have):
            own = track._smooth_feat[detections[j].camera_idx] if hasattr(detections[j], "camera_idx") else None
            camera[i, j] = float(D[col] @ unit(own)) if own is not None else combined[i, j]
    return combined, camera


original_get_dists = centroid.CentroidBotSort.get_dists


def spatial_cost(self, tracks, detections):
    keep = self.args.with_reid
    self.args.with_reid = False
    try:
        return original_get_dists(self, tracks, detections)
    finally:
        self.args.with_reid = keep


def fuse(self, spatial, sim):
    emb = np.where(np.isnan(sim), 1.0, 1.0 - sim)
    have = ~np.isnan(sim)
    if KIND == "none":
        return spatial
    if KIND == "autofit":
        prob = np.maximum(0.0, 1.0 - emb / 0.5)
        prob[spatial > float(FUSION["proximity"]) / self.args.match_thresh] = 0.0
        return np.minimum(spatial, 1 - prob).astype(np.float32)
    fused = spatial.copy()
    if KIND in ("sum", "sumveto"):
        w = float(FUSION["w"])
        app = np.minimum(1.0, emb / float(FUSION["scale"]))
        use = have & (spatial < 1.0)
        fused[use] = ((1 - w) * spatial + w * app)[use]
    if KIND in ("veto", "sumveto"):
        fused[have & (sim < float(FUSION["below"])) & (spatial < 1.0)] = 1.0
    return fused.astype(np.float32)


def get_dists(self, tracks, detections):
    if not state["in_match"]:  # remove_duplicate_stracks: tracks against tracks
        spatial = spatial_cost(self, tracks, detections)
        S["duplicate_calls"] += 1
        S["duplicate_pairs_spatial"] += int((spatial < 0.15).sum())
        if KIND == "autofit" and len(tracks) and len(detections):
            keep = self.args.proximity_thresh
            self.args.proximity_thresh = float(FUSION["proximity"])
            self.args.with_reid = True
            with_reid = original_get_dists(self, tracks, detections)
            self.args.proximity_thresh = keep
            S["duplicate_pairs_with_appearance"] += int((with_reid < 0.15).sum())
            return with_reid
        return spatial
    spatial = spatial_cost(self, tracks, detections)
    combined, camera = similarities(tracks, detections)
    fused = fuse(self, spatial, camera if EMB == "camera" else combined)
    if KIND == "autofit" and EMB == "combined" and len(tracks) and len(detections) and state["call"] % 200 == 0:
        keep = self.args.proximity_thresh
        self.args.proximity_thresh, self.args.with_reid = float(FUSION["proximity"]), True
        state["fidelity"] = max(state["fidelity"], float(np.abs(original_get_dists(self, tracks, detections) - fused).max()))
        self.args.proximity_thresh = keep
        S["fidelity_checks"] += 1
    state["last"] = (spatial, fused, combined, camera)
    return fused


original_match = byte_tracker.BYTETracker.match


def match(self, candidates, detections):
    state["in_match"] = True
    try:
        result = original_match(self, candidates, detections)
    finally:
        state["in_match"] = False
    step, call = state["step"] % 3, state["call"]
    state["step"] += 1
    state["call"] += 1
    S[f"match_calls_step{step}"] += 1
    if not candidates or not detections:
        return result
    spatial, fused, combined, camera = state["last"]
    gate = float(FUSION.get("proximity", 6.0)) / self.args.match_thresh
    with_track = np.array([t.combined_smooth_feat is not None for t in candidates])
    with_det = np.array([any(f is not None for f in d._curr_feat) for d in detections])
    S["tracks_in_calls"] += len(candidates)
    S["tracks_with_memory"] += int(with_track.sum())
    S["detections_in_calls"] += len(detections)
    S["detections_with_vector"] += int(with_det.sum())
    in_range = spatial < 1.0
    in_gate = spatial <= gate
    S["cells"] += spatial.size
    S["cells_in_matching_range"] += int(in_range.sum())
    S["cells_in_gate"] += int(in_gate.sum())
    S["cells_in_gate_with_both_vectors"] += int((in_gate & ~np.isnan(combined)).sum())
    S["cells_cost_lowered"] += int((fused < spatial - 1e-9).sum())
    S["cells_cost_raised"] += int((fused > spatial + 1e-9).sum())
    S["cells_in_gate_similarity_above_0.88"] += int((in_gate & (combined > 0.88)).sum())
    S["calls_with_a_track_with_2_candidates_in_gate"] += int((in_gate.sum(axis=1) >= 2).any())
    S["calls_with_a_track_with_2_candidates_in_range"] += int((in_range.sum(axis=1) >= 2).any())
    plain = {(int(a), int(b)) for a, b in matching.linear_assignment(spatial, thresh=0.99)[0]}
    mine = {(int(a), int(b)) for a, b in matching.linear_assignment(fused, thresh=0.99)[0]}
    if plain != mine:
        S["calls_assignment_differs"] += 1
        S[f"calls_assignment_differs_step{step}"] += 1
        S["matches_changed"] += len(plain ^ mine)
    S["matches"] += len(mine)
    det_person = np.array([person_of(d) for d in detections])
    track_person = np.array([votes[t.uuid].most_common(1)[0][0] if votes[t.uuid] else -1 for t in candidates])
    lost = np.array([t.state == LOST for t in candidates])
    age = np.array([self.frame_id - getattr(t, "start_frame", self.frame_id) for t in candidates])
    for i, j in zip(*np.nonzero(in_range)):
        cells.append((call, step, i, j, spatial[i, j], combined[i, j], camera[i, j], track_person[i], det_person[j],
                      age[i], lost[i], (i, j) in plain, (i, j) in mine, fused[i, j]))
    index = {id(t): i for i, t in enumerate(candidates)}
    column = {id(d): j for j, d in enumerate(detections)}
    for track, det in result[0]:
        i, j = index[id(track)], column[id(det)]
        right = -1 if det_person[j] < 0 or track_person[i] < 0 else int(det_person[j] == track_person[i])
        sims_matched.append((combined[i, j], camera[i, j], age[i], right, step))
    for track, det in result[0]:  # after the cells: a track's person is what it was matched with BEFORE this call
        if det_person[column[id(det)]] >= 0:
            votes[track.uuid][int(det_person[column[id(det)]])] += 1
    return result


centroid.CentroidBotSort.get_dists = get_dists
byte_tracker.BYTETracker.match = match

original_update_features = bot_sort.BOTrack.update_features


def update_features(self, feats):
    S["update_features_calls"] += 1
    S["update_features_vectors"] += sum(f is not None for f in feats)
    return original_update_features(self, feats)


bot_sort.BOTrack.update_features = update_features

for name in ("update", "re_activate"):
    def patched(self, new_track, *args, _original=getattr(human.HumanKeypointsTrack, name), _name=name, **kwargs):
        ray_net = human.HumanKeypointsTrack.shared_ray_net is not None and new_track._model_state is not None
        S[f"track_{_name}_calls"] += 1
        S[f"track_{_name}_on_ray_net_path"] += int(ray_net)
        result = _original(self, new_track, *args, **kwargs)
        if ray_net and REFRESH and any(f is not None for f in new_track._curr_feat):
            self.update_features([None if f is None else np.array(f) for f in new_track._curr_feat])
            S["memory_refreshed_by_probe"] += 1
        return result
    setattr(human.HumanKeypointsTrack, name, patched)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        return worker.main()
    finally:
        names = ("call", "step", "track", "detection", "spatial", "sim_combined", "sim_camera", "track_person",
                 "det_person", "age", "lost", "chosen_spatial", "chosen", "fused")
        table = np.array(cells, np.float32).reshape(-1, len(names))
        matched = np.array(sims_matched, np.float32).reshape(-1, 5)
        np.savez_compressed(OUT / "cells.npz", **{n: table[:, k] for k, n in enumerate(names)}, matched=matched)
        ok = matched[~np.isnan(matched[:, 0])]
        summary = {"fusion": FUSION, "refresh": REFRESH, "ray_net_loaded": human.HumanKeypointsTrack.shared_ray_net is not None,
                   "largest_difference_from_autofits_own_cost": state["fidelity"], **dict(S),
                   "matched_pairs_with_both_vectors": int(len(ok)),
                   "matched_similarity_percentiles_5_25_50_75_95":
                       [round(float(x), 3) for x in np.percentile(ok[:, 0], [5, 25, 50, 75, 95])] if len(ok) else None,
                   "matched_similarity_above_0.88": round(float((ok[:, 0] > 0.88).mean()), 4) if len(ok) else None}
        (OUT / "probe.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    raise SystemExit(main())

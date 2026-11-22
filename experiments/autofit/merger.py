"""Autofit's global track merger (re-identification of tracker tracks) against the reviewer's answers.

Run with AUTOFIT's interpreter from the Autofit repository root (flat imports):

    cd C:/Users/iantw/git/Autofit
    .venv/Scripts/python.exe C:/Users/iantw/git/data_engine/experiments/autofit/merger.py \
        <tracks.pkl> <labels.npz> <reid_answers.json>

``tracks.pkl``: the tracker's tracks of one replay (worker ``--dump-tracks``); ``labels.npz``: the same replay's
labels (which detection went to which tracker track); ``reid_answers.json``: ``replay.py export-reid``.

Variants of the merger are run on the same tracks (seconds each) and judged on the answers: of the pairs the
reviewer called the same person, how many end in one global id; of the pairs called different, how many are
wrongly joined. Hinted variants take half of the answers ("A") as hints and are judged on the other half.

Nothing in the Autofit repository is changed: the variants subclass ``ReIDMatcher`` here.
"""
from __future__ import annotations

import collections
import json
import os
import pickle
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, os.getcwd())  # Autofit's imports are flat: run from its repository root

import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

from streaming.global_track_merger import _DEFAULT_REID_CONFIG
from streaming.rerun_global_tracking import _MIN_TRACK_LENGTH, _SEND_EVERY, _DirectGlobalTrackMerger
from trackers.associators.reid_matcher import ReIDMatcher
from utils.types import TrackerOutput, TrackerTrack, TrackFrameData

tracks_path, labels_path, answers_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
with open(tracks_path, "rb") as handle:
    dumped = pickle.load(handle)
labels = dict(np.load(labels_path))
answers = json.loads(answers_path.read_text(encoding="utf-8"))
track_frames = {tid: [TrackFrameData(frame_idx=f, keypoints_3d=k, kalman_state=s, camera_detections={}) for f, k, s in frames]
                for tid, frames in dumped["tracks"].items()}
T = dumped["frames"]


def tracker_ids(side):
    """Tracker ids of the detections of one side of an answer, with the sync index they were judged at."""
    out = []
    for camera, row, t in side:
        raw = labels.get(f"raw_{camera}")
        if raw is not None and row < len(raw) and raw[row] >= 0:
            out.append((int(raw[row]), t))
    return out


class Matcher(ReIDMatcher):
    """ReIDMatcher with a best-versus-second margin and with pairs a person decided."""

    def __init__(self, config, *, margin=0.0, rule=None):
        super().__init__(config)
        self.margin = margin
        self.rule = rule  # (candidate tracker id, lost global id) -> "same" | "different" | None
        self.forced = self.forbidden = self.margin_refused = 0

    def attempt_reidentification(self, candidates, current_frame):
        if not self._lost or not candidates:
            return {}
        lost = list(self._lost.values())
        score = np.full((len(candidates), len(lost)), -1e6)
        for ci, candidate in enumerate(candidates):
            for li, signature in enumerate(lost):
                said = self.rule(candidate.track_id, signature.global_id) if self.rule else None
                if said == "different":
                    self.forbidden += 1
                    continue
                if said == "same":
                    score[ci, li] = 10.0
                    continue
                value = self._compute_match_score(candidate, signature, current_frame)
                if value is not None:
                    score[ci, li] = value
        result = {}
        rows, cols = linear_sum_assignment(-score)
        for r, c in zip(rows, cols):
            best = score[r, c]
            if best < self.config.min_combined_score:
                continue
            if best < 10.0 and self.margin > 0:
                others = np.delete(score[r], c)
                rivals = np.delete(score[:, c], r)
                second = max(others.max(initial=-1e6), rivals.max(initial=-1e6))
                if best - second < self.margin:
                    self.margin_refused += 1
                    continue
            if best >= 10.0:
                self.forced += 1
            gid = lost[c].global_id
            result[r] = gid
            signature = self._lost.pop(gid)
            signature.track_id = candidates[r].track_id
            self._active[gid] = signature
        return result


def run(config, *, margin=0.0, hints=None):
    """Returns (global id of (tracker id, sync index), number of global ids, matcher)."""
    merger = _DirectGlobalTrackMerger()
    same, different = hints or (set(), set())

    def rule(tracker_id, global_id):
        members = [tid for tid, gid in merger._tracker_to_global.items() if gid == global_id]
        if any((min(tracker_id, m), max(tracker_id, m)) in different for m in members):
            return "different"
        if any((min(tracker_id, m), max(tracker_id, m)) in same for m in members):
            return "same"
        return None

    matcher = Matcher(config, margin=margin, rule=rule if hints else None)
    matcher._next_global_id = 1
    merger.reid = matcher
    snapshots, sent = [], {}
    for window, start in enumerate(range(0, T, _SEND_EVERY)):
        end = start + _SEND_EVERY - 1
        tracks = []
        for tracker_id, frames in sorted(track_frames.items()):
            inside = [item for item in frames if start <= item.frame_idx <= end]
            if len(inside) >= _MIN_TRACK_LENGTH:
                tracks.append(TrackerTrack(tracker_id=tracker_id, frames=inside))
                sent.setdefault(tracker_id, {})[window] = (inside[0].frame_idx, inside[-1].frame_idx)
        if tracks:
            merger._run_internal(TrackerOutput(start_frame=start, end_frame=end, tracks=tracks))
        snapshots.append(dict(merger._tracker_to_global))

    def global_of(tracker_id, frame):
        windows = sent.get(tracker_id)
        if not windows:
            return 1_000_000 + tracker_id
        window = min(windows, key=lambda w: (max(windows[w][0] - frame, frame - windows[w][1], 0), w))
        return int(snapshots[window][tracker_id])

    return global_of, len({g for s in snapshots for g in s.values()}), matcher


def judge(global_of, half=None):
    out = collections.Counter()
    for answer in answers:
        if half and answer["half"] != half:
            continue
        a, b = tracker_ids(answer["a"]), tracker_ids(answer["b"])
        if not a or not b:
            out[(answer["kind"], "untracked")] += 1
        elif {tid for tid, _ in a} & {tid for tid, _ in b}:
            out[(answer["kind"], "one tracker track")] += 1
        elif {global_of(tid, t) for tid, t in a} & {global_of(tid, t) for tid, t in b}:
            out[(answer["kind"], "joined")] += 1
        else:
            out[(answer["kind"], "apart")] += 1
    return out


def hints_from(half):
    same, different = set(), set()
    for answer in answers:
        if answer["half"] != half:
            continue
        pairs = {(min(x, y), max(x, y)) for x, _ in tracker_ids(answer["a"]) for y, _ in tracker_ids(answer["b"]) if x != y}
        (same if answer["kind"] == "same" else different).update(pairs)
    return same, different - same


base = _DEFAULT_REID_CONFIG
# The defaults count frames at 30 fps; the engine's sync frames are 10 fps.
at_10fps = replace(base, max_lost_frames=base.max_lost_frames // 3, max_speed_per_frame=base.max_speed_per_frame * 3,
                   spatial_sigma_per_frame=base.spatial_sigma_per_frame * 3)
variants = [
    ("as run today (30 fps settings on 10 fps data)", dict(config=base)),
    ("settings converted to 10 fps", dict(config=at_10fps)),
    ("10 fps, remembers a lost track for 120 s", dict(config=replace(at_10fps, max_lost_frames=1200))),
    ("10 fps + margin 0.1 to the runner-up", dict(config=at_10fps, margin=0.1)),
    ("10 fps + margin 0.2", dict(config=at_10fps, margin=0.2)),
    ("as today + margin 0.1", dict(config=base, margin=0.1)),
    ("as today + margin 0.2", dict(config=base, margin=0.2)),
    ("stricter score (0.5) as today", dict(config=replace(base, min_combined_score=0.5))),
]
print(f"tracker tracks {len(track_frames)}; answers {len(answers)}")
print(f"{'variant':50s} {'ids':>4s} | same: joined / apart | different: wrongly joined / apart")


def line(name, n_ids, result, extra=""):
    print(f"{name:50s} {n_ids:4d} | {result[('same', 'joined')]:3d} / {result[('same', 'apart')]:3d}          | "
          f"{result[('different', 'joined')]:3d} / {result[('different', 'apart')]:3d} {extra}")


for name, settings in variants:
    global_of, n_ids, matcher = run(**settings)
    line(name, n_ids, judge(global_of), f"(margin refused {matcher.margin_refused})" if matcher.margin_refused else "")
print("\nwith half of the answers as hints (judged on the other half only):")
for name, settings in (("as run today", dict(config=base)), ("as today + margin 0.2", dict(config=base, margin=0.2)),
                       ("10 fps, 120 s memory + margin 0.2", dict(config=replace(at_10fps, max_lost_frames=1200), margin=0.2))):
    free_of, n_free, _ = run(**settings)
    hinted_of, n_ids, matcher = run(**settings, hints=hints_from("A"))
    line(f"{name}: no hints, half B", n_free, judge(free_of, "B"))
    line(f"{name}: hints from A, half B", n_ids, judge(hinted_of, "B"), f"(forced {matcher.forced}, forbidden {matcher.forbidden})")
    line(f"{name}: hints from A, half A (in sample)", n_ids, judge(hinted_of, "A"))

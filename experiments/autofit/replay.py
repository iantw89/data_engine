"""Replaying Autofit with what reviewers said: hints, how far a statement may be spread, and what it buys.

    python experiments/autofit/replay.py trust                         how trustworthy are single-camera tracklets?
    python experiments/autofit/replay.py build <variant> <half> <dir>  write <dir>/hints.npz
    python experiments/autofit/replay.py evaluate <labels.npz> ...     agreement of Autofit tracks with the answers

Variants (how far a statement about one detection is spread along its single-camera tracklet):
    drop      only leave rejected detections out (not a person, two people in one pose, bad pose)
    frame     + groups on the judged detections only
    safe      + groups spread along the tracklet while the box stays clear of every other box and without gaps
    tracklet  + groups spread over the whole tracklet (between cuts a reviewer confirmed)
Halves: the reviewer's tasks are split in two by task id; hints come from one half ("A"), the other ("B") is
what the replay is judged on. "all" uses every answer.

Read-only on the workspace: constraints come from the engine database, outputs go where you say.
"""
from __future__ import annotations

import collections
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data_engine.config import RECIPE  # noqa: E402
from data_engine.solve import link_ranking  # noqa: E402
from data_engine.solve.scene import load_scene  # noqa: E402
from data_engine.store import parse_det_key  # noqa: E402
from data_engine.workspace import Workspace  # noqa: E402

FELIX = "felix_20251223173052_20251223183103"
WINDOW = 20  # sync frames per cut window (stages/solve.py)
MAX_GAP = 5  # frames a tracklet may skip inside a "safe" range
CLEAR_OVERLAP = RECIPE["link_ranking"]["max_overlap"]


def load(ws_id: str = FELIX):
    ws = Workspace(ws_id)
    scene = load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)
    by_name = {camera.camera: camera for camera in scene.cameras}
    db = sqlite3.connect(f"file:{ws.path('engine.sqlite3')}?mode=ro", uri=True)
    constraints = []
    for cid, kind, a, b, detail, task in db.execute(
            "select id, kind, a, b, detail, task_id from constraints where active=1 and source='human' order by id"):
        constraints.append({"id": cid, "kind": kind, "a": json.loads(a), "b": json.loads(b) if b else [],
                            "detail": json.loads(detail), "task": task})
    return ws, scene, by_name, constraints


def row_of(by_name, key: str):
    name, frame, det = parse_det_key(key)
    camera = by_name[name]
    return camera, int(camera.detections.row(frame, det))


def rows_of(by_name, keys):
    out = []
    for key in keys:
        try:
            out.append(row_of(by_name, key))
        except (KeyError, ValueError):
            pass
    return out


def half_of(constraint: dict) -> str:
    return "A" if (constraint["task"] or 0) % 2 == 0 else "B"


class Tracklets:
    """Per camera: the rows of every tracker tracklet in time order, and where each box is clear of the others."""

    def __init__(self, scene):
        self.scene = scene
        self.rows = {}
        self.clear = {}
        sizes = None
        for camera in scene.cameras:
            ok = np.flatnonzero((camera.raw_tracklet >= 0) & (camera.t >= 0))
            order = ok[np.lexsort((camera.t[ok], camera.raw_tracklet[ok]))]
            bounds = np.flatnonzero(np.diff(camera.raw_tracklet[order])) + 1
            for part in np.split(order, bounds):
                if len(part):
                    self.rows[(camera.index, int(camera.raw_tracklet[part[0]]))] = part
        del sizes

    def overlap(self, camera, rows) -> np.ndarray:
        key = camera.index
        if key not in self.clear:
            self.clear[key] = {}
        cache = self.clear[key]
        missing = [int(r) for r in rows if int(r) not in cache]
        if missing:
            size = (int(self.scene.workspace.dataset.cameras[camera.camera].width),
                    int(self.scene.workspace.dataset.cameras[camera.camera].height))
            quality = link_ranking.view_quality(camera, np.array(missing), size, self.scene.joint_peak, 4.0)
            for r, value in zip(missing, quality["overlap"]):
                cache[r] = float(value)
        return np.array([cache[int(r)] for r in rows])

    def spread(self, camera, row: int, variant: str, cuts=()) -> np.ndarray:
        """The detections a statement about ``row`` is taken to hold for."""
        tracklet = int(camera.raw_tracklet[row])
        if variant == "frame" or tracklet < 0:
            return np.array([row])
        rows = self.rows[(camera.index, tracklet)]
        times = camera.t[rows]
        at = int(np.flatnonzero(rows == row)[0])
        lo, hi = 0, len(rows) - 1
        window = int(camera.t[row]) // WINDOW
        for cut in cuts:  # a confirmed change of person bounds every spread
            if cut > window:
                hi = min(hi, int(np.searchsorted(times // WINDOW, cut)) - 1)
            else:
                lo = max(lo, int(np.searchsorted(times // WINDOW, cut)))
        if variant == "tracklet":
            return rows[lo:hi + 1]
        clear = self.overlap(camera, rows[lo:hi + 1]) <= CLEAR_OVERLAP
        gaps = np.diff(times[lo:hi + 1]) <= MAX_GAP
        i = j = at - lo
        if not clear[i]:
            return np.array([row])
        while i > 0 and clear[i - 1] and gaps[i - 1]:
            i -= 1
        while j < len(clear) - 1 and clear[j + 1] and gaps[j]:
            j += 1
        return rows[lo + i:lo + j + 1]


def human_cuts(by_name, constraints) -> dict:
    cuts = collections.defaultdict(list)
    for c in constraints:
        if c["kind"] == "split" and c["b"]:
            found = rows_of(by_name, c["b"][:1])
            if found:
                camera, row = found[0]
                if camera.raw_tracklet[row] >= 0 and camera.t[row] >= 0:
                    cuts[(camera.index, int(camera.raw_tracklet[row]))].append(int(camera.t[row]) // WINDOW)
    return cuts


# --------------------------------------------------------------------------- how trustworthy are tracklets?
def trust() -> None:
    ws, scene, by_name, constraints = load()
    tracklets = Tracklets(scene)
    out = collections.Counter()
    for c in constraints:
        if c["kind"] not in ("split", "same", "different") or not c["a"] or not c["b"]:
            continue
        label = (c["kind"], "image flag" if c["detail"].get("image_flag") else c["detail"].get("task_type", "?"))
        for camera_a, row_a in rows_of(by_name, c["a"]):
            for camera_b, row_b in rows_of(by_name, c["b"]):
                if camera_a.index != camera_b.index or camera_a.raw_tracklet[row_a] < 0 \
                        or camera_a.raw_tracklet[row_a] != camera_b.raw_tracklet[row_b] or row_a == row_b:
                    continue
                reach = tracklets.spread(camera_a, row_a, "safe")
                connected = row_b in set(int(r) for r in reach)
                seconds = abs(int(camera_a.t[row_a]) - int(camera_b.t[row_b])) / 10.0
                out[(label, "one safe range" if connected else "separated by the safe-range rule")] += 1
                out[(label, "pairs in one tracklet")] += 1
                out[(label, "seconds apart (sum)")] += seconds
    print("pairs of judged detections that lie in ONE single-camera tracklet:")
    for label in sorted({k[0] for k in out}):
        n = out[(label, "pairs in one tracklet")]
        print(f"  {label[0]:9s} {label[1]:16s} n={n:3d}  in one safe range {out[(label, 'one safe range')]:3d}  "
              f"separated {out[(label, 'separated by the safe-range rule')]:3d}  mean gap {out[(label, 'seconds apart (sum)')] / max(n, 1):.1f} s")
    # how long are safe ranges, and how much of a tracklet do they cover?
    rng = np.random.default_rng(0)
    lengths, shares = [], []
    for camera in scene.cameras:
        tracked = np.flatnonzero((camera.raw_tracklet >= 0) & (camera.t >= 0))
        for row in rng.choice(tracked, size=min(300, len(tracked)), replace=False):
            reach = tracklets.spread(camera, int(row), "safe")
            whole = tracklets.rows[(camera.index, int(camera.raw_tracklet[row]))]
            lengths.append(len(reach))
            shares.append(len(reach) / len(whole))
    print(f"safe range around a random tracked detection: median {np.median(lengths):.0f} detections "
          f"(10%: {np.quantile(lengths, 0.1):.0f}, 90%: {np.quantile(lengths, 0.9):.0f}); "
          f"median share of its tracklet {np.median(shares):.0%}; single detection only: {np.mean(np.array(lengths) == 1):.0%}")


# --------------------------------------------------------------------------- hints
def build(variant: str, half: str, out: Path) -> None:
    ws, scene, by_name, constraints = load()
    tracklets = Tracklets(scene)
    used = [c for c in constraints if half == "all" or half_of(c) == half]
    cuts = human_cuts(by_name, used)
    drop = {camera.camera: np.zeros(len(camera.kept), bool) for camera in scene.cameras}
    dropped = collections.Counter()
    for c in used:
        if c["kind"] == "not_person":
            for camera, row in rows_of(by_name, c["a"]):
                if c["detail"].get("scope") == "detection" or camera.raw_tracklet[row] < 0:
                    drop[camera.camera][row] = True
                else:
                    drop[camera.camera][camera.raw_tracklet == camera.raw_tracklet[row]] = True
                dropped[c["detail"].get("problem", "not_person")] += 1
        elif c["kind"] == "bad_pose":
            for camera, row in rows_of(by_name, c["a"]):
                drop[camera.camera][row] = True
                dropped["bad_pose"] += 1
    group = {camera.camera: np.full(len(camera.kept), -1, np.int64) for camera in scene.cameras}
    parent = []

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def group_for(camera, row) -> int:
        """The group of the stretch a statement about this detection holds for (created on first use)."""
        reach = tracklets.spread(camera, row, variant, cuts.get((camera.index, int(camera.raw_tracklet[row])), ()))
        existing = group[camera.camera][reach]
        labels = {find(int(g)) for g in existing[existing >= 0]}
        if labels:
            label = min(labels)
            for other in labels:
                parent[other] = label
        else:
            label = len(parent)
            parent.append(label)
        group[camera.camera][reach] = label
        return label

    different = set()
    if variant != "drop":
        for c in used:
            if c["kind"] not in ("different", "split", "same", "duplicate") or not c["a"] or not c["b"]:
                continue
            a = [group_for(camera, row) for camera, row in rows_of(by_name, c["a"])]
            b = [group_for(camera, row) for camera, row in rows_of(by_name, c["b"])]
            if c["kind"] in ("different", "split"):
                different.update((x, y) for x in a for y in b)
            elif c["detail"].get("task_type") != "reidentify":
                # one person at one moment or along one tracklet (re-identification joins identities across
                # time: that is not for the tracker)
                for x in a + b:
                    parent[find(x)] = find(a[0])
        for name in group:
            labelled = group[name] >= 0
            group[name][labelled] = [find(int(g)) for g in group[name][labelled]]
        different = {(find(x), find(y)) for x, y in different}
        contradictions = sum(1 for x, y in different if x == y)
        different = {(min(x, y), max(x, y)) for x, y in different if x != y}
    else:
        contradictions = 0
    out.mkdir(parents=True, exist_ok=True)
    arrays = {"different": np.array(sorted(different), np.int64).reshape(-1, 2), "bind": np.array(0)}
    for name in group:
        arrays[f"group_{name}"] = group[name]
        arrays[f"drop_{name}"] = drop[name]
    np.savez_compressed(out / "hints.npz", **arrays)
    summary = {"variant": variant, "half": half, "constraints_used": len(used), "dropped": dict(dropped),
               "detections_dropped": int(sum(d.sum() for d in drop.values())),
               "groups": len({int(g) for values in group.values() for g in values[values >= 0]}),
               "detections_in_groups": int(sum((g >= 0).sum() for g in group.values())),
               "different_pairs": len(different), "same_group_declared_different": contradictions}
    (out / "hints.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))


# --------------------------------------------------------------------------- judging a replay
def evaluate(paths: list[str]) -> None:
    ws, scene, by_name, constraints = load()
    seen_a = set()
    for c in constraints:
        if half_of(c) == "A":
            seen_a.add((c["kind"], tuple(sorted(c["a"])), tuple(sorted(c["b"]))))
            seen_a.add((c["kind"], tuple(sorted(c["b"])), tuple(sorted(c["a"]))))
    judged = [c for c in constraints if half_of(c) == "B" and c["kind"] in ("same", "different", "split")
              and c["a"] and c["b"] and c["detail"].get("task_type") != "reidentify"
              and (c["kind"], tuple(sorted(c["a"])), tuple(sorted(c["b"]))) not in seen_a]
    in_sample = [c for c in constraints if half_of(c) == "A" and c["kind"] in ("same", "different", "split")
                 and c["a"] and c["b"] and c["detail"].get("task_type") != "reidentify"]
    print(f"held-out answers (half B, not re-identification, not a repeat of a half-A answer): {len(judged)}; "
          f"in-sample (half A): {len(in_sample)}")
    header = f"{'run':28s} {'tracks':>6s} {'assigned':>9s} | held out: different broken, same kept | in sample: different broken, same kept"
    print(header)
    for path in paths:
        raw = dict(np.load(path))

        def track(camera, row):
            ids = raw.get(f"raw_{camera.camera}")
            return int(ids[row]) if ids is not None and row < len(ids) else -1

        def score(group):
            result = collections.Counter()
            for c in group:
                ta = {track(camera, row) for camera, row in rows_of(by_name, c["a"])} - {-1}
                tb = {track(camera, row) for camera, row in rows_of(by_name, c["b"])} - {-1}
                kind = "same" if c["kind"] == "same" else "different"
                if not ta or not tb:
                    result[(kind, "untracked")] += 1
                elif ta & tb:
                    result[(kind, "one track")] += 1
                else:
                    result[(kind, "separate")] += 1
            return result

        def text(result):
            d = result[("different", "one track")] + result[("different", "separate")]
            s = result[("same", "one track")] + result[("same", "separate")]
            return (f"{result[('different', 'separate')]:3d}/{d:3d} ({result[('different', 'separate')] / max(d, 1):4.0%}), "
                    f"{result[('same', 'one track')]:3d}/{s:3d} ({result[('same', 'one track')] / max(s, 1):4.0%})")

        ids = np.concatenate([raw[k] for k in raw if k.startswith("raw_")])
        name = Path(path).parent.name
        print(f"{name:28s} {len(np.unique(ids[ids >= 0])):6d} {int((ids >= 0).sum()):9d} | {text(score(judged))} | {text(score(in_sample))}")


if __name__ == "__main__":
    if sys.argv[1] == "trust":
        trust()
    elif sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    elif sys.argv[1] == "evaluate":
        evaluate(sys.argv[2:])


# --------------------------------------------------------------------------- for the merger experiment (merger.py)
def export_reid(out: Path) -> None:
    """The reviewer's re-identification answers as (camera, raw row, sync index) lists, for a script that runs
    under Autofit's interpreter and cannot import the engine."""
    ws, scene, by_name, constraints = load()
    rows = []
    for c in constraints:
        if c["kind"] not in ("same", "different") or c["detail"].get("task_type") != "reidentify" \
                or c["detail"].get("image_flag") or not c["a"] or not c["b"]:
            continue
        sides = [[(camera.camera, int(row), int(camera.t[row])) for camera, row in rows_of(by_name, keys)]
                 for keys in (c["a"], c["b"])]
        if all(sides):
            rows.append({"kind": c["kind"], "half": half_of(c), "a": sides[0], "b": sides[1]})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows), encoding="utf-8")
    print(len(rows), "re-identification answers written:", collections.Counter((r["kind"], r["half"]) for r in rows))


if __name__ == "__main__" and sys.argv[1] == "export-reid":
    export_reid(Path(sys.argv[2]))

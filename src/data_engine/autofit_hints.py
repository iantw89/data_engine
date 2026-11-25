"""What reviewers said, as hints for Autofit (its ``trackers/assignment_hints.py``).

Autofit tracks detection by detection and knows nothing of the answers people gave. Replayed with them it
stops making the mistakes they corrected, and - because a tracker carries its state forward - the detections
next to a correction come out right more often too (``experiments/autofit/REPLAY.md``: on answers the
tracker never saw, pairs judged "different" that it keeps apart went from 57% to 63% forward, 71% to 78%
backward; before two fixes of the tracker 53% to 69% and 75% to 86%). In the solve the effect on answers
it has not seen is within the spread between tracker runs: the solver applies the same answers itself.

The hints are three things:

* ``drop``   detections left out of the tracker's input: rejected by a reviewer (not a person, two people in
  one pose) and reported bad poses. (Whether a bad pose should stay in, to keep a track alive with two
  cameras, is an open question; they are left out.)
* ``group``  a label on detections that show one person: the judged detection and its **safe range** - the
  stretch of its single-camera raw tracklet around it in which the box overlaps no other box (by more than
  ``safe_overlap`` of its area) and no gap exceeds ``max_gap_frames``, never across a cut a person
  confirmed. A whole raw tracklet is not safe: of 162 judged pairs inside one raw tracklet that reviewers called
  different people, a whole-tracklet group would hold all 162, a safe range 7.
* ``different``  pairs of groups a reviewer called different people ("different", a confirmed cut).
  Detections a reviewer called the same person at one moment or along one raw tracklet share a group.
  Re-identification across a gap joins linked tracks, not detections, and gives no hint.

Nothing is forced: the tracker only never puts groups declared different into one track.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict

import numpy as np

from .solve import link_ranking
from .solve.scene import Scene
from .store import parse_det_key

WINDOW = 20  # sync frames per cut window (stages/solve.py)


def _rows(scene: Scene, keys) -> list[tuple[object, int]]:
    by_name = {camera.camera: camera for camera in scene.cameras}
    out = []
    for key in keys or []:
        try:
            name, frame, det = parse_det_key(key)
            out.append((by_name[name], int(by_name[name].detections.row(frame, det))))
        except (KeyError, ValueError):
            pass  # a policy key, or a camera that is not part of this scene
    return out


class SafeRanges:
    """Rows of every tracker raw tracklet in time order, and the safe range around a detection."""

    def __init__(self, scene: Scene, recipe: dict):
        self.scene, self.recipe = scene, recipe
        self.rows: dict[tuple[int, int], np.ndarray] = {}
        self._overlap: dict[int, dict[int, float]] = defaultdict(dict)
        for camera in scene.cameras:
            ok = np.flatnonzero((camera.raw_tracklet >= 0) & (camera.t >= 0))
            order = ok[np.lexsort((camera.t[ok], camera.raw_tracklet[ok]))]
            if not len(order):
                continue
            for part in np.split(order, np.flatnonzero(np.diff(camera.raw_tracklet[order])) + 1):
                self.rows[(camera.index, int(camera.raw_tracklet[part[0]]))] = part

    def _clear(self, camera, rows: np.ndarray) -> np.ndarray:
        cache = self._overlap[camera.index]
        missing = [int(row) for row in rows if int(row) not in cache]
        if missing:
            size = self.scene.workspace.dataset.cameras[camera.camera]
            quality = link_ranking.view_quality(camera, np.array(missing), (int(size.width), int(size.height)),
                                                self.scene.joint_peak, -1.0)
            for row, value in zip(missing, quality["overlap"]):
                cache[row] = float(value)
        return np.array([cache[int(row)] for row in rows]) <= float(self.recipe["safe_overlap"])

    def around(self, camera, row: int, cuts=()) -> np.ndarray:
        raw_tracklet = int(camera.raw_tracklet[row])
        if raw_tracklet < 0 or camera.t[row] < 0:
            return np.array([row])
        rows = self.rows[(camera.index, raw_tracklet)]
        times = camera.t[rows]
        lo, hi = 0, len(rows) - 1
        window = int(camera.t[row]) // WINDOW
        for cut in cuts:  # a confirmed change of person bounds every range
            if cut > window:
                hi = min(hi, int(np.searchsorted(times // WINDOW, cut)) - 1)
            else:
                lo = max(lo, int(np.searchsorted(times // WINDOW, cut)))
        at = int(np.flatnonzero(rows == row)[0])
        if not lo <= at <= hi:
            return np.array([row])
        clear = self._clear(camera, rows[lo:hi + 1])
        joined = np.diff(times[lo:hi + 1]) <= int(self.recipe["max_gap_frames"])
        i = j = at - lo
        if not clear[i]:
            return np.array([row])
        while i > 0 and clear[i - 1] and joined[i - 1]:
            i -= 1
        while j < len(clear) - 1 and clear[j + 1] and joined[j]:
            j += 1
        return rows[lo + i:lo + j + 1]


def build(scene: Scene, constraints: list[dict], recipe: dict) -> tuple[dict[str, np.ndarray], dict]:
    """Hint arrays for the Autofit worker (``--hints``) and a summary.

    ``constraints``: active human constraints as the database returns them (``kind``, ``a``, ``b``, ``detail``).
    Arrays: ``drop_<camera>`` (bool per raw row), ``group_<camera>`` (int64 per raw row, -1 none), ``different``
    (K, 2), ``bind`` (0: nothing is forced)."""
    ranges = SafeRanges(scene, recipe)
    cuts: dict[tuple[int, int], list[int]] = defaultdict(list)
    for c in constraints:
        if c["kind"] == "split" and c["b"]:
            for camera, row in _rows(scene, c["b"][:1]):
                if camera.raw_tracklet[row] >= 0 and camera.t[row] >= 0:
                    cuts[(camera.index, int(camera.raw_tracklet[row]))].append(int(camera.t[row]) // WINDOW)
    drop = {camera.camera: np.zeros(len(camera.kept), bool) for camera in scene.cameras}
    dropped = Counter()
    for c in constraints:
        if c["kind"] == "not_person":
            for camera, row in _rows(scene, c["a"]):
                if (c.get("detail") or {}).get("scope") == "detection" or camera.raw_tracklet[row] < 0:
                    drop[camera.camera][row] = True
                else:
                    drop[camera.camera][camera.raw_tracklet == camera.raw_tracklet[row]] = True
                dropped[(c.get("detail") or {}).get("problem") or "not_person"] += 1
        elif c["kind"] == "bad_pose":
            for camera, row in _rows(scene, c["a"]):
                drop[camera.camera][row] = True
                dropped["bad_pose"] += 1
    group = {camera.camera: np.full(len(camera.kept), -1, np.int64) for camera in scene.cameras}
    parent: list[int] = []

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def group_of(camera, row: int) -> int:
        reach = ranges.around(camera, row, cuts.get((camera.index, int(camera.raw_tracklet[row])), ()))
        held = group[camera.camera][reach]
        labels = {find(int(g)) for g in held[held >= 0]}
        if labels:
            label = min(labels)
            for other in labels:
                parent[other] = label
        else:
            label = len(parent)
            parent.append(label)
        group[camera.camera][reach] = label
        return label

    different: set[tuple[int, int]] = set()
    for c in constraints:
        if c["kind"] not in ("different", "split", "same", "duplicate") or not c["a"] or not c["b"]:
            continue
        a = [group_of(camera, row) for camera, row in _rows(scene, c["a"])]
        b = [group_of(camera, row) for camera, row in _rows(scene, c["b"])]
        if not a or not b:
            continue
        if c["kind"] in ("different", "split"):
            different.update((x, y) for x in a for y in b)
        elif (c.get("detail") or {}).get("task_type") != "reidentify":
            for x in a + b:  # one person at one moment or along one raw tracklet
                parent[find(x)] = find(a[0])
    for name in group:
        labelled = group[name] >= 0
        group[name][labelled] = [find(int(g)) for g in group[name][labelled]]
    resolved = {(find(x), find(y)) for x, y in different}
    contradictions = sum(1 for x, y in resolved if x == y)  # said both "same" and "different": no hint from it
    pairs = sorted({(min(x, y), max(x, y)) for x, y in resolved if x != y})
    arrays: dict[str, np.ndarray] = {"different": np.array(pairs, np.int64).reshape(-1, 2), "bind": np.array(0)}
    for name in group:
        arrays[f"group_{name}"] = group[name]
        arrays[f"drop_{name}"] = drop[name]
    summary = {"constraints": len(constraints), "detections_dropped": int(sum(d.sum() for d in drop.values())),
               "dropped_by_reason": dict(dropped),
               "groups": len({int(g) for values in group.values() for g in values[values >= 0]}),
               "detections_in_groups": int(sum((g >= 0).sum() for g in group.values())),
               "different_pairs": len(pairs), "said_same_and_different": contradictions}
    return arrays, summary


def digest(arrays: dict[str, np.ndarray]) -> str:
    """Content hash of a hint set (an input of the Autofit stage)."""
    h = hashlib.sha256()
    for name in sorted(arrays):
        h.update(name.encode())
        h.update(np.ascontiguousarray(arrays[name]).tobytes())
    return h.hexdigest()[:16]


def empty(arrays: dict[str, np.ndarray]) -> bool:
    """Nothing to tell the tracker."""
    return not any(arrays[name].any() for name in arrays if name.startswith("drop_")) and not len(arrays["different"])


def combine(forward: list[np.ndarray], backward: list[np.ndarray]) -> list[np.ndarray]:
    """One evidence id per detection from a forward and a backward pass (per camera, per raw row): two
    detections share an id only when BOTH passes have them in one track, so a 2D raw tracklet is cut wherever
    either pass changes person. A detection one of the passes did not track gets no id (it stays with the
    tracklet it is in). The ids mean the same in every camera.

    On the golden reference this removes about 40% of the forward pass's wrongly grouped observations
    (183 -> 105): the passes are about equally good and fail in different places."""
    span = max((int(b.max()) for b in backward if len(b)), default=-1) + 2
    pairs = []
    for f, b in zip(forward, backward):
        n = min(len(f), len(b))
        code = np.full(len(f), -1, np.int64)
        both = (np.asarray(f[:n]) >= 0) & (np.asarray(b[:n]) >= 0)
        code[:n][both] = np.asarray(f[:n], np.int64)[both] * span + np.asarray(b[:n], np.int64)[both]
        pairs.append(code)
    known = np.unique(np.concatenate([code[code >= 0] for code in pairs])) if pairs else np.empty(0, np.int64)
    return [np.where(code >= 0, np.searchsorted(known, code), -1).astype(np.int64) for code in pairs]

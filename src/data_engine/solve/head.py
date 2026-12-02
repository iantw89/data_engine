"""Head and tail: which detections are clear and matchable, what each open question puts at stake, how far the
head is settled, and how many people the solution could be.

Nothing in this module decides a label. It measures the current solution so that the tasks stage can ask the
questions about long, clear tracks first (``stages/tasks.py``, measured in the retired engine's experiments, git history before the prune).

head detection   a clear view (``solve/link_ranking.py``'s rule: most joints found, the box not cut by the image
                 border, not overlapped, tall enough) of a person seen by two or more cameras at that instant in
                 the current solution. A border-cut box is never head. Everything else is tail.
stake            the detections a question is about (below, per kind); ``n_head`` of them are head detections.
head question    enough head detections at stake (``RECIPE["head"]``: ``min_detections`` and ``min_share``), for
                 the kinds that decide who a long track is.
settled          a linked track no open identity question is about: it is not the track whose start is in question
                 (``identity_link``), not a party of an open swap check (``identity_swap``) and not one of the
                 tracks of a held answer (``identity_conflict``). Being offered as the *earlier* track in somebody
                 else's question does not unsettle it. A short track is settled as soon as its question is closed -
                 by a join or by "none of these" - so someone who walks out after a minute does not count against
                 the measure for being short.
head coverage    the share of head detections that lie in settled linked tracks. No number of people enters it.
people           a range, from the solution alone: at most its linked tracks; at least the fewest people that could
                 be all of them (``people_range``).

What is at stake, per kind of unknown (resolved through detection keys, so the same code reads a stored round):

  identity_link      every detection of the linked track whose start is in question (long fragments first)
  identity_swap      both linked tracks from the moment on, ``swap_window_s`` long; a head question only between
                     two linked tracks of ``long_identity_s`` or more
  identity_conflict  the linked tracks of the two tracks and of the judged images; always a head question
  answer_conflict    the linked tracks of the two tracks; a head question where it can be asked
  tracklet_purity    the stretch of the single-camera raw tracklet shown; a head question when the stretch lies in an
                     linked track with ``min_detections`` head detections (it protects the purity of a head track)
  association        the single-camera tracklet; unassigned: every tracklet of the chain; pose_ownership: the two poses
  policy questions (grouped fragments, outside coverage), calibration, alignment: class "policy", asked as before
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..store import parse_det_key
from . import link_ranking
from .scene import Scene

INCH = 0.0254
# questions about who a 3D track is
IDENTITY_KINDS = ("identity_link", "identity_swap", "identity_conflict", "answer_conflict")


@dataclass
class View:
    """What a solution says about every raw detection row, per camera index."""
    scene: Scene
    component: list[np.ndarray]  # component label per row, -1 = none
    linked_track: list[np.ndarray]  # linked track per row; -1 unless the component is a 3D track (seen by 2+ cameras)
    atom: list[np.ndarray] | None = None  # tracklet per row, -1 = untracked

    @classmethod
    def from_solved(cls, solved) -> "View":
        from . import recover

        scene, labels = solved.scene, solved.labels
        multi = np.zeros(labels.next_label() + 1, dtype=bool)
        for label, cameras in recover.camera_counts(scene, labels).items():
            multi[label] = len(cameras) >= 2
        linked_track = []
        for camera in scene.cameras:
            component = labels.label[camera.index]
            linked_track.append(np.where((component >= 0) & multi[np.clip(component, 0, None)],
                                     solved.linked_track_of_label[np.clip(component, 0, None)], -1).astype(np.int64))
        return cls(scene, [np.asarray(c) for c in labels.label], linked_track, [np.asarray(a) for a in labels.atom])

    @classmethod
    def from_round(cls, scene: Scene, round_dir: Path) -> "View":
        """The view of a stored round (``solution.npz``)."""
        with np.load(Path(round_dir) / "solution.npz") as solution:
            def per_camera(name: str, fill: int = -1):
                out = []
                for camera in scene.cameras:
                    full = np.full(len(camera.kept), fill, dtype=np.int64)
                    if f"{name}_{camera.camera}" in solution.files:
                        given = solution[f"{name}_{camera.camera}"]
                        full[:min(len(given), len(full))] = given[:len(full)]
                    out.append(full)
                return out

            has_atoms = any(name.startswith("atom_") for name in solution.files)
            return cls(scene, per_camera("component"), per_camera("identity"), per_camera("atom") if has_atoms else None)


def image_sizes(scene: Scene) -> list[tuple[int, int]]:
    cameras = scene.workspace.dataset.cameras
    return [(int(cameras[camera.camera].width), int(cameras[camera.camera].height)) for camera in scene.cameras]


def _overlap(boxes: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Largest share of each box covered by another box of the same instant (rows sorted by ``t``)."""
    n = len(boxes)
    out = np.zeros(n)
    if not n:
        return out
    starts, ends = np.searchsorted(t, t, side="left"), np.searchsorted(t, t, side="right")
    area = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1e-9)
    index = np.arange(n)
    for k in range(int((ends - starts).max())):
        partner = starts + k
        ok = (partner < ends) & (partner != index)
        if not ok.any():
            continue
        i, j = index[ok], partner[ok]
        w = np.minimum(boxes[i, 2], boxes[j, 2]) - np.maximum(boxes[i, 0], boxes[j, 0])
        h = np.minimum(boxes[i, 3], boxes[j, 3]) - np.maximum(boxes[i, 1], boxes[j, 1])
        np.maximum.at(out, i, np.clip(w, 0, None) * np.clip(h, 0, None) / area[i])
    return out


@dataclass
class Table:
    """Per camera index, one value per raw row (False / 0 outside the kept detections on the timeline)."""
    used: list[np.ndarray]  # kept and on the timeline
    clear: list[np.ndarray]
    cut: list[np.ndarray]  # the box touches the image border
    multi: list[np.ndarray]  # its component has detections in 2+ cameras at this instant
    head: list[np.ndarray]  # clear and multi
    reason: dict[str, int]  # head, and the tail by its first failing reason


def table(view: View, clear_recipe: dict, sizes: list[tuple[int, int]] | None = None) -> Table:
    """Which detections are head (``link_ranking``'s clear view, computed for every detection at once)."""
    scene = view.scene
    sizes = sizes or image_sizes(scene)
    span = int(scene.T) + 1
    keys = []
    for camera in scene.cameras:
        rows = camera.order
        label = view.component[camera.index][rows].astype(np.int64)
        keys.append(np.unique(label[label >= 0] * span + camera.t[rows][label >= 0]))
    every = np.concatenate(keys) if keys else np.zeros(0, np.int64)
    found, counts = np.unique(every, return_counts=True)
    shared = found[counts >= 2]  # (component, instant) with detections in two or more cameras
    out = Table([], [], [], [], [], {})
    reason = {name: 0 for name in ("head", "single_view", "border_cut", "small", "partial", "overlapped")}
    for camera in scene.cameras:
        rows = camera.order
        total = len(camera.kept)
        boxes = camera.detections.boxes[rows, :4].astype(np.float64)
        points = camera.detections.keypoints[rows]
        width, height = sizes[camera.index]
        inside = (points[:, :, 0] >= 0) & (points[:, :, 0] < width) & (points[:, :, 1] >= 0) & (points[:, :, 1] < height)
        border = float(clear_recipe["border_px"])
        quality = {
            "joints": ((points[:, :, 2] >= scene.joint_peak) & inside).sum(axis=1),
            "overlap": _overlap(boxes, camera.t[rows]),
            "cut": (boxes[:, 0] <= border) | (boxes[:, 1] <= border) | (boxes[:, 2] >= width - border)
                   | (boxes[:, 3] >= height - border),
            "height": boxes[:, 3] - boxes[:, 1]}
        clear = link_ranking.clear_view(quality, clear_recipe)
        label = view.component[camera.index][rows].astype(np.int64)
        multi = (label >= 0) & np.isin(label * span + camera.t[rows], shared)

        def full(values: np.ndarray) -> np.ndarray:
            array = np.zeros(total, dtype=bool)
            array[rows] = values
            return array

        used = np.zeros(total, dtype=bool)
        used[rows] = True
        out.used.append(used)
        out.clear.append(full(clear))
        out.cut.append(full(quality["cut"]))
        out.multi.append(full(multi))
        out.head.append(full(clear & multi))
        # the tail by its first failing reason, in the study's order (border-cut before the other image reasons:
        # the pose model fits a whole skeleton into what is visible, whatever the joint count says)
        left = np.ones(len(rows), dtype=bool)
        for name, failing in (("single_view", ~multi), ("border_cut", quality["cut"]),
                              ("small", quality["height"] < clear_recipe["min_height_px"]),
                              ("partial", quality["joints"] < clear_recipe["min_joints"]),
                              ("overlapped", quality["overlap"] > clear_recipe["max_overlap"])):
            reason[name] += int((left & failing).sum())
            left &= ~failing
        reason["head"] += int(left.sum())
    out.reason = reason
    return out


class Index:
    """Detections of the 3D linked tracks, sorted by linked track and time: counts and time windows per linked track."""

    def __init__(self, view: View, head: Table):
        self.view, self.head = view, head
        linked_track, t, is_head = [], [], []
        for camera in view.scene.cameras:
            rows = camera.order
            who = view.linked_track[camera.index][rows]
            keep = who >= 0
            linked_track.append(who[keep].astype(np.int64))
            t.append(camera.t[rows][keep].astype(np.int64))
            is_head.append(head.head[camera.index][rows][keep])
        linked_track = np.concatenate(linked_track) if linked_track else np.zeros(0, np.int64)
        t = np.concatenate(t) if t else np.zeros(0, np.int64)
        is_head = np.concatenate(is_head) if is_head else np.zeros(0, bool)
        order = np.lexsort((t, linked_track))
        self.linked_track, self.t, self.is_head = linked_track[order], t[order], is_head[order]
        self.ids, self.start, self.size = np.unique(self.linked_track, return_index=True, return_counts=True)
        self.n_head = np.add.reduceat(self.is_head.astype(np.int64), self.start) if len(self.ids) else np.zeros(0, np.int64)
        self.first = self.t[self.start] if len(self.ids) else np.zeros(0, np.int64)
        self.last = self.t[self.start + self.size - 1] if len(self.ids) else np.zeros(0, np.int64)
        self.position = {int(who): k for k, who in enumerate(self.ids)}
        self._cameras = {camera.camera: camera for camera in view.scene.cameras}

    def counts(self, who: int, lo: int | None = None, hi: int | None = None) -> tuple[int, int]:
        """(detections, head detections) of a linked track, optionally with sync index in [lo, hi]."""
        k = self.position.get(int(who))
        if k is None:
            return 0, 0
        a, b = int(self.start[k]), int(self.start[k] + self.size[k])
        if lo is not None or hi is not None:
            t = self.t[a:b]
            a, b = a + int(np.searchsorted(t, -1 if lo is None else lo, side="left")), \
                a + int(np.searchsorted(t, np.iinfo(np.int64).max if hi is None else hi, side="right"))
        return max(0, b - a), int(self.is_head[a:b].sum())

    def span_s(self, who: int) -> float:
        k = self.position.get(int(who))
        return 0.0 if k is None else float(self.last[k] - self.first[k]) / 10.0

    def row(self, key: str) -> tuple[int, int] | None:
        """(camera index, raw row) of a detection key, or None when it is not a detection of this scene."""
        try:
            name, frame, det = parse_det_key(key)
            camera = self._cameras[name]
            return camera.index, int(camera.detections.row(frame, det))
        except (KeyError, ValueError, IndexError):
            return None

    def rows(self, keys) -> list[tuple[int, int]]:
        return [found for found in (self.row(key) for key in keys or []) if found is not None]

    def linked_tracks(self, keys) -> list[int]:
        """Linked tracks of the detections named, most frequent first."""
        found: dict[int, int] = {}
        for camera_index, row in self.rows(keys):
            who = int(self.view.linked_track[camera_index][row])
            if who >= 0:
                found[who] = found.get(who, 0) + 1
        return [who for who, _ in sorted(found.items(), key=lambda item: -item[1])]


def _tracklet_rows(index: Index, keys) -> dict[int, np.ndarray]:
    """Rows per camera index of the tracklets (atoms) the detections named lie in; the detections
    themselves where a row has no tracklet."""
    view = index.view
    out: dict[int, list] = {}
    for camera_index, row in index.rows(keys):
        camera = view.scene.cameras[camera_index]
        atom = int(view.atom[camera_index][row]) if view.atom is not None else -1
        rows = np.flatnonzero((view.atom[camera_index] == atom) & (camera.t >= 0) & camera.kept) if atom >= 0 \
            else np.array([row], np.int64)
        out.setdefault(camera_index, []).append(rows)
    return {camera_index: np.unique(np.concatenate(parts)) for camera_index, parts in out.items()}


def _is_policy(kind: str, detail: dict) -> bool:
    return bool(kind in ("calibration", "alignment", "stream_layout") or detail.get("policy") or detail.get("policy_question"))


def annotate(unknowns: dict[str, list[dict]], view: View, head: Table, recipe: dict, index: Index | None = None) -> dict:
    """Give every unknown its ``detail["head"]`` = ``{"n_head", "n_stake", "share", "class"}`` (class: head, tail or
    policy), single-camera tracklets their ``detail["triage"]`` (how much of the tracklet is cut by the image border and
    where it is in the image), and return which linked tracks open questions are about:
    ``{"unsettled": linked tracks named by an identity question, "open_head": those named by a head question}``."""
    index = index or Index(view, head)
    scene = view.scene
    sizes = image_sizes(scene)
    minimum, share = int(recipe["min_detections"]), float(recipe["min_share"])
    unsettled, open_head = set(), set()

    def classed(n_head: int, n_stake: int) -> str:
        return "head" if n_head >= minimum and n_head >= share * max(n_stake, 1) else "tail"

    def tally(rows_by_camera: dict[int, np.ndarray]) -> tuple[int, int]:
        n = sum(int(head.used[c][rows].sum()) for c, rows in rows_by_camera.items())
        return n, sum(int(head.head[c][rows].sum()) for c, rows in rows_by_camera.items())

    for kind, items in unknowns.items():
        for unknown in items:
            detail = unknown.setdefault("detail", {})
            subject = str(unknown.get("subject", ""))
            anchor = subject.split(":", 1)[1].split("|") if ":" in subject else []
            named: list[int] = []
            n_stake = n_head = 0
            kind_class = None
            if _is_policy(kind, detail):
                kind_class = "policy"
                if kind == "identity_link":  # the short tracks asked about as a group: each start is still open
                    named = index.linked_tracks(detail.get("member_keys") or detail.get("reference_keys"))
                    for who in named:
                        n, h = index.counts(who)
                        n_stake, n_head = n_stake + n, n_head + h
            elif kind == "identity_link":
                named = (index.linked_tracks(anchor[:1]) or index.linked_tracks(detail.get("reference_keys")))[:1]
                if named:
                    n_stake, n_head = index.counts(named[0])
            elif kind == "identity_swap":
                first = index.linked_tracks(detail.get("reference_keys"))[:1] or index.linked_tracks(detail.get("after_a_keys"))[:1]
                second = [who for who in index.linked_tracks((detail.get("after_b_keys") or []) + (detail.get("before_b_keys") or []))
                          if who not in first][:1]
                named = first + second
                start = int((detail.get("span_t") or [detail.get("t") or 0])[0])
                for who in named:
                    n, h = index.counts(who, start, start + int(round(float(recipe["swap_window_s"]) * 10)))
                    n_stake, n_head = n_stake + n, n_head + h
                long_enough = bool(named) and all(index.span_s(who) >= float(recipe["long_identity_s"]) for who in named)
                kind_class = classed(n_head, n_stake) if long_enough else "tail"
            elif kind == "identity_conflict":
                keys = list(detail.get("reference_keys") or []) + [key for candidate in detail.get("candidates") or []
                                                                   for key in candidate.get("keys") or []]
                named = index.linked_tracks(keys)
                for who in named:
                    n, h = index.counts(who)
                    n_stake, n_head = n_stake + n, n_head + h
                kind_class = "head"  # a held human answer about two tracks: always asked with the head
            elif kind == "answer_conflict":
                # A reviewer's "same" between two tracks is held by a reviewer's "different": both tracks are open.
                named = index.linked_tracks(detail.get("keys"))
                for who in named:
                    n, h = index.counts(who)
                    n_stake, n_head = n_stake + n, n_head + h
                kind_class = "tail" if detail.get("not_askable") else "head"  # asked with the head, like the above
            elif kind == "tracklet_purity":
                rows = index.rows(detail.get("keys") or anchor)
                if rows:
                    camera_index = rows[0][0]
                    camera = scene.cameras[camera_index]
                    source = getattr(camera, "source_raw_tracklet", camera.raw_tracklet)
                    raw_tracklet = int(source[rows[0][1]])
                    times = [int(camera.t[row]) for c, row in rows if c == camera_index]
                    stretch = np.flatnonzero((source == raw_tracklet) & (camera.t >= min(times)) & (camera.t <= max(times)) & camera.kept) \
                        if raw_tracklet >= 0 else np.array([row for _, row in rows], np.int64)
                    n_stake, n_head = tally({camera_index: stretch})
                    who = view.linked_track[camera_index][stretch]
                    protects = [int(i) for i in np.unique(who[who >= 0])]
                    kind_class = "head" if any(index.counts(i)[1] >= minimum for i in protects) else "tail"
            elif kind == "association":
                n_stake, n_head = tally(_tracklet_rows(index, anchor[:1] or detail.get("reference_keys")))
            elif kind == "unassigned":
                tracklets = _tracklet_rows(index, detail.get("member_keys") or detail.get("reference_keys"))
                n_stake, n_head = tally(tracklets)
                cut = sum(int(head.cut[c][rows].sum()) for c, rows in tracklets.items())
                total = sum(len(rows) for rows in tracklets.values())
                if total:
                    c, rows = next(iter(tracklets.items()))
                    boxes = scene.cameras[c].detections.boxes[rows, :4].astype(np.float64)
                    width, height = sizes[c]
                    detail["triage"] = {
                        "detections": int(total), "border_cut": int(cut), "border_cut_share": round(cut / total, 3),
                        # where the tracklet is in its camera's image (centre and box height, as shares of the image)
                        "place": [round(float(np.median((boxes[:, 0] + boxes[:, 2]) / 2) / width), 4),
                                  round(float(np.median((boxes[:, 1] + boxes[:, 3]) / 2) / height), 4),
                                  round(float(np.median(boxes[:, 3] - boxes[:, 1]) / height), 4)]}
            elif kind == "pose_ownership":
                rows_by_camera: dict[int, list] = {}
                for c, row in index.rows(detail.get("keys") or anchor):
                    rows_by_camera.setdefault(c, []).append(row)
                n_stake, n_head = tally({c: np.array(rows, np.int64) for c, rows in rows_by_camera.items()})
            elif kind == "pose_quality":
                found = index.row(detail.get("key") or (anchor[0] if anchor else ""))
                if found is not None:
                    n_stake, n_head = tally({found[0]: np.array([found[1]], np.int64)})
            kind_class = kind_class or classed(n_head, n_stake)
            detail["head"] = {"n_head": int(n_head), "n_stake": int(n_stake),
                              "share": round(n_head / n_stake, 3) if n_stake else 0.0, "class": kind_class}
            if kind in IDENTITY_KINDS:
                unsettled.update(named)
                if kind_class == "head":
                    open_head.update(named)
    return {"unsettled": unsettled, "open_head": open_head}


def people_range(index: Index, tracks: tuple[np.ndarray, np.ndarray, np.ndarray], different: list, recipe: dict) -> dict:
    """How many people the 3D linked tracks of this solution could be, as a range.

    At most: every linked track is a person of its own. At least: the fewest people that could be all of them. Two
    linked tracks can be one person unless they are measured at the same instants in different places
    (``temporal.apart_min_common`` / ``apart_m``, the engine's own "two people" test), a reviewer called them
    different people, or the later one starts farther from where the earlier one ended than anybody moves in the
    time between (``temporal.max_speed_mps`` and ``slack_m``). People are then chains of linked tracks in order of
    first appearance, each next to the one before allowed; the fewest chains covering all linked tracks is the
    lower bound (a minimum path cover: linked tracks minus a maximum matching of "could continue as").

    It is a lower bound because every true person is such a chain. It ignores the engine's 120 s window for
    offering link candidates on purpose: someone can leave and come back later, so two tracks minutes apart can
    still be one person. People seen by one camera only have no linked track and are not counted at either end.
    The range narrows from both sides as questions are answered: a join removes a linked track, a "different"
    (or "none of these") removes a way two linked tracks could be one person.

    ``tracks``: (linked track, sync index, root in inches) per measured position. ``different``: pairs of linked tracks
    reviewers called different people."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    temporal = recipe["temporal"]
    ids = index.ids
    n = len(ids)
    result = {"upper": int(n), "lower": int(n), "identities_with_head": int((index.n_head > 0).sum()) if n else 0,
              "at_once_max": 0, "pairs": {"measured_apart": 0, "called_different": 0, "out_of_reach": 0}}
    if n == 0:
        return result
    linked_track, t, root = (np.asarray(part) for part in tracks)
    known = np.isfinite(root[:, 0]) & np.isin(linked_track, ids) & (t >= 0)
    linked_track, t, root = linked_track[known].astype(np.int64), t[known].astype(np.int64), root[known].astype(np.float64)
    slot = np.searchsorted(ids, linked_track)
    order = np.lexsort((t, slot))
    slot, t, root = slot[order], t[order], root[order]
    keep = np.ones(len(slot), dtype=bool)
    keep[1:] = (slot[1:] != slot[:-1]) | (t[1:] != t[:-1])  # one position per linked track and instant
    slot, t, root = slot[keep], t[keep], root[keep]
    bounds = np.searchsorted(slot, np.arange(n + 1))
    if len(t):
        result["at_once_max"] = int(np.unique(t, return_counts=True)[1].max())
    span = int(t.max()) + 1 if len(t) else 1
    presence = csr_matrix((np.ones(len(slot), np.int32), (slot, t)), shape=(n, span))
    common = (presence @ presence.T).tocoo()
    blocked = np.zeros((n, n), dtype=bool)
    minimum, apart_m = int(temporal.get("apart_min_common", 5)), float(temporal.get("apart_m", 0.5))
    for i, j, count in zip(common.row, common.col, common.data):
        if i >= j or count < minimum:
            continue
        ti, tj = t[bounds[i]:bounds[i + 1]], t[bounds[j]:bounds[j + 1]]
        _, ia, ib = np.intersect1d(ti, tj, return_indices=True)
        distance = float(np.median(np.linalg.norm(root[bounds[i]:bounds[i + 1]][ia] - root[bounds[j]:bounds[j + 1]][ib], axis=1)))
        if distance * INCH > apart_m:
            blocked[i, j] = blocked[j, i] = True
            result["pairs"]["measured_apart"] += 1
    for a, b in different:
        i, j = index.position.get(int(a)), index.position.get(int(b))
        if i is not None and j is not None and i != j and not blocked[i, j]:
            blocked[i, j] = blocked[j, i] = True
            result["pairs"]["called_different"] += 1
    # Could j continue i? In order of first appearance; where i has ended before j starts, j must be within reach.
    first = index.first
    has = bounds[1:] > bounds[:-1]
    end_t = np.where(has, t[np.clip(bounds[1:] - 1, 0, max(len(t) - 1, 0))] if len(t) else 0, -1)
    start_t = np.where(has, t[np.clip(bounds[:-1], 0, max(len(t) - 1, 0))] if len(t) else 0, -1)
    end_xy = root[np.clip(bounds[1:] - 1, 0, max(len(t) - 1, 0))] if len(t) else np.zeros((n, 3))
    start_xy = root[np.clip(bounds[:-1], 0, max(len(t) - 1, 0))] if len(t) else np.zeros((n, 3))
    earlier = (first[:, None] < first[None, :]) | ((first[:, None] == first[None, :]) & (np.arange(n)[:, None] < np.arange(n)[None, :]))
    allowed = earlier & ~blocked
    after = has[:, None] & has[None, :] & (end_t[:, None] < start_t[None, :])  # i's last position precedes j's first
    gap_s = (start_t[None, :] - end_t[:, None]) / 10.0
    distance_m = np.linalg.norm(end_xy[:, None, :] - start_xy[None, :, :], axis=2) * INCH
    out_of_reach = after & (distance_m > float(temporal["max_speed_mps"]) * gap_s + float(temporal["slack_m"]))
    result["pairs"]["out_of_reach"] = int((allowed & out_of_reach).sum())
    allowed &= ~out_of_reach
    matching = maximum_bipartite_matching(csr_matrix(allowed), perm_type="column")
    result["lower"] = int(n - (matching >= 0).sum())
    return result


def coverage(index: Index, head: Table, named: dict, recipe: dict, people: dict | None = None) -> dict:
    """How far the head is settled (module docstring). ``named``: what ``annotate`` returned."""
    total = int(sum(int(part.sum()) for part in head.head))
    used = int(sum(int(part.sum()) for part in head.used))
    ids = [int(who) for who in index.ids]
    counts = {who: int(n) for who, n in zip(ids, index.n_head)}
    unsettled, open_head = set(named["unsettled"]), set(named["open_head"])
    settled = sum(n for who, n in counts.items() if who not in unsettled)
    in_open_head = sum(n for who, n in counts.items() if who in open_head)
    in_open_other = sum(n for who, n in counts.items() if who in unsettled and who not in open_head)

    def share(value: int) -> float:
        return round(value / total, 4) if total else 0.0

    spans = {who: index.span_s(who) for who in ids}
    largest = sorted(counts.values(), reverse=True)
    result = {
        "detections": used, "head": total, "head_share": round(total / used, 4) if used else 0.0, "by_reason": head.reason,
        "identities": len(ids), "identities_settled": sum(1 for who in ids if who not in unsettled),
        "settled": int(settled), "settled_share": share(settled),
        "open_head": int(in_open_head), "open_head_share": share(in_open_head),
        "open_other": int(in_open_other), "open_other_share": share(in_open_other),
        # for comparison with the head-first study; neither enters the gate
        "in_identities_of": {f"{int(seconds)}s": share(sum(n for who, n in counts.items() if spans[who] >= seconds))
                             for seconds in recipe["long_s"]},
    }
    if people:
        result["in_largest"] = {f"{k} (people, {end} bound)": share(sum(largest[:k])) for end, k in
                                (("lower", people["lower"]), ("upper", people["upper"]))}
    return result


def measure(view: View, unknowns: dict[str, list[dict]], tracks: tuple[np.ndarray, np.ndarray, np.ndarray],
            different_rows: list, recipe: dict) -> dict:
    """Everything the solve stage records about the head: annotates ``unknowns`` in place and returns the
    ``head`` block of ``solve.json``. ``different_rows``: ``Constraints.different`` (pairs of lists of
    (camera index, row)); ``recipe``: the whole ``RECIPE``."""
    head_recipe = recipe["head"]
    head = table(view, recipe["link_ranking"])
    index = Index(view, head)
    named = annotate(unknowns, view, head, head_recipe, index)
    pairs = set()
    for first, second in different_rows:
        a = {int(view.linked_track[c][r]) for c, r in first} - {-1}
        b = {int(view.linked_track[c][r]) for c, r in second} - {-1}
        pairs.update((i, j) for i in a for j in b if i != j)
    people = people_range(index, tracks, sorted(pairs), recipe)
    result = coverage(index, head, named, head_recipe, people)
    classes: dict[str, dict[str, int]] = {}
    for kind, items in unknowns.items():
        for unknown in items:
            info = unknown["detail"]["head"]
            entry = classes.setdefault(info["class"], {"unknowns": 0, "n_head": 0})
            entry["unknowns"] += 1
            entry["n_head"] += info["n_head"]
            entry.setdefault("by_kind", {})
            entry["by_kind"][kind] = entry["by_kind"].get(kind, 0) + 1
    result.update({
        "people": people, "open_unknowns": classes, "open_head_unknowns": classes.get("head", {}).get("unknowns", 0),
        "definition": {"clear_view": {name: recipe["link_ranking"][name] for name in
                                      ("min_joints", "max_overlap", "min_height_px", "border_px")},
                       "multi_view": "the detection's component has detections in 2+ cameras at that instant",
                       "head_question": head_recipe}})
    return result

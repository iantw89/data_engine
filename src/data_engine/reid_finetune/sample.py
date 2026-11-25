"""The training detections of a recording and what the engine knows about them (no label is invented).

    same        detections of one linked track of the solution - only detections clear enough to trust that the box
                shows this person (``RECIPE["reid_finetune"]["gate"]``: joints found, little overlap, tall enough);
    different   two linked tracks SEEN APART at the same time (``solve/same_time.py``): measured apart - both have a
                3D position at ``apart_min_common`` common instants or more and the median distance between them
                exceeds ``apart_m`` (``RECIPE["temporal"]``, the solve's own test) - or apart in a view by more
                than ``apart_heights`` body heights; and linked tracks a reviewer called different;
    unknown     the rest. Two linked tracks that never coexist may be one person whose track broke. Two linked tracks
                tracked at the same time (``Sample.overlap``) that are not seen apart may be one person
                tracked twice - by cameras whose views the association did not merge (owner, 2026-11-23:
                "overlapping tracks can be legitimate if the cameras that saw the tracks aren't the same"; the
                numbers: ``experiments/identity_rules/RESULTS.md``). Never a negative.
                (An hour of gym has a few dozen people and, early on, hundreds of linked tracks: most pairs are unknown.)

A join made by a machine rule is not knowledge either (owner, 2026-11-23: "Let's not use a machine-joined track as
feedback"): linked tracks that such a join holds together (the solve records the source of every link) are cut back
into the parts people and geometry vouch for (``without_machine_joins``); the parts are unknown to each other -
never positives, never negatives.

Detections a reviewer reported on are left out (``untrusted_rows``): a wrong pose, the worse pose of a duplicate,
not a person, or an image flagged as somebody else than its group. A box cut by the image border is kept when it
passes the gate: its linked track is as reliable as any other (golden: 4,986 of 4,987 right), and partial views are
what the model meets later (``experiments/reid_finetune/REPORT.md`` section 6).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..solve import link_ranking


@dataclass
class Sample:
    picked: np.ndarray  # (n, 4) int64: camera index, detection row, linked track, sync index
    ids: np.ndarray  # (classes,) linked track of each class; class of a detection = position of its linked track here
    different: np.ndarray  # (classes, classes) bool: known to be two people
    # (classes, classes) bool: tracked at ``coexist_frames`` or more common instants - whoever they are. Without
    # 3D positions (``track_root`` not given: experiments written before 2026-11-23) this IS ``different``.
    overlap: np.ndarray | None = None
    # (classes, classes) float32: median distance in metres over the common measured instants, NaN where there
    # are fewer than ``apart_min_common`` of them (or no positions were given)
    distance: np.ndarray | None = None
    heights: np.ndarray | None = None  # (classes, classes) float32: the gap in a view, in body heights, or NaN

    @property
    def label(self) -> np.ndarray:
        return np.searchsorted(self.ids, self.picked[:, 2])

    def counts(self) -> dict:
        n = len(self.ids)
        found = {"crops": int(len(self.picked)), "identities": int(n),
                 "pairs_known_different": int(self.different.sum() // 2), "pairs": int(n * (n - 1) // 2)}
        if self.overlap is not None and self.distance is not None:
            found["pairs_tracked_at_the_same_time"] = int(self.overlap.sum() // 2)
        return found


def untrusted_rows(constraints) -> dict[int, np.ndarray]:
    """Rows per camera index that a reviewer's answers say not to learn from (``solve.pipeline.Constraints``)."""
    rows: dict[int, set] = {}
    single = list(constraints.bad_pose) + list(constraints.demoted) + list(constraints.not_person)
    for image, _rest in constraints.flagged:  # "someone else": not the person its group shows
        single += list(image)
    for camera, row in single:
        rows.setdefault(int(camera), set()).add(int(row))
    return {camera: np.array(sorted(found), np.int64) for camera, found in rows.items()}


def rule_closed_rows(scene, keys, round_dir: Path | None = None) -> dict[int, np.ndarray]:
    """Rows per camera index of the single-camera tracklets a machine rule closed as "a person seen by one camera,
    identity unknown" (``tasks/triage_rule.py``; ``keys``: the detection keys of its closures). The rule says
    nothing about who they are, so they are never training labels. They carry no linked track today (``choose`` only
    takes detections of 3D linked tracks); this keeps them out whatever a later solution does with them."""
    from ..tasks import triage_rule

    atoms = None
    if round_dir is not None and (Path(round_dir) / "solution.npz").is_file():
        with np.load(Path(round_dir) / "solution.npz") as solution:
            if all(f"atom_{camera.camera}" in solution.files for camera in scene.cameras):
                atoms = [solution[f"atom_{camera.camera}"] for camera in scene.cameras]
    return triage_rule.closed_rows(scene, keys, atoms)


def merge_rows(*parts: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """Union of rows per camera index."""
    rows: dict[int, set] = {}
    for part in parts:
        for camera, found in (part or {}).items():
            rows.setdefault(int(camera), set()).update(int(row) for row in found)
    return {camera: np.array(sorted(found), np.int64) for camera, found in rows.items()}


def image_sizes(scene) -> list[tuple[int, int]]:
    cameras = scene.workspace.dataset.cameras
    return [(int(cameras[c.camera].width), int(cameras[c.camera].height)) for c in scene.cameras]


def without_machine_joins(linked_track_of: list[np.ndarray], component_of: list[np.ndarray], track_linked_track: np.ndarray,
                          track_component: np.ndarray, links: list[dict]) -> tuple[list[np.ndarray], np.ndarray, dict[int, int]]:
    """The linked tracks as people and geometry vouch for them: every linked track that a machine join holds together is
    cut back into its parts. ``links``: the accepted identity links of the solve (``{"from", "to", "source"}``
    between components; ``solve.json``). A part is a set of the linked track's COMPONENTS (one person observed
    continuously - the association's geometry) connected by the links that are NOT a machine rule's: the solve's
    own motion links and reviewers' answers. Returns the new ``linked_track_of``, the new ``track_linked_track`` and
    ``{new linked track: the linked track it was cut from}``; linked tracks without a machine join keep their number.

    The parts of one linked track are unknown to each other: they get numbers of their own, so they are never
    positives, and ``choose`` calls two linked tracks different only on evidence (measured apart, a reviewer's
    answer), so they are never negatives either. (Owner, 2026-11-23: "Let's not use a machine-joined track as
    feedback.")"""
    def is_machine(link: dict) -> bool:
        return str(link.get("source", "")).startswith("machine:")

    linked_track_of = [np.array(linked_track, np.int64) for linked_track in linked_track_of]
    track_linked_track = np.array(track_linked_track, np.int64)
    machine = [(int(link["from"]), int(link["to"])) for link in links if is_machine(link)]
    if not machine:
        return linked_track_of, track_linked_track, {}
    parent: dict[int, int] = {}

    def find(k: int) -> int:
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for link in links:
        if not is_machine(link):
            parent[find(int(link["from"]))] = find(int(link["to"]))
    track_component = np.asarray(track_component, np.int64)
    linked_track_of_component: dict[int, int] = {}
    for linked_track, component in zip(track_linked_track, track_component):
        if linked_track >= 0:
            linked_track_of_component.setdefault(int(component), int(linked_track))
    for camera in range(len(linked_track_of)):
        component = np.asarray(component_of[camera], np.int64)
        rows = np.flatnonzero((linked_track_of[camera] >= 0) & (component >= 0))
        for linked_track, label in zip(linked_track_of[camera][rows], component[rows]):
            linked_track_of_component.setdefault(int(label), int(linked_track))
    touched = sorted({linked_track_of_component[c] for pair in machine for c in pair if c in linked_track_of_component})
    fresh = max([int(linked_track.max()) for linked_track in linked_track_of if len(linked_track)]
                + [int(track_linked_track.max()) if len(track_linked_track) else -1]) + 1
    number: dict[tuple[int, int], int] = {}  # (linked track, part) -> new linked track
    origin: dict[int, int] = {}

    def part(linked_track: int, component: int) -> int:
        nonlocal fresh
        key = (linked_track, find(component))
        if key not in number:
            number[key] = fresh
            origin[fresh] = linked_track
            fresh += 1
        return number[key]

    for camera in range(len(linked_track_of)):
        component = np.asarray(component_of[camera], np.int64)
        for row in np.flatnonzero(np.isin(linked_track_of[camera], touched)):
            # a detection of the linked track that lies in no component has nothing that vouches for it: not trained on
            linked_track_of[camera][row] = part(int(linked_track_of[camera][row]), int(component[row])) if component[row] >= 0 else -1
    for row in np.flatnonzero(np.isin(track_linked_track, touched)):
        track_linked_track[row] = part(int(track_linked_track[row]), int(track_component[row]))
    return linked_track_of, track_linked_track, origin


def choose(scene, linked_track_of: list[np.ndarray], track_linked_track: np.ndarray, track_t: np.ndarray, recipe: dict, *,
           seed: int = 0, exclude: dict[int, np.ndarray] | None = None, human_different=(),
           t_range: tuple[int, int] | None = None, sizes=None, track_root: np.ndarray | None = None,
           track_rows: np.ndarray | None = None) -> Sample:
    """``identity_of[camera index]``: linked track per detection row (-1 = none). ``track_linked_track`` / ``track_t``: the
    3D tracks (linked track and sync index per measured position). ``exclude[camera index]``: rows never trained on.
    ``human_different``: pairs (a, b) of lists of (camera index, row) a reviewer called different people
    (``Constraints.different``). ``t_range``: only sync indices lo <= t < hi are used (experiments that hold out
    a part of the recording). ``track_root``: the 3D position of every row of the tracks (inches, NaN = none),
    ``track_rows``: its detection row per camera (-1 = none): two linked tracks are then different when they are SEEN
    APART (``solve/same_time.py``), not merely tracked at the same time; without ``track_root`` (experiments
    written before 2026-11-23) every pair with ``coexist_frames`` common instants is different."""
    sizes = sizes or image_sizes(scene)
    gate = dict(recipe["gate"])
    step = int(recipe["step_frames"])
    picked = []
    for camera in scene.cameras:
        linked_track = np.asarray(linked_track_of[camera.index])
        rows = np.flatnonzero((linked_track >= 0) & (camera.t >= 0) & (camera.t % step == 0) & camera.kept)
        if t_range is not None:
            rows = rows[(camera.t[rows] >= t_range[0]) & (camera.t[rows] < t_range[1])]
        if exclude is not None and camera.index in exclude:
            rows = rows[~np.isin(rows, exclude[camera.index])]
        if not len(rows):
            continue
        quality = link_ranking.view_quality(camera, rows, sizes[camera.index], scene.joint_peak, 4.0)
        quality["cut"] = np.zeros(len(rows), bool)  # a person cut by the image border is still that person
        rows = rows[link_ranking.clear_view(quality, gate)]
        picked.append(np.stack([np.full(len(rows), camera.index), rows, linked_track[rows], camera.t[rows]], axis=1))
    picked = np.concatenate(picked).astype(np.int64) if picked else np.zeros((0, 4), np.int64)
    rng = np.random.default_rng(seed)
    if len(picked) > int(recipe["max_crops"]):
        picked = picked[np.sort(rng.choice(len(picked), int(recipe["max_crops"]), replace=False))]
    ids = np.unique(picked[:, 2])
    track_linked_track, track_t = np.asarray(track_linked_track, np.int64), np.asarray(track_t, np.int64)
    known = np.isin(track_linked_track, ids) & (track_t >= 0)
    if t_range is not None:
        known &= (track_t >= t_range[0]) & (track_t < t_range[1])
    distance = heights = None
    if track_root is None:
        track_linked_track, track_t = track_linked_track[known], track_t[known]
        presence = np.zeros((len(ids), int(track_t.max()) + 1 if len(track_t) else 1), np.float32)
        presence[np.searchsorted(ids, track_linked_track), track_t] = 1.0
        overlap = (presence @ presence.T) >= int(recipe["coexist_frames"])
        np.fill_diagonal(overlap, False)
        different = overlap.copy()
    else:
        from ..config import RECIPE
        from ..solve import same_time

        temporal = RECIPE["temporal"]
        found = same_time.measure(scene, track_linked_track[known], track_t[known],
                                  None if track_rows is None else np.asarray(track_rows)[known],
                                  np.asarray(track_root)[known], ids, coexist_frames=int(recipe["coexist_frames"]),
                                  min_common=int(temporal["apart_min_common"]), apart_m=float(temporal["apart_m"]),
                                  apart_heights=recipe.get("apart_heights"))
        overlap, distance, heights, different = found.overlap, found.distance, found.heights, found.apart.copy()
    position = {int(linked_track): k for k, linked_track in enumerate(ids)}
    for group_a, group_b in human_different:
        first = {position.get(int(linked_track_of[camera][row])) for camera, row in group_a} - {None}
        second = {position.get(int(linked_track_of[camera][row])) for camera, row in group_b} - {None}
        for i in first:
            for j in second - {i}:
                different[i, j] = different[j, i] = True
    np.fill_diagonal(different, False)
    return Sample(picked, ids, different, overlap, distance, heights)


def from_round(scene, round_dir: Path, recipe: dict, **options) -> Sample:
    """The sample of a solved round (its ``solution.npz``, ``tracks3d.npz`` and ``solve.json``). Linked tracks that a
    machine join holds together are cut back into what people and geometry vouch for (``without_machine_joins``)."""
    round_dir = Path(round_dir)
    with np.load(round_dir / "solution.npz") as solution:
        linked_track_of = [solution[f"identity_{camera.camera}"] for camera in scene.cameras]
        component_of = [solution[f"component_{camera.camera}"] for camera in scene.cameras]
    with np.load(round_dir / "tracks3d.npz") as tracks:
        linked_track, t, root, component = tracks["identity"], tracks["t"], tracks["root"], tracks["component"]
        rows = tracks["rows"] if "rows" in tracks.files else None
    links = []
    if (round_dir / "solve.json").is_file():
        links = json.loads((round_dir / "solve.json").read_text(encoding="utf-8")).get("links") or []
    linked_track_of, linked_track, _cut = without_machine_joins(linked_track_of, component_of, linked_track, component, links)
    return choose(scene, linked_track_of, linked_track, t, recipe, track_root=root, track_rows=rows, **options)

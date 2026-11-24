"""The training detections of a recording and what the engine knows about them (no label is invented).

    same        detections of one identity of the solution - only detections clear enough to trust that the box
                shows this person (``RECIPE["reid_finetune"]["gate"]``: joints found, little overlap, tall enough);
    different   two identities MEASURED APART at the same time - both have a 3D position at ``apart_min_common``
                common instants or more and the median distance between them exceeds ``apart_m``
                (``RECIPE["temporal"]``, the solve's own test: ``solve.identity.measured_apart``) - and identities
                a reviewer called different;
    unknown     the rest. Two identities that never coexist may be one person whose track broke. Two identities
                tracked at the same time (``Sample.overlap``) that are not measured apart may be one person
                tracked twice - by cameras whose views the association did not merge (owner, 2026-11-23:
                "overlapping tracks can be legitimate if the cameras that saw the tracks aren't the same"; the
                numbers: ``experiments/identity_rules/RESULTS.md``). Never a negative.
                (An hour of gym has a few dozen people and, early on, hundreds of identities: most pairs are unknown.)

A join made by a machine rule is not knowledge either (owner, 2026-11-23: "Let's not use a machine-joined track as
feedback"): identities that such a join holds together (the solve records the source of every link) are cut back
into the parts people and geometry vouch for (``without_machine_joins``); the parts are unknown to each other -
never positives, never negatives.

Detections a reviewer reported on are left out (``untrusted_rows``): a wrong pose, the worse pose of a duplicate,
not a person, or an image flagged as somebody else than its group. A box cut by the image border is kept when it
passes the gate: its identity is as reliable as any other (golden: 4,986 of 4,987 right), and partial views are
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
    picked: np.ndarray  # (n, 4) int64: camera index, detection row, identity, sync index
    ids: np.ndarray  # (classes,) identity of each class; class of a detection = position of its identity here
    different: np.ndarray  # (classes, classes) bool: known to be two people
    # (classes, classes) bool: tracked at ``coexist_frames`` or more common instants - whoever they are. Without
    # 3D positions (``track_root`` not given: experiments written before 2026-11-23) this IS ``different``.
    overlap: np.ndarray | None = None
    # (classes, classes) float32: median distance in metres over the common measured instants, NaN where there
    # are fewer than ``apart_min_common`` of them (or no positions were given)
    distance: np.ndarray | None = None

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
    """Rows per camera index of the single-camera pieces a machine rule closed as "a person seen by one camera,
    identity unknown" (``tasks/triage_rule.py``; ``keys``: the detection keys of its closures). The rule says
    nothing about who they are, so they are never training labels. They carry no identity today (``choose`` only
    takes detections of 3D identities); this keeps them out whatever a later solution does with them."""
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


def measured_distance(track_identity: np.ndarray, track_t: np.ndarray, track_root: np.ndarray, ids: np.ndarray,
                      pairs: np.ndarray, min_common: int) -> np.ndarray:
    """(classes, classes) float32: the median distance in metres between two tracks over the instants at which both
    have a 3D position (``track_root``, inches; NaN = none), for the ``pairs`` (bool) asked about; NaN where they
    share fewer than ``min_common`` such instants. The solve's test of "measured apart" (``solve.identity``)."""
    from ..solve.identity import INCH

    distance = np.full((len(ids), len(ids)), np.nan, np.float32)
    root = np.asarray(track_root, np.float64)
    measured = np.isfinite(root[:, 0])
    identity, t, root = np.asarray(track_identity)[measured], np.asarray(track_t)[measured], root[measured]
    order = np.lexsort((t, identity))
    identity, t, root = identity[order], t[order], root[order]
    start, stop = np.searchsorted(identity, ids, side="left"), np.searchsorted(identity, ids, side="right")
    for i, j in zip(*np.nonzero(np.triu(pairs, 1))):
        times_a, first_a = np.unique(t[start[i]:stop[i]], return_index=True)
        times_b, first_b = np.unique(t[start[j]:stop[j]], return_index=True)
        common, ia, ib = np.intersect1d(times_a, times_b, return_indices=True)
        if len(common) >= int(min_common):
            apart = np.linalg.norm(root[start[i]:stop[i]][first_a[ia]] - root[start[j]:stop[j]][first_b[ib]], axis=1)
            distance[i, j] = distance[j, i] = float(np.median(apart)) * INCH
    return distance


def without_machine_joins(identity_of: list[np.ndarray], component_of: list[np.ndarray], track_identity: np.ndarray,
                          track_component: np.ndarray, links: list[dict]) -> tuple[list[np.ndarray], np.ndarray, dict[int, int]]:
    """The identities as people and geometry vouch for them: every identity that a machine join holds together is
    cut back into its parts. ``links``: the accepted identity links of the solve (``{"from", "to", "source"}``
    between components; ``solve.json``). A part is a set of the identity's COMPONENTS (one person observed
    continuously - the association's geometry) connected by the links that are NOT a machine rule's: the solve's
    own motion links and reviewers' answers. Returns the new ``identity_of``, the new ``track_identity`` and
    ``{new identity: the identity it was cut from}``; identities without a machine join keep their number.

    The parts of one identity are unknown to each other: they get numbers of their own, so they are never
    positives, and ``choose`` calls two identities different only on evidence (measured apart, a reviewer's
    answer), so they are never negatives either. (Owner, 2026-11-23: "Let's not use a machine-joined track as
    feedback.")"""
    def is_machine(link: dict) -> bool:
        return str(link.get("source", "")).startswith("machine:")

    identity_of = [np.array(identity, np.int64) for identity in identity_of]
    track_identity = np.array(track_identity, np.int64)
    machine = [(int(link["from"]), int(link["to"])) for link in links if is_machine(link)]
    if not machine:
        return identity_of, track_identity, {}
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
    identity_of_component: dict[int, int] = {}
    for identity, component in zip(track_identity, track_component):
        if identity >= 0:
            identity_of_component.setdefault(int(component), int(identity))
    for camera in range(len(identity_of)):
        component = np.asarray(component_of[camera], np.int64)
        rows = np.flatnonzero((identity_of[camera] >= 0) & (component >= 0))
        for identity, label in zip(identity_of[camera][rows], component[rows]):
            identity_of_component.setdefault(int(label), int(identity))
    touched = sorted({identity_of_component[c] for pair in machine for c in pair if c in identity_of_component})
    fresh = max([int(identity.max()) for identity in identity_of if len(identity)]
                + [int(track_identity.max()) if len(track_identity) else -1]) + 1
    number: dict[tuple[int, int], int] = {}  # (identity, part) -> new identity
    origin: dict[int, int] = {}

    def part(identity: int, component: int) -> int:
        nonlocal fresh
        key = (identity, find(component))
        if key not in number:
            number[key] = fresh
            origin[fresh] = identity
            fresh += 1
        return number[key]

    for camera in range(len(identity_of)):
        component = np.asarray(component_of[camera], np.int64)
        for row in np.flatnonzero(np.isin(identity_of[camera], touched)):
            # a detection of the identity that lies in no component has nothing that vouches for it: not trained on
            identity_of[camera][row] = part(int(identity_of[camera][row]), int(component[row])) if component[row] >= 0 else -1
    for row in np.flatnonzero(np.isin(track_identity, touched)):
        track_identity[row] = part(int(track_identity[row]), int(track_component[row]))
    return identity_of, track_identity, origin


def choose(scene, identity_of: list[np.ndarray], track_identity: np.ndarray, track_t: np.ndarray, recipe: dict, *,
           seed: int = 0, exclude: dict[int, np.ndarray] | None = None, human_different=(),
           t_range: tuple[int, int] | None = None, sizes=None, track_root: np.ndarray | None = None) -> Sample:
    """``identity_of[camera index]``: identity per detection row (-1 = none). ``track_identity`` / ``track_t``: the
    3D tracks (identity and sync index per measured position). ``exclude[camera index]``: rows never trained on.
    ``human_different``: pairs (a, b) of lists of (camera index, row) a reviewer called different people
    (``Constraints.different``). ``t_range``: only sync indices lo <= t < hi are used (experiments that hold out
    a part of the recording). ``track_root``: the 3D position of every row of the tracks (inches, NaN = none):
    two identities are then different when they are MEASURED APART, not merely tracked at the same time; without
    it (experiments written before 2026-11-23) every pair with ``coexist_frames`` common instants is different."""
    sizes = sizes or image_sizes(scene)
    gate = dict(recipe["gate"])
    step = int(recipe["step_frames"])
    picked = []
    for camera in scene.cameras:
        identity = np.asarray(identity_of[camera.index])
        rows = np.flatnonzero((identity >= 0) & (camera.t >= 0) & (camera.t % step == 0) & camera.kept)
        if t_range is not None:
            rows = rows[(camera.t[rows] >= t_range[0]) & (camera.t[rows] < t_range[1])]
        if exclude is not None and camera.index in exclude:
            rows = rows[~np.isin(rows, exclude[camera.index])]
        if not len(rows):
            continue
        quality = link_ranking.view_quality(camera, rows, sizes[camera.index], scene.joint_peak, 4.0)
        quality["cut"] = np.zeros(len(rows), bool)  # a person cut by the image border is still that person
        rows = rows[link_ranking.clear_view(quality, gate)]
        picked.append(np.stack([np.full(len(rows), camera.index), rows, identity[rows], camera.t[rows]], axis=1))
    picked = np.concatenate(picked).astype(np.int64) if picked else np.zeros((0, 4), np.int64)
    rng = np.random.default_rng(seed)
    if len(picked) > int(recipe["max_crops"]):
        picked = picked[np.sort(rng.choice(len(picked), int(recipe["max_crops"]), replace=False))]
    ids = np.unique(picked[:, 2])
    track_identity, track_t = np.asarray(track_identity, np.int64), np.asarray(track_t, np.int64)
    known = np.isin(track_identity, ids) & (track_t >= 0)
    if t_range is not None:
        known &= (track_t >= t_range[0]) & (track_t < t_range[1])
    if track_root is not None:
        track_root = np.asarray(track_root)[known]
    track_identity, track_t = track_identity[known], track_t[known]
    presence = np.zeros((len(ids), int(track_t.max()) + 1 if len(track_t) else 1), np.float32)
    presence[np.searchsorted(ids, track_identity), track_t] = 1.0
    overlap = (presence @ presence.T) >= int(recipe["coexist_frames"])
    np.fill_diagonal(overlap, False)
    distance = None
    if track_root is None:
        different = overlap.copy()
    else:
        from ..config import RECIPE

        temporal = RECIPE["temporal"]
        distance = measured_distance(track_identity, track_t, track_root, ids, overlap, int(temporal["apart_min_common"]))
        different = np.nan_to_num(distance, nan=0.0) > float(temporal["apart_m"])
    position = {int(identity): k for k, identity in enumerate(ids)}
    for group_a, group_b in human_different:
        first = {position.get(int(identity_of[camera][row])) for camera, row in group_a} - {None}
        second = {position.get(int(identity_of[camera][row])) for camera, row in group_b} - {None}
        for i in first:
            for j in second - {i}:
                different[i, j] = different[j, i] = True
    np.fill_diagonal(different, False)
    return Sample(picked, ids, different, overlap, distance)


def from_round(scene, round_dir: Path, recipe: dict, **options) -> Sample:
    """The sample of a solved round (its ``solution.npz``, ``tracks3d.npz`` and ``solve.json``). Identities that a
    machine join holds together are cut back into what people and geometry vouch for (``without_machine_joins``)."""
    round_dir = Path(round_dir)
    with np.load(round_dir / "solution.npz") as solution:
        identity_of = [solution[f"identity_{camera.camera}"] for camera in scene.cameras]
        component_of = [solution[f"component_{camera.camera}"] for camera in scene.cameras]
    with np.load(round_dir / "tracks3d.npz") as tracks:
        identity, t, root, component = tracks["identity"], tracks["t"], tracks["root"], tracks["component"]
    links = []
    if (round_dir / "solve.json").is_file():
        links = json.loads((round_dir / "solve.json").read_text(encoding="utf-8")).get("links") or []
    identity_of, identity, _cut = without_machine_joins(identity_of, component_of, identity, component, links)
    return choose(scene, identity_of, identity, t, recipe, track_root=root, **options)

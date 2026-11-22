"""The training detections of a recording and what the engine knows about them (no label is invented).

    same        detections of one identity of the solution - only detections clear enough to trust that the box
                shows this person (``RECIPE["reid_finetune"]["gate"]``: joints found, little overlap, tall enough);
    different   two identities measured at the same instant (``coexist_frames`` or more common instants of the 3D
                tracks), and identities a reviewer called different;
    unknown     the rest: two identities that never coexist may be one person whose track broke. Never a negative.
                (An hour of gym has a few dozen people and, early on, hundreds of identities: most pairs are unknown.)

Detections a reviewer reported on are left out (``untrusted_rows``): a wrong pose, the worse pose of a duplicate,
not a person, or an image flagged as somebody else than its group. A box cut by the image border is kept when it
passes the gate: its identity is as reliable as any other (golden: 4,986 of 4,987 right), and partial views are
what the model meets later (``experiments/reid_finetune/REPORT.md`` section 6).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..solve import link_ranking


@dataclass
class Sample:
    picked: np.ndarray  # (n, 4) int64: camera index, detection row, identity, sync index
    ids: np.ndarray  # (classes,) identity of each class; class of a detection = position of its identity here
    different: np.ndarray  # (classes, classes) bool: known to be two people

    @property
    def label(self) -> np.ndarray:
        return np.searchsorted(self.ids, self.picked[:, 2])

    def counts(self) -> dict:
        n = len(self.ids)
        return {"crops": int(len(self.picked)), "identities": int(n),
                "pairs_known_different": int(self.different.sum() // 2), "pairs": int(n * (n - 1) // 2)}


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


def choose(scene, identity_of: list[np.ndarray], track_identity: np.ndarray, track_t: np.ndarray, recipe: dict, *,
           seed: int = 0, exclude: dict[int, np.ndarray] | None = None, human_different=(),
           t_range: tuple[int, int] | None = None, sizes=None) -> Sample:
    """``identity_of[camera index]``: identity per detection row (-1 = none). ``track_identity`` / ``track_t``: the
    3D tracks (identity and sync index per measured position). ``exclude[camera index]``: rows never trained on.
    ``human_different``: pairs (a, b) of lists of (camera index, row) a reviewer called different people
    (``Constraints.different``). ``t_range``: only sync indices lo <= t < hi are used (experiments that hold out
    a part of the recording)."""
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
    track_identity, track_t = track_identity[known], track_t[known]
    presence = np.zeros((len(ids), int(track_t.max()) + 1 if len(track_t) else 1), np.float32)
    presence[np.searchsorted(ids, track_identity), track_t] = 1.0
    different = (presence @ presence.T) >= int(recipe["coexist_frames"])
    position = {int(identity): k for k, identity in enumerate(ids)}
    for group_a, group_b in human_different:
        first = {position.get(int(identity_of[camera][row])) for camera, row in group_a} - {None}
        second = {position.get(int(identity_of[camera][row])) for camera, row in group_b} - {None}
        for i in first:
            for j in second - {i}:
                different[i, j] = different[j, i] = True
    np.fill_diagonal(different, False)
    return Sample(picked, ids, different)


def from_round(scene, round_dir: Path, recipe: dict, **options) -> Sample:
    """The sample of a solved round (its ``solution.npz`` and ``tracks3d.npz``)."""
    with np.load(Path(round_dir) / "solution.npz") as solution:
        identity_of = [solution[f"identity_{camera.camera}"] for camera in scene.cameras]
    with np.load(Path(round_dir) / "tracks3d.npz") as tracks:
        identity, t = tracks["identity"], tracks["t"]
    return choose(scene, identity_of, identity, t, recipe, **options)

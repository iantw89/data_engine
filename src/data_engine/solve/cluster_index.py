"""What the "build a person" screens are made from: every track with clear crops, embedded by the recording's model.

A *track* is a linked track of a round's solution. It takes part when it has at least ``min_crops`` crops that pass
the fine-tune's gate (``reid_finetune/sample.py``: joints found, little overlap, tall enough) on that sample's
grid (every ``step_frames``-th sync frame). At most ``max_crops`` of them are kept, spread over the track's time -
crops the crop store already holds first, so that little is decoded anew.

The index holds, per track: its linked track, when it is tracked, its detections and head detections
(``solve/head.py``), the sampled crops (camera, row, detection key, instant) with their embeddings, and what is
known about two tracks at the same time:

    overlap    they are tracked at ``coexist_frames`` or more common instants. That alone does NOT make them two
               people: one person is sometimes tracked twice, by cameras whose views the association did not merge
               (owner, 2026-11-23). On golden 7 of 310 such pairs are one person, on felix 14 of the 21 pairs of
               people whose join was held for it (``experiments/identity_rules/RESULTS.md``).
    distance   the median distance between their 3D positions over the common measured instants (NaN: fewer than
               ``apart_min_common`` of them).
    heights    the gap between them in a view, in body heights, where only one of them has a 3D position or one
               camera holds a detection of each (``solve/same_time.py``; NaN: no such view).
    coexist    SEEN APART: ``distance`` above ``apart_m`` (the solve's own test, ``solve.identity.measured_apart``)
               or ``heights`` above ``apart_heights`` - certainly two people.

An index written before 2026-11-23 has no ``overlap``: its ``coexist`` is the time overlap, and everything behaves
as it did (``data-engine cluster-index DATASET --retime`` adds the three tables without embedding anything).

It is written next to the round's solution (``cluster_index.npz`` + ``cluster_index.json``) by the solve stage
(never failing it) or by ``data-engine cluster-index``. Without a recording model (``data-engine reid-finetune``)
there is no index and no screen. Everything here orders and selects what a reviewer is shown; it changes no label.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import RECIPE
from ..store import parse_det_key

FILE, META = "cluster_index.npz", "cluster_index.json"
SCORES = ("mean", "median", "q75", "same_camera")
_SIDE = 96  # crops of a group compared at most (evenly over its crops)


@dataclass
class ClusterIndex:
    round: int
    weights_sha256: str
    cameras: list[str]
    track: np.ndarray  # (T,) linked track
    first: np.ndarray  # (T,) first / last sync index the linked track is tracked at
    last: np.ndarray
    detections: np.ndarray  # (T,)
    head: np.ndarray  # (T,) head detections (clear views seen by 2+ cameras)
    coexist: np.ndarray  # (T, T) bool: certainly two people (seen apart; an old index: tracked at the same time)
    crop_track: np.ndarray  # (N,) position in ``track``; sorted by (track, instant)
    crop_camera: np.ndarray  # (N,) camera index
    crop_row: np.ndarray  # (N,)
    crop_t: np.ndarray  # (N,)
    crop_key: list[str]  # (N,) detection keys
    vectors: np.ndarray  # (N, D) unit vectors, float32
    directory: Path | None = None
    # (N, D) unit vectors of the same crops by the generic model (fast-reid as it comes), or None in an index
    # written before 2026-11-23. Only the machine join rule reads them (``tasks/reid_join.py``): the recording's
    # model is taught to separate people who are tracked together, a join across a gap asks a second opinion.
    generic: np.ndarray | None = None
    overlap: np.ndarray | None = None  # (T, T) bool: tracked at the same time, whoever they are (None: an old index)
    distance: np.ndarray | None = None  # (T, T) float32 metres between them at the common measured instants, or NaN
    heights: np.ndarray | None = None  # (T, T) float32 body heights between them in a view, or NaN
    _starts: np.ndarray | None = field(default=None, repr=False)
    _linked_track: dict | None = field(default=None, repr=False)
    _key_track: dict = field(default_factory=dict, repr=False)
    _position: dict = field(default_factory=dict, repr=False)

    def __len__(self) -> int:
        return len(self.track)

    def crops_of(self, k: int) -> np.ndarray:
        if self._starts is None:
            self._starts = np.searchsorted(self.crop_track, np.arange(len(self.track) + 1))
        return np.arange(int(self._starts[k]), int(self._starts[k + 1]))

    def crops(self, tracks) -> np.ndarray:
        """Crops of several tracks, by instant."""
        found = np.concatenate([self.crops_of(int(k)) for k in tracks]) if len(tracks) else np.zeros(0, np.int64)
        return found[np.argsort(self.crop_t[found], kind="stable")]

    def position(self) -> dict[int, int]:
        return {int(linked_track): k for k, linked_track in enumerate(self.track)}

    def same_time(self) -> np.ndarray:
        """(T, T) bool: the two tracks are tracked at the same time - two people, or one person tracked twice."""
        return self.coexist if self.overlap is None else (self.overlap | self.coexist)

    def twice(self) -> np.ndarray:
        """(T, T) bool: tracked at the same time and NOT seen apart - possibly one person tracked twice."""
        return np.zeros_like(self.coexist) if self.overlap is None else (self.overlap & ~self.coexist)

    def score(self, group, other, how: str = "mean") -> float:
        """How alike the crops of two groups of tracks are (higher: more). ``how``: ``mean`` - cosine of the mean
        embeddings; ``median`` / ``q75`` - of the cosines of all crop pairs; ``same_camera`` - the median over
        the pairs of one camera where there are four or more, else the median of all, lowered by 0.05."""
        a, b = _evenly(self.crops(group), _SIDE), _evenly(self.crops(other), _SIDE)
        if not len(a) or not len(b):
            return -1.0
        if how == "mean":
            return float(_unit(self.vectors[a].sum(axis=0)) @ _unit(self.vectors[b].sum(axis=0)))
        block = self.vectors[a] @ self.vectors[b].T
        if how == "median":
            return float(np.median(block))
        if how == "q75":
            return float(np.quantile(block, 0.75))
        if how == "same_camera":
            same = self.crop_camera[a][:, None] == self.crop_camera[b][None, :]
            return float(np.median(block[same])) if int(same.sum()) >= 4 else float(np.median(block)) - 0.05
        raise ValueError(f"unknown score '{how}'")

    def tracks_of_keys(self, workspace, keys) -> list[int]:
        """Positions in ``track`` of the tracks the detection keys lie in (by this round's solution), in the order
        given, without repeats. Keys of other detections, of no linked track or of a track not in the index: left out."""
        if self._linked_track is None:
            with np.load(Path(self.directory) / "solution.npz") as solution:
                self._linked_track = {camera: solution[f"identity_{camera}"] for camera in self.cameras
                                  if f"identity_{camera}" in solution.files}
            self._key_track = {}
            self._position = self.position()
        found: list[int] = []
        for key in keys or []:
            if key not in self._key_track:  # looked up once: a screen maps every key of every answer
                try:
                    camera, _frame, _det = parse_det_key(key)
                    row = workspace.detections.camera(camera).row_of_key(key)
                    self._key_track[key] = self._position.get(int(self._linked_track[camera][row]))
                except (KeyError, ValueError, IndexError):
                    self._key_track[key] = None
            k = self._key_track[key]
            if k is not None and k not in found:
                found.append(k)
        return found

    def save(self, directory: Path, meta: dict) -> None:
        directory = Path(directory)
        temporary = directory / "cluster_index.tmp.npz"
        np.savez_compressed(
            temporary, cameras=np.array(self.cameras), track=self.track, first=self.first, last=self.last,
            detections=self.detections, head=self.head, coexist=self.coexist, crop_track=self.crop_track,
            crop_camera=self.crop_camera, crop_row=self.crop_row, crop_t=self.crop_t, crop_key=np.array(self.crop_key),
            vectors=self.vectors.astype(np.float16),
            **({"generic": self.generic.astype(np.float16)} if self.generic is not None else {}),
            **({"overlap": self.overlap, "distance": self.distance.astype(np.float32)}
               if self.overlap is not None and self.distance is not None else {}),
            **({"heights": self.heights.astype(np.float32)} if self.heights is not None else {}))
        temporary.replace(directory / FILE)
        (directory / META).write_text(json.dumps({"round": self.round, "weights_sha256": self.weights_sha256, **meta},
                                                 indent=1, default=int), encoding="utf-8")
        self.directory = directory

    @classmethod
    def load(cls, directory: Path) -> "ClusterIndex | None":
        directory = Path(directory)
        if not (directory / FILE).is_file() or not (directory / META).is_file():
            return None
        meta = json.loads((directory / META).read_text(encoding="utf-8"))
        with np.load(directory / FILE) as data:
            vectors = data["vectors"].astype(np.float32)
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
            generic = None
            if "generic" in data.files and len(data["generic"]) == len(vectors):
                generic = data["generic"].astype(np.float32)
                generic /= np.maximum(np.linalg.norm(generic, axis=1, keepdims=True), 1e-12)
            timed = "overlap" in data.files and "distance" in data.files
            overlap = data["overlap"].astype(bool) if timed else None
            distance = data["distance"].astype(np.float32) if timed else None
            heights = data["heights"].astype(np.float32) if timed and "heights" in data.files else None
            return cls(int(meta["round"]), str(meta["weights_sha256"]), [str(c) for c in data["cameras"]],
                       data["track"].astype(np.int64), data["first"].astype(np.int64), data["last"].astype(np.int64),
                       data["detections"].astype(np.int64), data["head"].astype(np.int64), data["coexist"].astype(bool),
                       data["crop_track"].astype(np.int64), data["crop_camera"].astype(np.int64),
                       data["crop_row"].astype(np.int64), data["crop_t"].astype(np.int64),
                       [str(key) for key in data["crop_key"]], vectors, directory, generic, overlap, distance, heights)


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


def _evenly(values: np.ndarray, count: int) -> np.ndarray:
    return values if len(values) <= count else values[np.linspace(0, len(values) - 1, count).astype(int)]


def spread(held: np.ndarray, count: int) -> np.ndarray:
    """Which of a track's crops (in time order; ``held``: already in the crop store) are kept: all when there are
    at most ``count``; else held ones first, evenly over time, filled up evenly from the others."""
    n = len(held)
    if n <= count:
        return np.arange(n)
    mine, others = np.flatnonzero(held), np.flatnonzero(~held)
    if len(mine) >= count:
        return _evenly(mine, count)
    return np.sort(np.concatenate([mine, _evenly(others, count - len(mine))]))


def latest_directory(workspace) -> Path | None:
    """The directory of the latest solved round, when it holds an index (an index of an older round describes
    tracks that no longer exist, and is not used)."""
    solution = workspace.latest_round_file("solution.npz")
    if solution is None or not (solution.parent / FILE).is_file() or not (solution.parent / META).is_file():
        return None
    return solution.parent


def build(workspace, scene, round_dir: Path, *, recipe: dict | None = None, exclude=None, bad_pose=(),
          log: Callable[[str], None] = print) -> ClusterIndex | None:
    """Build and write the index of the round in ``round_dir``. Returns None, with the reason logged, when the
    recording has no model of its own or it cannot be run here. ``exclude``: rows per camera index a reviewer
    reported on (``reid_finetune.sample.untrusted_rows``); ``bad_pose``: ``Constraints.bad_pose``."""
    from ..reid_finetune import model as recording
    from ..reid_finetune import sample
    from . import head as head_module

    recipe = recipe or RECIPE["cluster"]
    started = time.time()
    round_dir = Path(round_dir)
    manifest = recording.manifest(workspace)
    if manifest is None:
        log("cluster index: the recording has no model of its own (data-engine reid-finetune): not built")
        return None
    with np.load(round_dir / "solution.npz") as solution:
        linked_track_of = [solution[f"identity_{camera.camera}"].astype(np.int64) for camera in scene.cameras]
    with np.load(round_dir / "tracks3d.npz") as tracks:
        track_linked_track, track_t = tracks["identity"].astype(np.int64), tracks["t"].astype(np.int64)
        track_root, track_rows = tracks["root"], tracks["rows"]
    chosen = sample.choose(scene, linked_track_of, track_linked_track, track_t, {**RECIPE["reid_finetune"], "max_crops": 10 ** 9},
                           exclude=exclude, track_root=track_root, track_rows=track_rows)
    picked = chosen.picked
    picked = picked[np.lexsort((picked[:, 0], picked[:, 3], picked[:, 2]))]  # by linked track, instant, camera
    store = recording.CropStore(workspace.path("evidence", "reid_crops"))
    held = np.zeros(len(picked), bool)
    for camera in scene.cameras:
        mine = picked[:, 0] == camera.index
        held[mine] = np.isin(picked[mine, 1], store.usable(camera.camera))
    keep = []
    ids, starts = np.unique(picked[:, 2], return_index=True)
    for start, stop in zip(starts, np.append(starts[1:], len(picked))):
        if stop - start >= int(recipe["min_crops"]):
            keep.append(start + spread(held[start:stop], int(recipe["max_crops"])))
    picked = picked[np.concatenate(keep)] if keep else picked[:0]
    # The device is the embedder's (reid_finetune.model.device): a few thousand crops once per round, so the CPU will do.
    embed = recording.embedder(workspace, scene, log, directory="appearance_cluster", tracks3d=round_dir / "tracks3d.npz",
                               bad_pose=bad_pose, allow_cpu=True)
    if embed is None:
        log("cluster index: the recording's model cannot be run here: not built")
        return None
    tables = embed({camera.index: picked[picked[:, 0] == camera.index, 1] for camera in scene.cameras})
    vectors = np.zeros((len(picked), recording.DIM), np.float32)
    usable = np.zeros(len(picked), bool)
    for camera in scene.cameras:
        slot, table = tables[camera.index]
        mine = np.flatnonzero(picked[:, 0] == camera.index)
        found = slot[picked[mine, 1]]
        usable[mine[found >= 0]] = True
        vectors[mine[found >= 0]] = table[found[found >= 0]]
    picked, vectors = picked[usable], vectors[usable]
    ids, counts = np.unique(picked[:, 2], return_counts=True)
    ids = ids[counts >= int(recipe["min_crops"])]
    mine = np.isin(picked[:, 2], ids)
    picked, vectors = picked[mine], vectors[mine]
    generic = generic_vectors(workspace, scene, picked, log)
    view = head_module.View.from_round(scene, round_dir)
    measured = head_module.Index(view, head_module.table(view, RECIPE["link_ranking"]))
    place = [measured.position[int(linked_track)] for linked_track in ids]
    where = np.searchsorted(chosen.ids, ids)
    index = ClusterIndex(
        round=_round_number(round_dir), weights_sha256=str(manifest.get("weights_sha256", "")),
        cameras=[camera.camera for camera in scene.cameras], track=ids.astype(np.int64),
        first=measured.first[place].astype(np.int64), last=measured.last[place].astype(np.int64),
        detections=measured.size[place].astype(np.int64), head=measured.n_head[place].astype(np.int64),
        coexist=chosen.different[np.ix_(where, where)].copy(), overlap=chosen.overlap[np.ix_(where, where)].copy(),
        distance=chosen.distance[np.ix_(where, where)].copy(),
        heights=None if chosen.heights is None else chosen.heights[np.ix_(where, where)].copy(),
        crop_track=np.searchsorted(ids, picked[:, 2]),
        crop_camera=picked[:, 0].copy(), crop_row=picked[:, 1].copy(), crop_t=picked[:, 3].copy(),
        crop_key=[scene.cameras[int(c)].detections.key(int(r)) for c, r in picked[:, :2]], vectors=vectors,
        generic=generic)
    index.save(round_dir, {"dataset": getattr(workspace, "dataset_id", ""), "tracks": int(len(ids)), "crops": int(len(picked)),
                           "identities_in_solution": int(len(measured.ids)),
                           "head_detections": int(measured.n_head.sum()), "head_detections_in_index": int(index.head.sum()),
                           "pairs_coexisting": int(index.coexist.sum() // 2),
                           "pairs_tracked_at_the_same_time": int(index.same_time().sum() // 2),
                           "pairs_possibly_one_person_tracked_twice": int(index.twice().sum() // 2), "recipe": dict(recipe),
                           "generic_vectors": generic is not None,
                           "model_labels_from": manifest.get("labels_from"), "seconds": round(time.time() - started, 1),
                           "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    log(f"cluster index: {len(ids)} of {len(measured.ids)} tracks have {recipe['min_crops']} or more clear crops "
        f"({int(index.head.sum())} of {int(measured.n_head.sum())} head detections); {len(picked)} crops; "
        f"{int(index.same_time().sum() // 2)} pairs of tracks are tracked at the same time, {int(index.coexist.sum() // 2)} "
        f"of them seen apart ({time.time() - started:.0f} s)")
    return index


def retime(workspace, scene, round_dir: Path, log: Callable[[str], None] = print) -> ClusterIndex | None:
    """Give an existing index the tables of what is known about two tracks at the same time (``overlap``,
    ``distance``, ``heights``, ``coexist`` as "seen apart") from the round's 3D tracks. Nothing is embedded and no
    crop changes; the tracks and their order stay as they are. For an index written before 2026-11-23.
    (``scene`` None: the 3D test alone.)"""
    from . import same_time

    round_dir = Path(round_dir)
    index = ClusterIndex.load(round_dir)
    if index is None:
        log("cluster index: none to retime")
        return None
    meta = json.loads((round_dir / META).read_text(encoding="utf-8"))
    with np.load(round_dir / "tracks3d.npz") as tracks:
        linked_track, t, root = tracks["identity"].astype(np.int64), tracks["t"].astype(np.int64), tracks["root"]
        rows = tracks["rows"] if scene is not None and "rows" in tracks.files else None
    temporal, settings = RECIPE["temporal"], RECIPE["reid_finetune"]
    found = same_time.measure(scene, linked_track, t, rows, root, index.track, coexist_frames=int(settings["coexist_frames"]),
                              min_common=int(temporal["apart_min_common"]), apart_m=float(temporal["apart_m"]),
                              apart_heights=settings.get("apart_heights"))
    before = int(index.same_time().sum() // 2)
    index.overlap, index.distance, index.heights, index.coexist = found.overlap, found.distance, found.heights, found.apart
    for key in ("round", "weights_sha256"):
        meta.pop(key, None)
    index.save(round_dir, {**meta, "pairs_coexisting": int(index.coexist.sum() // 2),
                           "pairs_tracked_at_the_same_time": int(index.same_time().sum() // 2),
                           "pairs_possibly_one_person_tracked_twice": int(index.twice().sum() // 2),
                           "retimed_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    log(f"cluster index retimed: {before} pairs of tracks were held apart for being tracked at the same time; "
        f"{int(index.coexist.sum() // 2)} are seen apart, {int(index.twice().sum() // 2)} may be one person tracked twice")
    return index


def generic_vectors(workspace, scene, picked: np.ndarray, log: Callable[[str], None] = print) -> np.ndarray | None:
    """The same crops (``picked``: camera index, row, ...) by the generic model - fast-reid as it comes, on the
    stored crops with the other people blanked, exactly what the recording's model starts from. None, with the
    reason logged, when it cannot be run or a crop is missing; the index is then written without them and the
    machine join rule does nothing. Never fails the build."""
    from ..reid_finetune import model as recording
    from ..reid_finetune import train

    try:
        where = recording.device()
        store = recording.CropStore(workspace.path("evidence", "reid_crops"))
        out = np.zeros((len(picked), recording.DIM), np.float32)
        generic = train.base_model(workspace, where).eval()
        for camera in scene.cameras:
            mine = np.flatnonzero(picked[:, 0] == camera.index)
            if not len(mine):
                continue
            images, others, valid = store.get(camera.camera, picked[mine, 1])
            if not bool(np.all(valid)):
                log("cluster index: a crop is missing from the crop store; no generic vectors (the join rule stays idle)")
                return None
            out[mine] = recording.embed_crops(generic, images, others, batch=256 if where == "cuda" else 32,
                                              half=False, where=where).astype(np.float32)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    except Exception as exc:  # optional: the screens do not need it
        log(f"cluster index: generic vectors not made ({type(exc).__name__}: {exc}); the join rule stays idle")
        return None


def _round_number(round_dir: Path) -> int:
    name = Path(round_dir).name
    return int(name[1:]) if name[:1] == "r" and name[1:].isdigit() else -1

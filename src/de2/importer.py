"""Import a workspace of the current engine into de2 (docs/REDESIGN.md, sections 2-5 and 10).

``extract(old_dir, round=None) -> Imported`` reads the old workspace strictly read-only and returns plain arrays:

* the detection table (section 3) for every detection of the raw store;
* ``tracklet_of``: one tracklet per (camera, old ``atom_<cam>`` id); detections the old solve attached by projection
  (a ``component_<cam>`` but no atom) become tracklets of runs of consecutive frames per (camera, old component);
  everything else -1;
* machine ``same`` edges reproducing the old grouping: inside an old component a maximum spanning tree over the
  number of common instants (rule ``import:assoc``), between the components of one old linked track a chain in time
  order (rule ``import:link``). ``Imported.grouping`` says whether the edges reproduce the old grouping exactly;
* the old human answers that map exactly onto docs/REDESIGN.md 12.1 (rule of 12.6, ``classify``), in the order they
  were given; every other answer is dropped with its reason (``Imported.dropped``, counted in ``Imported.counts``);
* appearance vectors of the old cluster index, and the paths / fingerprints for ``source.json``.

``load(imported, workspace)`` creates the State with the old grouping as machine links and replays the exact
statements (dropping those whose sides no longer lie in one identity, and every pair that collides); ``run(dataset)``
does both. ``reimport(dataset)`` rebuilds an existing workspace that way and replays the statements made in de2.
Old field names (atom, component, linked track) appear here only to name the old files' fields.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from data_engine.config import RECIPE
from data_engine.dataset import Dataset
from data_engine.solve import link_ranking
from data_engine.store import load_camera, parse_det_key

from . import config
from .workspace import OLD_DATA_ROOT, Workspace

# thresholds: de2/config.py, block IMPORT_*
ASSOC_CAP_INSTANTS = config.IMPORT_ASSOC_CAP_INSTANTS
ASSOC_GAP_SCORE = config.IMPORT_ASSOC_GAP_SCORE
LINK_SCORE = config.IMPORT_LINK_SCORE
# the import's machine rules, declared like de2.grouping.rules.SIMULTANEOUS: the old association's components rest on
# simultaneous multi-view agreement; the old linked-track chains join components across time
RULE_SIMULTANEOUS = {"import:assoc": True, "import:link": False}
COPY_MAX_BYTES = config.IMPORT_COPY_MAX_BYTES
ROUND_FILES = ("solution.npz", "tracks3d.npz", "solve.json")
NOTE_KINDS = ("undeterminable", "calibration", "alignment")
STATEMENT_KINDS = ("same", "different", "split", "duplicate", "not_person", "bad_pose")


@dataclass
class Imported:
    dataset: str
    old_dir: Path
    round: int
    round_dir: Path
    cameras: list[str]
    det: dict[str, np.ndarray]  # section 3 columns + "cameras"
    cam_offset: np.ndarray  # (C+1,) det ids of camera c are cam_offset[c]:cam_offset[c+1] (store row order)
    frame_start: list[np.ndarray]  # per camera (frame_count+1,) store row offsets per frame
    tracklet_of: np.ndarray  # (N,) int32
    tracklets: dict[str, list]  # id, camera, origin, old_component per tracklet (parallel lists)
    edges: list[tuple[str, int, int, float]]  # (rule, a, b, score) machine "same" edges anchored on dets
    statements: list[dict]  # exact statements in the order given (see classify)
    notes: list[dict]  # human rows that are not evidence about detections (not replayed)
    counts: dict  # translated / dropped / skipped per kind
    grouping: dict  # verification of the edge set against the old grouping
    old_component: np.ndarray  # (N,) old component per det (-1 none), for later comparison
    old_linked: np.ndarray  # (N,) old linked track per det (-1 none)
    appearance: dict | None  # old cluster index: per crop the old track, det and vectors (both models)
    source: dict  # paths + fingerprints for source.json
    dropped: list[dict] = field(default_factory=list)  # old answers not imported, with the reason (for the record)
    old_rows: list[dict] = field(default_factory=list, repr=False)  # the old constraint rows (for the import report)
    copies: list[Path] = field(default_factory=list)  # small derived files to copy into import/
    timings: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(len(self.tracklet_of))

    def det_of_key(self, key) -> int | None:
        """Det id of an old key ``"<camera>/<frame>/<row in frame>"``; None when it does not parse or exist."""
        return _det_of_key(self.cameras, self.frame_start, self.cam_offset, key)

    def key_of_det(self, det: int) -> str:
        c = int(self.det["cam"][det])
        return f"{self.cameras[c]}/{int(self.det['frame'][det])}/{int(self.det['idx'][det])}"


# --------------------------------------------------------------------------- small helpers

def _det_of_key(cameras: list[str], frame_start: list[np.ndarray], cam_offset: np.ndarray, key) -> int | None:
    if not isinstance(key, str):
        return None
    try:
        camera, frame, index = parse_det_key(key)
    except ValueError:
        return None
    try:
        c = cameras.index(camera)
    except ValueError:
        return None
    start = frame_start[c]
    if not (0 <= frame < len(start) - 1) or index < 0 or start[frame] + index >= start[frame + 1]:
        return None
    return int(cam_offset[c] + start[frame] + index)


def _fingerprint(path: Path, full: bool = False) -> dict | None:
    """Size, mtime and a sha256 (of the whole file when ``full``, else of its first and last MiB)."""
    path = Path(path)
    if not path.is_file():
        return None
    stat = path.stat()
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        if full:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        else:
            digest.update(stream.read(1 << 20))
            if stat.st_size > 2 << 20:
                stream.seek(-(1 << 20), os.SEEK_END)
                digest.update(stream.read())
    return {"path": str(path), "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns),
            ("sha256" if full else "sha256_head_tail"): digest.hexdigest()}


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat(timespec="milliseconds")


def complete_rounds(old_dir: Path) -> list[int]:
    """Round numbers whose directory holds every file of a finished solve (solve.json is written last)."""
    rounds = []
    for directory in sorted(Path(old_dir, "rounds").glob("r[0-9]*")):
        if all((directory / name).is_file() for name in ROUND_FILES):
            rounds.append(int(directory.name[1:]))
    return rounds


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        parent = self.parent
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.parent[rb] = ra
        return True


def _same_partition(first: np.ndarray, second: np.ndarray) -> tuple[bool, int, int, int]:
    """Do two labelings of the same items define the same partition? (equal, groups1, groups2, distinct pairs)"""
    if not len(first):
        return True, 0, 0, 0
    pairs = np.unique(np.stack([first, second], axis=1), axis=0)
    g1, g2 = len(np.unique(first)), len(np.unique(second))
    return (len(pairs) == g1 == g2), g1, g2, len(pairs)


# --------------------------------------------------------------------------- detections

def _overlap_kept(boxes: np.ndarray, frame_of_row: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """Per row: the largest share of its box covered by another KEPT box of the same frame (head.table's overlap,
    which compares the kept detections of one instant; one instant shows one frame of a camera)."""
    n = len(boxes)
    out = np.zeros(n)
    kept_rows = np.flatnonzero(kept)
    if not n or not len(kept_rows):
        return out
    kept_frame = frame_of_row[kept_rows]
    first = np.searchsorted(kept_frame, frame_of_row, side="left")
    last = np.searchsorted(kept_frame, frame_of_row, side="right")
    area = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1e-9)
    index = np.arange(n)
    for k in range(int((last - first).max(initial=0))):
        position = first + k
        ok = position < last
        partner = np.where(ok, kept_rows[np.minimum(position, len(kept_rows) - 1)], -1)
        ok &= partner != index
        if not ok.any():
            continue
        i, j = index[ok], partner[ok]
        w = np.minimum(boxes[i, 2], boxes[j, 2]) - np.maximum(boxes[i, 0], boxes[j, 0])
        h = np.minimum(boxes[i, 3], boxes[j, 3]) - np.maximum(boxes[i, 1], boxes[j, 1])
        np.maximum.at(out, i, np.clip(w, 0, None) * np.clip(h, 0, None) / area[i])
    return out


def clear_views(boxes: np.ndarray, keypoints: np.ndarray, frame_of_row: np.ndarray, kept: np.ndarray,
                size: tuple[int, int], joint_peak: float, recipe: dict) -> np.ndarray:
    """The old engine's clear-view rule (``solve/link_ranking.clear_view`` with ``RECIPE["link_ranking"]``, the
    qualities computed as ``solve/head.table`` does) for every row of one camera."""
    width, height = size
    boxes = boxes[:, :4].astype(np.float64)
    inside = (keypoints[:, :, 0] >= 0) & (keypoints[:, :, 0] < width) & (keypoints[:, :, 1] >= 0) \
        & (keypoints[:, :, 1] < height)
    border = float(recipe["border_px"])
    quality = {
        "joints": ((keypoints[:, :, 2] >= joint_peak) & inside).sum(axis=1),
        "overlap": _overlap_kept(boxes, frame_of_row, kept),
        "cut": (boxes[:, 0] <= border) | (boxes[:, 1] <= border) | (boxes[:, 2] >= width - border)
               | (boxes[:, 3] >= height - border),
        "height": boxes[:, 3] - boxes[:, 1]}
    return np.asarray(link_ranking.clear_view(quality, recipe), dtype=bool)


def _camera_table(old_dir: Path, camera: str, index: int, frame_count: int, size: tuple[int, int],
                  native_column: np.ndarray) -> dict:
    detections = load_camera(old_dir / "detections" / "raw", camera, frame_count)
    m = len(detections.boxes)
    with np.load(old_dir / "tracklets" / f"{camera}.npz") as data:
        kept = data["kept"].astype(bool)
    if len(kept) != m:
        raise ValueError(f"{camera}: tracklets/{camera}.npz has {len(kept)} rows, the raw store {m}")
    frame_of_row = detections.frame_of_row
    # sync instant per native frame: the first instant showing the frame (solve/scene.load_scene)
    sync_of_frame = np.full(frame_count, -1, dtype=np.int32)
    shown = np.flatnonzero(native_column >= 0)
    frames = native_column[shown]
    ok = frames < frame_count
    sync_of_frame[frames[ok][::-1]] = shown[ok][::-1].astype(np.int32)
    t = sync_of_frame[frame_of_row] if m else np.empty(0, np.int32)
    clear = clear_views(detections.boxes, detections.keypoints, frame_of_row, kept, size,
                        float(RECIPE["geometry"]["joint_peak"]), RECIPE["link_ranking"]) if m else np.zeros(0, bool)
    idx = (np.arange(m, dtype=np.int64) - detections.start[frame_of_row]).astype(np.int32)
    return {"cam": np.full(m, index, np.int16), "frame": frame_of_row.astype(np.int32), "idx": idx,
            "t": t.astype(np.int32), "clear": clear, "kept": kept, "start": detections.start.astype(np.int64),
            "boxes": detections.boxes[:, :4].astype(np.float32)}


# --------------------------------------------------------------------------- tracklets and edges

def _tracklets(cameras: list[str], solution, det_cam_offset: np.ndarray, det_frame: np.ndarray):
    """tracklet_of per det, tracklet metadata, old component per det."""
    n = int(det_cam_offset[-1])
    tracklet_of = np.full(n, -1, np.int32)
    component = np.full(n, -1, np.int32)
    camera_of, origin, comp_of, first_frame = [], [], [], []
    local = []  # per camera: (local id per row or -1, number)
    for c, camera in enumerate(cameras):
        lo, hi = int(det_cam_offset[c]), int(det_cam_offset[c + 1])
        comp = solution[f"component_{camera}"].astype(np.int64)
        atom = solution[f"atom_{camera}"].astype(np.int64)
        if len(comp) != hi - lo or len(atom) != hi - lo:
            raise ValueError(f"{camera}: solution rows ({len(comp)}) differ from the raw store ({hi - lo})")
        component[lo:hi] = comp
        frames = det_frame[lo:hi]
        local_id = np.full(hi - lo, -1, np.int64)
        names, comps, firsts = [], [], []
        # one tracklet per old atom
        rows = np.flatnonzero(atom >= 0)
        atoms, first_index, inverse = np.unique(atom[rows], return_index=True, return_inverse=True)
        local_id[rows] = inverse
        for a, f in zip(atoms.tolist(), first_index.tolist()):
            row = rows[f]
            names.append(f"import:{camera}:{a}")
            comps.append(int(comp[row]))
            firsts.append(int(frames[row]))
        base = len(atoms)
        # detections attached by projection (a component, no atom): runs of consecutive frames per component
        rows = np.flatnonzero((comp >= 0) & (atom < 0))
        if len(rows):
            rows = rows[np.lexsort((frames[rows], comp[rows]))]
            new = np.ones(len(rows), bool)
            new[1:] = (comp[rows][1:] != comp[rows][:-1]) | (frames[rows][1:] - frames[rows][:-1] != 1)
            run = np.cumsum(new) - 1
            local_id[rows] = base + run
            starts = np.flatnonzero(new)
            k_of_comp = Counter()
            for s in starts.tolist():
                row = rows[s]
                cc = int(comp[row])
                names.append(f"import:{camera}:component{cc}:run{k_of_comp[cc]}")
                k_of_comp[cc] += 1
                comps.append(cc)
                firsts.append(int(frames[row]))
        local.append((local_id, names, comps, firsts))
    # global ids: per camera, by first frame
    next_id = 0
    for c, (local_id, names, comps, firsts) in enumerate(local):
        order = np.argsort(np.asarray(firsts, np.int64), kind="stable")
        new_of_local = np.empty(len(order), np.int64)
        new_of_local[order] = np.arange(next_id, next_id + len(order))
        lo, hi = int(det_cam_offset[c]), int(det_cam_offset[c + 1])
        tracklet_of[lo:hi] = np.where(local_id >= 0, new_of_local[np.clip(local_id, 0, None)], -1)
        for o in order.tolist():
            camera_of.append(c)
            origin.append(names[o])
            comp_of.append(comps[o])
        next_id += len(order)
    tracklets = {"id": list(range(next_id)), "camera": [cameras[c] for c in camera_of], "camera_index": camera_of,
                 "origin": origin, "old_component": comp_of}
    return tracklet_of, tracklets, component


def _first_last(group: np.ndarray, t: np.ndarray, dets: np.ndarray, size: int):
    """Per group id (0..size-1) the det with the smallest / largest t (ties: smallest det), -1 where empty."""
    first = np.full(size, -1, np.int64)
    last = np.full(size, -1, np.int64)
    if len(dets):
        order = np.lexsort((dets, t, group))
        g = group[order]
        starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
        ends = np.r_[starts[1:], len(g)] - 1
        first[g[starts]] = dets[order][starts]
        last[g[ends]] = dets[order][ends]
    return first, last


def _edges(tracklet_of: np.ndarray, t: np.ndarray, frame: np.ndarray, n_tracklets: int,
           tracklet_component: np.ndarray, component_linked: np.ndarray):
    """Machine same edges: inside each old component a maximum spanning tree over common instants (import:assoc),
    between the components of one old linked track a chain in time order (import:link)."""
    edges: list[tuple[str, int, int, float]] = []
    stats = Counter()
    dets = np.flatnonzero(tracklet_of >= 0)
    tr = tracklet_of[dets].astype(np.int64)
    # time key per det: the sync instant, else (no instant) the frame pushed after every instant (order only)
    span = int(max(int(t.max(initial=0)), 0)) + 1
    tkey = np.where(t[dets] >= 0, t[dets].astype(np.int64), span + frame[dets].astype(np.int64))
    first_det, last_det = _first_last(tr, tkey, dets, n_tracklets)
    key_of = np.full(len(tracklet_of), 0, np.int64)
    key_of[dets] = tkey
    # -- common instants of two tracklets of one component
    timed = t[dets] >= 0
    d, trd, td = dets[timed], tr[timed], t[dets][timed].astype(np.int64)
    comp = tracklet_component[trd].astype(np.int64)
    usable = comp >= 0
    d, trd, td, comp = d[usable], trd[usable], td[usable], comp[usable]
    order = np.lexsort((d, trd, td, comp))
    d, trd, td, comp = d[order], trd[order], td[order], comp[order]
    unique = np.r_[True, (trd[1:] != trd[:-1]) | (td[1:] != td[:-1])]  # one det per (tracklet, instant)
    d, trd, td, comp = d[unique], trd[unique], td[unique], comp[unique]
    group = comp * span + td
    pa, pb, da, db, pt = [], [], [], [], []
    k = 1
    while k < len(group):
        same = group[k:] == group[:-k]
        if not same.any():
            break
        i = np.flatnonzero(same)
        pa.append(trd[i]), pb.append(trd[i + k]), da.append(d[i]), db.append(d[i + k]), pt.append(td[i])
        k += 1
    candidates = []
    if pa:
        pa, pb, da, db, pt = (np.concatenate(x) for x in (pa, pb, da, db, pt))
        pair = pa * n_tracklets + pb
        order = np.lexsort((pt, pair))
        pair, pa, pb, da, db = pair[order], pa[order], pb[order], da[order], db[order]
        keys, starts, counts = np.unique(pair, return_index=True, return_counts=True)
        middle = starts + counts // 2
        rank = np.lexsort((keys, -counts))
        candidates = list(zip(counts[rank].tolist(), pa[middle][rank].tolist(), pb[middle][rank].tolist(),
                              da[middle][rank].tolist(), db[middle][rank].tolist()))
    uf = _UnionFind(n_tracklets)
    for count, a, b, anchor_a, anchor_b in candidates:
        if uf.union(a, b):
            edges.append(("import:assoc", int(anchor_a), int(anchor_b), min(count, ASSOC_CAP_INSTANTS) / ASSOC_CAP_INSTANTS))
            stats["assoc_overlap"] += 1
    # -- tracklets of one component that never overlap: join the pieces in time order
    members = defaultdict(list)
    for tracklet in np.flatnonzero(tracklet_component >= 0).tolist():
        members[int(tracklet_component[tracklet])].append(tracklet)
    for component_id, tracklets in members.items():
        if len(tracklets) < 2:
            continue
        pieces = defaultdict(list)
        for tracklet in tracklets:
            pieces[uf.find(tracklet)].append(tracklet)
        if len(pieces) < 2:
            continue
        start = {x: int(key_of[first_det[x]]) for x in tracklets}
        end = {x: int(key_of[last_det[x]]) for x in tracklets}
        ordered = sorted(pieces.values(), key=lambda piece: min(start[x] for x in piece))
        earlier = list(ordered[0])
        for piece in ordered[1:]:
            later = min(piece, key=lambda x: (start[x], x))
            before = [x for x in earlier if end[x] <= start[later]] or earlier
            partner = min(before, key=lambda x: (abs(start[later] - end[x]), x))
            if uf.union(partner, later):
                a, b = (partner, later) if end[partner] <= start[later] else (later, partner)
                edges.append(("import:assoc", int(last_det[a]), int(first_det[b]), ASSOC_GAP_SCORE))
                stats["assoc_gap"] += 1
            earlier.extend(piece)
    # -- components of one old linked track: a chain in time order
    comp_det = np.flatnonzero((tracklet_of >= 0))
    comp_of_det = tracklet_component[tracklet_of[comp_det]].astype(np.int64)
    ok = comp_of_det >= 0
    n_comp = len(component_linked)
    c_first, c_last = _first_last(comp_of_det[ok], key_of[comp_det[ok]], comp_det[ok], n_comp)
    by_linked = defaultdict(list)
    for component_id in np.flatnonzero(c_first >= 0).tolist():
        if component_linked[component_id] >= 0:
            by_linked[int(component_linked[component_id])].append(component_id)
    for linked, components in by_linked.items():
        if len(components) < 2:
            continue
        components.sort(key=lambda x: (int(key_of[c_first[x]]), x))
        for earlier, later in zip(components, components[1:]):
            edges.append(("import:link", int(c_last[earlier]), int(c_first[later]), LINK_SCORE))
            stats["link"] += 1
    return edges, dict(stats)


def check_grouping(edges, tracklet_of: np.ndarray, n_tracklets: int, tracklet_component: np.ndarray,
                   component_linked: np.ndarray) -> dict:
    """Do the edges reproduce the old grouping? Connected components of tracklets over the assoc edges must equal
    the old components, over all edges the old linked tracks (a tracklet without a component stands alone)."""
    result = {}
    alone = np.flatnonzero(tracklet_component < 0)
    for name, rules in (("components", ("import:assoc",)), ("linked_tracks", ("import:assoc", "import:link"))):
        uf = _UnionFind(n_tracklets)
        for rule, a, b, _ in edges:
            if rule in rules:
                uf.union(int(tracklet_of[a]), int(tracklet_of[b]))
        found = np.array([uf.find(x) for x in range(n_tracklets)], np.int64)
        old = tracklet_component.astype(np.int64) if name == "components" else \
            np.where(tracklet_component >= 0, component_linked[np.clip(tracklet_component, 0, None)], -1).astype(np.int64)
        old = np.where(old >= 0, old, -(np.arange(n_tracklets) + 2))  # no old group: alone
        equal, g_found, g_old, pairs = _same_partition(found, old)
        mismatched = []
        if not equal:
            # old groups split over several connected components, or connected components spanning old groups
            pairs_array = np.unique(np.stack([found, old], axis=1), axis=0)
            split_old = np.unique(pairs_array[:, 1], return_counts=True)
            merged = np.unique(pairs_array[:, 0], return_counts=True)
            mismatched = {"old_groups_split": int((split_old[1] > 1).sum()),
                          "groups_spanning_old": int((merged[1] > 1).sum())}
        result[name] = {"equal": bool(equal), "groups": int(g_found), "old_groups": int(g_old),
                        "mismatch": mismatched or None}
    result["tracklets_without_component"] = int(len(alone))
    return result


# --------------------------------------------------------------------------- human statements: only what maps exactly
#
# docs/REDESIGN.md 12.6. An old human answer is imported only when it maps onto 12.1 exactly:
#   * a detection verdict (not_person of one image, mixed, bad_pose) on detections that exist;
#   * a cut inside one tracklet: the cut detection and seen detections before it in that tracklet;
#   * a membership statement (same, duplicate, different, a tracklet's not_person, a split whose sides lie in two
#     tracklets): each side's detections were ONE object on the old screen (one group of images the screen showed
#     as one person / one tracklet), only the images that were on screen count (``seen``), and no other imported
#     statement contradicts it, directly or through a chain of statements - of a contradicted set all are dropped.
#     At replay each side's seen detections must lie in tracklets of ONE identity.
# Everything else is dropped and counted; nothing is kept as a hint.

DROP_REASONS = ("inactive", "key_missing", "shown_unknown", "several_objects", "one_tracklet_both_sides",
                "contradicted", "side_spans_identities")


def _read_constraints(db_path: Path) -> tuple[list[dict], dict[int, dict]]:
    connection = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in connection.execute("SELECT * FROM constraints ORDER BY id")]
        tasks = {int(r["id"]): dict(r) for r in connection.execute(
            "SELECT id, type, answered, answered_by, payload, answer FROM tasks")}
    finally:
        connection.close()
    return rows, tasks


def _camera_frame(key) -> tuple[str, int] | None:
    """(camera, frame) of a detection key, also of the old engine's ``yolo-unmatched:<camera>:<frame>:<idx>``."""
    if not isinstance(key, str):
        return None
    try:
        if key.startswith("yolo-unmatched:"):
            _, camera, frame, _ = key.split(":")
            return camera, int(frame)
        camera, frame, _ = parse_det_key(key)
        return camera, int(frame)
    except ValueError:
        return None


def screen_groups(task: dict | None) -> list[tuple[str, str, list | None]]:
    """What an old task's screen showed: ``(group, key, box or None)`` per image, a group being one object as the
    screen presented it - the reference, each candidate (with its popup), each context track (by its label), each lettered group
    of a conflict, the strip (one tracklet), the person of a review page and each crop marked on it. For a
    "this camera is someone else" verdict only the two columns compared (``answer.apart``)."""
    if task is None:
        return []
    payload = json.loads(task.get("payload") or "{}")
    answer = json.loads(task.get("answer") or "null") or {}
    items: list[tuple[str, str, list | None]] = []

    def panels(group: str, ps) -> None:
        for panel in ps or ():
            if isinstance(panel, dict):
                for key in panel.get("highlight") or ():
                    items.append((group, str(key), panel.get("box")))

    if answer.get("apart"):
        for side in ("a", "b"):
            items += [(f"apart:{side}", str(k), None) for k in answer["apart"].get(side) or ()]
        return items
    if payload.get("ui") == "strip":
        panels("strip", payload.get("panels"))
        return items
    reference = payload.get("reference") or {}
    panels(f"group:{reference.get('id', 'A')}", reference.get("panels"))
    for candidate in payload.get("candidates") or ():
        panels(f"group:{candidate.get('id')}", candidate.get("panels"))
        panels(f"group:{candidate.get('id')}", candidate.get("more"))
    for panel in payload.get("context_panels") or ():  # e.g. "person 1 before": one track, shown in several cameras
        panels(f"context:{panel.get('label')}", [panel])
    for group in payload.get("panel_groups") or ():
        for panel in group.get("panels") or ():
            panels(f"group:{panel.get('label')}", [panel])
    for panel in payload.get("panels") or ():
        panels(f"group:{panel.get('label')}", [panel])
    for letter, keys in ((payload.get("contradiction") or {}).get("groups") or {}).items():
        items += [(f"group:{letter}", str(k), None) for k in keys or ()]
    person = payload.get("person") or {}
    items += [("person", str(k), None) for k in person.get("keys") or ()]
    for crop in payload.get("crops") or ():
        if isinstance(crop, dict) and crop.get("key"):
            items.append((f"crop:{crop['key']}", str(crop["key"]), None))
    return items


def _iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return float(inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9))


class _Screen:
    """Which group of an old screen a detection was shown in (None: not on that screen)."""

    def __init__(self, items, cameras: list[str], det: dict, boxes: np.ndarray):
        self.by_camera: dict[str, list] = defaultdict(list)
        for group, key, box in items:
            cf = _camera_frame(key)
            if cf is not None:
                self.by_camera[cf[0]].append((cf[1], group, key, box))
        self.cameras, self.det, self.boxes = cameras, det, boxes

    def groups(self, d: int, key: str) -> set[str]:
        camera = self.cameras[int(self.det["cam"][d])]
        frame = int(self.det["frame"][d])
        exact, near = set(), set()
        for f, group, k, box in self.by_camera.get(camera, ()):
            if k == key:
                exact.add(group)
            elif abs(f - frame) <= config.IMPORT_SHOWN_FRAMES:
                # the 2026-11-24 detector backfill rewrote the constraints' keys, not the stored screens: the same
                # image is recognised by its box where the screen kept one, else by its camera and frame
                if box is not None and _iou(box, self.boxes[d]) >= config.IMPORT_SHOWN_IOU:
                    near.add(group)
                elif box is None and f == frame:
                    near.add(group)
        return exact or near


def _side(keys, det_of_key, screen: _Screen | None) -> tuple[list[int], str | None, str | None]:
    """The seen detections of one side, the one screen group they were shown in, or why the side does not map."""
    dets = []
    for key in keys:
        d = det_of_key(key)
        if d is not None and d not in [x for x, _ in dets]:
            dets.append((d, key))
    if not dets:
        return [], None, "key_missing"
    if screen is None:
        return [], None, "shown_unknown"
    seen, common = [], None
    for d, key in dets:
        groups = screen.groups(d, key)
        if groups:
            seen.append(d)
            common = set(groups) if common is None else common & groups
    if not seen:
        return [], None, "shown_unknown"
    if not common:
        return [], None, "several_objects"
    return seen, sorted(common)[0], None


def classify(rows: list[dict], tasks: dict[int, dict], det_of_key, tracklet_of: np.ndarray, det: dict,
             boxes: np.ndarray, cameras: list[str]) -> tuple[list[dict], list[dict], list[dict]]:
    """Old constraint rows -> (exact statements in the order given, dropped answers, notes).

    A statement: ``{"op": "same" | "different" | "cut" | "reject", "constraint", "task", "task_type", "kind", "ts",
    "author", "context", ...}`` with ``a``/``b`` (seen detections) for membership, ``at`` + ``seen`` for a cut,
    ``dets`` or ``tracklets`` + ``reason`` for a rejection; ``force`` on a same (one object in two poses, or said
    despite being seen apart). A dropped answer: ``{"constraint", "task", "task_type", "kind", "reason", ...}``."""
    statements, dropped, notes = [], [], []
    screens: dict[int, _Screen] = {}

    def given(row: dict) -> float:
        task = tasks.get(int(row["task_id"])) if row.get("task_id") is not None else None
        if task is not None and task.get("answered") is not None:
            return float(task["answered"])
        return float(row["created"])

    for row in rows:
        if row["source"] != "human":
            continue
        kind = str(row["kind"])
        detail = json.loads(row["detail"] or "{}")
        task = tasks.get(int(row["task_id"])) if row.get("task_id") is not None else None
        base = {"constraint": int(row["id"]), "task": row.get("task_id"), "task_type": detail.get("task_type"),
                "kind": kind}
        if kind in NOTE_KINDS or kind not in STATEMENT_KINDS:
            notes.append({**base, "a": json.loads(row["a"] or "[]"), "detail": detail, "active": bool(row["active"])})
            continue
        if not row["active"]:
            dropped.append({**base, "reason": "inactive", "superseded_by": row.get("superseded_by")})
            continue
        a_keys, b_keys = json.loads(row["a"] or "[]"), json.loads(row["b"] or "[]")
        who = str((task or {}).get("answered_by") or detail.get("answered_by") or "unknown")
        statement = {**base, "ts": given(row), "author": who,
                     "context": {"old_constraint": int(row["id"]), "task_id": row.get("task_id"),
                                 "task_type": detail.get("task_type"), "old_round": row.get("round")}}
        if task is not None and int(task["id"]) not in screens:
            screens[int(task["id"])] = _Screen(screen_groups(task), cameras, det, boxes)
        screen = screens.get(int(task["id"])) if task is not None else None

        if kind == "bad_pose" or (kind == "not_person" and detail.get("scope") == "detection"):
            dets = sorted({d for d in map(det_of_key, a_keys) if d is not None})
            if not dets:
                dropped.append({**base, "reason": "key_missing"})
                continue
            reason = "bad_pose" if kind == "bad_pose" else \
                "mixed" if detail.get("problem") == "mixed_pose" else "not_object"
            statements.append({**statement, "op": "reject", "dets": dets, "reason": reason})
            continue
        a, group_a, why_a = _side(a_keys, det_of_key, screen)
        if kind == "not_person":  # the tracklet of the images the person judged
            if why_a:
                dropped.append({**base, "reason": why_a, "side": "a"})
                continue
            reason = "mixed" if detail.get("problem") == "mixed_pose" else "not_object"
            statements.append({**statement, "op": "reject", "seen": a, "reason": reason})
            continue
        b, group_b, why_b = _side(b_keys, det_of_key, screen)
        if why_a or why_b:
            dropped.append({**base, "reason": why_a or why_b, "side": "a" if why_a else "b"})
            continue
        if kind == "split":
            at = det_of_key(b_keys[0]) if b_keys else None
            if at is not None and at in b and tracklet_of[at] >= 0 and any(
                    tracklet_of[x] == tracklet_of[at] and det["frame"][x] < det["frame"][at] for x in a):
                statements.append({**statement, "op": "cut", "at": int(at), "seen": sorted(set(a) | set(b))})
            else:  # the two runs lie in two tracklets already: what was said is that they are two people
                statements.append({**statement, "op": "different", "a": a, "b": b})
            continue
        force = kind == "duplicate" or bool(detail.get("despite_apart"))
        statements.append({**statement, "op": "same" if kind in ("same", "duplicate") else "different",
                           "a": a, "b": b, **({"force": True} if force else {})})
    statements.sort(key=lambda s: (s["ts"], s["constraint"]))
    return statements, dropped, notes


def _pieces(statements: list[dict], tracklet_of: np.ndarray, frame: np.ndarray):
    """Detection -> tracklet piece after every imported cut (a piece: (tracklet, number of cuts before it))."""
    cuts: dict[int, list[int]] = defaultdict(list)
    for s in statements:
        if s["op"] == "cut":
            cuts[int(tracklet_of[s["at"]])].append(int(frame[s["at"]]))
    for t in cuts:
        cuts[t].sort()

    def piece(d: int):
        t = int(tracklet_of[d])
        if t < 0:
            return ("det", int(d))
        return (t, int(np.searchsorted(cuts[t], int(frame[d]), side="right"))) if t in cuts else (t, 0)

    return piece


def contradictions(statements: list[dict], tracklet_of: np.ndarray, frame: np.ndarray) -> dict[int, dict]:
    """The statements no exact import can keep: a ``different`` whose two sides are joined by imported ``same``
    statements (directly or through a chain), together with every ``same`` of such a chain, and a ``different``
    whose two sides share a tracklet piece. Returns {constraint: {reason, with: [constraints]}}."""
    piece = _pieces(statements, tracklet_of, frame)
    out: dict[int, dict] = {}
    adjacency: dict = defaultdict(list)
    for s in statements:
        if s["op"] == "same":
            nodes = sorted({piece(d) for d in s["a"] + s["b"]})
            for node in nodes[1:]:
                adjacency[nodes[0]].append((node, s["constraint"]))
                adjacency[node].append((nodes[0], s["constraint"]))
    for s in statements:
        if s["op"] != "different":
            continue
        src, dst = {piece(d) for d in s["a"]}, {piece(d) for d in s["b"]}
        if src & dst:
            out[s["constraint"]] = {"reason": "one_tracklet_both_sides", "with": []}
            continue
        while True:  # every chain between the two sides: of a contradicted set all are dropped
            prev = {x: None for x in src}
            queue, hit = list(src), None
            while queue and hit is None:
                u = queue.pop(0)
                for v, cid in adjacency[u]:
                    if v not in prev and cid not in out:
                        prev[v] = (u, cid)
                        if v in dst:
                            hit = v
                            break
                        queue.append(v)
            if hit is None:
                break
            chain, x = [], hit
            while prev[x] is not None:
                x, cid = prev[x]
                chain.append(cid)
            entry = out.setdefault(s["constraint"], {"reason": "contradicted", "with": []})
            entry["with"] = sorted(set(entry["with"]) | set(chain))
            for cid in chain:
                same = out.setdefault(cid, {"reason": "contradicted", "with": []})
                same["with"] = sorted(set(same["with"]) | {s["constraint"]})
    return out


def grouping_support(rows: list[dict], kept: set[int], det_of_key, tracklet_of: np.ndarray,
                     tracklet_linked: np.ndarray) -> dict:
    """How much of the old grouping rests on human answers that an exact import keeps: the old linked tracks of 2 or
    more tracklets that an active human same joined inside (before), those still joined by a kept one (after); and
    the human differents between two old linked tracks that are not imported (pairs a machine may propose again)."""
    multi = Counter(int(x) for x in tracklet_linked if x >= 0)
    multi = {k for k, n in multi.items() if n >= 2}
    supported, still, lost_pairs, lost = set(), set(), set(), 0

    def linked(keys) -> set[int]:
        out = set()
        for key in keys:
            d = det_of_key(key)
            if d is not None and tracklet_of[d] >= 0 and tracklet_linked[tracklet_of[d]] >= 0:
                out.add(int(tracklet_linked[tracklet_of[d]]))
        return out

    for row in rows:
        if row["source"] != "human" or not row["active"]:
            continue
        a, b = linked(json.loads(row["a"] or "[]")), linked(json.loads(row["b"] or "[]"))
        if row["kind"] in ("same", "duplicate"):
            inside = (a & b) & multi
            supported |= inside
            if int(row["id"]) in kept:
                still |= inside
        elif row["kind"] == "different" and int(row["id"]) not in kept:
            lost += 1
            lost_pairs |= {(min(x, y), max(x, y)) for x in a for y in b if x != y}
    return {"linked_tracks_multi": len(multi), "joined_by_human_before": len(supported),
            "joined_by_human_after": len(still), "held_only_by_machine_links_now": len(supported - still),
            "differents_not_imported": lost, "linked_track_pairs_no_longer_kept_apart": len(lost_pairs)}


def import_counts(rows: list[dict], statements: list[dict], dropped: list[dict], notes: list[dict]) -> dict:
    """Per old task type and constraint kind: how many answers are imported exactly and how many are dropped, by
    reason (each old constraint counted once)."""
    table: dict[str, Counter] = defaultdict(Counter)
    for s in {s["constraint"]: s for s in statements}.values():
        table[f"{s['task_type'] or 'none'}:{s['kind']}"]["exact"] += 1
    for d in dropped:
        table[f"{d['task_type'] or 'none'}:{d['kind']}"][d["reason"]] += 1
    totals = Counter()
    for counter in table.values():
        totals.update(counter)
    return {"human_rows": sum(1 for r in rows if r["source"] == "human"), "notes": len(notes),
            "machine_rows": sum(1 for r in rows if r["source"] != "human"),
            "statements": len(statements), "totals": dict(totals),
            "by_type": {k: dict(v) for k, v in sorted(table.items())}}


# --------------------------------------------------------------------------- extract

def _appearance(round_dir: Path, imported_det_of_key) -> dict | None:
    path = round_dir / "cluster_index.npz"
    if not path.is_file():
        return None
    with np.load(path) as data:
        track = data["track"].astype(np.int64)
        crop_track = data["crop_track"].astype(np.int64)
        keys = [str(k) for k in data["crop_key"]]
        vectors = data["vectors"].astype(np.float16)
        generic = data["generic"].astype(np.float16) if "generic" in data.files and len(data["generic"]) == len(keys) \
            else None
    det = np.array([d if d is not None else -1 for d in map(imported_det_of_key, keys)], np.int64)
    meta = round_dir / "cluster_index.json"
    return {"old_track": track[crop_track], "det": det, "vectors": vectors, "generic": generic,
            "missing_dets": int((det < 0).sum()),
            "meta": json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {}}


def calibration_descriptor(old_dir: Path, dataset_id: str, store=None) -> dict | None:
    """The calibration an imported recording uses, as a data_management VERSION: the old workspace's file matched to
    the registered version it is (``dm_adapter.match_version``: its bytes, or its content without the old stage's note),
    copied locally and verified (``dm_adapter.materialize``). The descriptor keeps the old file's own sha256 beside the
    version's (``file_sha256``, ``match``). Without a reachable data_management (``store`` None and none configured)
    the old file is recorded as it is, ``version`` None and ``unresolved`` saying why: publication is then blocked until
    ``python -m de2 dm-migrate`` resolves it. A store that has no version for the file refuses the import
    (``import.calibration_unregistered``: data_management must hold the calibration first)."""
    from . import dm_adapter
    old = old_dir / "calibration" / "calibration.json"
    given = store is not None
    if store is None:
        try:
            store = dm_adapter.reader()
        except dm_adapter.StoreError as exc:
            store, reason = None, exc.code
    if store is not None:
        try:
            if not old.is_file():  # no decision in the old workspace: the dataset's active version
                return {**dm_adapter.materialize(store, dataset_id), "match": "active at import"}
            found = dm_adapter.match_version(store, dataset_id, old)
            if found is None:
                raise ValueError(f"import.calibration_unregistered: {old} (sha256 {_fingerprint(old, True)['sha256']}) is "
                                 "not a calibration version of data_management")
            desc = dm_adapter.materialize(store, dataset_id, found["version"])
            return {**desc, "match": found["match"], "file_sha256": found["file_sha256"], "file_path": str(old)}
        except dm_adapter.StoreError as exc:
            if given:
                raise
            reason = exc.code
    if not old.is_file():
        return None
    return {**_fingerprint(old, full=True), "version": None, "unresolved": reason}


def _source(old_dir: Path, dataset: Dataset, round_number: int, round_dir: Path, dm_store=None) -> dict:
    shards = sorted((old_dir / "detections" / "raw").glob("*/[0-9]*.npz"))
    store = hashlib.sha256()
    for shard in shards:
        stat = shard.stat()
        store.update(f"{shard.relative_to(old_dir).as_posix()}:{stat.st_size}:{stat.st_mtime_ns};".encode())
    videos = {camera: [part.path for part in info.parts] for camera, info in sorted(dataset.cameras.items())}
    tracks3d = round_dir / "tracks3d.npz"
    return {
        "old_workspace": str(old_dir), "imported_at": _iso(time.time()),
        "round": {"number": round_number, "dir": str(round_dir),
                  "files": {name: _fingerprint(round_dir / name, full=(round_dir / name).stat().st_size <= COPY_MAX_BYTES)
                            for name in ROUND_FILES + ("cluster_index.npz", "cluster_index.json")
                            if (round_dir / name).is_file()}},
        "detection_store": {"path": str(old_dir / "detections" / "raw"), "shards": len(shards),
                            "sha256_of_sizes_mtimes": store.hexdigest()},
        "tracklets": {"path": str(old_dir / "tracklets")},
        "dataset_json": _fingerprint(old_dir / "dataset.json", full=True),
        "calibration": calibration_descriptor(old_dir, dataset.dataset_id.split("@", 1)[0], dm_store),
        "sync_table": _fingerprint(old_dir / "alignment" / "sync_table.npz", full=True),
        "old_database": str(old_dir / "engine.sqlite3"),
        "tracks3d": _fingerprint(tracks3d),
        "videos": videos,
    }


def extract(old_workspace_dir, round: int | None = None, store=None) -> Imported:  # noqa: A002 - the CLI's name
    started = time.perf_counter()
    old_dir = Path(old_workspace_dir)
    rounds = complete_rounds(old_dir)
    if not rounds:
        raise FileNotFoundError(f"{old_dir}: no complete round (solution.npz, tracks3d.npz, solve.json)")
    if round is None:
        round = rounds[-1]
    elif round not in rounds:
        raise FileNotFoundError(f"{old_dir}: round {round} is not complete; complete rounds: {rounds}")
    round_dir = old_dir / "rounds" / f"r{round:03d}"
    dataset = Dataset.load(old_dir / "dataset.json")
    with np.load(old_dir / "alignment" / "sync_table.npz") as table:
        cameras = [str(c) for c in table["cameras"]]
        native = table["native"].astype(np.int64)
    timings = {}

    # detections, per camera in parallel (decompression releases the GIL)
    def one(c: int) -> dict:
        info = dataset.cameras[cameras[c]]
        return _camera_table(old_dir, cameras[c], c, info.frame_count, (int(info.width), int(info.height)),
                             native[:, c])

    with ThreadPoolExecutor(max_workers=min(len(cameras), 8)) as pool:
        tables = list(pool.map(one, range(len(cameras))))
    cam_offset = np.concatenate([[0], np.cumsum([len(x["cam"]) for x in tables])]).astype(np.int64)
    det = {name: np.concatenate([x[name] for x in tables]) for name in ("cam", "frame", "idx", "t", "clear", "kept")}
    det["gen"] = np.zeros(int(cam_offset[-1]), np.int16)
    det["cameras"] = np.array(cameras)
    frame_start = [x["start"] for x in tables]
    timings["detections_s"] = round_s(time.perf_counter() - started)

    # tracklets and edges from the round's solution
    mark = time.perf_counter()
    with np.load(round_dir / "solution.npz") as data:
        solution = {name: data[name] for name in data.files}
    if [str(c) for c in solution["cameras"]] != cameras:
        raise ValueError("solution.npz and the sync table list different cameras")
    tracklet_of, tracklets, old_component = _tracklets(cameras, solution, cam_offset, det["frame"])
    component_linked = solution["component_identity"].astype(np.int64)
    edges, edge_stats = _edges(tracklet_of, det["t"], det["frame"], len(tracklets["id"]),
                               np.asarray(tracklets["old_component"], np.int64), component_linked)
    tracklet_component = np.asarray(tracklets["old_component"], np.int64)
    grouping = check_grouping(edges, tracklet_of, len(tracklets["id"]), tracklet_component, component_linked)
    grouping["edges"] = edge_stats
    old_linked = np.where(old_component >= 0, component_linked[np.clip(old_component, 0, None)], -1).astype(np.int32)
    timings["tracklets_edges_s"] = round_s(time.perf_counter() - mark)

    imported = Imported(dataset=old_dir.name, old_dir=old_dir, round=int(round), round_dir=round_dir, cameras=cameras,
                        det=det, cam_offset=cam_offset, frame_start=frame_start, tracklet_of=tracklet_of,
                        tracklets=tracklets, edges=edges, statements=[], notes=[], counts={}, grouping=grouping,
                        old_component=old_component, old_linked=old_linked, appearance=None, source={})
    # human statements: only what maps exactly (12.6)
    mark = time.perf_counter()
    rows, tasks = _read_constraints(old_dir / "engine.sqlite3")
    boxes = np.concatenate([x["boxes"] for x in tables])
    statements, dropped, notes = classify(rows, tasks, imported.det_of_key, tracklet_of, det, boxes, cameras)
    # a seen detection in no tracklet gets one of its own (a statement takes effect on tracklets)
    named = sorted({d for s in statements for d in s.get("a", []) + s.get("b", []) + s.get("seen", [])
                    if tracklet_of[d] < 0})
    for d in named:
        c = int(det["cam"][d])
        tracklet_of[d] = len(tracklets["id"])
        tracklets["id"].append(len(tracklets["id"]))
        tracklets["camera"].append(cameras[c])
        tracklets["camera_index"].append(c)
        tracklets["origin"].append(f"import:named:{cameras[c]}:{int(det['frame'][d])}:{int(det['idx'][d])}")
        tracklets["old_component"].append(-1)
    grouping["named_tracklets"] = len(named)
    contradicted = contradictions(statements, tracklet_of, det["frame"])
    dropped += [{"constraint": s["constraint"], "task": s["task"], "task_type": s["task_type"], "kind": s["kind"],
                 **contradicted[s["constraint"]]} for s in statements if s["constraint"] in contradicted]
    imported.statements = [s for s in statements if s["constraint"] not in contradicted]
    imported.dropped = sorted(dropped, key=lambda x: x["constraint"])
    imported.notes = notes
    imported.old_rows = rows
    imported.counts = import_counts(rows, imported.statements, imported.dropped, notes)
    tracklet_linked = np.full(len(tracklets["id"]), -1, np.int64)
    inside = tracklet_of >= 0
    tracklet_linked[tracklet_of[inside]] = old_linked[inside]
    imported.counts["grouping_support"] = grouping_support(rows, {s["constraint"] for s in imported.statements},
                                                           imported.det_of_key, tracklet_of, tracklet_linked)
    timings["statements_s"] = round_s(time.perf_counter() - mark)
    mark = time.perf_counter()
    imported.appearance = _appearance(round_dir, imported.det_of_key)
    imported.source = _source(old_dir, dataset, int(round), round_dir, store)
    imported.copies = [round_dir / name for name in ("solution.npz", "solve.json", "cluster_index.npz",
                                                      "cluster_index.json", "tracks3d.npz")
                       if (round_dir / name).is_file() and (round_dir / name).stat().st_size <= COPY_MAX_BYTES]
    timings["appearance_source_s"] = round_s(time.perf_counter() - mark)
    timings["total_s"] = round_s(time.perf_counter() - started)
    imported.timings = timings
    return imported


def round_s(value: float) -> float:
    return float(f"{value:.3f}")


def summary(imported: Imported) -> dict:
    """Plain numbers of an extraction (for reports and the CLI)."""
    return {"dataset": imported.dataset, "round": imported.round, "detections": imported.n,
            "clear": int(imported.det["clear"].sum()), "kept": int(imported.det["kept"].sum()),
            "on_timeline": int((imported.det["t"] >= 0).sum()),
            "tracklets": len(imported.tracklets["id"]),
            "dets_in_tracklets": int((imported.tracklet_of >= 0).sum()),
            "edges": dict(Counter(rule for rule, *_ in imported.edges)), "grouping": imported.grouping,
            "statements": len(imported.statements), "counts": imported.counts,
            "appearance_crops": None if imported.appearance is None else int(len(imported.appearance["det"])),
            "timings": imported.timings}


# --------------------------------------------------------------------------- load

def _copy_snapshot(imported: Imported, workspace: Workspace) -> dict:
    """Small derived files of the old round into ``import/``; larger ones are referenced by path (source.json)."""
    copied = {}
    for path in imported.copies:
        target = workspace.imported / path.name
        temporary = target.with_name(target.name + ".tmp")
        shutil.copyfile(path, temporary)
        os.replace(temporary, target)
        copied[path.name] = str(target)
    return copied


def _write_json(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1, default=str), encoding="utf-8")
    os.replace(temporary, path)


def _save_appearance(imported: Imported, workspace: Workspace) -> str | None:
    app = imported.appearance
    if app is None:
        return None
    path = workspace.imported / "appearance.npz"
    temporary = workspace.imported / "appearance.tmp.npz"
    np.savez_compressed(temporary, old_track=app["old_track"], det=app["det"], vectors=app["vectors"],
                        **({"generic": app["generic"]} if app["generic"] is not None else {}))
    os.replace(temporary, path)
    return str(path)


def _sides_one_identity(state, s: dict) -> bool:
    """12.6 (c): each side's seen detections lie in tracklets of ONE identity, now."""
    for side in ("a", "b"):
        identities = {state.identity_of(state.tracklet_of_det(int(d))) for d in s.get(side) or ()}
        if len(identities) != 1 or None in identities:
            return False
    return True


def _side_edit(state, dets: list[int]) -> dict:
    tracklets = sorted({state.tracklet_of_det(int(d)) for d in dets})
    return {"seen": [int(d) for d in dets], "tracklets": tracklets,
            "identity": state.identity_of(tracklets[0]) if tracklets and tracklets[0] >= 0 else None}


def _edit(state, s: dict) -> dict:
    """One exact statement as an edit of docs/REDESIGN.md 12.1 (``State.preview`` / ``State.commit``)."""
    if s["op"] in ("same", "different"):
        return {"action": "belong" if s["op"] == "same" else "not_belong",
                "a": _side_edit(state, s["a"]), "b": _side_edit(state, s["b"])}
    if s["op"] == "cut":
        t = state.tracklet_of_det(int(s["at"]))
        return {"action": "cut", "tracklet": t, "at": [int(s["at"])],
                "seen": [int(d) for d in s["seen"] if state.tracklet_of_det(int(d)) == t]}
    if s.get("seen"):
        tracklets = sorted({state.tracklet_of_det(int(d)) for d in s["seen"]} - {-1})
        seen = [int(d) for d in s["seen"] if state.tracklet_of_det(int(d)) >= 0]
        return {"action": "tracklet_not_object", "tracklets": tracklets, "seen": seen}
    return {"action": "verdict", "dets": [int(d) for d in s["dets"]], "verdict": s["reason"]}


def replay(state, statements: list[dict]) -> tuple[dict, set[int], dict[int, dict]]:
    """Replay exact statements in order through ``State.preview`` / ``State.commit``. Returns (counts per kind, the
    constraints of every collision - the statement and each imported statement or chain link standing against it -,
    statements dropped because a side's seen detections do not lie in ONE identity now). Geometry is accepted: the
    old answer was given seeing the images."""
    from .state import EditError

    counts: dict[str, Counter] = defaultdict(Counter)
    collided: set[int] = set()
    spans: dict[int, dict] = {}
    constraint_of: dict[int, int] = {}
    for s in statements:
        name = f"{s['kind']}:{s['op']}"
        if s["op"] in ("same", "different") and not _sides_one_identity(state, s):
            spans[s["constraint"]] = {"reason": "side_spans_identities"}
            counts[name]["side_spans_identities"] += 1
            continue
        edit = _edit(state, s)
        try:
            plan = state.preview(edit, s["author"], source="import:human", context=s["context"])
        except EditError as error:
            spans[s["constraint"]] = {"reason": "side_spans_identities", "edit_error": error.args[0] if error.args else
                                      type(error).__name__}
            counts[name]["edit_refused"] += 1
            continue
        against = set()
        for item in plan["against"]:
            if item["kind"] == "statement":
                against.add(constraint_of.get(item["evidence"]))
            elif item["kind"] == "chain" and not item.get("machine"):  # only chains of human statements contradict
                against |= {constraint_of.get(link["evidence"]) for link in item["links"] if link["evidence"]}
        against.discard(None)
        if against:  # an earlier imported statement (or a chain of them) stands against it: none of them is kept
            collided |= against | {s["constraint"]}
            counts[name]["collided"] += 1
            continue
        answer = state.commit(edit, s["author"], accept=True, ts=_iso(s["ts"]), context=s["context"],
                              source="import:human")
        for evidence in answer.statements:
            constraint_of[int(evidence)] = s["constraint"]
        counts[name]["committed"] += 1
        if any(i["kind"] == "geometry" for i in plan["against"]):
            counts[name]["geometry_accepted"] += 1
    return {k: dict(v) for k, v in sorted(counts.items())}, collided, spans


def _same_time(state) -> dict:
    """The same-time rule over every identity (docs/REDESIGN.md 14): the old grouping's machine links were committed
    without checks, so the links that hold two people one camera shows at once are withdrawn here; what imported human
    answers hold is left to the person (R5). A summary for the report."""
    from . import geometry3d, sametime  # noqa: F401 (geometry3d registers the checks)
    rep = sametime.enforce(state, None, author="import")
    return {"withdrawn": [{"identity": w["identity"], "links": len(w["links"]), "dets": w["dets_changed"],
                           "raised": len(w["raised"])} for w in rep["withdrawn"]],
            "held": [it["identity"] for it in rep["held"]], "odd": [it["identity"] for it in rep["odd"]],
            "skipped": rep["skipped"], "no_geometry": bool(rep.get("no_geometry"))}


def load(imported: Imported, workspace: Workspace, replay_statements: bool = True, same_time: bool = True) -> dict:
    """Create the State with the old grouping as machine links, then replay the exact statements (12.6). A statement
    that an earlier imported statement stands against is not imported, and neither is the earlier one: the replay is
    repeated without them until nothing collides. The dropped answers' old ids go to ``import/dropped.json`` (for the
    record; the engine never reads it)."""
    from .state import State

    started = time.perf_counter()
    workspace.make()
    copied = _copy_snapshot(imported, workspace)
    source = {**imported.source, "snapshot": copied}
    det = {name: imported.det[name] for name in ("cam", "frame", "idx", "t", "gen", "clear", "kept", "cameras")}
    meta = {int(t): {"origin": origin} for t, origin in zip(imported.tracklets["id"], imported.tracklets["origin"])}
    machine_ts = _iso((imported.round_dir / "solution.npz").stat().st_mtime)
    excluded: dict[int, dict] = {}
    statements = list(imported.statements) if replay_statements else []
    passes = []
    while True:
        state = State.create(workspace, det, imported.tracklet_of, meta, imported.edges, source, ts=machine_ts)
        mark = time.perf_counter()
        counts, collided, spans = replay(state, [s for s in statements if s["constraint"] not in excluded])
        passes.append({"replay_s": round_s(time.perf_counter() - mark), "collided": len(collided),
                       "spans": len(spans)})
        new = {c: {"reason": "contradicted", "at_replay": True} for c in collided if c not in excluded}
        new.update({c: v for c, v in spans.items() if c not in excluded})
        if not collided:
            excluded.update(new)
            break
        excluded.update(new)
        state.close()
        for path in (workspace.db, workspace.db.with_name("state.sqlite3-wal"), workspace.db.with_name("state.sqlite3-shm"),
                     workspace.det_npz, workspace.tracklet_of_npy, workspace.flags_npy, workspace.arrays / "arrays.gen"):
            if path.exists():
                path.unlink()
    state.verify()
    same_time = _same_time(state) if same_time else None  # a re-import applies it after its own statements
    by_constraint = {s["constraint"]: s for s in imported.statements}
    dropped = list(imported.dropped) + [
        {"constraint": c, "task": by_constraint[c]["task"], "task_type": by_constraint[c]["task_type"],
         "kind": by_constraint[c]["kind"], **v} for c, v in sorted(excluded.items())]
    kept = [s for s in imported.statements if s["constraint"] not in excluded]
    tracklet_of = imported.tracklet_of
    tracklet_linked = np.full(len(imported.tracklets["id"]), -1, np.int64)
    inside = tracklet_of >= 0
    tracklet_linked[tracklet_of[inside]] = imported.old_linked[inside]
    support = grouping_support(imported.old_rows, {s["constraint"] for s in kept}, imported.det_of_key, tracklet_of,
                               tracklet_linked)
    report = {"dataset": imported.dataset, "round": imported.round, "replay": counts, "passes": passes,
              "imported": {**import_counts(imported.old_rows, kept, dropped, imported.notes),
                           "grouping_support": support}, "verify": "ok",
              "conflicts_open": len(state.conflicts()), "same_time": same_time,
              "total_s": round_s(time.perf_counter() - started),
              "appearance": _save_appearance(imported, workspace), "snapshot": copied, "extract": summary(imported)}
    _write_json(workspace.imported / "notes.json", imported.notes)
    _write_json(workspace.imported / "dropped.json",
                {"why": "old answers not imported (docs/REDESIGN.md 12.6); for the record, never read by the engine",
                 "dropped": dropped})
    _write_json(workspace.imported / "report.json", report)
    state.close()
    return report


def run(dataset: str, round: int | None = None, data_root=None) -> dict:  # noqa: A002 - the CLI's name
    """``python -m de2 import DATASET``: extract the old workspace, create the de2 workspace, replay, verify."""
    old_dir = OLD_DATA_ROOT / dataset
    workspace = Workspace.of(dataset, data_root)
    if workspace.db.exists():
        raise FileExistsError(f"{workspace.root} already holds a state; remove it to import again")
    imported = extract(old_dir, round)
    report = load(imported, workspace)
    s = report["extract"]
    totals = report["imported"]["totals"]
    print(f"{dataset}: round r{imported.round:03d}, {s['detections']} detections, {s['tracklets']} tracklets, "
          f"{sum(s['edges'].values())} machine links; grouping reproduced: "
          f"{s['grouping']['components']['equal'] and s['grouping']['linked_tracks']['equal']}")
    print(f"  old answers: {totals.get('exact', 0)} imported exactly; dropped "
          f"{ {k: v for k, v in totals.items() if k != 'exact'} } (old ids in import/dropped.json)")
    for kind, value in report["replay"].items():
        print(f"  {kind}: {value}")
    print(f"  verify {report['verify']}; {report['total_s']} s in {len(report['passes'])} pass(es)")
    from .state import State
    report["warm"] = warm(State.open(workspace))
    return report


def warm(state) -> dict:
    """Appearance vectors from the old caches, then every identity's 3D positions and the proposers' index
    (``python -m de2 warm``; also run after an import). Prints and returns the time of each."""
    from . import appearance, propose

    started = time.perf_counter()
    counts = appearance.build(state.ws, state.cameras, state.det["cam"])
    appearance_s = round_s(time.perf_counter() - started)
    print(f"  appearance vectors {counts} in {appearance_s} s")
    mark = time.perf_counter()
    warmed = propose.warm(state)
    print(f"  warm: {warmed['identities']} identities, geometry {warmed['geometry_s']} s "
          f"({warmed['triangulated']} instants triangulated), proposers' index {warmed['index_s']} s, "
          f"total {round_s(time.perf_counter() - mark)} s")
    return {"appearance": counts, "appearance_s": appearance_s, **warmed}


# --------------------------------------------------------------------------- re-import of an existing workspace

STATE_FILES = ("state.sqlite3", "state.sqlite3-wal", "state.sqlite3-shm", "arrays", "source.json", "import")


def _all_evidence(state) -> list[dict]:
    rows, offset = [], 0
    while True:
        page = state.log(limit=10000, offset=offset)
        rows += page
        offset += len(page)
        if len(page) < 10000:
            break
    return sorted(rows, key=lambda r: r["id"])


def _old_constraint(state, evidence_id) -> int | None:
    """The old constraint an imported statement came from (None: not an imported statement)."""
    row = state.evidence(int(evidence_id)) if evidence_id is not None else None
    return (((row or {}).get("payload") or {}).get("context") or {}).get("old_constraint")


def _own_statements(state) -> list[dict]:
    """Every statement made in de2 itself (source ``human``), oldest first, with what it saw as detection keys and,
    for a rename, the keys of the identity's detections then (identity ids do not survive a rebuild)."""
    out = []
    for row in _all_evidence(state):
        if row["source"] != "human":
            continue
        p = dict(row["payload"] or {})
        keys = {}
        for name in ("a", "b", "dets"):
            value = p.get(name) or ()
            if isinstance(value, dict):  # an edit's side: {seen, tracklets, identity}
                value = value.get("seen") or ()
            keys[name] = [state.key_of_det(int(d)) for d in value]
        if p.get("at") is not None:
            keys["at"] = [state.key_of_det(int(d)) for d in (p["at"] if isinstance(p["at"], list) else [p["at"]])]
        oth = (row.get("result") or {}).get("others") if row["kind"] == "member" else None
        if oth:  # what a person's move decided for the others (docs/REDESIGN.md 15): replayed as decided
            from .state import unpack_dets
            for name in ("follow", "unassoc"):
                z = oth.get(f"{name}_z")
                keys[f"others_{name}"] = [state.key_of_det(int(d)) for d in unpack_dets(z)] if z else []
        if row["kind"] == "rename" and p.get("identity") is not None:
            known = {int(i["id"]) for i in state.identities()}
            members = state.tracklets_of(int(p["identity"])) if int(p["identity"]) in known else []
            keys["members"] = [state.key_of_det(int(d)) for t in members for d in state.dets_of(t)[:3]]
        out.append({"id": row["id"], "ts": row["ts"], "author": row["author"], "kind": row["kind"],
                    "status": row["status"], "payload": p, "keys": keys,
                    "old_constraint": _old_constraint(state, p.get("target")) if row["kind"] == "retract" else None})
    return out


def _replay_own(state, own: list[dict]) -> dict:
    """Replay de2's own statements in order through ``State.commit`` on the re-imported state (later answer wins among
    them). A statement whose seen detections no longer exist or lie in no tracklet, or that a chain of statements
    now blocks, is stale: reported, not forced. A retract of an imported answer that the exact-only import no longer
    holds has nothing to withdraw: reported as moot."""
    from .state import EditError, NeedsAccept, NeedsChoice

    new_answer: dict[int, int] = {}
    imported_answer: dict[int, int] = {}
    for row in _all_evidence(state):
        context = (row["payload"] or {}).get("context") or {}
        if row["source"] == "import:human" and "old_constraint" in context:
            imported_answer.setdefault(int(context["old_constraint"]), int(row.get("answer") or row["id"]))
    done, stale, moot = [], [], []

    def dets(keys):
        out = [state.det_of_key(k) for k in keys or ()]
        if any(d is None or state.tracklet_of_det(int(d)) < 0 for d in out):
            return None
        return [int(d) for d in out]

    def side(seen):
        tracklets = sorted({state.tracklet_of_det(d) for d in seen})
        identities = {state.identity_of(t) for t in tracklets}
        return {"seen": seen, "tracklets": tracklets, "identity": identities.pop() if len(identities) == 1 else None}

    for s in own:
        p, keys, kind = s["payload"], s["keys"], s["kind"]
        common = {"ts": s["ts"], "context": {**(p.get("context") or {}), "reimport": {"was": s["id"]}},
                  "source": "human"}
        why, answer, edit = None, None, None
        if kind in ("same", "different", "member"):
            a, b = dets(keys["a"]), dets(keys["b"])
            if not a or not b:
                why = "a seen detection no longer exists or is in no tracklet"
            else:
                relation = p.get("relation") or kind
                edit = {"action": "belong" if relation == "same" else "not_belong", "a": side(a), "b": side(b)}
                if relation == "same" and isinstance((p.get("action") or {}).get("still"), str):
                    edit["still"] = p["action"]["still"]
                if relation != "same" and ("others_follow" in keys or "others_unassoc" in keys):
                    from .state import pack_dets  # the direction the person gave, as decided, not the defaults now
                    zs = {}
                    for name in ("follow", "unassoc"):
                        ds = [d for d in (state.det_of_key(k) for k in keys.get(f"others_{name}") or ()) if d is not None]
                        zs[name] = pack_dets(ds) if ds else None
                    edit["_others_z"] = zs
        elif kind in ("cut", "tracklet_cut"):
            at = dets(keys.get("at"))
            if not at:
                why = "the cut detection is in no tracklet"
            else:
                edit = {"action": "cut", "tracklet": state.tracklet_of_det(at[0]), "at": at}
        elif kind in ("reject", "verdict"):
            d = [state.det_of_key(k) for k in keys["dets"] or ()]
            if not d or any(x is None for x in d):
                why = "a seen detection no longer exists"
            else:
                edit = {"action": "verdict", "dets": [int(x) for x in d], "verdict": p.get("reason") or p.get("verdict")}
        elif kind in ("retract", "undo"):
            target = p.get("target")
            mapped = new_answer.get(target)
            if mapped is None and s["old_constraint"] is not None:
                mapped = imported_answer.get(int(s["old_constraint"]))
                if mapped is None:
                    moot.append({"was": s["id"], "kind": kind, "author": s["author"], "ts": s["ts"],
                                 "old_constraint": s["old_constraint"]})
                    continue
            if mapped is None:
                why = "what it withdrew is not in the re-imported state"
            else:
                try:
                    answer = state.undo(mapped, s["author"], **common)
                except EditError as error:
                    why = f"it cannot be undone now ({error.args[0] if error.args else type(error).__name__})"
        elif kind in ("rename", "label"):
            members = [d for d in (dets(keys.get("members")) or []) if state.tracklet_of_det(d) >= 0]
            identities = Counter(i for i in (state.identity_of(state.tracklet_of_det(d)) for d in members)
                                 if i is not None)
            if not identities:
                why = "the identity it named is not in the re-imported state"
            else:
                edit = {"action": "rename", "identity": identities.most_common(1)[0][0], "label": p.get("label")}
        elif kind == "interest":  # "of interest" (docs/REDESIGN.md 17): replayed on the detections it saw
            seen = [d for d in (state.det_of_key(k) for k in keys.get("dets") or ()) if d is not None]
            try:
                out = state.say_interest(seen, bool(p.get("of_interest")), s["author"], note=p.get("note"),
                                         context=common["context"], ts=s["ts"])
                done.append({"was": s["id"], "kind": kind, "now": out.evidence_id, "superseded": []})
            except EditError as error:
                why = f"refused: {error.args[0] if error.args else type(error).__name__}"
        elif kind == "publish":
            why = "a publication is a record of the past, not replayed"
        else:
            why = f"a '{kind}' statement is not replayed by a re-import"
        if edit is not None:
            try:
                answer = state.commit(edit, s["author"], accept=True, **common)
            except NeedsChoice:
                why = "a chain of statements stands against it now"
            except (NeedsAccept, EditError) as error:
                why = f"refused: {error.args[0] if error.args else type(error).__name__}"
        if answer is not None:
            new_answer[s["id"]] = answer.answer
            done.append({"was": s["id"], "kind": kind, "now": answer.answer,
                         "superseded": list(answer.superseded)})
        if why:
            stale.append({"was": s["id"], "kind": kind, "author": s["author"], "ts": s["ts"], "why": why})
    return {"replayed": done, "stale": stale, "moot": moot}


def reimport(dataset: str, data_root=None, out=print) -> dict:
    """``python -m de2 reimport DATASET``: rebuild an existing workspace from its old workspace under the exact-only
    rule (12.6), keeping the previous state in a dated backup folder next to it, then replay every statement made in
    de2 itself in order. Statements that no longer fit are reported as stale, not forced. ``cache/`` stays (it is
    keyed by detections, not by the state)."""
    from .state import State

    workspace = Workspace.of(dataset, data_root)
    if not workspace.db.is_file():
        raise FileNotFoundError(f"{workspace.root}: no state to re-import")
    state = State.open(workspace)
    own = _own_statements(state)
    before = {"conflicts": len(state.conflicts()), "identities": len(state.identities()),
              "evidence": len(_all_evidence(state))}
    source = workspace.source()
    state.close()
    backup = workspace.root.parent / f"{workspace.root.name}.backup-{time.strftime('%Y%m%d-%H%M%S')}"
    backup.mkdir()
    for name in STATE_FILES:
        if (workspace.root / name).exists():
            os.replace(workspace.root / name, backup / name)
    out(f"{dataset}: previous state kept in {backup}")
    imported = extract(Path(source["old_workspace"]), int(source["round"]["number"]))
    report = load(imported, workspace, same_time=False)
    state = State.open(workspace)
    own_result = _replay_own(state, own)
    report["same_time"] = _same_time(state)
    state.verify()
    report.update(reimport={"backup": str(backup), "own_statements": len(own), **own_result, "before": before,
                            "after": {"conflicts": len(state.conflicts()), "identities": len(state.identities()),
                                      "evidence": len(_all_evidence(state))}})
    _write_json(workspace.imported / "report.json", report)
    totals = report["imported"]["totals"]
    out(f"  old answers: {totals.get('exact', 0)} imported exactly, dropped "
        f"{ {k: v for k, v in totals.items() if k != 'exact'} }")
    out(f"  de2 statements: {len(own)}; replayed {len(own_result['replayed'])} (superseding "
        f"{sum(len(x['superseded']) for x in own_result['replayed'])} earlier statements); "
        f"stale {len(own_result['stale'])}; moot {len(own_result['moot'])} (withdrew imported answers the exact-only "
        "import does not hold)")
    for item in own_result["stale"]:
        out(f"    stale: statement {item['was']} ({item['kind']} by {item['author']}, {item['ts']}): {item['why']}")
    out(f"  before: {before}; after: {report['reimport']['after']}; verify ok")
    return report

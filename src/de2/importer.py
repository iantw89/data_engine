"""Import a workspace of the current engine into de2 (docs/REDESIGN.md, sections 2-5 and 10).

``extract(old_dir, round=None) -> Imported`` reads the old workspace strictly read-only and returns plain arrays:

* the detection table (section 3) for every detection of the raw store;
* ``tracklet_of``: one tracklet per (camera, old ``atom_<cam>`` id); detections the old solve attached by projection
  (a ``component_<cam>`` but no atom) become tracklets of runs of consecutive frames per (camera, old component);
  everything else -1;
* machine ``same`` edges reproducing the old grouping: inside an old component a maximum spanning tree over the
  number of common instants (rule ``import:assoc``), between the components of one old linked track a chain in time
  order (rule ``import:link``). ``Imported.grouping`` says whether the edges reproduce the old grouping exactly;
* every human row of the old ``constraints`` table translated to State operations, in the order they were given;
* appearance vectors of the old cluster index, and the paths / fingerprints for ``source.json``.

``load(imported, workspace)`` creates the State and replays the statements; ``run(dataset)`` does both.
Old field names (atom, component, linked track) appear here only to name the old files' fields.
"""
from __future__ import annotations

import hashlib
import json
import re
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
    statements: list[dict]  # operations in the order given (see translate_constraints)
    notes: list[dict]  # human rows that are not evidence about detections (not replayed)
    counts: dict  # translated / dropped / skipped per kind
    grouping: dict  # verification of the edge set against the old grouping
    old_component: np.ndarray  # (N,) old component per det (-1 none), for later comparison
    old_linked: np.ndarray  # (N,) old linked track per det (-1 none)
    appearance: dict | None  # old cluster index: per crop the old track, det and vectors (both models)
    source: dict  # paths + fingerprints for source.json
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


def _named_without_tracklet(rows: list[dict], det_of_key, tracklet_of: np.ndarray) -> list[int]:
    """Detections named by a human statement that is replayed (active, or superseded by a later answer) and that
    are in no tracklet, in id order."""
    named = set()
    for row in rows:
        if row["source"] != "human" or row["kind"] not in STATEMENT_KINDS:
            continue
        if not row["active"] and row.get("superseded_by") is None:
            continue
        for key in json.loads(row["a"] or "[]") + json.loads(row["b"] or "[]"):
            d = det_of_key(key)
            if d is not None and tracklet_of[d] < 0:
                named.add(d)
    return sorted(named)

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
            "t": t.astype(np.int32), "clear": clear, "kept": kept, "start": detections.start.astype(np.int64)}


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


# --------------------------------------------------------------------------- human statements

def _read_constraints(db_path: Path) -> tuple[list[dict], dict[int, dict]]:
    connection = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in connection.execute("SELECT * FROM constraints ORDER BY id")]
        tasks = {int(r["id"]): dict(r) for r in connection.execute(
            "SELECT id, type, answered, answered_by, payload FROM tasks")}
    finally:
        connection.close()
    return rows, tasks


def _shown_keys(payload) -> set[str]:
    """Every detection key a task's screen showed as an image (the ``highlight`` of its panels)."""
    found: set[str] = set()

    def walk(x, name=None):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, k)
        elif isinstance(x, list):
            for v in x:
                walk(v, name)
        elif name == "highlight" and isinstance(x, str):
            found.add(x)

    walk(payload)
    return found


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


def _shown_frames(keys) -> dict[str, np.ndarray]:
    out = defaultdict(list)
    for key in keys:
        cf = _camera_frame(key)
        if cf is not None:
            out[cf[0]].append(cf[1])
    return {camera: np.array(sorted(frames)) for camera, frames in out.items()}


def _was_shown(key, shown: dict[str, np.ndarray]) -> bool:
    """The detection is one a screen showed: same camera, a frame within ``IMPORT_SHOWN_FRAMES`` of a shown image's.
    (A tolerance, not identity: the RF-DETR backfill of 2026-11-24 rewrote the constraints' keys, not the stored
    screens, and moved some by a frame.)"""
    cf = _camera_frame(key)
    if cf is None or cf[0] not in shown:
        return False
    frames = shown[cf[0]]
    i = int(np.searchsorted(frames, cf[1]))
    return any(0 <= j < len(frames) and abs(int(frames[j]) - cf[1]) <= config.IMPORT_SHOWN_FRAMES for j in (i - 1, i))


def stretches(a: list[int], b: list[int], det_t: np.ndarray, window: int) -> tuple[list[tuple[list, list]], int]:
    """Pairs (a part, b part) of one stretch of time each: a's detections closer than ``window`` instants to each other
    form a stretch, paired with b's detections within ``window`` of it. Returns the pairs and how many detections were
    left without a counterpart (or without a sync instant)."""
    timed_a = sorted((int(det_t[x]), x) for x in a if det_t[x] >= 0)
    timed_b = [(int(det_t[x]), x) for x in b if det_t[x] >= 0]
    groups: list[list[tuple[int, int]]] = []
    for t, x in timed_a:
        if groups and t - groups[-1][-1][0] <= window:
            groups[-1].append((t, x))
        else:
            groups.append([(t, x)])
    pairs, used_b = [], set()
    for group in groups:
        lo, hi = group[0][0] - window, group[-1][0] + window
        near = [x for t, x in timed_b if lo <= t <= hi]
        if near:
            pairs.append(([x for _, x in group], near))
            used_b.update(near)
    used = sum(len(pa) for pa, _ in pairs) + len(used_b)
    return pairs, len(set(a)) + len(set(b)) - used


def translate_constraints(rows: list[dict], tasks: dict[int, dict], det_of_key, tracklet_of: np.ndarray,
                          det_frame: np.ndarray, det_t: np.ndarray | None = None):
    """Human rows of the old constraints table -> State operations in the order given, plus notes and counts.

    Each operation: ``{"op", "ts" (epoch s), "author", "constraint", "kind", "seq", <op arguments>}``; ops are
    ``say_same(a, b, force)``, ``say_different(a, b, odd)``, ``cut(at, keep_apart)``,
    ``reject(dets | tracklet, reason)`` and ``retract(target)`` (target: the old constraint id whose evidence is
    taken back). Old rows superseded by a later answer are replayed and then retracted at the superseding answer's
    time; inactive rows nobody superseded (e.g. deactivated by a store backfill) are skipped and counted."""
    counts = {"rows": len(rows), "machine_rows": 0, "translated": Counter(), "ops": Counter(), "notes": Counter(),
              "dropped_keys": Counter(), "dropped_no_tracklet": Counter(), "skipped": Counter(),
              "inactive_replayed_then_retracted": 0,
              "inactive_skipped": Counter(), "unknown_kind": Counter(), "narrowed": Counter(),
              "narrowed_dropped_dets": Counter(), "narrowed_examples": defaultdict(list)}
    notes, statements = [], []
    by_id = {int(r["id"]): r for r in rows}

    def given(row: dict) -> float:
        task = tasks.get(int(row["task_id"])) if row.get("task_id") is not None else None
        if task is not None and task.get("answered") is not None:
            return float(task["answered"])
        return float(row["created"])

    def author(row: dict, detail: dict) -> str:
        task = tasks.get(int(row["task_id"])) if row.get("task_id") is not None else None
        return str((task or {}).get("answered_by") or detail.get("answered_by") or "unknown")

    def dets(keys, kind) -> list[int]:
        out = []
        for key in keys:
            det = det_of_key(key)
            if det is None:
                counts["dropped_keys"][kind] += 1
            elif det not in out:
                out.append(det)
        return out

    for row in rows:
        kind, source = str(row["kind"]), str(row["source"])
        if source != "human":
            counts["machine_rows"] += 1
            continue
        detail = json.loads(row["detail"] or "{}")
        a_keys, b_keys = json.loads(row["a"] or "[]"), json.loads(row["b"] or "[]")
        ts, who = given(row), author(row, detail)
        base = {"ts": ts, "author": who, "constraint": int(row["id"]), "kind": kind,
                "context": {"old_constraint": int(row["id"]), "task_id": row.get("task_id"),
                            "task_type": detail.get("task_type"), "old_round": row.get("round")}}
        if kind in NOTE_KINDS:
            notes.append({**base, "a": a_keys, "b": b_keys, "detail": detail, "active": bool(row["active"])})
            counts["notes"][kind] += 1
            continue
        if kind not in STATEMENT_KINDS:
            counts["unknown_kind"][kind] += 1
            continue
        superseded = row.get("superseded_by")
        if not row["active"] and superseded is None:
            counts["inactive_skipped"][kind] += 1
            continue
        # Say no more than the person saw (see narrowing in the module docstring).
        task = tasks.get(int(row["task_id"])) if row.get("task_id") is not None else None
        narrowed = None
        if task is not None and detail.get("task_type") == "detection_triage" and (
                (kind == "different" and detail.get("image_flag") == "other_person")
                or (kind == "not_person" and detail.get("scope") != "detection")):
            shown = _shown_frames(_shown_keys(json.loads(task.get("payload") or "{}")))
            side = "b" if kind == "different" else "a"
            keys = b_keys if side == "b" else a_keys
            kept_keys = [k for k in keys if _was_shown(k, shown)]
            if len(kept_keys) < len(keys):
                narrowed = {"rule": "triage_shown", "side": side, "from": len(keys), "kept": len(kept_keys),
                            "dropped": len(keys) - len(kept_keys)}
                if side == "b":
                    b_keys = kept_keys
                else:
                    a_keys = kept_keys
        a, b = dets(a_keys, kind), dets(b_keys, kind)
        if kind in ("same", "duplicate", "different"):  # State: such a statement names detections of tracklets
            loose = [x for x in a + b if tracklet_of[x] < 0]
            if loose:
                counts["dropped_no_tracklet"][kind] += len(loose)
                a, b = [x for x in a if tracklet_of[x] >= 0], [x for x in b if tracklet_of[x] >= 0]
        ops = []
        if kind in ("same", "duplicate"):
            if a and b:
                force = kind == "duplicate" or bool(detail.get("despite_apart"))
                ops.append({"op": "say_same", "a": a, "b": b, "force": force})
        elif kind == "different" and detail.get("task_type") == "answer_conflict" and detail.get("camera")                 and det_t is not None:
            # "this camera's images are someone else than its other cameras' images": compared stretch by stretch
            window = int(round(config.IMPORT_STRETCH_S * config.SYNC_HZ))
            pairs, dropped = stretches(a, b, det_t, window)
            for pa, pb in pairs:
                ops.append({"op": "say_different", "a": pa, "b": pb, "odd": "a"})
            if len(pairs) != 1 or dropped:
                narrowed = {"rule": "camera_stretches", "stretches": len(pairs), "dropped": dropped,
                            "from": [len(a), len(b)]}
        elif kind == "different":
            if a and b:
                ops.append({"op": "say_different", "a": a, "b": b,
                            "odd": "a" if detail.get("image_flag") == "other_person" else None})
        elif kind == "split":
            if b:
                at = b[0]
                if tracklet_of[at] < 0:
                    counts["skipped"]["split_without_tracklet"] += 1
                    continue
                # The old split cut the tracker's raw tracklet at b[0] and kept a apart from b. Our tracklets are
                # the old solve's pieces, often already cut near there: the two parts of the cut are kept apart only
                # when the person judged both, i.e. 'a' has a detection of that tracklet before b[0].
                same = tracklet_of[at]
                judged_before = any(tracklet_of[x] == same and det_frame[x] < det_frame[at] for x in a)
                ops.append({"op": "cut", "at": at, "keep_apart": bool(judged_before)})
                # where 'a' lies outside the cut tracklet, it is kept apart from 'b' directly
                outside = [x for x in a if tracklet_of[x] >= 0 and tracklet_of[x] != tracklet_of[at]]
                after = [x for x in b if tracklet_of[x] >= 0]
                if outside:
                    ops.append({"op": "say_different", "a": outside, "b": after, "odd": None})
        elif kind == "not_person":
            if a:
                reason = "mixed" if detail.get("problem") == "mixed_pose" else "not_object"
                if detail.get("scope") == "detection":
                    ops.append({"op": "reject", "dets": a, "tracklet": None, "reason": reason})
                else:  # the old solve rejected the whole tracklet of each sample
                    loose = [x for x in a if tracklet_of[x] < 0]
                    for tracklet in sorted({int(tracklet_of[x]) for x in a if tracklet_of[x] >= 0}):
                        ops.append({"op": "reject", "dets": None, "tracklet": tracklet, "reason": reason})
                    if loose:
                        ops.append({"op": "reject", "dets": loose, "tracklet": None, "reason": reason})
        elif kind == "bad_pose":
            if a:
                ops.append({"op": "reject", "dets": a, "tracklet": None, "reason": "bad_pose"})
        if narrowed is not None:
            rule = narrowed["rule"]
            counts["narrowed"][rule] += 1
            counts["narrowed_dropped_dets"][rule] += int(narrowed["dropped"])
            if len(counts["narrowed_examples"][rule]) < 3:
                counts["narrowed_examples"][rule].append({"constraint": int(row["id"]), "task": row.get("task_id"),
                                                          **narrowed, "ops": len(ops)})
            base["context"] = {**base["context"], "narrowed": narrowed}
        if not ops:
            if narrowed is not None:
                counts["skipped"]["narrowed_to_nothing"] += 1
                notes.append({**base, "a": a_keys, "b": b_keys, "detail": detail, "active": bool(row["active"]),
                              "why": "nothing the person saw is left after narrowing"})
                continue
            counts["skipped"][f"{kind}_empty_side"] += 1
            continue
        counts["translated"][kind] += 1
        for sub, op in enumerate(ops):
            counts["ops"][op["op"]] += 1
            statements.append({**base, **op, "sub": sub})
        if not row["active"]:
            later = by_id.get(int(superseded))
            when = given(later) if later is not None else ts
            by_author = author(later, json.loads(later["detail"] or "{}")) if later is not None else who
            statements.append({**base, "op": "retract", "target": int(row["id"]), "ts": max(when, ts),
                               "author": by_author, "superseded_by": int(superseded), "sub": 0})
            counts["inactive_replayed_then_retracted"] += 1
    # order: by time given; a retract goes just before the answer that superseded it, never before its target
    position = {}
    statements.sort(key=lambda s: (s["ts"], s["op"] != "retract", s["constraint"], s["sub"]))
    for i, s in enumerate(statements):
        if s["op"] != "retract":
            position.setdefault(s["constraint"], i)
    keyed = []
    for i, s in enumerate(statements):
        key = float(i)
        if s["op"] == "retract":
            target_at = max(j for j, x in enumerate(statements) if x["constraint"] == s["target"] and x["op"] != "retract")
            by = position.get(s["superseded_by"])
            key = by - 0.5 if by is not None and by > target_at else max(key, target_at + 0.5)
        keyed.append((key, i, s))
    statements = [s for _, _, s in sorted(keyed, key=lambda x: (x[0], x[1]))]
    for seq, s in enumerate(statements):
        s["seq"] = seq
    counts["narrowed_examples"] = dict(counts["narrowed_examples"])
    for name in ("translated", "ops", "notes", "dropped_keys", "dropped_no_tracklet", "skipped", "inactive_skipped",
                 "unknown_kind", "narrowed", "narrowed_dropped_dets"):
        counts[name] = dict(counts[name])
    return statements, notes, counts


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


def _source(old_dir: Path, dataset: Dataset, round_number: int, round_dir: Path) -> dict:
    calibration = old_dir / "calibration" / "calibration.json"
    if not calibration.is_file():
        from data_engine.config import load_site
        calibration = Path(load_site()["calibration"])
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
        "calibration": _fingerprint(calibration, full=True),
        "sync_table": _fingerprint(old_dir / "alignment" / "sync_table.npz", full=True),
        "old_database": str(old_dir / "engine.sqlite3"),
        "tracks3d": _fingerprint(tracks3d),
        "videos": videos,
    }


def extract(old_workspace_dir, round: int | None = None) -> Imported:  # noqa: A002 - the CLI's name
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
    # every detection a replayed human statement names gets a tracklet (State operations need one)
    rows, tasks = _read_constraints(old_dir / "engine.sqlite3")
    frames_of = [x["start"] for x in tables]
    named = _named_without_tracklet(rows, lambda key: _det_of_key(cameras, frames_of, cam_offset, key), tracklet_of)
    for d in named:
        c = int(det["cam"][d])
        tracklet_of[d] = len(tracklets["id"])
        tracklets["id"].append(len(tracklets["id"]))
        tracklets["camera"].append(cameras[c])
        tracklets["camera_index"].append(c)
        tracklets["origin"].append(f"import:named:{cameras[c]}:{int(det['frame'][d])}:{int(det['idx'][d])}")
        tracklets["old_component"].append(-1)
    n_tracklets = len(tracklets["id"])
    tracklet_component = np.asarray(tracklets["old_component"], np.int64)
    grouping = check_grouping(edges, tracklet_of, n_tracklets, tracklet_component, component_linked)
    grouping["edges"] = edge_stats
    grouping["named_tracklets"] = len(named)
    old_linked = np.where(old_component >= 0, component_linked[np.clip(old_component, 0, None)], -1).astype(np.int32)
    timings["tracklets_edges_s"] = round_s(time.perf_counter() - mark)

    imported = Imported(dataset=old_dir.name, old_dir=old_dir, round=int(round), round_dir=round_dir, cameras=cameras,
                        det=det, cam_offset=cam_offset, frame_start=frame_start, tracklet_of=tracklet_of,
                        tracklets=tracklets, edges=edges, statements=[], notes=[], counts={}, grouping=grouping,
                        old_component=old_component, old_linked=old_linked, appearance=None, source={})
    # human statements
    mark = time.perf_counter()
    imported.statements, imported.notes, imported.counts = translate_constraints(rows, tasks, imported.det_of_key,
                                                                               tracklet_of, det["frame"], det["t"])
    timings["statements_s"] = round_s(time.perf_counter() - mark)
    mark = time.perf_counter()
    imported.appearance = _appearance(round_dir, imported.det_of_key)
    imported.source = _source(old_dir, dataset, int(round), round_dir)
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


def load(imported: Imported, workspace: Workspace, replay: bool = True, trace: list | None = None) -> dict:
    """Create the State from an extraction, replay the human statements through its operations, then commit the
    imported machine grouping with ``add_machine_edges`` (its checks skip what a human statement forbids).

    The old grouping was computed after every answer: committing it first and replaying the history over it would
    let early answers min-cut a grouping that later answers had already shaped, and report conflicts the old engine
    never had. Human statements therefore meet only each other; the machine edges come last, as the old solve did."""
    from .state import State

    started = time.perf_counter()
    workspace.make()
    copied = _copy_snapshot(imported, workspace)
    source = {**imported.source, "snapshot": copied}
    det = {name: imported.det[name] for name in ("cam", "frame", "idx", "t", "gen", "clear", "kept", "cameras")}
    meta = {int(t): {"origin": origin} for t, origin in zip(imported.tracklets["id"], imported.tracklets["origin"])}
    state = State.create(workspace, det, imported.tracklet_of, meta, (), source)
    report = {"dataset": imported.dataset, "round": imported.round, "create_s": round_s(time.perf_counter() - started)}
    appearance = _save_appearance(imported, workspace)
    _write_json(workspace.imported / "notes.json", imported.notes)
    replayed = {}
    if replay:
        mark = time.perf_counter()
        replayed = replay_statements(state, imported.statements, trace)
        report["replay_s"] = round_s(time.perf_counter() - mark)
    mark = time.perf_counter()
    machine_ts = _iso((imported.round_dir / "solution.npz").stat().st_mtime)
    machine = {}
    for rule in sorted({rule for rule, *_ in imported.edges}):
        outcome = state.add_machine_edges(rule, [(a, b, score) for r, a, b, score in imported.edges if r == rule],
                                          ts=machine_ts, author="import", checks=False)
        skipped = outcome.changes.get("skipped", [])
        machine[rule] = {"edges": sum(1 for r, *_ in imported.edges if r == rule), "skipped": len(skipped),
                         "skipped_by": dict(Counter(str(x[3]) for x in skipped)),
                         "skipped_edges": [[imported.key_of_det(x[0]), imported.key_of_det(x[1])] for x in skipped]}
    report["machine_s"] = round_s(time.perf_counter() - mark)
    mark = time.perf_counter()
    state.verify()
    report["verify"] = "ok"
    report["verify_s"] = round_s(time.perf_counter() - mark)
    report.update({"replay": replayed, "machine": machine, "appearance": appearance, "snapshot": copied,
                   "extract": summary(imported)})
    _write_json(workspace.imported / "report.json", report)
    state.close()
    return report


def replay_statements(state, statements: list[dict], trace: list | None = None) -> dict:
    """Apply the translated statements in order; per kind how many were applied / noop / conflict (by kind).
    ``trace``: a list that receives ``(statement, outcome)`` for every operation."""
    result: dict[str, dict] = defaultdict(lambda: {"applied": 0, "noop": 0, "conflict": Counter(), "other": Counter()})
    evidence_of: dict[int, list[int]] = defaultdict(list)
    for s in statements:
        common = {"author": s["author"], "source": "import:human", "ts": _iso(s["ts"])}
        name = s["op"]
        if name == "retract":
            targets = evidence_of.get(s["target"], [])
            outcome = None
            for evidence_id in targets:
                outcome = state.retract(evidence_id, author=s["author"], source="import:human", ts=_iso(s["ts"]),
                                        context=s["context"])
                _tally(result["retract"], outcome)
                if trace is not None:
                    trace.append((s, outcome))
            if not targets:
                result["retract"]["other"]["no_target"] += 1
            continue
        context = s["context"]
        if name == "say_same":
            outcome = state.say_same(s["a"], s["b"], force=s["force"], context=context, **common)
        elif name == "say_different":
            outcome = state.say_different(s["a"], s["b"], odd=s["odd"], context=context, **common)
        elif name == "cut":
            outcome = state.cut(s["at"], keep_apart=s["keep_apart"], context=context, **common)
        elif name == "reject":
            outcome = state.reject(dets=s["dets"], tracklet=s["tracklet"], reason=s["reason"], context=context,
                                   **common)
        else:
            raise ValueError(f"unknown operation {name}")
        evidence_of[s["constraint"]].append(outcome.evidence_id)
        if trace is not None:
            trace.append((s, outcome))
        _tally(result[f"{s['kind']}:{name}"], outcome)
    return {kind: {**value, "conflict": dict(value["conflict"]), "other": dict(value["other"])}
            for kind, value in sorted(result.items())}


def _tally(bucket: dict, outcome) -> None:
    status = outcome.status
    if status == "conflict":
        bucket["conflict"][(outcome.conflict or {}).get("kind", "?")] += 1
    elif status in ("applied", "noop"):
        bucket[status] += 1
    else:
        bucket["other"][status] += 1


def run(dataset: str, round: int | None = None, data_root=None) -> dict:  # noqa: A002 - the CLI's name
    """``python -m de2 import DATASET``: extract the old workspace, create the de2 workspace, replay, verify."""
    old_dir = OLD_DATA_ROOT / dataset
    workspace = Workspace.of(dataset, data_root)
    if workspace.db.exists():
        raise FileExistsError(f"{workspace.root} already holds a state; remove it to import again")
    imported = extract(old_dir, round)
    report = load(imported, workspace)
    s = report["extract"]
    print(f"{dataset}: round r{imported.round:03d}, {s['detections']} detections, {s['tracklets']} tracklets, "
          f"{sum(s['edges'].values())} machine edges; grouping reproduced: "
          f"{s['grouping']['components']['equal'] and s['grouping']['linked_tracks']['equal']}")
    print(f"  statements {s['statements']} (translated {s['counts']['translated']}, dropped keys "
          f"{s['counts']['dropped_keys']}, skipped {s['counts']['skipped']}, inactive skipped "
          f"{s['counts']['inactive_skipped']})")
    for kind, value in report["replay"].items():
        print(f"  {kind}: applied {value['applied']}, noop {value['noop']}, conflict {value['conflict'] or 0}")
    for rule, value in report["machine"].items():
        print(f"  {rule}: {value['edges']} edges, {value['skipped']} skipped {value['skipped_by']}")
    print(f"  verify {report['verify']}; extract {s['timings']['total_s']} s, create {report['create_s']} s, "
          f"replay {report.get('replay_s')} s, machine edges {report['machine_s']} s")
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


# --------------------------------------------------------------------------- repair of an earlier import

REPAIR = "import-narrow-1"  # what this repair corrects: imported statements that said more than the person saw
REPAIR_META = "repair_import"


def _all_evidence(state) -> list[dict]:
    rows, offset = [], 0
    while True:
        page = state.log(limit=10000, offset=offset)
        rows += page
        offset += len(page)
        if len(page) < 10000:
            break
    return sorted(rows, key=lambda r: r["id"])


def _acted_on(state, evidence_ids: set[int], rows: list[dict], asked: list[dict]) -> list[str]:
    """Why a person has since acted on these statements (empty: nobody has): a later human statement retracting or
    contradicting them, a retry of one of them, or an answered conflict question about them."""
    why = []
    for row in rows:
        if row["source"] != "human":
            continue
        payload, result = row["payload"] or {}, row["result"] or {}
        if row["kind"] == "retract" and payload.get("target") in evidence_ids:
            why.append(f"retracted by statement {row['id']}")
        if set((result.get("conflict") or {}).get("evidence") or ()) & evidence_ids:
            why.append(f"contradicted by statement {row['id']}")
    for e in evidence_ids:
        for retry in ((state.evidence(e) or {}).get("result") or {}).get("retries") or ():
            why.append(f"statement {e} retried by {retry.get('author')}")
    for row in asked:
        if row["shape"] != "conflict" or row.get("state") in (None, "open"):
            continue
        about = set()
        for number in re.findall(r"\d+", json.dumps([row.get("anchors"), row.get("evidence")])):
            held = state.evidence(int(number))
            if held is not None:
                about |= {int(number)} | set(((held.get("result") or {}).get("conflict") or {}).get("evidence") or ())
        if about & evidence_ids:
            why.append(f"conflict question {row['id']} answered ({row.get('state')})")
    return sorted(set(why))


def repair_plan(state, imported: Imported) -> dict:
    """What ``repair_import`` would do: per old constraint whose translation is now narrower, the imported statements
    to retract and the statements to add instead (det ids of the workspace), or why it is left alone."""
    rows = _all_evidence(state)
    asked = state.asked_get()
    done = json.loads(state.meta_get(REPAIR_META) or "{}").get(REPAIR, {}).get("constraints", [])
    imported_by: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        context = (row["payload"] or {}).get("context") or {}
        if row["source"] == "import:human" and row["kind"] != "retract" and "old_constraint" in context \
                and not context.get("repair"):
            imported_by[int(context["old_constraint"])].append(row)
    new_by: dict[int, list[dict]] = defaultdict(list)
    narrowed: dict[int, dict] = {}
    for s in imported.statements:
        if s["op"] != "retract" and s["context"].get("narrowed"):
            new_by[s["constraint"]].append(s)
            narrowed[s["constraint"]] = s["context"]["narrowed"]
    for note in imported.notes:
        if note.get("why") and note["context"].get("narrowed"):
            narrowed[note["constraint"]] = note["context"]["narrowed"]

    def remap(dets):
        out = []
        for d in dets or ():
            mine = state.det_of_key(imported.key_of_det(int(d)))
            if mine is not None and state.tracklet_of_det(mine) >= 0:
                out.append(int(mine))
        return out

    plan = {"repair": REPAIR, "items": [], "left_alone": [], "already_done": []}
    for cid in sorted(narrowed):
        if cid in done:
            plan["already_done"].append(cid)
            continue
        every = {int(r["id"]) for r in imported_by.get(cid, [])}
        why = _acted_on(state, every, rows, asked) if every else []
        if why:
            plan["left_alone"].append({"constraint": cid, "evidence": sorted(every), "why": why})
            continue
        old = [r for r in imported_by.get(cid, []) if r["status"] != "retracted"]
        if not old:
            continue  # not imported, or withdrawn at import (a later answer superseded it)
        ids = {int(r["id"]) for r in old}
        adds = []
        for s in new_by.get(cid, []):
            t = {**s, "context": {**s["context"], "repair": REPAIR, "replaces": sorted(ids)}}
            for name in ("a", "b"):
                if name in t:
                    t[name] = remap(t[name])
            if t.get("dets") is not None:
                t["dets"] = remap(t["dets"])
            if t["op"] == "cut":
                at = remap([t["at"]])
                if not at:
                    continue
                t["at"] = at[0]
            if t["op"] in ("say_same", "say_different") and (not t["a"] or not t["b"]):
                continue
            if t["op"] == "reject" and t.get("tracklet") is not None:
                # the import's tracklet id; the workspace's tracklet of the same detections may have been cut since
                t = {**t, "tracklet": None, "dets": remap(np.flatnonzero(imported.tracklet_of == s["tracklet"]))}
            adds.append(t)
        plan["items"].append({
            "constraint": cid, "narrowed": narrowed[cid], "retract": sorted(ids),
            "old": [{"id": r["id"], "kind": r["kind"], "status": r["status"],
                     "sizes": [len((r["payload"] or {}).get(n) or ()) for n in ("a", "b", "dets")]} for r in old],
            "add": [{"op": t["op"], "sizes": [len(t.get(n) or ()) for n in ("a", "b", "dets")], "ts": _iso(t["ts"]),
                     "author": t["author"]} for t in adds],
            "_statements": adds})
    return plan


def repair_import(dataset: str, data_root=None, dry_run: bool = False, out=print) -> dict:
    """``python -m de2 repair-import DATASET [--dry-run]``: replace imported statements that said more than the
    person saw by what they saw. Each replaced statement is retracted (source import:human, context naming the
    repair) and its corrected statements are added with the original time and author; all of it is evidence, so it
    is logged and can be undone with retract. Statements a person has acted on since are left alone and listed."""
    from .state import State

    workspace = Workspace.of(dataset, data_root)
    state = State.open(workspace)
    source = workspace.source()
    imported = extract(Path(source["old_workspace"]), int(source["round"]["number"]))
    plan = repair_plan(state, imported)
    for item in plan["items"]:
        old = ", ".join(f"{n} x {what}" if n > 1 else what for what, n in Counter(
            "{} {} {}".format(o["kind"], o["status"], "x".join(map(str, o["sizes"]))) for o in item["old"]).items())
        add = ", ".join(f"{n} x {what}" if n > 1 else what for what, n in Counter(
            "{} {}".format(a["op"], "x".join(map(str, a["sizes"]))) for a in item["add"]).items()) or "nothing"
        out(f"constraint {item['constraint']} ({item['narrowed']['rule']}): retract {item['retract']} ({old}); "
            f"add {add}")
    for item in plan["left_alone"]:
        out(f"constraint {item['constraint']}: left alone ({'; '.join(item['why'])})")
    out(f"{len(plan['items'])} to repair, {len(plan['left_alone'])} left alone, {len(plan['already_done'])} repaired "
        "before" + (" (dry run: nothing written)" if dry_run else ""))
    report = {"repair": REPAIR, "dry_run": dry_run,
              "items": [{k: v for k, v in i.items() if k != "_statements"} for i in plan["items"]],
              "left_alone": plan["left_alone"], "already_done": plan["already_done"]}
    if dry_run:
        return report
    now = _iso(time.time())
    results = []
    with state.lock:
        for item in plan["items"]:
            outcomes = []
            for e in item["retract"]:
                o = state.retract(e, author="repair-import", source="import:human", ts=now,
                                  context={"repair": REPAIR, "old_constraint": item["constraint"]})
                outcomes.append(["retract", e, o.evidence_id, o.status])
            trace: list = []
            replay_statements(state, item["_statements"], trace)
            outcomes += [[s["op"], None, o.evidence_id, o.status] for s, o in trace]
            results.append({"constraint": item["constraint"], "outcomes": outcomes})
        done = json.loads(state.meta_get(REPAIR_META) or "{}")
        entry = done.setdefault(REPAIR, {"constraints": [], "runs": []})
        entry["constraints"] = sorted(set(entry["constraints"]) | {i["constraint"] for i in plan["items"]})
        entry["runs"].append({"ts": now, "repaired": len(plan["items"])})
        state.meta_set(REPAIR_META, json.dumps(done))
    state.verify()
    report.update(results=results, verify="ok")
    out(f"repaired {len(results)}: {dict(Counter(o[3] for r in results for o in r['outcomes']))}; "
        f"open conflicts {len(state.conflicts())}; verify ok")
    return report

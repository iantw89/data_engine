"""Two tracks at the same time: one person tracked twice, or two people?

Being tracked at the same time does not make two tracks two people (owner, 2026-11-23: "overlapping tracks can be
legitimate if the cameras that saw the tracks aren't the same. That would mean a flaw in the raw tracklet merging
logic, not an impossibility of simultaneous tracks"). What does is that they are SEEN APART, and there are two ways
to see that:

* **measured apart** - both have a 3D position at the common instants and the median distance between them exceeds
  ``apart_m`` (the solve's own test, ``solve.identity.measured_apart``);
* **apart in a view** - where only one of them has a 3D position (the other is seen by one camera then), that
  position is projected into the other's camera and compared with where the other's detection is; where one camera
  holds a detection of each, the two detections are compared. The distance is the gap between the hip centres in
  the image, in units of the detection's box height ("body heights"): one person seen twice is at about 0, two
  people standing next to each other at 1/2 or more. The median over all such samples above ``apart_heights``,
  with samples at ``apart_min_common`` instants or more, is "apart in a view".

Everything else is unknown: the two tracks may be one person. (Two tracks that are each seen by one camera, a
different one, give no sample here: their rays could be compared, which was not needed for any labelled pair.)

The numbers behind ``apart_heights`` = 1.0 (measured 2026-11-23): above it, golden's reference has 11 pairs of two
people and 2 of one person, and felix 74 pairs the owner calls different and none he joined; 0.3 to 1.0 is mixed
and stays unknown.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

INCH = 0.0254  # metres per inch (the calibration's unit is the inch)

HIPS = (11, 12)


@dataclass
class SameTime:
    overlap: np.ndarray  # (n, n) bool: tracked at ``coexist_frames`` or more common instants
    distance: np.ndarray  # (n, n) float32: median metres between the 3D positions (NaN: fewer than min_common instants)
    heights: np.ndarray  # (n, n) float32: median gap in a view, in body heights (NaN: fewer than min_common instants)
    apart: np.ndarray  # (n, n) bool: seen apart - certainly two people

    def twice(self) -> np.ndarray:
        return self.overlap & ~self.apart


def hip_centre(detections, rows: np.ndarray, joint_peak: float) -> tuple[np.ndarray, np.ndarray]:
    """((m, 2) pixel of the hip centre - of the box, 55% down, where the hips were not found; (m,) box height)."""
    boxes = detections.boxes[rows, :4].astype(np.float64)
    height = np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)
    centre = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 1] + 0.55 * height])
    points = detections.keypoints[rows][:, HIPS, :].astype(np.float64)
    found = (points[:, :, 2] >= joint_peak).all(axis=1)
    centre[found] = points[found, :, :2].mean(axis=1)
    return centre, height


def measure(scene, track_linked_track: np.ndarray, track_t: np.ndarray, track_rows: np.ndarray | None,
            track_root: np.ndarray, ids: np.ndarray, *, coexist_frames: int, min_common: int, apart_m: float,
            apart_heights: float | None) -> SameTime:
    """``track_*``: the rows of ``tracks3d.npz`` (linked track, sync index, detection row per camera or -1, 3D root in
    inches or NaN). ``ids``: the tracks asked about, sorted. ``track_rows`` None or ``apart_heights`` None: only
    the 3D test."""
    ids = np.asarray(ids, np.int64)
    n = len(ids)
    track_linked_track, track_t = np.asarray(track_linked_track, np.int64), np.asarray(track_t, np.int64)
    known = np.isin(track_linked_track, ids) & (track_t >= 0)
    linked_track, t = track_linked_track[known], track_t[known]
    root = np.asarray(track_root, np.float64)[known]
    rows = None if track_rows is None else np.asarray(track_rows, np.int64)[known]
    order = np.lexsort((t, linked_track))
    linked_track, t, root = linked_track[order], t[order], root[order]
    rows = None if rows is None else rows[order]
    # one row per (linked track, instant): a linked track can hold two components at one instant
    first = np.ones(len(t), bool)
    first[1:] = (linked_track[1:] != linked_track[:-1]) | (t[1:] != t[:-1])
    if rows is not None and not first.all():
        merged = np.full((int(first.sum()), rows.shape[1]), -1, np.int64)
        np.maximum.at(merged, np.cumsum(first) - 1, rows)
        rows = merged
    linked_track, t, root = linked_track[first], t[first], root[first]
    start, stop = np.searchsorted(linked_track, ids, side="left"), np.searchsorted(linked_track, ids, side="right")
    presence = np.zeros((n, int(t.max()) + 1 if len(t) else 1), np.float32)
    presence[np.searchsorted(ids, linked_track), t] = 1.0
    overlap = (presence @ presence.T) >= int(coexist_frames)
    np.fill_diagonal(overlap, False)
    distance = np.full((n, n), np.nan, np.float32)
    heights = np.full((n, n), np.nan, np.float32)
    views = rows is not None and apart_heights is not None
    for i, j in zip(*np.nonzero(np.triu(overlap, 1))):
        a, b = slice(start[i], stop[i]), slice(start[j], stop[j])
        common, ia, ib = np.intersect1d(t[a], t[b], return_indices=True)
        root_a, root_b = root[a][ia], root[b][ib]
        both = np.isfinite(root_a[:, 0]) & np.isfinite(root_b[:, 0])
        if int(both.sum()) >= int(min_common):
            distance[i, j] = distance[j, i] = float(np.median(np.linalg.norm(root_a[both] - root_b[both], axis=1))) * INCH
        if not views:
            continue
        rows_a, rows_b = rows[a][ia], rows[b][ib]
        gaps, instants = [], []
        for camera in scene.cameras:
            c = camera.index
            in_a, in_b = rows_a[:, c] >= 0, rows_b[:, c] >= 0
            if not in_a.any() and not in_b.any():
                continue
            where = np.flatnonzero(in_a & in_b)  # the camera holds a detection of each
            if len(where):
                pa, ha = hip_centre(camera.detections, rows_a[where, c], scene.joint_peak)
                pb, hb = hip_centre(camera.detections, rows_b[where, c], scene.joint_peak)
                gaps.append(np.linalg.norm(pa - pb, axis=1) / np.maximum(ha, hb))
                instants.append(where)
            if camera.cam is None:
                continue
            for mine, other_root, mine_rows in ((in_a & ~in_b, root_b, rows_a), (in_b & ~in_a, root_a, rows_b)):
                where = np.flatnonzero(mine & np.isfinite(other_root[:, 0]))
                if not len(where):
                    continue
                projected = camera.cam.project(other_root[where])
                seen = np.isfinite(projected[:, 0])
                if seen.any():
                    centre, height = hip_centre(camera.detections, mine_rows[where[seen], c], scene.joint_peak)
                    gaps.append(np.linalg.norm(centre - projected[seen], axis=1) / height)
                    instants.append(where[seen])
        if gaps and len(np.unique(np.concatenate(instants))) >= int(min_common):
            heights[i, j] = heights[j, i] = float(np.median(np.concatenate(gaps)))
    apart = np.nan_to_num(distance, nan=0.0) > float(apart_m)
    if views:
        apart |= np.nan_to_num(heights, nan=0.0) > float(apart_heights)
    return SameTime(overlap, distance, heights, apart)

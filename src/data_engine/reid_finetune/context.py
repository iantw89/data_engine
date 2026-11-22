"""Who else is in the frame of a detection, and who is nearer to the camera.

``FrameContext(scene, tracks3d)`` gives, for a detection row of a camera, the detection itself and the other kept
detections of the same native frame whose boxes touch its (widened) box, each with its depth in that camera where
the engine's 3D tracks hold it.

A skeleton a reviewer reported as wrong (``bad_pose``: typically a whole body fitted into the part of a person the
image border left) draws nothing: as another person it blanks nothing, and as the detection itself it protects
nothing - a wrong skeleton must not decide which pixels are whose.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .regions import MARGIN, Person


class FrameContext:
    def __init__(self, scene, tracks3d: Path | dict | None = None, bad_pose=()):
        """``tracks3d``: a round's ``tracks3d.npz`` (or its ``rows`` (n, cameras) and ``root`` (n, 3) in a dict);
        without it the depth order falls back to the lower box (``regions.in_front``). ``bad_pose``: (camera index,
        row) of the detections whose keypoints a reviewer reported as wrong (``Constraints.bad_pose``)."""
        self.scene = scene
        self.bad_pose = {(int(camera), int(row)) for camera, row in bad_pose}
        self.depth = [np.full(len(camera.kept), np.nan, np.float32) for camera in scene.cameras]
        data = None
        if isinstance(tracks3d, dict):
            data = tracks3d
        elif tracks3d is not None and Path(tracks3d).is_file():
            with np.load(tracks3d) as loaded:
                data = {"rows": loaded["rows"], "root": loaded["root"]}
        if data is not None:
            rows, root = np.asarray(data["rows"]), np.asarray(data["root"])
            for camera in scene.cameras:
                if camera.cam is None:
                    continue
                used = np.flatnonzero((rows[:, camera.index] >= 0) & np.isfinite(root).all(axis=1))
                self.depth[camera.index][rows[used, camera.index]] = camera.cam.depth(root[used]).astype(np.float32)

    def frame_rows(self, camera_index: int, row: int) -> np.ndarray:
        """Kept detections of the row's native frame (including the row)."""
        camera = self.scene.cameras[camera_index]
        frame = int(camera.detections.frame_of_row[row])
        rows = np.arange(int(camera.detections.start[frame]), int(camera.detections.start[frame + 1]))
        return rows[camera.kept[rows] | (rows == row)]

    def overlappers(self, camera_index: int, row: int) -> np.ndarray:
        """Other kept rows of the frame whose box touches the row's box widened by the crop margin."""
        boxes = self.scene.cameras[camera_index].detections.boxes
        others = self.frame_rows(camera_index, row)
        others = others[others != row]
        if not len(others):
            return others
        mine = boxes[row, :4].astype(np.float64)
        mw, mh = MARGIN * (mine[2] - mine[0]), MARGIN * (mine[3] - mine[1])
        other = boxes[others, :4]
        touch = (other[:, 0] < mine[2] + mw) & (other[:, 2] > mine[0] - mw) & (other[:, 1] < mine[3] + mh) \
            & (other[:, 3] > mine[1] - mh)
        return others[touch]

    def person(self, camera_index: int, row: int) -> Person:
        detections = self.scene.cameras[camera_index].detections
        points = detections.keypoints[row]
        if (camera_index, int(row)) in self.bad_pose:
            points = np.array(points, np.float32)
            points[:, 2] = 0.0  # no keypoint is believed
        return Person(points, detections.boxes[row, :4], self.depth[camera_index][row])

    def people(self, camera_index: int, row: int) -> tuple[Person, list[Person]]:
        """(the detection, the other people whose boxes touch its box and whose skeleton is believed)."""
        return self.person(camera_index, row), [self.person(camera_index, int(other))
                                                for other in self.overlappers(camera_index, row)
                                                if (camera_index, int(other)) not in self.bad_pose]

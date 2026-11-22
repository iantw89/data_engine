"""Who else is in the frame of a detection, and who is nearer to the camera (not a script).

``FrameContext(scene, tracks3d.npz)`` gives, for a detection row of a camera, the detection itself and the other
kept detections of the same native frame whose boxes touch its (widened) box, each with its depth in that camera
when the engine's 3D tracks hold it (``tracks3d.npz`` of the workspace's latest round: nothing from a reference).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from parts import Person


class FrameContext:
    def __init__(self, scene, tracks3d: Path | None = None):
        self.scene = scene
        self.depth = [np.full(len(camera.kept), np.nan, np.float32) for camera in scene.cameras]
        self.identity = [np.full(len(camera.kept), -1, np.int32) for camera in scene.cameras]
        if tracks3d is not None and Path(tracks3d).is_file():
            with np.load(tracks3d) as data:
                rows, root, identity = data["rows"], data["root"], data["identity"]
            for camera in scene.cameras:
                if camera.cam is None:
                    continue
                used = np.flatnonzero((rows[:, camera.index] >= 0) & np.isfinite(root).all(axis=1))
                self.depth[camera.index][rows[used, camera.index]] = camera.cam.depth(root[used]).astype(np.float32)
                self.identity[camera.index][rows[used, camera.index]] = identity[used]
        self._frame_rows = []
        for camera in scene.cameras:
            detections = camera.detections
            self._frame_rows.append((detections.start, camera.kept))

    def frame_rows(self, camera_index: int, row: int) -> np.ndarray:
        """Kept detections of the row's native frame (including the row)."""
        camera = self.scene.cameras[camera_index]
        frame = int(camera.detections.frame_of_row[row])
        rows = np.arange(int(camera.detections.start[frame]), int(camera.detections.start[frame + 1]))
        return rows[camera.kept[rows] | (rows == row)]

    def overlap(self, camera_index: int, rows: np.ndarray) -> np.ndarray:
        """Largest share of each row's box covered by another kept box of its frame (``link_ranking``'s measure)."""
        camera = self.scene.cameras[camera_index]
        boxes = camera.detections.boxes
        out = np.zeros(len(rows))
        for i, row in enumerate(rows):
            others = self.frame_rows(camera_index, int(row))
            others = others[others != row]
            if not len(others):
                continue
            mine, other = boxes[row, :4].astype(np.float64), boxes[others, :4].astype(np.float64)
            w = np.minimum(mine[2], other[:, 2]) - np.maximum(mine[0], other[:, 0])
            h = np.minimum(mine[3], other[:, 3]) - np.maximum(mine[1], other[:, 1])
            area = max((mine[2] - mine[0]) * (mine[3] - mine[1]), 1e-9)
            out[i] = float(np.max(np.clip(w, 0, None) * np.clip(h, 0, None)) / area)
        return out

    def overlappers(self, camera_index: int, row: int, margin: float = 0.12) -> np.ndarray:
        """Other kept rows of the frame whose box touches the row's box widened by ``margin``."""
        camera = self.scene.cameras[camera_index]
        boxes = camera.detections.boxes
        others = self.frame_rows(camera_index, row)
        others = others[others != row]
        if not len(others):
            return others
        mine = boxes[row, :4].astype(np.float64)
        mw, mh = margin * (mine[2] - mine[0]), margin * (mine[3] - mine[1])
        other = boxes[others, :4]
        touch = (other[:, 0] < mine[2] + mw) & (other[:, 2] > mine[0] - mw) & (other[:, 1] < mine[3] + mh) \
            & (other[:, 3] > mine[1] - mh)
        return others[touch]

    def person(self, camera_index: int, row: int) -> Person:
        detections = self.scene.cameras[camera_index].detections
        return Person(detections.keypoints[row], detections.boxes[row, :4], self.depth[camera_index][row])

    def people(self, camera_index: int, row: int) -> tuple[Person, list[Person]]:
        return self.person(camera_index, row), [self.person(camera_index, int(other))
                                                for other in self.overlappers(camera_index, row)]

"""How close can the poses of two DIFFERENT people in one frame be? (golden: the reference says who is who)

    python experiments/reasks/pose_gate.py

The double-detection test (``solve/pipeline.one_pose_test``, ``RECIPE["association"]["double_detection"]``) lets a
person's "same" through when two detections of one frame show one pose. This measures, on golden's first 10
minutes, the same distance for every pair of kept detections of one frame whose boxes overlap and which the
reference gives to two different people: a tolerance is safe on this recording when no such pair is below it.
(The reference labels one detection per person and frame, so true double detections cannot be counted here;
for those see the felix overlaps printed by ``diag_held`` in the scratch directory.)
Read-only on the workspace.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data_engine import evaluation  # noqa: E402
from data_engine.config import RECIPE, load_site  # noqa: E402
from data_engine.solve.scene import load_scene  # noqa: E402
from data_engine.workspace import Workspace  # noqa: E402

WORKSPACE, DATASET = "golden_20250505071549_20250505080000@first600s", "golden_20250505071549_20250505080000"


def main() -> None:
    scene = load_scene(Workspace(WORKSPACE), joint_peak=RECIPE["geometry"]["joint_peak"])
    reference = evaluation.load_reference(scene, load_site().repo("data_management") / "data" / "labels", DATASET)
    gate = RECIPE["association"]["double_detection"]
    distances, unmeasured = [], 0
    for camera in scene.cameras:
        person = reference.person[camera.index]
        boxes, keypoints = camera.detections.boxes, camera.detections.keypoints
        for t in range(scene.T):
            rows = camera.rows_at(t)
            rows = rows[person[rows] >= 0]
            for i, a in enumerate(rows):
                for b in rows[i + 1:]:
                    if person[a] == person[b]:
                        continue
                    width = min(boxes[a, 2], boxes[b, 2]) - max(boxes[a, 0], boxes[b, 0])
                    height = min(boxes[a, 3], boxes[b, 3]) - max(boxes[a, 1], boxes[b, 1])
                    if width <= 0 or height <= 0:
                        continue
                    pose_a, pose_b = keypoints[a][5:17], keypoints[b][5:17]
                    both = (pose_a[:, 2] >= scene.joint_peak) & (pose_b[:, 2] >= scene.joint_peak)
                    if both.sum() < gate["min_joints"]:
                        unmeasured += 1
                        continue
                    smaller = max(float(min(boxes[a, 3] - boxes[a, 1], boxes[b, 3] - boxes[b, 1])), 1.0)
                    distances.append(float(np.median(np.linalg.norm(pose_a[both, :2] - pose_b[both, :2], axis=1))) / smaller)
    distances = np.array(distances)
    print(f"pairs of two different people with overlapping boxes in one frame: {len(distances)} measured, "
          f"{unmeasured} without {gate['min_joints']} common joints (never pass)")
    for tolerance in (0.05, 0.075, 0.10, 0.15, 0.20, 0.30):
        print(f"   at most {tolerance:.3f} of the smaller box height: {int((distances <= tolerance).sum())}")
    print(f"   smallest {np.sort(distances)[:5].round(3).tolist()}, median {np.median(distances):.2f}")


if __name__ == "__main__":
    main()

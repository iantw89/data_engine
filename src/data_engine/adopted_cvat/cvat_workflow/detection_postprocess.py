"""Adopted (2026-11-09) detection post-filter applied after ViTPose and before BoT-SORT.

Production YOLO (.1/.7) and ViTPose are unchanged. Detections below the policy score
floor are dropped, then a lower-score box is suppressed when it overlaps a kept box
and its ViTPose body pose is near-identical. Parameters come from
``prelabel_policy.json["detection_postprocess"]``.
"""

from __future__ import annotations

import numpy as np

POSE_GATE_IOU, POSE_GATE_CONTAINMENT = .3, .6
POSE_MIN_PEAK, POSE_MIN_JOINTS = .3, 6
REQUIRED_KEYS = {"score_floor", "pose_suppression"}
REQUIRED_POSE_KEYS = {"tau", "gate_iou", "gate_containment", "min_raw_peak", "min_common_body_joints"}


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.prod(np.maximum(0, np.minimum(a[2:4], b[2:4]) - np.maximum(a[:2], b[:2]))))
    union = float(np.prod(a[2:4] - a[:2]) + np.prod(b[2:4] - b[:2]) - inter)
    return inter / union if union > 0 else 0.


def containment(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.prod(np.maximum(0, np.minimum(a[2:4], b[2:4]) - np.maximum(a[:2], b[:2]))))
    smaller = min(np.prod(a[2:4] - a[:2]), np.prod(b[2:4] - b[:2]))
    return inter / smaller if smaller > 0 else 0.


def pose_distance(a_box, b_box, a_pose, b_pose, min_peak: float = POSE_MIN_PEAK,
                  min_joints: int = POSE_MIN_JOINTS) -> float | None:
    """Median body-joint distance over the smaller box height; None when not comparable."""
    a_pose, b_pose = np.asarray(a_pose), np.asarray(b_pose)
    common = (a_pose[5:, 2] >= min_peak) & (b_pose[5:, 2] >= min_peak)
    if common.sum() < min_joints:
        return None
    distance = np.linalg.norm(a_pose[5:, :2][common] - b_pose[5:, :2][common], axis=1)
    height = max(1., min(a_box[3] - a_box[1], b_box[3] - b_box[1]))
    return float(np.median(distance) / height)


def pose_suppress(boxes: np.ndarray, poses: list, indices: list[int], tau: float | None, *,
                  gate_iou: float = POSE_GATE_IOU, gate_containment: float = POSE_GATE_CONTAINMENT,
                  min_peak: float = POSE_MIN_PEAK, min_joints: int = POSE_MIN_JOINTS) -> list[int]:
    """Greedy score-ordered suppression of overlapping boxes whose ViTPose poses are near-identical.

    ``boxes`` rows are x1, y1, x2, y2, score; ``poses`` hold raw clipped heatmap peaks (not
    multiplied by person score). Only kept boxes suppress. Returns indices by descending score.
    """
    ordered = sorted(indices, key=lambda index: (-boxes[index][4], index))
    if tau is None:
        return ordered
    kept = []
    for index in ordered:
        duplicate = False
        for other in kept:
            a, b = np.asarray(boxes[other][:4], dtype=np.float64), np.asarray(boxes[index][:4], dtype=np.float64)
            if _iou(a, b) < gate_iou and containment(a, b) < gate_containment:
                continue
            distance = pose_distance(a, b, poses[other], poses[index], min_peak, min_joints)
            if distance is not None and distance <= tau:
                duplicate = True
                break
        if not duplicate:
            kept.append(index)
    return kept


def validate(settings: dict) -> dict:
    if not REQUIRED_KEYS <= settings.keys() or not REQUIRED_POSE_KEYS <= settings["pose_suppression"].keys():
        raise ValueError("Incomplete detection_postprocess policy")
    return settings


def keep_indices(boxes: np.ndarray, raw_poses: list, settings: dict) -> list[int]:
    """Source-order indices surviving the adopted post-filter.

    ``boxes`` rows are x1, y1, x2, y2, score (source detector order); ``raw_poses`` are
    ViTPose joints with raw heatmap peaks (clipped to [0, 1] here).
    """
    settings = validate(settings)
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 5)
    if len(boxes) != len(raw_poses):
        raise ValueError("Box/pose counts differ")
    poses = []
    for pose in raw_poses:
        pose = np.asarray(pose, dtype=np.float64).copy()
        pose[:, 2] = np.clip(pose[:, 2], 0, 1)
        poses.append(pose)
    eligible = [index for index in range(len(boxes)) if boxes[index][4] >= settings["score_floor"]]
    pose = settings["pose_suppression"]
    return sorted(pose_suppress(boxes, poses, eligible, pose["tau"], gate_iou=pose["gate_iou"],
                                gate_containment=pose["gate_containment"], min_peak=pose["min_raw_peak"],
                                min_joints=pose["min_common_body_joints"]))

"""How well the vectors separate people at the time scale of a tracker: one camera, half a second apart.

    python experiments/reid_tracking/separation.py

For every reference observation and the labelled frame half a second later (the reference labels every fifth frame):
the cosine similarity to the same person there, and to every other person there whose box overlaps the first box
(IoU >= 0.1: the candidates a tracker could confuse). Reported per embedding set and half of the recording: the
quantiles of both, the share of contested cases in which the same person is NOT the most similar candidate, and
what an appearance gate at cosine similarity 0.6 / 0.8 (BoT-SORT's appearance_thresh 0.8 / 0.9) would let through.
Only slots that are embedded are used.
"""
from __future__ import annotations

import json

import numpy as np

import common
from data_engine.evaluation import load_reference


def iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    w = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    h = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = w * h
    return inter / np.maximum((box[2] - box[0]) * (box[3] - box[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter, 1e-9)


def main() -> None:
    ws, scene = common.open_golden()
    reference = load_reference(scene, common.LABELS, common.GOLDEN.split("@")[0])
    _, slot_of = common.slots(scene)
    valid = common.valid_slots()
    result = {}
    for name in common.MODELS:
        vectors = common.embeddings(name)
        has = valid & (np.abs(np.asarray(vectors[:, :8], np.float32)).sum(axis=1) > 0)  # the plain set covers the first stretch only
        for half in (0, 1):
            same, other, contested, wrong = [], [], 0, 0
            for camera in scene.cameras:
                person, frame_of = reference.person[camera.index], camera.detections.frame_of_row
                rows = np.flatnonzero((person >= 0) & ((camera.t >= common.HALF) == bool(half)) & (slot_of[camera.index] >= 0))
                rows = rows[has[slot_of[camera.index][rows]]]
                by_frame = {}
                for row in rows:
                    by_frame.setdefault(int(frame_of[row]), []).append(int(row))
                boxes = camera.detections.boxes
                for frame, mine in by_frame.items():
                    later = by_frame.get(frame + 5)
                    if not later:
                        continue
                    later = np.array(later)
                    b = np.asarray(vectors[slot_of[camera.index][later]], np.float32)
                    for row in mine:
                        a = np.asarray(vectors[slot_of[camera.index][row]], np.float32)
                        sims = b @ a
                        is_same = person[later] == person[row]
                        near = iou_one_to_many(boxes[row, :4].astype(np.float64), boxes[later, :4].astype(np.float64)) >= 0.1
                        if not is_same.any():
                            continue
                        s = float(sims[is_same][0])
                        same.append(s)
                        rivals = sims[~is_same & near]
                        other.extend(rivals.tolist())
                        if len(rivals):
                            contested += 1
                            wrong += int(rivals.max() >= s)
            same, other = np.array(same), np.array(other)
            q = lambda v: [round(float(x), 3) for x in np.quantile(v, [0.01, 0.05, 0.25, 0.5, 0.75])] if len(v) else None  # noqa: E731
            result[f"{name}/{'second' if half else 'first'}"] = {
                "pairs_same": int(len(same)), "same_quantiles_1_5_25_50_75": q(same),
                "rivals": int(len(other)), "rival_quantiles_1_5_25_50_75": q(other),
                "rival_quantiles_95_99": [round(float(x), 3) for x in np.quantile(other, [0.95, 0.99])] if len(other) else None,
                "contested": contested, "same_not_most_similar": wrong,
                "same_below_0.6": round(float((same < 0.6).mean()), 4) if len(same) else None,
                "same_below_0.8": round(float((same < 0.8).mean()), 4) if len(same) else None,
                "rival_at_least_0.6": round(float((other >= 0.6).mean()), 4) if len(other) else None,
                "rival_at_least_0.8": round(float((other >= 0.8).mean()), 4) if len(other) else None}
            print(name, "second" if half else "first", json.dumps(result[f"{name}/{'second' if half else 'first'}"]), flush=True)
    (common.SCRATCH / "separation.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

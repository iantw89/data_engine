"""Check that a vector reaches Autofit as the vector of the right detection, and write the reference person of every
slot for ``autofit_probe.py``.

    python experiments/reid_tracking/check_export.py

1. ``picked.npy`` (camera index, row of every slot) is what ``common.slots`` gives now, and the camera index is the
   position in ``scene.cameras`` (the worker's ``--camera-order``).
2. A row of the worker (``autofit_worker.load_camera``: the raw shards of a camera, concatenated) is the same row of
   the scene (same box): the worker indexes ``slot_of`` by its own rows.
3. The vectors belong to their rows: with the reference's people, the vector of a detection is closer to the same
   person's other detections of that camera than to other people's - and no longer when the rows are shifted by one
   slot (a shifted mapping would look like the second number).
"""
from __future__ import annotations

import json

import numpy as np

import common

OUT = common.SCRATCH.parent / "reid_check"


def worker_boxes(root, camera: str) -> np.ndarray:
    boxes = []
    for path in sorted((root / camera).glob("[0-9]*.npz")):
        if ".tmp" in path.name:
            continue
        with np.load(path) as shard:
            boxes.append(shard["boxes"])
    return np.concatenate(boxes)


def main() -> None:
    from data_engine.evaluation import load_reference

    ws, scene = common.open_golden()
    picked, slot_of = common.slots(scene)
    stored = np.load(common.SCRATCH / "emb" / "picked.npy")
    report = {"slots": int(len(picked)), "picked_file_equals_slots": bool(np.array_equal(stored, picked)),
              "camera_index_is_position": all(camera.index == k for k, camera in enumerate(scene.cameras)),
              "camera_order": [camera.camera for camera in scene.cameras]}
    same_rows = {}
    for camera in scene.cameras:
        raw = worker_boxes(ws.path("detections", "raw"), camera.camera)
        mine = camera.detections.boxes
        same_rows[camera.camera] = bool(len(raw) == len(mine) and np.array_equal(raw[:, :4], mine[:, :4]))
    report["worker_rows_are_scene_rows"] = same_rows

    reference = load_reference(scene, common.LABELS, common.GOLDEN.split("@")[0])
    person = np.full(len(picked), -1, np.int32)
    for camera in scene.cameras:
        mine = picked[:, 0] == camera.index
        person[mine] = reference.person[camera.index][picked[mine, 1]]
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "person.npy", person)
    report["slots_with_a_reference_person"] = int((person >= 0).sum())

    valid = common.valid_slots()
    rng = np.random.default_rng(0)
    for name in ("general_blank", "g0_blank"):
        vectors = common.embeddings(name)
        result = {}
        for shift in (0, 1):
            same, other = [], []
            for camera in scene.cameras:
                slots = np.flatnonzero((picked[:, 0] == camera.index) & (person >= 0) & valid)
                chosen = rng.choice(slots, min(1500, len(slots)), replace=False)
                moved = np.minimum(chosen + shift, len(vectors) - 1)  # the vector the worker would hand over if shifted
                v = np.asarray(vectors[np.sort(moved)], np.float32)[np.argsort(np.argsort(moved))]
                v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
                sim = v @ v.T
                who = person[chosen]
                eq = who[:, None] == who[None, :]
                off = ~np.eye(len(who), dtype=bool)
                same.append(sim[eq & off])
                other.append(sim[~eq])
            result["as stored" if shift == 0 else "shifted by one slot"] = {
                "same person, median similarity": round(float(np.median(np.concatenate(same))), 3),
                "other people, median similarity": round(float(np.median(np.concatenate(other))), 3)}
        report[name] = result
    (OUT / "check_export.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

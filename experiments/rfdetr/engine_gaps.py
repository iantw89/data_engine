"""Where the engine knows a person is: does a detector find them? (felix: its 3D tracks; golden: the reference)

    <engine venv, PYTHONPATH=src> engine_gaps.py felix  NAME:THRESHOLD [NAME:THRESHOLD ...] [--montage]
    <engine venv, PYTHONPATH=src> engine_gaps.py golden NAME:THRESHOLD [...]

felix (no reference). For every window frame, the people the engine's solution has at that instant:
  held       the track has a detection of this camera there (the stored detector found the person);
  recovered  the recover stage read a pose there afterwards - the person is visibly there and the detector had missed
             them (``tracks3d_recovered.npz``: the box of the pose it read);
  gap        the track has a measured 3D position at that instant, this camera should see the person (the engine's own
             view test, ``coverage.view_of``) and has no detection of them: the projected box. Many of these are people
             hidden behind equipment or other people, whom no detector can find - read the differences, not the level.
A detector's box (score >= its threshold) takes the expected box it overlaps most, IoU >= 0.3 (projected boxes are
approximate), best score first. ``--pair A B`` compares two variants frame by frame. What is left over is an EXTRA box: on a stored kept detection that no track holds, on
a stored detection the post-filter dropped, or on nothing the store has.
golden: the reference's boxes on its labelled frames, split by whether the stored kept detections have the person
(IoU >= 0.5); found at IoU >= 0.5 and >= 0.3; extra boxes are those on no reference person.
The live workspaces are only read.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from data_engine.config import RECIPE
from data_engine.solve import coverage
from data_engine.solve.scene import load_scene
from data_engine.workspace import Workspace

import common

WORKSPACES = {"felix": ("felix_20251223173052_20251223183103", "r022"), "golden": ("golden_20250505071549_20250505080000@first600s", "r008")}
LABELS = Path(r"C:\Users\iantw\git\data_management\data\labels\data")


def take(expected: np.ndarray, boxes: np.ndarray, scores: np.ndarray, iou: float):
    """(expected index of each prediction or -1, found (n_expected,))."""
    target = np.full(len(boxes), -1, np.int64)
    found = np.zeros(len(expected), bool)
    if len(expected) and len(boxes):
        overlap = common.iou_matrix(boxes.astype(np.float64), expected.astype(np.float64))
        for p in np.argsort(-scores, kind="stable"):
            row = np.where(found, -1.0, overlap[p])
            best = int(np.argmax(row))
            if row[best] >= iou:
                target[p], found[best] = best, True
    return target, found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("recording", choices=tuple(WORKSPACES))
    parser.add_argument("variants", nargs="+", help="NAME:THRESHOLD")
    parser.add_argument("--montage", action="store_true")
    parser.add_argument("--pair", nargs=2, metavar=("A", "B"), help="A minus B per category, interval by bootstrap over frames")
    args = parser.parse_args()
    dataset, round_name = WORKSPACES[args.recording]
    ws = Workspace(dataset)
    scene = load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)
    index = json.loads((common.SCRATCH / "frames" / args.recording / "index.json").read_text())["frames"]
    recipe = RECIPE["coverage"]

    # expected boxes per index entry: list of (category, box)
    expected: list[list[tuple[str, np.ndarray]]] = [[] for _ in index]
    entries_at = defaultdict(list)  # (camera index, t) -> entry
    for k, entry in enumerate(index):
        entries_at[(entry["camera_index"], entry["t"])].append(k)
    if args.recording == "felix":
        with np.load(ws.path("rounds", round_name, "tracks3d.npz")) as tracks:
            t_all, rows_all, xyz_all = tracks["t"], tracks["rows"], tracks["xyz"]
        wanted_t = {entry["t"] for entry in index}
        for i in np.flatnonzero(np.isin(t_all, list(wanted_t))):
            t = int(t_all[i])
            for camera in scene.cameras:
                for k in entries_at.get((camera.index, t), ()):
                    row = int(rows_all[i, camera.index])
                    if row >= 0:
                        expected[k].append(("held", camera.detections.boxes[row, :4].astype(np.float64)))
                    else:
                        view = coverage.view_of(scene, camera.index, t, xyz_all[i].astype(np.float64), recipe)
                        if view is not None:
                            expected[k].append(("gap", np.asarray(view[0], np.float64)))
        with np.load(ws.path("rounds", round_name, "tracks3d_recovered.npz")) as rec:
            rt, rxyz, rframe, rbox = rec["t"], rec["xyz"], rec["pose_frame"], rec["pose_box"]
        for j in np.flatnonzero(np.isin(rt, list(wanted_t))):
            t = int(rt[j])
            for camera in scene.cameras:
                for k in entries_at.get((camera.index, t), ()):
                    if rframe[j, camera.index] >= 0 and np.isfinite(rbox[j, camera.index]).all():
                        expected[k].append(("recovered", rbox[j, camera.index].astype(np.float64)))
                    else:
                        view = coverage.view_of(scene, camera.index, t, rxyz[j].astype(np.float64), recipe)
                        if view is not None:
                            expected[k].append(("gap", np.asarray(view[0], np.float64)))
    else:
        source = ws.dataset_id.split("@")[0]
        by_camera = {}
        for camera in scene.cameras:
            data = json.loads((LABELS / f"{source}.two_d_tracklets.cvat_identity" / "cameras" / f"{camera.camera}.json").read_text())
            by_camera[camera.camera] = {int(e["frame"]): [d["bbox"] for d in e["detections"] if d.get("bbox")] for e in data["frames"]}
        for k, entry in enumerate(index):
            camera = scene.cameras[entry["camera_index"]]
            reference = np.array(by_camera[entry["camera"]].get(entry["frame"], []), np.float64).reshape(-1, 4)
            rows = camera.detections.rows(entry["frame"])
            stored = camera.detections.boxes[rows, :4][camera.kept[rows]].astype(np.float64)
            _, has = take(reference, stored, np.ones(len(stored)), 0.5)
            for box, held in zip(reference, has):
                expected[k].append(("reference, stored detector has it" if held else "reference, stored detector misses it", box))

    categories = sorted({c for group in expected for c, _ in group})
    totals = {c: sum(1 for group in expected for name, _ in group if name == c) for c in categories}
    print(f"{args.recording}: {len(index)} frames; expected people: " + ", ".join(f"{c} {n}" for c, n in totals.items()))
    report = {"frames": len(index), "expected": totals, "variants": {}}
    extras_for_montage = {}
    per_frame = {}  # variant -> category -> (frames,) found at IoU 0.3; "extra" -> new boxes
    for spec in args.variants:
        name, threshold = spec.rsplit(":", 1)
        threshold = float(threshold)
        with np.load(common.SCRATCH / "engine" / args.recording / f"{name}.npz") as data:
            entry_of, boxes, scores = data["entry"], data["box"].astype(np.float64), data["score"].astype(np.float64)
        keep = scores >= threshold
        entry_of, boxes, scores = entry_of[keep], boxes[keep], scores[keep]
        order = np.argsort(entry_of, kind="stable")
        entry_of, boxes, scores = entry_of[order], boxes[order], scores[order]
        starts = np.searchsorted(entry_of, np.arange(len(index) + 1))
        found = {iou: defaultdict(int) for iou in (0.3, 0.5)}
        frames_found = {c: np.zeros(len(index)) for c in categories + ["extra"]}
        extra = defaultdict(int)
        samples = []
        for k, entry in enumerate(index):
            mine = slice(starts[k], starts[k + 1])
            group = expected[k]
            want = np.array([b for _, b in group], np.float64).reshape(-1, 4)
            for iou in (0.3, 0.5):
                target, hit = take(want, boxes[mine], scores[mine], iou)
                for (category, _), h in zip(group, hit):
                    found[iou][category] += int(h)
                    if iou == 0.3:
                        frames_found[category][k] += int(h)
                if iou == 0.3:
                    left = np.flatnonzero(target < 0)
            if len(left):
                camera = scene.cameras[entry["camera_index"]]
                rows = camera.detections.rows(entry["frame"])
                stored = camera.detections.boxes[rows, :4].astype(np.float64)
                kept = camera.kept[rows]
                overlap = common.iou_matrix(boxes[mine][left], stored)
                for n, p in enumerate(left):
                    if len(stored) and overlap[n].max() >= 0.5:
                        kind = "on a stored kept detection" if kept[int(np.argmax(overlap[n]))] else "on a stored detection the post-filter dropped"
                    else:
                        kind = "on nothing the store has"
                    extra[kind] += 1
                    if kind == "on nothing the store has":
                        samples.append((k, boxes[mine][p], float(scores[mine][p])))
                        frames_found["extra"][k] += 1
        report["variants"][name] = {"threshold": threshold, "boxes": int(len(boxes)),
                                    "found_iou_0.3": dict(found[0.3]), "found_iou_0.5": dict(found[0.5]), "extra": dict(extra)}
        extras_for_montage[name] = samples
        per_frame[name] = frames_found
        print(f"\n{name} at score >= {threshold:.3f}: {len(boxes)} boxes ({len(boxes) / len(index):.2f} a frame)")
        for category in categories:
            n = totals[category]
            print(f"   {category}: {found[0.3][category]} of {n} ({found[0.3][category] / max(n, 1):.3f}) at IoU 0.3; "
                  f"{found[0.5][category]} ({found[0.5][category] / max(n, 1):.3f}) at IoU 0.5")
        print("   extra boxes: " + ", ".join(f"{kind} {count} ({count / len(index):.2f} a frame)" for kind, count in sorted(extra.items())))
    if args.pair:
        a, b = (per_frame[name.rsplit(":", 1)[0]] for name in args.pair)
        rng = np.random.default_rng(0)
        pick = rng.integers(0, len(index), (2000, len(index)))
        expected_per_frame = {c: np.array([sum(1 for name, _ in group if name == c) for group in expected], float) for c in categories}
        print()
        print(f"{args.pair[0]} minus {args.pair[1]}, found at IoU 0.3, 95% interval by bootstrap over frames:")
        report["pair"] = {"a": args.pair[0], "b": args.pair[1]}
        for category in categories + ["extra"]:
            diff = a[category] - b[category]
            weight = expected_per_frame[category] if category != "extra" else np.ones(len(index))
            stat = diff[pick].sum(axis=1) / np.maximum(weight[pick].sum(axis=1), 1e-9)
            value = diff.sum() / weight.sum()
            low, high = np.percentile(stat, [2.5, 97.5])
            unit = "points" if category != "extra" else "boxes a frame"
            scale = 100 if category != "extra" else 1
            print(f"   {category}: {value * scale:+.2f} [{low * scale:+.2f}, {high * scale:+.2f}] {unit}")
            report["pair"][category] = [float(value), float(low), float(high)]
    out = common.SCRATCH / "engine" / args.recording / "gaps.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")

    if args.montage:
        import cv2

        rng = np.random.default_rng(0)
        for name, samples in extras_for_montage.items():
            if not samples:
                continue
            chosen = [samples[i] for i in rng.choice(len(samples), min(60, len(samples)), replace=False)]
            tiles = []
            for k, box, score in chosen:
                image = cv2.imread(index[k]["file"])
                x1, y1, x2, y2 = box
                w, h = x2 - x1, y2 - y1
                a0, b0 = int(max(x1 - 0.5 * w - 10, 0)), int(max(y1 - 0.25 * h - 10, 0))
                a1, b1 = int(min(x2 + 0.5 * w + 10, image.shape[1])), int(min(y2 + 0.25 * h + 10, image.shape[0]))
                crop = image[b0:b1, a0:a1].copy()
                cv2.rectangle(crop, (int(x1 - a0), int(y1 - b0)), (int(x2 - a0), int(y2 - b0)), (0, 255, 255), 1)
                scale = 220 / crop.shape[0]
                crop = cv2.resize(crop, (min(max(int(crop.shape[1] * scale), 30), 300), 220))
                cv2.putText(crop, f"{score:.2f}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                tiles.append(crop)
            rows_of, row, width = [], [], 0
            for tile in tiles:
                if width + tile.shape[1] > 1800:
                    rows_of.append(row)
                    row, width = [], 0
                row.append(tile)
                width += tile.shape[1]
            rows_of.append(row)
            canvas = [np.concatenate(r + [np.zeros((220, 1800 - sum(t.shape[1] for t in r), 3), np.uint8)], axis=1) for r in rows_of]
            target = common.SCRATCH / "montage" / f"extra_{args.recording}_{name}.jpg"
            target.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(target), np.concatenate(canvas, axis=0))
            print("montage", target)


if __name__ == "__main__":
    main()

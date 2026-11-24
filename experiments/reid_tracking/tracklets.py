"""Single-camera tracklets with and without appearance: the tracklet stage's own loop, run as variants on golden.

    python experiments/reid_tracking/tracklets.py run            # every variant not run yet (7 cameras side by side)
    python experiments/reid_tracking/tracklets.py table          # the tables of REPORT.md

A variant is the adopted BoT-SORT settings (``RECIPE["tracklets"]``, equal to cvat_labeling's prelabel policy) with
some of them replaced, and optionally the embeddings of ``embed.py`` handed to the tracker. The library is not
patched: ultralytics' BoT-SORT takes ``feats`` in ``update`` when ``with_reid`` is on and ``model`` is "auto"
(its "native features" path), so the engine's vectors on the engine's crops go in as they are.

``window``: "full" tracks the 600 s; "second" starts the tracker at the second half (sync t >= 3054), the half the
fine-tuned model has not seen; "first" tracks the first 240 s only (sync t < 2400), which that model HAS seen - its
numbers there are those of a model trained on the recording it is used on, with the reference's identities. Scores are on the reference's labelled frames (every fifth native frame) of the
window, for the raw tracker ids and for the tracklets after the engine's over-splitting.

What the appearance does in this BoT-SORT (ultralytics 8.3.228): cost = min(IoU cost, cosine distance / 2), the
appearance term being dropped where cosine distance / 2 > 1 - appearance_thresh or IoU < 1 - proximity_thresh.
With the default proximity_thresh 0.5 it therefore only re-orders candidates that already overlap the predicted
box by half. ``grid`` prints every setting on the two scored windows side by side.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import common

OUT = common.SCRATCH / "tracklets"
SPLIT_KEYS = ("split_gap_frames", "split_jump_heights", "bridge_gap_frames", "bridge_iou", "bridge_competitor_iou")


def variants() -> dict[str, dict]:
    """name -> {"features": embedding set or None, "window": "full" | "second", "set": tracker settings replaced}."""
    found: dict[str, dict] = {}
    for window in ("full", "second", "first"):
        found[f"adopted/{window}"] = {"features": None, "window": window, "set": {}}
        for features in common.MODELS:
            if features != "general_plain" or window == "first":  # the plain set has vectors for the first stretch only
                found[f"{features}/{window}"] = {"features": features, "window": window, "set": {}}
    for window in ("second", "first"):
        # where re-id is on: how far from the predicted box it may match, and how alike it has to look
        for features in ("general_blank", "g0_blank"):
            for proximity in (0.3, 0.1, 0.0):
                for appearance in (0.9, 0.8, 0.7):
                    found[f"{features}/{window}/prox{proximity}_app{appearance}"] = {
                        "features": features, "window": window,
                        "set": {"proximity_thresh": proximity, "appearance_thresh": appearance}}
            found[f"{features}/{window}/prox0.5_app0.9"] = {"features": features, "window": window, "set": {"appearance_thresh": 0.9}}
            found[f"{features}/{window}/prox0.5_app0.7"] = {"features": features, "window": window, "set": {"appearance_thresh": 0.7}}
        # the three thresholds of the 2026-11-10 sweep, with and without appearance
        for name, change in (("match0.8", {"match_thresh": 0.8}), ("match0.9", {"match_thresh": 0.9}),
                             ("buffer300", {"track_buffer": 300}), ("buffer3600", {"track_buffer": 3600}),
                             ("new0.45", {"new_track_thresh": 0.45})):
            found[f"adopted/{window}/{name}"] = {"features": None, "window": window, "set": change}
            for features in ("general_blank", "g0_blank"):
                found[f"{features}/{window}/{name}"] = {"features": features, "window": window, "set": change}
                found[f"{features}/{window}/prox0.1_app0.8_{name}"] = {
                    "features": features, "window": window, "set": {**change, "proximity_thresh": 0.1, "appearance_thresh": 0.8}}
    # the setting that was best on the first window, over the whole recording (for the solve check)
    for features in ("general_blank", "g0_blank"):
        found[f"{features}/full/prox0.1_app0.7"] = {"features": features, "window": "full",
                                                    "set": {"proximity_thresh": 0.1, "appearance_thresh": 0.7}}
    # no appearance, one unrelated setting changed: how much the solve moves when the tracklets barely do (solve check)
    found["adopted/full/buffer3600"] = {"features": None, "window": "full", "set": {"track_buffer": 3600}}
    # 2026-11-23 check (CHECK.md): how much does one solve move? Neighbouring settings over the whole recording, as
    # replicates of "generic with a widened gate" and "fine-tuned with a widened gate", and two more of "no appearance"
    for features in ("general_blank", "g0_blank"):
        for proximity, appearance in ((0.1, 0.8), (0.1, 0.9), (0.3, 0.8)):
            found[f"{features}/full/prox{proximity}_app{appearance}"] = {
                "features": features, "window": "full", "set": {"proximity_thresh": proximity, "appearance_thresh": appearance}}
    found["adopted/full/buffer300"] = {"features": None, "window": "full", "set": {"track_buffer": 300}}
    found["adopted/full/new0.45"] = {"features": None, "window": "full", "set": {"new_track_thresh": 0.45}}
    return found


def in_window(camera, window: str) -> np.ndarray:
    """Rows of the camera that lie in the window."""
    if window == "second":
        return camera.t >= common.HALF
    if window == "first":
        return (camera.t >= 0) & (camera.t < common.FIRST_END)
    return np.ones(len(camera.t), bool)


def directory(name: str) -> Path:
    return OUT / name.replace("/", "__")


# --------------------------------------------------------------------------- one camera (worker process)
def track_camera(args: tuple) -> dict:
    """The tracklet stage's loop (``stages/tracklets.track_camera``) with features handed to the tracker and an
    optional first frame. Kept identical otherwise: the "adopted/full" variant must reproduce the stage's artifact."""
    (detections_dir, camera, frame_count, height, width, cvat_labeling, postfilter, tracking, splitting, output,
     features, slot_of, first_frame, end_frame) = args
    sys.path.insert(0, cvat_labeling)
    import torch
    from cvat_workflow.detection_postprocess import keep_indices
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.bot_sort import BOTSORT

    from data_engine.stages.tracklets import box_iou, local_assignments
    from data_engine.store import load_camera

    started = time.time()
    detections = load_camera(Path(detections_dir), camera, frame_count)
    vectors = np.load(common.SCRATCH / "emb" / f"{features}.npy", mmap_mode="r") if features else None
    filler = np.zeros(common.DIM, np.float32)
    filler[0] = 1.0  # a detection without a crop (box too small): a vector that looks like nobody
    settings = dict(tracking)
    if features:
        settings.update(with_reid=True, model="auto")
    tracker = BOTSORT(SimpleNamespace(**settings), frame_rate=10)
    kept = np.zeros(len(detections.boxes), dtype=bool)
    tracker_id = np.full(len(detections.boxes), -1, dtype=np.int32)
    high, low = tracking["track_high_thresh"], tracking["track_low_thresh"]
    for frame in range(frame_count):
        if not detections.covered[frame]:
            continue
        rows = detections.rows(frame)
        boxes = detections.boxes[rows]
        keep = keep_indices(boxes, list(detections.keypoints[rows]), postfilter) if len(boxes) else []
        kept[rows.start + np.asarray(keep, dtype=np.int64)] = True
        if frame < first_frame or frame >= end_frame:
            continue
        proposals = np.column_stack([boxes[keep, :4], boxes[keep, 4], np.zeros(len(keep))]).astype(np.float32) \
            if len(keep) else np.empty((0, 6), np.float32)
        feats = None
        if features and len(keep):
            index = slot_of[rows.start + np.asarray(keep, dtype=np.int64)]
            block = np.stack([np.asarray(vectors[i], np.float32) if i >= 0 and np.any(vectors[i]) else filler for i in index])
            feats = torch.from_numpy(block)
        tracked = tracker.update(Boxes(proposals, (height, width)), None, feats)
        for index, track in local_assignments(np.asarray(tracked), proposals, high, low).items():
            tracker_id[rows.start + keep[index]] = track

    # Over-split: cut a tracker id wherever it bridged a gap or the box teleported (as the stage does).
    frame_of_row = detections.frame_of_row
    tracklet = np.full(len(tracker_id), -1, dtype=np.int32)
    next_id = 0
    cuts = {"gap": 0, "jump": 0, "bridged": 0}
    order = np.lexsort((frame_of_row, tracker_id))
    order = order[tracker_id[order] >= 0]
    previous = None
    for row in order:
        box = detections.boxes[row]
        cut = previous is None or tracker_id[row] != tracker_id[previous]
        if not cut:
            gap = int(frame_of_row[row] - frame_of_row[previous])
            last = detections.boxes[previous]
            scale = max(1.0, min(box[3] - box[1], last[3] - last[1]))
            shift = np.hypot((box[0] + box[2] - last[0] - last[2]) / 2, (box[1] + box[3] - last[1] - last[3]) / 2)
            if gap > splitting["split_gap_frames"]:
                bridged = False
                if gap <= splitting["bridge_gap_frames"] and box_iou(last, box) >= splitting["bridge_iou"]:
                    frame_rows = detections.rows(int(frame_of_row[row]))
                    others = np.flatnonzero(kept[frame_rows]) + frame_rows.start
                    bridged = not any(other != row and box_iou(last, detections.boxes[other])
                                      >= splitting["bridge_competitor_iou"] for other in others)
                if bridged:
                    cuts["bridged"] += 1
                else:
                    cut, cuts["gap"] = True, cuts["gap"] + 1
            elif shift / scale > splitting["split_jump_heights"] * max(1, gap):
                cut, cuts["jump"] = True, cuts["jump"] + 1
        if cut:
            next_id += 1
        tracklet[row] = next_id - 1
        previous = row
    np.savez_compressed(output, kept=kept, tracklet=tracklet, tracker=tracker_id)
    return {"camera": camera, "kept": int(kept.sum()), "tracked": int((tracklet >= 0).sum()),
            "tracker_ids": int(len(np.unique(tracker_id[tracker_id >= 0]))), "tracklets": int(next_id), "cuts": cuts,
            "seconds": round(time.time() - started, 1)}


# --------------------------------------------------------------------------- scoring
def unit_scores(unit: np.ndarray, person: np.ndarray, frame: np.ndarray, use: np.ndarray, min_minor: int = 3) -> dict:
    """Units (tracker ids or tracklets) of one camera against the reference person of its rows.

    ``use``: the reference observations in scope (labelled, in the window). Fragments: units a person's observations
    lie in. Switches: changes of unit along a person's observations in time (tracked ones). Mixed: a unit with
    ``min_minor`` or more observations of a person who is not its majority; impure: those observations."""
    rows = np.flatnonzero(use)
    tracked = rows[unit[rows] >= 0]
    result = {"observations": int(len(rows)), "tracked": int(len(tracked)), "fragments": 0, "pairs": 0, "switches": 0,
              "mixed_units": 0, "impure": 0, "units": int(len(np.unique(unit[tracked])))}
    for who in np.unique(person[rows]):
        mine = tracked[person[tracked] == who]
        if not len(mine):
            continue
        mine = mine[np.argsort(frame[mine], kind="stable")]
        ids = unit[mine]
        result["pairs"] += 1
        result["fragments"] += int(len(np.unique(ids)))
        result["switches"] += int((ids[1:] != ids[:-1]).sum())
    for value in np.unique(unit[tracked]):
        people, counts = np.unique(person[tracked[unit[tracked] == value]], return_counts=True)
        minor = np.sort(counts)[:-1]
        result["impure"] += int(minor.sum())
        result["mixed_units"] += int((minor >= min_minor).any())
    return result


def score(name: str, scene, reference) -> dict:
    spec = variants()[name]
    total = {level: {} for level in ("tracker", "tracklet")}
    all_units = {"tracker": 0, "tracklet": 0}
    for camera in scene.cameras:
        with np.load(directory(name) / f"{camera.camera}.npz") as data:
            units = {"tracker": data["tracker"], "tracklet": data["tracklet"]}
        person = reference.person[camera.index]
        use = (person >= 0) & in_window(camera, spec["window"])
        for level, unit in units.items():
            inside = unit[in_window(camera, spec["window"])]
            all_units[level] += int(len(np.unique(inside[inside >= 0])))
            for key, value in unit_scores(unit, person, camera.detections.frame_of_row, use).items():
                total[level][key] = total[level].get(key, 0) + value
    result = {"variant": name, **spec}
    for level, values in total.items():
        minutes = values["tracked"] * 0.5 / 60.0  # the reference labels every fifth frame of 10 per second
        result[level] = {**values, "units_all": all_units[level],
                         "coverage": round(values["tracked"] / max(1, values["observations"]), 4),
                         "fragments_per_pair": round(values["fragments"] / max(1, values["pairs"]), 2),
                         "breaks_per_minute": round((values["fragments"] - values["pairs"]) / max(minutes, 1e-9), 3),
                         "switches_per_minute": round(values["switches"] / max(minutes, 1e-9), 3)}
    return result


# --------------------------------------------------------------------------- commands
def run(only: list[str]) -> None:
    from data_engine.config import RECIPE
    from data_engine.evaluation import load_reference
    from data_engine.stages.tracklets import adopted_policy

    ws, scene = common.open_golden()
    site = ws.site
    postfilter, tracking, _ = adopted_policy(site.repo("cvat_labeling"))
    splitting = {key: RECIPE["tracklets"][key] for key in SPLIT_KEYS}
    _, slot_of = common.slots(scene)
    reference = load_reference(scene, common.LABELS, common.GOLDEN.split("@")[0])
    names = [name for name in variants() if (not only or any(part in name for part in only))]
    for name in names:
        spec = variants()[name]
        target = directory(name)
        if (target / "metrics.json").is_file():
            continue
        target.mkdir(parents=True, exist_ok=True)
        started = time.time()
        jobs = []
        for camera in scene.cameras:
            info = ws.dataset.cameras[camera.camera]
            frames = camera.detections.frame_of_row
            rows = np.flatnonzero(camera.t >= common.HALF)
            first = int(frames[rows].min()) if spec["window"] == "second" and len(rows) else 0
            rows = np.flatnonzero(camera.t >= common.FIRST_END)
            end = int(frames[rows].min()) if spec["window"] == "first" and len(rows) else info.frame_count
            jobs.append((str(ws.detections_dir), camera.camera, info.frame_count, info.height, info.width,
                         str(site.repo("cvat_labeling")), postfilter, {**tracking, **spec["set"]}, splitting,
                         str(target / f"{camera.camera}.npz"), spec["features"], slot_of[camera.index], first, end))
        with ProcessPoolExecutor(max_workers=7) as pool:
            results = list(pool.map(track_camera, jobs))
        metrics = score(name, scene, reference)
        metrics["per_camera"] = results
        metrics["seconds"] = round(time.time() - started, 1)
        (target / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
        t, k = metrics["tracker"], metrics["tracklet"]
        print(f"{name}: ids {t['units']} frag/pair {t['fragments_per_pair']} mixed {t['mixed_units']} impure {t['impure']} | "
              f"tracklets {k['units']} frag/pair {k['fragments_per_pair']} mixed {k['mixed_units']} impure {k['impure']} "
              f"({metrics['seconds']} s)", flush=True)


def check_baseline() -> None:
    """The adopted variant over the whole recording is the stage's own artifact, row for row."""
    ws, scene = common.open_golden()
    for camera in scene.cameras:
        with np.load(ws.path("tracklets", f"{camera.camera}.npz")) as stage, \
                np.load(directory("adopted/full") / f"{camera.camera}.npz") as mine:
            local = np.where(stage["tracklet"] >= 0, stage["tracklet"] % 1_000_000, -1)
            same = bool(np.array_equal(stage["tracker"], mine["tracker"]) and np.array_equal(local, mine["tracklet"])
                        and np.array_equal(stage["kept"], mine["kept"]))
            print(camera.camera, "identical to the stage's artifact" if same else "DIFFERS from the stage's artifact")


def table() -> None:
    rows = []
    for name in variants():
        path = directory(name) / "metrics.json"
        if path.is_file():
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    header = ("variant", "ids", "frag/pair", "breaks/min", "switch/min", "mixed", "impure", "coverage",
              "tracklets", "frag/pair", "breaks/min", "mixed", "impure")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for m in rows:
        t, k = m["tracker"], m["tracklet"]
        print(f"| {m['variant']} | {t['units']} | {t['fragments_per_pair']} | {t['breaks_per_minute']} | {t['switches_per_minute']} | "
              f"{t['mixed_units']} | {t['impure']} | {t['coverage']} | {k['units']} | {k['fragments_per_pair']} | "
              f"{k['breaks_per_minute']} | {k['mixed_units']} | {k['impure']} |")
    if rows:
        first = rows[0]["tracker"]
        print(f"\nreference observations in scope (full): {first['observations']}; person-camera pairs: {first['pairs']}")


def grid() -> None:
    """Every setting on the two windows side by side (tracklets after the engine's over-splitting), and their sum:
    a setting is only worth something if it helps on both."""
    found = {}
    for name in variants():
        path = directory(name) / "metrics.json"
        if not path.is_file():
            continue
        parts = name.split("/")
        if parts[1] not in ("first", "second"):
            continue
        key = (parts[0], parts[2] if len(parts) > 2 else "default")
        found.setdefault(key, {})[parts[1]] = json.loads(path.read_text(encoding="utf-8"))
    print("| vectors | setting | first: ids mixed / impure | first: tracklets | mixed | impure | frag/pair | second: ids mixed / impure | "
          "second: tracklets | mixed | impure | frag/pair | both: mixed | impure | tracklets |")
    print("|" + "---|" * 15)
    for (features, setting), windows in found.items():
        if len(windows) < 2:
            continue
        a, b = windows["first"], windows["second"]
        ka, kb = a["tracklet"], b["tracklet"]
        print(f"| {features} | {setting} | {a['tracker']['mixed_units']} / {a['tracker']['impure']} | {ka['units']} | {ka['mixed_units']} | "
              f"{ka['impure']} | {ka['fragments_per_pair']} | {b['tracker']['mixed_units']} / {b['tracker']['impure']} | {kb['units']} | "
              f"{kb['mixed_units']} | {kb['impure']} | {kb['fragments_per_pair']} | {ka['mixed_units'] + kb['mixed_units']} | "
              f"{ka['impure'] + kb['impure']} | {ka['units'] + kb['units']} |")
    any_row = next(iter(found.values()))
    for window in ("first", "second"):
        if window in any_row:
            m = any_row[window]["tracklet"]
            print(f"{window}: {m['observations']} reference observations, {m['pairs']} person-camera pairs")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "table"
    if command == "run":
        run(sys.argv[2:])
    elif command == "check":
        check_baseline()
    elif command == "grid":
        grid()
    else:
        table()

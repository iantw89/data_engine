"""Can a re-solve of just the affected people over a window around a human cut run in real time?

    python experiments/windowed_resolve/spike.py [DATASET] [--half 150] [--cuts 6]

Loads the workspace read-only (its database is copied to the scratch folder first; nothing is written to the
workspace), takes the kept association of the last solve (``solve_state/``) as the reference, and for a few human
cuts ("split" constraints) re-runs the expensive part of the solve (``associate_and_refine``: pair evidence,
association, refinement) on a scene that holds only the detections of the people around the cut within
+-``half`` sync frames. Reports the time of each step, and how the window's grouping compares with the reference
(pairs of detections put together the same way; whether the cut is honoured).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pickle
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

from data_engine.config import RECIPE
from data_engine.db import Database
from data_engine.engine import Context
from data_engine.solve import pipeline
from data_engine.solve.evidence import pair_samples
from data_engine.solve.pipeline import associate_and_refine, unit_scene
from data_engine.solve.scene import load_scene
from data_engine.stages import solve as solve_stage
from data_engine.workspace import Workspace

SCRATCH = Path("C:/data_engine_data/_scratch/windowed_resolve")
NEAR_IN = 40.0  # inches: people whose root comes this close to the cut people's in the window are re-decided too


def timed(timings: dict, name: str, fn, *args, **kwargs):
    started = time.perf_counter()
    result = fn(*args, **kwargs)
    timings[name] = round(time.perf_counter() - started, 3)
    return result


def open_readonly(dataset: str, root: Path | None = None) -> Context:
    """The workspace (or a frozen copy of it at ``root``), with its database copied to the scratch folder."""
    ws = Workspace(dataset, root=root) if root is not None else Workspace(dataset)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    copy = SCRATCH / f"{dataset}.sqlite3"
    live = sqlite3.connect(f"file:{ws.path('engine.sqlite3')}?mode=ro", uri=True)
    mine = sqlite3.connect(str(copy))
    live.backup(mine)
    live.close(), mine.close()
    ws.__dict__["db"] = Database(copy)
    return Context(ws, round=0, stage="spike")


def restricted(units, selected: list[np.ndarray]):
    """The scene with only ``selected`` rows (per camera) on its timeline; row numbers are unchanged."""
    cameras = []
    for camera, rows in zip(units.cameras, selected):
        order = rows[np.argsort(camera.t[rows], kind="stable")].astype(camera.order.dtype)
        row_start = np.searchsorted(camera.t[order], np.arange(units.T + 1)).astype(np.int64)
        copy = dataclasses.replace(camera, order=order, row_start=row_start)
        # attributes set after construction (the unit scene's ``source_raw_tracklet``, which maps human cuts onto
        # its tracklets) are not fields: replace() drops them
        for name, value in vars(camera).items():
            if name not in vars(copy):
                setattr(copy, name, value)
        cameras.append(copy)
    return dataclasses.replace(units, cameras=cameras)


def pair_agreement(rows_by_camera, reference, window) -> dict:
    """Over the window's detections that both solves label: pairs put together alike."""
    ref = np.concatenate([reference[c][rows] for c, rows in enumerate(rows_by_camera)])
    new = np.concatenate([window[c][rows] for c, rows in enumerate(rows_by_camera)])
    out = {"detections": int(len(ref)), "labelled_reference": int((ref >= 0).sum()), "labelled_window": int((new >= 0).sum())}
    keep = (ref >= 0) & (new >= 0)
    ref, new = ref[keep], new[keep]
    if not len(ref):
        return out
    _, ref_i = np.unique(ref, return_inverse=True)
    _, new_i = np.unique(new, return_inverse=True)
    table = np.zeros((ref_i.max() + 1, new_i.max() + 1), np.int64)
    np.add.at(table, (ref_i, new_i), 1)
    pairs = lambda x: (x * (x - 1) // 2).sum()  # noqa: E731
    both, in_ref, in_new = int(pairs(table)), int(pairs(table.sum(1))), int(pairs(table.sum(0)))
    out.update({"reference_together_kept": round(both / in_ref, 4) if in_ref else None,
                "window_together_also_in_reference": round(both / in_new, 4) if in_new else None,
                "reference_groups": int(table.shape[0]), "window_groups": int(table.shape[1])})
    return out


def select_people(units, labels, frames, camera, in_window: np.ndarray, lo: int, hi: int, *,
                  everyone: bool = False) -> list[np.ndarray]:
    """Rows (per camera) of the people a cut of ``camera``'s tracklet (its rows ``in_window``) re-decides within
    [lo, hi]: the cut tracklet's people, anyone whose root comes within NEAR_IN of them (``frames``: 3D of
    ``labels``) - or, with ``everyone``, every person seen in the window - and the unlabelled rows of the tracklets
    they use."""
    cut_labels = {int(x) for x in labels[camera.index][in_window] if x >= 0}
    near = set(cut_labels)
    span = (frames.t >= lo) & (frames.t <= hi)
    mine = span & np.isin(frames.label, list(cut_labels))
    for t in np.unique(frames.t[mine]):
        here = span & (frames.t == t)
        roots, people = frames.root[here], frames.label[here]
        ours = np.isin(people, list(cut_labels)) & np.isfinite(roots).all(1)
        if not ours.any():
            continue
        dist = np.linalg.norm(roots[:, None, :2] - roots[ours][None, :, :2], axis=-1).min(1)
        near.update(int(x) for x in people[np.nan_to_num(dist, nan=1e9) <= NEAR_IN])
    if everyone:  # every person seen in the window, by any camera
        near = {int(x) for cam in units.cameras
                for x in labels[cam.index][cam.order[(cam.t[cam.order] >= lo) & (cam.t[cam.order] <= hi)]] if x >= 0}
    selected = []
    for cam in units.cameras:
        rows = cam.order[(cam.t[cam.order] >= lo) & (cam.t[cam.order] <= hi)]
        label = labels[cam.index][rows]
        ours = np.isin(label, list(near))
        touched = set(cam.raw_tracklet[rows[ours]].tolist()) - {-1}
        take = ours | ((label < 0) & np.isin(cam.raw_tracklet[rows], list(touched)))
        if cam.index == camera.index:
            take |= np.isin(rows, in_window)
        selected.append(rows[take])
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="felix_20251223173052_20251223183103")
    parser.add_argument("--half", type=int, default=150, help="sync frames each side of the cut (10 Hz)")
    parser.add_argument("--cuts", type=int, default=6)
    args = parser.parse_args()
    load = {}
    context = timed(load, "copy_database", open_readonly, args.dataset)
    scene = timed(load, "load_scene", load_scene, context.workspace, joint_peak=RECIPE["geometry"]["joint_peak"])
    constraints, _info = timed(load, "load_constraints", solve_stage.load_constraints, context, scene)
    evidence = context.workspace.path("evidence", "autofit", "labels.npz")
    if evidence.is_file():
        backward = context.workspace.path("evidence", "autofit", "reverse", "labels.npz")
        constraints.external = timed(load, "autofit_evidence", solve_stage.autofit_evidence, scene, evidence,
                                     backward if RECIPE["autofit_replay"].get("backward") else None)
    step = 2 if scene.T > 40000 else 1
    solve_stage.apply_image_answers(scene, constraints)
    units, _unit_stats = timed(load, "unit_scene", unit_scene, scene, RECIPE, constraints)
    key = solve_stage.association_key(context, step)
    kept_key = json.loads(context.workspace.path("solve_state", "key.json").read_text(encoding="utf-8")).get("key")
    started = time.perf_counter()
    with open(context.workspace.path("solve_state", "associated.pkl"), "rb") as handle:
        state = pickle.load(handle)
    load["load_kept_association"] = round(time.perf_counter() - started, 3)
    associated = state["associated"]
    cuts = pipeline.unit_cuts(units, constraints.cuts)
    picked = sorted((int(u), int(w)) for u, windows in cuts.items() for w in set(windows))
    print(json.dumps({"load_s": load, "T": units.T, "step": step, "kept_state_matches_inputs": key == kept_key,
                      "human_cuts": len(picked)}), flush=True)

    reference, frames = associated.labels.label, associated.frames
    if len(picked) > args.cuts:
        rng = np.random.default_rng(0)
        picked = [picked[i] for i in sorted(rng.choice(len(picked), args.cuts, replace=False))]
    results = []
    for unit_tracklet, w in picked:
        camera = next(c for c in units.cameras if (c.raw_tracklet == unit_tracklet).any())
        tracklet_rows = np.flatnonzero((camera.raw_tracklet == unit_tracklet) & (camera.t >= 0))
        tc = w * solve_stage.WINDOW
        lo, hi = max(0, tc - args.half), min(units.T - 1, tc + args.half)
        in_window = tracklet_rows[(camera.t[tracklet_rows] >= lo) & (camera.t[tracklet_rows] <= hi)]
        selected = select_people(units, reference, frames, camera, in_window, lo, hi)
        sub = restricted(units, selected)
        timings = {}
        started = time.perf_counter()
        samples = timed(timings, "pair_samples", pair_samples, sub, RECIPE, step=step)
        window_assoc = timed(timings, "associate_and_refine", associate_and_refine, sub, RECIPE, constraints,
                             step=step, samples=samples, log=lambda *a, **k: None)
        timings.update({f"inner_{k}": round(v, 3) for k, v in window_assoc.timings.items()})
        timings["total"] = round(time.perf_counter() - started, 3)
        new = window_assoc.labels.label

        def labels_of(rows, labels):
            return sorted({int(x) for x in labels[camera.index][rows] if x >= 0})
        after, before = in_window[camera.t[in_window] >= tc], in_window[camera.t[in_window] < tc]
        result = {"camera": camera.camera, "unit_tracklet": unit_tracklet, "cut_t": tc, "window": [lo, hi],
                  "people_re_decided": len({int(x) for c, r in zip(units.cameras, selected) for x in reference[c.index][r] if x >= 0}), "detections": int(sum(len(s) for s in selected)), "seconds": timings,
                  "cut": {"reference_before": labels_of(before, reference), "reference_after": labels_of(after, reference),
                          "window_before": labels_of(before, new), "window_after": labels_of(after, new)},
                  "agreement": pair_agreement(selected, reference, new)}
        results.append(result)
        print(json.dumps(result), flush=True)
    (SCRATCH / f"{args.dataset}_half{args.half}.json").write_text(json.dumps({"load_s": load, "results": results}, indent=1))


if __name__ == "__main__":
    sys.exit(main())

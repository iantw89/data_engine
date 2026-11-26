"""Does an edge check tell when a windowed re-solve is exactly what a full solve would give?

    python experiments/windowed_resolve/containment.py [DATASET] [--cuts 5] [--halves 150,600]

For a few human cuts ("split" constraints whose tracklet spans the cut), with the workspace read-only (database
copied to the scratch folder):

* AFTER  = the kept association of the last solve (every answer in; ``solve_state/``, its key matches the inputs);
* BEFORE = a full ``associate_and_refine`` with that one cut's answer switched off (on the copy) - the state a
  person's "break" answer would change;
* LOCAL  = BEFORE everywhere, except the people around the cut within +-half sync frames, re-solved with the answer
  on (``spike.restricted``), their pieces mapped back onto BEFORE's people through the window's edges.

The edge check passes ("contained") when every piece of BEFORE that reaches the window's edge (or continues outside
it) is still exactly one piece of the window's result, and that piece holds no other BEFORE piece's edge
detections. Reported per cut and window: the check, and how many detections LOCAL groups differently from AFTER
(0 = exact). A first full run with nothing switched off measures the noise floor (a full solve run twice).
Results are appended to ``containment.jsonl`` in the scratch folder as they come.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

import spike
from data_engine.config import RECIPE
from data_engine.solve.evidence import pair_samples
from data_engine.solve.pipeline import associate_and_refine, unit_scene
from data_engine.solve.scene import load_scene
from data_engine.stages import solve as solve_stage
from data_engine.store import parse_det_key

EDGE = 20  # sync frames (2 s, one evidence window) at each end of the window count as its edge


def differing(first: list[np.ndarray], second: list[np.ndarray]) -> tuple[int, int, list[int]]:
    """Detections grouped differently: pair every first-label with its dominant second-label (and back); a detection
    whose pair is not the dominant one both ways counts. Returns (differing, labelled in both, their sync times)."""
    a = np.concatenate(first)
    b = np.concatenate(second)
    both = (a >= 0) & (b >= 0)
    a, b = a[both], b[both]
    if not len(a):
        return 0, 0, []
    pairs, counts = np.unique(np.stack([a, b], 1), axis=0, return_counts=True)
    best_of_a, best_of_b = {}, {}
    for (x, y), n in zip(map(tuple, pairs), counts):
        if n > best_of_a.get(x, (None, -1))[1]:
            best_of_a[x] = (y, n)
        if n > best_of_b.get(y, (None, -1))[1]:
            best_of_b[y] = (x, n)
    good = np.array([best_of_a[x][0] == y and best_of_b[y][0] == x for x, y in zip(a, b)])
    return int((~good).sum()), int(len(a)), np.flatnonzero(~good).tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="felix_20251223173052_20251223183103")
    parser.add_argument("--cuts", type=int, default=5)
    parser.add_argument("--halves", default="150,600")
    parser.add_argument("--no-noise", action="store_true", help="skip the full run with nothing switched off")
    parser.add_argument("--screen", action="store_true",
                        help="pick the cuts whose window changes when the answer is switched off (cheap), not at random")
    parser.add_argument("--include", default="", help="constraint ids always taken (comma-separated)")
    parser.add_argument("--everyone", action="store_true", help="re-solve every person seen in the window, not only those near the cut")
    parser.add_argument("--root", default=None, help="a frozen copy of the workspace (snapshot.py) instead of the live one")
    args = parser.parse_args()
    halves = [int(h) for h in args.halves.split(",")]
    out = spike.SCRATCH / "containment.jsonl"

    def emit(record: dict) -> None:
        print(json.dumps(record), flush=True)
        with open(out, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    context = spike.open_readonly(args.dataset, Path(args.root) if args.root else None)
    db = context.workspace.db
    scene = load_scene(context.workspace, joint_peak=RECIPE["geometry"]["joint_peak"])
    step = 2 if scene.T > 40000 else 1

    def prepared():
        constraints, _ = solve_stage.load_constraints(context, scene)
        evidence = context.workspace.path("evidence", "autofit", "labels.npz")
        if evidence.is_file():
            backward = context.workspace.path("evidence", "autofit", "reverse", "labels.npz")
            constraints.external = solve_stage.autofit_evidence(
                scene, evidence, backward if RECIPE["autofit_replay"].get("backward") else None)
        solve_stage.apply_image_answers(scene, constraints)
        units, _ = unit_scene(scene, RECIPE, constraints)
        return constraints, units

    constraints_all, units = prepared()
    kept_key = json.loads(context.workspace.path("solve_state", "key.json").read_text(encoding="utf-8")).get("key")
    emit({"event": "start", "dataset": args.dataset, "root": args.root,
          "kept_state_matches_inputs": solve_stage.association_key(context, step) == kept_key})
    with open(context.workspace.path("solve_state", "associated.pkl"), "rb") as handle:
        after_run = pickle.load(handle)["associated"]
    after = after_run.labels.label
    started = time.perf_counter()
    samples = pair_samples(units, RECIPE, step=step)  # the evidence does not depend on the answers
    emit({"event": "pair_samples", "seconds": round(time.perf_counter() - started, 1)})
    quiet = lambda *a, **k: None  # noqa: E731

    def full(constraints, units_now):
        started = time.perf_counter()
        result = associate_and_refine(units_now, RECIPE, constraints, step=step, samples=samples, log=quiet)
        return result, round(time.perf_counter() - started, 1)

    if not args.no_noise:
        again, seconds = full(constraints_all, units)
        n, of, _ = differing(again.labels.label, after)
        emit({"event": "noise_floor", "seconds": seconds, "differing": n, "of": of})

    # cuts whose unit tracklet spans the cut (the cut is applied there)
    index = {camera.camera: camera for camera in units.cameras}
    usable = []
    for row in db.constraints("split"):
        if not row["b"]:
            continue
        try:
            camera_name, frame, det = parse_det_key(row["b"][0])
            camera = index[camera_name]
            first = camera.detections.row(frame, det)
        except (KeyError, ValueError):
            continue
        unit, tc = int(camera.raw_tracklet[first]), (int(camera.t[first]) // solve_stage.WINDOW) * solve_stage.WINDOW
        rows = np.flatnonzero((camera.raw_tracklet == unit) & (camera.t >= 0))
        if unit >= 0 and (camera.t[rows] < tc).any() and (camera.t[rows] >= tc).any():
            usable.append((int(row["id"]), camera.index, unit, tc))
    include = {int(x) for x in args.include.split(",") if x.strip()}
    if args.screen:
        # the window with the answer on (AFTER's people) against the same window with it off: which answers change it
        effect = {}
        for constraint_id, camera_index, unit, tc in usable:
            camera = units.cameras[camera_index]
            lo, hi = max(0, tc - 600), min(units.T - 1, tc + 600)
            tracklet_rows = np.flatnonzero((camera.raw_tracklet == unit) & (camera.t >= lo) & (camera.t <= hi))
            selected = spike.select_people(units, after, after_run.frames, camera, tracklet_rows, lo, hi)
            sub = spike.restricted(units, selected)
            sub_samples = pair_samples(sub, RECIPE, step=step)
            on = associate_and_refine(sub, RECIPE, constraints_all, step=step, samples=sub_samples, log=quiet).labels.label
            db.execute("UPDATE constraints SET active = 0 WHERE id = ?", (constraint_id,))
            try:
                constraints_off, units_off = prepared()
            finally:
                db.execute("UPDATE constraints SET active = 1 WHERE id = ?", (constraint_id,))
            off = associate_and_refine(spike.restricted(units_off, selected), RECIPE, constraints_off, step=step,
                                       samples=sub_samples, log=quiet).labels.label
            n, _, _ = differing([on[c.index][r] for c, r in zip(units.cameras, selected)],
                                [off[c.index][r] for c, r in zip(units.cameras, selected)])
            effect[constraint_id] = n
        emit({"event": "screen", "window_changes_by_answer": effect})
        chosen = [u for u in usable if effect[u[0]] > 0 or u[0] in include]
        chosen.sort(key=lambda u: (u[0] not in include, -effect[u[0]]))
        # one answer per cut: several answers can make the same cut
        seen, picked = set(), []
        for u in chosen:
            if (u[1], u[2], u[3]) not in seen:
                seen.add((u[1], u[2], u[3]))
                picked.append(u)
        picked = picked[:args.cuts]
    else:
        rng = np.random.default_rng(1)
        picked = [usable[i] for i in sorted(rng.choice(len(usable), min(args.cuts, len(usable)), replace=False))]
        picked += [u for u in usable if u[0] in include and u not in picked]
    emit({"event": "cuts", "usable": len(usable), "picked": [p[0] for p in picked]})

    for constraint_id, camera_index, unit, tc in picked:
        db.execute("UPDATE constraints SET active = 0 WHERE id = ?", (constraint_id,))
        try:
            constraints_off, units_off = prepared()
            before_run, seconds = full(constraints_off, units_off)
            before = before_run.labels.label
        finally:
            db.execute("UPDATE constraints SET active = 1 WHERE id = ?", (constraint_id,))
        changed, of, flat = differing(before, after)
        t_all = np.concatenate([cam.t[np.flatnonzero((b >= 0) & (a >= 0))] for cam, b, a in zip(units.cameras, before, after)])
        spread = np.abs(t_all[flat] - tc) if changed else np.zeros(0)
        record = {"event": "cut", "constraint": constraint_id, "camera": units.cameras[camera_index].camera, "cut_t": tc,
                  "full_seconds": seconds,
                  "answer_changes": {"detections": changed, "of": of,
                                     "within_15s": int((spread <= 150).sum()), "within_60s": int((spread <= 600).sum()),
                                     "farthest_s": round(float(spread.max()) / 10, 1) if changed else 0.0},
                  "windows": []}
        camera = units.cameras[camera_index]
        for half in halves:
            lo, hi = max(0, tc - half), min(units.T - 1, tc + half)
            tracklet_rows = np.flatnonzero((camera.raw_tracklet == unit) & (camera.t >= lo) & (camera.t <= hi))
            selected = spike.select_people(units, before, before_run.frames, camera, tracklet_rows, lo, hi,
                                           everyone=args.everyone)
            sub = spike.restricted(units, selected)
            started = time.perf_counter()
            window = associate_and_refine(sub, RECIPE, constraints_all, step=step,
                                          samples=pair_samples(sub, RECIPE, step=step), log=quiet).labels.label
            local_seconds = round(time.perf_counter() - started, 2)
            # edge check: BEFORE's pieces in the window's first and last EDGE frames vs the window's pieces there
            edge_before, edge_window = [], []
            for cam, rows in zip(units.cameras, selected):
                old = before[cam.index][rows]
                at_edge = (cam.t[rows] < lo + EDGE) | (cam.t[rows] > hi - EDGE)
                keep = at_edge & (old >= 0) & (window[cam.index][rows] >= 0)
                edge_before.append(old[keep]), edge_window.append(window[cam.index][rows][keep])
            eb, ew = np.concatenate(edge_before), np.concatenate(edge_window)
            to_window = {int(b): set(ew[eb == b].tolist()) for b in np.unique(eb)}
            to_before = {int(w): set(eb[ew == w].tolist()) for w in np.unique(ew)}
            contained = all(len(v) == 1 for v in to_window.values()) and all(len(v) == 1 for v in to_before.values())
            # LOCAL: BEFORE, with the window's pieces under BEFORE's names where an edge names them, else new names
            local = [lab.copy() for lab in before]
            fresh = max(int(lab.max()) for lab in before) + 1
            name = {w: next(iter(v)) for w, v in to_before.items() if len(v) == 1}
            for cam, rows in zip(units.cameras, selected):
                new = window[cam.index][rows]
                local[cam.index][rows] = np.array([name.get(int(w), fresh + int(w)) if w >= 0 else -1 for w in new])
            wrong, of_local, flat_wrong = differing(local, after)
            where = {"in_window": 0, "window_edge": 0, "outside_window": 0}
            if wrong:
                both = [np.flatnonzero((lab >= 0) & (a >= 0)) for lab, a in zip(local, after)]
                t_both = np.concatenate([cam.t[r] for cam, r in zip(units.cameras, both)])[flat_wrong]
                where["outside_window"] = int(((t_both < lo) | (t_both > hi)).sum())
                edge = ((t_both >= lo) & (t_both < lo + EDGE)) | ((t_both <= hi) & (t_both > hi - EDGE))
                where["window_edge"] = int(edge.sum())
                where["in_window"] = int(wrong - where["outside_window"] - where["window_edge"])
            record["windows"].append({"half_s": half / 10, "people": len(np.unique(np.concatenate(
                [before[c.index][r] for c, r in zip(units.cameras, selected)]))), "seconds": local_seconds,
                "contained": contained, "local_vs_full_differing": wrong, "where": where,
                "edge_pieces_split": {int(b): sorted(v) for b, v in to_window.items() if len(v) > 1},
                "edge_pieces_merged": {int(w): sorted(v) for w, v in to_before.items() if len(v) > 1}})
        emit(record)


if __name__ == "__main__":
    main()

"""Autofit's tracks on golden with and without appearance vectors, measured the way the engine uses them.

    python experiments/reid_tracking/autofit_eval.py run [NAME ...]   # variants not run yet (Autofit's interpreter, CPU)
    python experiments/reid_tracking/autofit_eval.py table

The replay is ``autofit_worker.py`` - the engine's Python worker with the vectors of ``embed.py`` handed to Autofit as
``PersonDetections.features`` (Autofit's own configuration has ``with_reid`` on; the engine's worker forces it off).
Autofit's tracker (``centroid_bot_sort.get_dists``) then uses cost = min(distance cost, cosine distance / 0.5) for a
track and a detection that are at most ``proximity_thresh`` apart (its configuration: 6.0 with ``match_thresh`` 25).
One forward pass of the Python tracker, no hints: the engine's stage runs the NATIVE tracker forward and backward,
and the native tracker has no re-id (``autofit_native.tracker_config`` refuses ``with_reid``).

A variant named ``...@first`` tracks sync t < 2400 only (the stretch every camera has vectors for); the others the
whole recording. Scopes of the scores: "first" (t < 2400), "second" (t >= 3054, the half the fine-tuned model has
not seen), "all".

Scored as in ``experiments/autofit`` (the engine uses the raw tracker ids, not the global merger's):
  A  the raw ids as a labelling of the kept detections against the reference;
  B  the engine's link rule - two simultaneous pieces of different cameras with the same single Autofit id on five
     or more common instants (share >= 0.95, conflicting <= 0.1) - on the pieces of golden's adopted solution;
  C  the cuts: the engine cuts a tracklet wherever the Autofit id changes; the pieces that result, and how many mix
     people.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import common

OUT = common.SCRATCH / "autofit"
AUTOFIT = Path("C:/Users/iantw/git/Autofit")
ROUND = "r008"
SCOPES = ("first", "second", "all")


def variants() -> dict[str, dict]:
    found = {"none": {"features": None, "proximity": None, "t_end": None}}
    for t_end, suffix in ((common.FIRST_END, "@first"), (None, "")):
        for features in ("general_blank", "g0_blank"):
            for proximity in (6.0, 25.0):
                found[f"{features}_prox{proximity:g}{suffix}"] = {"features": features, "proximity": proximity, "t_end": t_end}
    return found


def run(only: list[str]) -> None:
    ws, scene = common.open_golden()
    interpreter = ws.site.interpreter("autofit")
    order = ",".join(camera.camera for camera in scene.cameras)
    for name, spec in variants().items():
        target = OUT / name.replace("@", "__")
        if (only and name not in only) or (target / "labels.npz").is_file():
            continue
        command = [str(interpreter), str(Path(__file__).with_name("autofit_worker.py")), "--workspace", str(ws.root),
                   "--calibration", str(ws.path("calibration", "calibration.json")), "--variant", "kept", "--no-merger",
                   "--out", str(target)]
        if spec["t_end"] is not None:
            command += ["--t-end", str(spec["t_end"])]
        if spec["features"]:
            command += ["--embeddings", str(common.SCRATCH / "emb" / f"{spec['features']}.npy"), "--picked",
                        str(common.SCRATCH / "emb" / "picked.npy"), "--camera-order", order, "--proximity", str(spec["proximity"])]
        target.mkdir(parents=True, exist_ok=True)
        started = time.time()
        with open(target / "worker.log", "w", encoding="utf-8") as log:
            code = subprocess.run(command, cwd=str(AUTOFIT), stdout=log, stderr=subprocess.STDOUT,
                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8"}).returncode
        print(f"{name}: exit {code} in {time.time() - started:.0f} s", flush=True)


def evaluate_module():
    spec = importlib.util.spec_from_file_location("autofit_evaluate", common.REPO / "experiments" / "autofit" / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def window(camera, scope: str) -> np.ndarray:
    if scope == "first":
        return (camera.t >= 0) & (camera.t < common.FIRST_END)
    if scope == "second":
        return camera.t >= common.HALF
    return np.ones(len(camera.t), bool)


def score_all() -> list[dict]:
    from data_engine.evaluation import Reference, cross_camera_pairs, load_reference, score

    ev = evaluate_module()
    ws, scene = common.open_golden()
    reference = load_reference(scene, common.LABELS, common.GOLDEN.split("@")[0])
    scoped = {scope: Reference([np.where(window(camera, scope), reference.person[camera.index], -1) for camera in scene.cameras],
                               reference.labelled_frames, reference.observations, reference.matched, reference.people)
              for scope in SCOPES}
    with np.load(ws.path("rounds", ROUND, "solution.npz")) as solution:
        atom = [solution[f"atom_{camera.camera}"] for camera in scene.cameras]
    atoms = ev.Units(scene, reference, atom, min_rows=1, min_share=1.0)
    usable = np.array(sorted(a for a, who in atoms.truth.items() if who is not None))
    rows = []
    for name, spec in variants().items():
        target = OUT / name.replace("@", "__")
        if not (target / "labels.npz").is_file():
            continue
        meta = json.loads((target / "meta.json").read_text(encoding="utf-8"))
        with np.load(target / "labels.npz") as labels:
            raw = [np.where(camera.kept, labels[f"raw_{camera.camera}"], -1) for camera in scene.cameras]
        row = {"variant": name, **spec, "tracker_ids": meta["tracker_ids"], "assigned": meta["assigned_detections"],
               "seconds_tracking": meta["tracking_wall_s"], "frames": meta["frames"],
               "with_reid": meta["tracker_config"].get("with_reid"), "detections_with_a_vector": meta.get("detections_with_a_vector")}
        scopes = SCOPES if spec["t_end"] is None else ("first",)
        # B: the engine's link rule on simultaneous pieces of different cameras (pieces whose labelled rows agree);
        # split at the end of the first window, and at the half
        links = {}
        for scope, split, half in (("first", common.FIRST_END, 0), ("second", common.HALF, 1)):
            pairs = ev.pair_evidence(scene, atom, raw, raw, usable, split)
            truth = np.full(int(max(usable.max(), pairs["b"].max())) + 2, -1, np.int64)
            for a in usable:
                truth[a] = atoms.truth[int(a)]
            same = truth[pairs["a"]] == truth[pairs["b"]]
            fired = ev.rule_mask(pairs, "raw", 0.95, 5, 0.1)
            inside = pairs["half"] == half
            links[scope] = {"pairs": int(inside.sum()), "truly_same": int((same & inside).sum()),
                            "linked_correct": int((fired & same & inside).sum()), "linked_wrong": int((fired & ~same & inside).sum())}
        for scope in scopes:
            ref = scoped[scope]
            labelling = [np.where(window(camera, scope), raw[camera.index], -1) for camera in scene.cameras]
            s, p = score(scene, ref, labelling), cross_camera_pairs(scene, ref, labelling)
            entry = {"coverage": s["coverage"], "labels": s["labels"], "mixed_labels": s["mixed_labels"],
                     "impure": s["impure_observations"], "pair_precision": p["precision"], "pair_recall": p["recall"],
                     "wrong_pairs": p["wrong_pairs"],
                     "fragments_per_person": round(float(np.mean([v["fragments"] for v in s["per_person"].values()])), 2)}
            if scope in links:
                entry["links"] = links[scope]
            # C: tracklets cut wherever the Autofit id changes
            pieces = mixed = impure = cuts = 0
            for camera in scene.cameras:
                use = (camera.raw_tracklet >= 0) & (raw[camera.index] >= 0) & window(camera, scope)
                key = camera.raw_tracklet[use].astype(np.int64) * 100_000 + raw[camera.index][use]
                person = reference.person[camera.index][use]
                pieces += len(np.unique(key))
                cuts += len(np.unique(key)) - len(np.unique(camera.raw_tracklet[use]))
                order = np.argsort(key, kind="stable")
                key, person = key[order], person[order]
                for block in np.split(person, np.flatnonzero(np.diff(key)) + 1):
                    block = block[block >= 0]
                    if len(block):
                        counts = np.sort(np.unique(block, return_counts=True)[1])[:-1]
                        impure += int(counts.sum())
                        mixed += int((counts >= 3).any())
            entry["cuts"] = {"pieces": int(pieces), "cuts_added": int(cuts), "mixed_pieces": int(mixed), "impure": int(impure)}
            row[scope] = entry
        rows.append(row)
    (OUT / "scores.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows


def table() -> None:
    rows = score_all()
    header = ("variant", "ids (whole run)", "coverage", "impure", "mixed ids", "pair precision", "pair recall", "fragments/person",
              "links right / wrong", "pieces after cuts", "mixed pieces", "impure in pieces", "s/frame")
    for scope in SCOPES:
        shown = [r for r in rows if scope in r]
        if not shown:
            continue
        print(f"\nscope: {scope}")
        print("| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))
        for r in shown:
            a = r[scope]
            links = a.get("links")
            print(f"| {r['variant']} | {r['tracker_ids']} | {a['coverage']} | {a['impure']} | {a['mixed_labels']} | {a['pair_precision']} | "
                  f"{a['pair_recall']} | {a['fragments_per_person']} | "
                  f"{(str(links['linked_correct']) + ' / ' + str(links['linked_wrong'])) if links else '-'} | {a['cuts']['pieces']} | "
                  f"{a['cuts']['mixed_pieces']} | {a['cuts']['impure']} | {r['seconds_tracking'] / max(1, r['frames']):.3f} |")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "table"
    if command == "run":
        run(sys.argv[2:])
    else:
        table()

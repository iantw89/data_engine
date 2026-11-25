"""What the replayed Autofit evidence does to the SOLVE (not just to Autofit's own tracks).

    python experiments/autofit/replay_solve.py golden <name> <forward labels.npz> [<backward labels.npz>]
    python experiments/autofit/replay_solve.py felix  <name> <forward labels.npz> [<backward labels.npz>]

golden: no reviewer answers; the solve is scored against the golden reference.
felix:  the solve gets the reviewer's answers of half A only (task id even) and is judged on half B: pairs
        called different that end in different identities, pairs called the same (at one moment) that end in
        one identity. Re-identification answers and repeats of half-A answers are not judged.

Everything runs in memory on a copy of the engine database; nothing is written to a workspace. One line of
JSON per run is appended to <scratch>/replay_solve.jsonl.
"""
from __future__ import annotations

import collections
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data_engine.config import RECIPE  # noqa: E402
from data_engine.db import Database  # noqa: E402
from data_engine.engine import Context  # noqa: E402
from data_engine.evaluation import load_reference, score  # noqa: E402
from data_engine.solve.pipeline import associate_and_refine, coverage_metrics, identify, unit_scene  # noqa: E402
from data_engine.solve.scene import load_scene  # noqa: E402
from data_engine.stages import solve as stage  # noqa: E402
from data_engine.store import parse_det_key  # noqa: E402
from data_engine.workspace import Workspace  # noqa: E402

SCRATCH = Path(r"C:\data_engine_data\_scratch\autofit_replay")
WORKSPACES = {"golden": "golden_20250505071549_20250505080000@first600s", "felix": "felix_20251223173052_20251223183103"}
STORE = Path(r"C:\Users\iantw\git\data_management\data\labels")

which, name, forward = sys.argv[1], sys.argv[2], Path(sys.argv[3])
backward = Path(sys.argv[4]) if len(sys.argv) > 4 else None
ws = Workspace(WORKSPACES[which])
copy = SCRATCH / f"_db_{which}_{name}.sqlite3"
copy.unlink(missing_ok=True)
source = sqlite3.connect(f"file:{ws.path('engine.sqlite3')}?mode=ro", uri=True)
target = sqlite3.connect(str(copy))
source.backup(target)
held_out = []
if which == "felix":
    seen = set()
    for kind, a, b in target.execute("select kind, a, b from constraints where active=1 and source='human' and task_id % 2 = 0"):
        seen.add((kind, a, b))
    for kind, a, b, detail in target.execute("select kind, a, b, detail from constraints where active=1 and source='human' "
                                             "and task_id % 2 = 1 and kind in ('same', 'different', 'split')"):
        if json.loads(detail).get("task_type") != "reidentify" and b and (kind, a, b) not in seen:
            held_out.append((kind, json.loads(a), json.loads(b)))
    target.execute("update constraints set active=0 where source='human' and task_id % 2 = 1")
    target.commit()
target.close(), source.close()
ws.__dict__["db"] = Database(copy)
context = Context(ws, 0, "solve")
started = time.time()
scene = load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"])
constraints, info = stage.load_constraints(context, scene)
constraints.external = stage.autofit_evidence(scene, forward, backward)
step = 2 if scene.T > 40000 else 1
stage.apply_image_answers(scene, constraints)
units, stats = unit_scene(scene, RECIPE, constraints)
associated = associate_and_refine(units, RECIPE, constraints, step=step, log=lambda *_: None, unit_stats=stats)
solved = identify(units, associated, RECIPE, constraints, log=lambda *_: None)
unknowns = stage.extract_unknowns(solved, info["resolved_keys"], same=constraints.same)
unknowns.update(stage.human_unknowns(solved, constraints))
coverage = coverage_metrics(solved)
result = {"workspace": which, "run": name, "passes": 2 if backward else 1, "seconds": round(time.time() - started),
          "evidence_ids": int(sum(len(np.unique(e[e >= 0])) for e in constraints.external)),
          "tracklet_cuts": (stats or {}).get("tracklet_cuts"),
          "identities": coverage["identities"], "components_with_3d": coverage["components_with_3d"],
          "share_detections_in_3d_tracks": coverage["share_detections_in_3d_tracks"],
          "share_person_frames_with_3d": coverage["share_person_frames_with_3d"],
          "identity_links": coverage["identity_links"],
          "open": {kind: len(items) for kind, items in unknowns.items() if items}}
identity = [np.where(solved.labels.label[c.index] >= 0, solved.linked_track_of_label[np.clip(solved.labels.label[c.index], 0, None)], -1)
            for c in scene.cameras]
if which == "golden":
    reference = load_reference(scene, STORE, WORKSPACES[which].split("@")[0])
    for label, rows in (("components", solved.labels.label), ("identities", identity)):
        s = score(scene, reference, [np.asarray(x) for x in rows])
        result[f"reference_{label}"] = {key: s[key] for key in ("coverage", "impure_observations", "mixed_labels", "labels", "extra_fragments")}
else:
    by_name = {camera.camera: camera for camera in scene.cameras}

    def ids(keys):
        out = set()
        for key in keys:
            try:
                camera, frame, det = parse_det_key(key)
                out.add(int(identity[by_name[camera].index][by_name[camera].detections.row(frame, det)]))
            except (KeyError, ValueError):
                pass
        return out - {-1}

    judged = collections.Counter()
    for kind, a, b in held_out:
        ia, ib = ids(a), ids(b)
        group = "same" if kind == "same" else "different"
        if not ia or not ib:
            judged[f"{group}: a side in no track"] += 1
        elif ia & ib:
            judged[f"{group}: one identity"] += 1
        else:
            judged[f"{group}: separate"] += 1
    result["held_out"] = dict(judged)
    d = judged["different: separate"] + judged["different: one identity"]
    s_ = judged["same: one identity"] + judged["same: separate"]
    result["held_out_different_apart"] = f"{judged['different: separate']}/{d}"
    result["held_out_same_joined"] = f"{judged['same: one identity']}/{s_}"
ws.db.connection.close()
copy.unlink(missing_ok=True)
with open(SCRATCH / "replay_solve.jsonl", "a", encoding="utf-8") as handle:
    handle.write(json.dumps(result) + "\n")
print(json.dumps(result, indent=1))

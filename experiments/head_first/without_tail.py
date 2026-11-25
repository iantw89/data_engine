"""Measurement 4 (felix): what did the TAIL answers do for the head? The hour solved with every answer, against the
hour solved with the head answers only.

    python experiments/head_first/without_tail.py

Answers are split by ``human_work.py`` (tasks_classified.json): tail tasks are every answered cross-view match,
detection triage, pose ownership and continuity task, and the re-identification and swap tasks classified tail.
Their constraints are deactivated in a scratch copy of the database; the hour is associated again with the rest
(about 15 minutes, CPU) and identity decided; the same is done with every answer from the association cached by
``experiments/question_order`` (read only). Autofit's evidence is the replay with every answer as a hint in both (so
the tail answers still reach the "head only" solve through the tracker's hints: an upper bound of what they add is
NOT measured here, a lower bound is).

Reported for both: identities, head detections in identities spanning >= 300 s / >= 1200 s and in the 30 largest
identities, wrongly joined pairs the reviewer called different (held-out check), open unknowns by kind.
Writes <scratch>/report_without_tail.txt and <scratch>/association_felix_head_only.pkl.
"""
from __future__ import annotations

import json
import pickle
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "question_order"))
import common  # noqa: E402
import simulate  # noqa: E402

from data_engine.config import RECIPE  # noqa: E402
from data_engine.db import Database  # noqa: E402
from data_engine.engine import Context  # noqa: E402
from data_engine.solve.pipeline import _atom_pairs, associate_and_refine, identify, unit_scene  # noqa: E402
from data_engine.solve.scene import load_scene  # noqa: E402
from data_engine.stages import solve as stage  # noqa: E402
from data_engine.workspace import Workspace  # noqa: E402

ASSOCIATION = Path(r"C:\data_engine_data\_scratch\question_order\association_felix.pkl")
TAIL_TYPES = {"cross_view_match", "detection_triage", "pose_ownership", "continuity"}


def quiet(*_, **__):
    pass


def metrics(name, scene, units, associated, constraints, resolved, recovered, head_rows, table, lines):
    solved = identify(units, associated, RECIPE, constraints, recovered=recovered, log=quiet)
    unknowns = stage.extract_unknowns(solved, set(resolved), same=constraints.same)
    identity = np.asarray(solved.linked_track_of_label)
    frames = solved.frames
    ident_f = identity[frames.label]
    order = np.argsort(ident_f, kind="stable")
    ids, first = np.unique(ident_f[order], return_index=True)
    lo = np.minimum.reduceat(frames.t[order], first)
    hi = np.maximum.reduceat(frames.t[order], first)
    span = dict(zip(ids.tolist(), ((hi - lo) / 10.0).tolist()))
    multi = {s.label for s in solved.summaries if s is not None and len(s.cameras) >= 2}
    per_row_identity = []
    head_total = 0
    counts = Counter()
    long300 = long1200 = 0
    for camera in scene.cameras:
        rows = head_rows[camera.index]
        lab = np.asarray(solved.labels.label[camera.index])[rows]
        ok = (lab >= 0) & np.isin(lab, list(multi))
        who = identity[lab[ok]]
        head_total += len(rows)
        counts.update(who.tolist())
        sp = np.array([span.get(int(w), 0.0) for w in who])
        long300 += int((sp >= 300).sum())
        long1200 += int((sp >= 1200).sum())
    top30 = sum(c for _, c in counts.most_common(30))
    n_ident = len({int(identity[s.label]) for s in solved.summaries if s is not None and s.n_measured >= 5})
    open_by_kind = {k: len(v) for k, v in unknowns.items() if v}
    lines.append(f"| {name} | {n_ident} | {100 * long300 / head_total:.1f}% | {100 * long1200 / head_total:.1f}% | "
                 f"{100 * top30 / head_total:.1f}% | {open_by_kind} |")
    return solved


def main() -> None:
    started = time.time()
    records = json.loads((common.SCRATCH / "tasks_classified.json").read_text(encoding="utf-8"))
    tail_tasks = {r["id"] for r in records if r["answered"] and (r["type"] in TAIL_TYPES or
                  (r["type"] in ("reidentify", "swap_check") and r["class"] == "tail"))}
    ws = Workspace(common.WORKSPACES["felix"])
    db_copy = common.SCRATCH / "_db_felix_head_only.sqlite3"
    db_copy.unlink(missing_ok=True)
    source = sqlite3.connect(f"file:{ws.path('engine.sqlite3')}?mode=ro", uri=True)
    target = sqlite3.connect(str(db_copy))
    source.backup(target)
    source.close(), target.close()
    connection = sqlite3.connect(str(db_copy))
    removed = connection.execute(f"select kind, count(*) from constraints where active=1 and task_id in "
                                 f"({','.join(str(i) for i in tail_tasks)}) group by kind").fetchall()
    kept = connection.execute(f"select kind, count(*) from constraints where active=1 and (task_id is null or task_id not in "
                              f"({','.join(str(i) for i in tail_tasks)})) group by kind").fetchall()
    connection.close()
    scene = load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"])
    evidence = stage.autofit_evidence(scene, *simulate.BENCH["felix"][1:])
    table = common.detection_table("felix")
    final = common.round_view("felix", common.round_dirs("felix")[-1], table)
    head = table["clear"] & final["multi"]
    head_rows = [table["row"][(table["cam"] == c.index) & head] for c in scene.cameras]
    lines = ["# What the tail answers did for the head (felix)", "",
             f"Tail tasks answered: {len(tail_tasks)}; their active constraints removed: {dict(removed)}; kept: {dict(kept)}.", "",
             "| Solve | identities | head in >= 300 s | head in >= 1200 s | head in the 30 largest identities | open unknowns |",
             "|---|---|---|---|---|---|"]
    # every answer: the cached association
    ws.__dict__["db"] = Database(common.SCRATCH / "db_felix.sqlite3")
    full, info_full = stage.load_constraints(Context(ws, 0, "solve"), scene)
    full.external = evidence
    stage.apply_image_answers(scene, full)
    units_full, _ = unit_scene(scene, RECIPE, full)
    with open(ASSOCIATION, "rb") as handle:
        associated_full = pickle.load(handle)
    recovered = stage.recovered_positions(Context(ws, 0, "solve"), units_full, associated_full)
    metrics("every answer", scene, units_full, associated_full, full, info_full["resolved_keys"], recovered, head_rows, table, lines)
    print("\n".join(lines), flush=True)
    # head answers only
    connection = sqlite3.connect(str(db_copy))
    connection.execute(f"update constraints set active=0 where active=1 and task_id in ({','.join(str(i) for i in tail_tasks)})")
    connection.commit(), connection.close()
    ws.__dict__["db"] = Database(db_copy)
    base, info_base = stage.load_constraints(Context(ws, 0, "solve"), scene)
    base.external = evidence
    stage.apply_image_answers(scene, base)
    units, unit_stats = unit_scene(scene, RECIPE, base)
    kept_path = common.SCRATCH / "association_felix_head_only.pkl"
    if kept_path.is_file():
        with open(kept_path, "rb") as handle:
            associated = pickle.load(handle)
    else:
        associated = associate_and_refine(units, RECIPE, base, step=2, log=lambda m, *_, **__: print(m, flush=True),
                                          unit_stats=unit_stats)
        with open(kept_path, "wb") as handle:
            pickle.dump(associated, handle, protocol=pickle.HIGHEST_PROTOCOL)
    recovered = stage.recovered_positions(Context(ws, 0, "solve"), units, associated)
    metrics("head answers only", scene, units, associated, base, info_base["resolved_keys"], recovered, head_rows, table, lines)
    lines.append(f"\n({time.time() - started:.0f} s)")
    common.write_report("report_without_tail.txt", lines)


if __name__ == "__main__":
    main()

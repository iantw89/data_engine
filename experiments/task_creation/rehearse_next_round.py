"""Rehearsal on a COPY of the felix workspace: what would the tasks stage do in the next round, with the code as
it is now? Also builds the copy a private web server can show (real images, nothing real is written).

    python experiments/task_creation/rehearse_next_round.py            (builds the copy if missing, then rehearses)
    $env:DATA_ENGINE_CONFIG = "C:\\data_engine_data\\_scratch\\task_creation\\site.json"
    python -c "from data_engine.web.app import serve; serve('127.0.0.1', 8614)"

The copy (``<scratch>/site/<dataset>``): the engine database through a read-only connection, ``dataset.json``,
the frame index, tracklets, alignment, calibration and the detection shards, copied file by file. The real
workspace is only read. The copy's database is fresh on every run of this script.

The rehearsal does what the next round would do after its solve, without solving (a solve takes an hour):
1. the open unknowns get what the solve stage now measures (``solve/head.py`` on the round-19 solution): head
   detections at stake, class, how much of a single-camera piece is cut by the border; the head block is stored
   as the solve's metrics;
2. the triage rule reads the reviewers' answers (``triage_rule.review``); answers that wait for the next round
   count as answers, and stay "answered" (they are not applied: that needs the solve);
3. the tasks stage runs (``stages/tasks.py: run``): closes what the rule may close, decides the phase, refreshes
   the open tasks and creates new ones.
Unknowns whose task is answered and waiting stay as they are (the next solve would close most of them), so the
counts are those of today's open set, not of the set after the next solve.

Writes <scratch>/report_rehearsal.txt.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

SITE = common.SCRATCH / "site"
CONFIG = common.SCRATCH / "site.json"
os.environ["DATA_ENGINE_CONFIG"] = str(CONFIG)  # before the engine reads its site: every Workspace below is the copy

from data_engine.config import RECIPE, load_site  # noqa: E402
from data_engine.engine import Context  # noqa: E402
from data_engine.solve import head as head_module  # noqa: E402
from data_engine.solve.scene import load_scene  # noqa: E402
from data_engine.stages import tasks as tasks_stage  # noqa: E402
from data_engine.tasks import triage_rule  # noqa: E402
from data_engine.workspace import Workspace  # noqa: E402

REAL = Path(r"C:\data_engine_data") / common.FELIX


def build_copy() -> Path:
    target = SITE / common.FELIX
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps({"data_root": str(SITE)}), encoding="utf-8")
    target.mkdir(parents=True, exist_ok=True)
    for name in ("dataset.json",):
        shutil.copy2(REAL / name, target / name)
    for name in ("frame_index", "tracklets", "alignment", "calibration", "detections"):
        if not (target / name).is_dir():
            shutil.copytree(REAL / name, target / name)
    for name in ("engine.sqlite3", "engine.sqlite3-wal", "engine.sqlite3-shm"):
        (target / name).unlink(missing_ok=True)
    source = sqlite3.connect(f"file:{REAL / 'engine.sqlite3'}?mode=ro", uri=True)
    copy = sqlite3.connect(str(target / "engine.sqlite3"))
    source.backup(copy)
    copy.close(), source.close()
    return target


def main() -> None:
    target = build_copy()
    assert load_site().data_root == SITE, "the engine must look at the copy"
    workspace = Workspace(common.FELIX)
    assert workspace.root == target and workspace.root != REAL
    db = workspace.db
    last = db.current_round()
    scene = load_scene(workspace, joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)
    round_dir = REAL / "rounds" / f"r{last:03d}"  # read only
    # 1. what the solve stage measures now, for the open unknowns of the last round
    view = head_module.View.from_round(scene, round_dir)
    unknowns: dict[str, list[dict]] = {}
    for unknown in db.unknowns(status="open"):
        unknowns.setdefault(unknown["kind"], []).append(unknown)
    with np.load(round_dir / "tracks3d.npz") as tracks:
        measured = (tracks["identity"], tracks["t"], tracks["root"])
    from data_engine.stages.solve import load_constraints

    constraints, _ = load_constraints(Context(workspace, last, "solve"), scene)
    head = head_module.measure(view, unknowns, measured, constraints.different, RECIPE)
    for items in unknowns.values():
        for unknown in items:
            db.execute("UPDATE unknowns SET detail = ? WHERE id = ?", (json.dumps(unknown["detail"]), unknown["id"]))
    solve = db.latest_stage_run("solve", "done")
    db.execute("UPDATE stage_runs SET metrics = ? WHERE id = ?", (json.dumps({**solve["metrics"], "head": head}), solve["id"]))
    # 2. and 3.: the rule reads the answers, the tasks stage runs - as round last + 1
    round_number = db.open_round("manual")
    before = Counter(task["type"] for task in db.tasks(status="open"))
    rule = triage_rule.review(workspace, round_number)
    result = tasks_stage.run(Context(workspace, round_number, "tasks"))
    db.finish_stage(db.start_stage("tasks", round_number, None), "done", metrics=result.metrics, message=result.message)
    db.close_round(round_number, {"stages_run": ["tasks"], "answers_applied": 0, "rehearsal": True})
    open_tasks = db.tasks(status="open")
    new = [task for task in open_tasks if task["round"] == round_number]
    preselected = [task for task in open_tasks if task["payload"].get("preselect")]
    audits = [task for task in open_tasks if (task["payload"].get("unknown") or {}).get("audit")]
    phase = tasks_stage.phase_status(db)
    people = head["people"]
    lines = ["# Rehearsal of the next felix round's tasks stage (on a copy; no solve)", "",
             f"Head: {head['head']:,} head detections; coverage {head['settled_share']:.1%} settled, {head['open_head_share']:.1%} in "
             f"identities with an open head question, {head['open_other_share']:.1%} other; {head['open_head_unknowns']} head questions "
             f"open; people {people['lower']} to {people['upper']}.",
             f"Triage rule: {rule['state']} - {rule['agreeing_in_a_row']} answers 'a person' in a row, exceptions {rule['exceptions'] or 'none'}; "
             f"closed {result.metrics['triage_rule']['closed']} unknowns, left to people: {result.metrics['triage_rule']['left_to_people']}.",
             f"Phase: {phase['phase']} - {phase['why']}.", f"Shown to the reviewer: {phase['text']}",
             f"Open tasks before: {dict(before)} ({sum(before.values())}); withdrawn {result.metrics['withdrawn']}, "
             f"refreshed {result.metrics['refreshed']}.",
             f"New tasks: {result.metrics['created']} ({len(new)}); by class {result.metrics['created_by_class']}; head detections at "
             f"stake {result.metrics['head_detections_at_stake']:,}.",
             f"Waiting (open in the ledger, not asked): {result.metrics['waiting_by_kind']}.",
             f"Open tasks with a pre-selected candidate: {len(preselected)} (ids {[task['id'] for task in preselected][:12]} ...); "
             f"open audit tasks: {len(audits)} (ids {[task['id'] for task in audits]}).",
             f"Stage message: {result.message}"]
    common.write_report("report_rehearsal.txt", lines)
    db.close()


if __name__ == "__main__":
    main()

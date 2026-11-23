"""Head first in task creation (stages/tasks.py): the head phase asks the questions about long, clear tracks
first and keeps a small share of the round for the rest; the tail phase is the budget per task type.

Which question is asked first changes no label.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from data_engine.config import RECIPE
from data_engine.db import Database
from data_engine.stages import tasks as stage_tasks

# --------------------------------------------------------------------------- phases
PHASES = RECIPE["task_phases"]


def test_the_head_phase_lasts_until_the_head_is_settled_asked_or_the_round_limit():
    low, high = {"settled_share": 0.3}, {"settled_share": 0.85}
    assert stage_tasks.decide_phase(low, 12, 0, PHASES)[0] == "head"
    assert stage_tasks.decide_phase(high, 12, 0, PHASES)[0] == "tail", "coverage reached the gate"
    assert stage_tasks.decide_phase(low, 0, 0, PHASES)[0] == "tail", "no head question is open or can be asked"
    phase, why = stage_tasks.decide_phase(low, 12, PHASES["max_head_rounds"], PHASES)
    assert phase == "tail" and "limit" in why, "liveness: people seen by one camera never reach the head"
    assert stage_tasks.decide_phase(None, 12, 0, PHASES)[0] == "tail", "a solve from before the measure: as before"
    assert stage_tasks.decide_phase(low, 12, 0, {**PHASES, "enabled": False})[0] == "tail"


def candidate(kind, task_type, cls, n_head=0, severity=1.0, **extra):
    return {"subject": f"{kind}:{n_head}:{severity}:{len(extra)}", "kind": kind, "task_type": task_type, "class": cls,
            "n_head": n_head, "severity": severity, "audit": False, "reopened": None, **extra}


def test_the_head_phase_fills_the_round_with_head_questions_by_stake_and_a_small_share_of_the_rest():
    heads = [candidate("identity_link", "reidentify", "head", n_head=100 + k) for k in range(200)]
    tails = ([candidate("association", "cross_view_match", "tail", severity=50 - k) for k in range(50)]
             + [candidate("unassigned", "detection_triage", "tail", severity=40 - k) for k in range(40)]
             + [candidate("pose_ownership", "pose_ownership", "tail") for _ in range(3)])
    policy = [candidate("calibration", "calibration_review", "policy") for _ in range(2)]
    chosen, held = stage_tasks.choose(tails + heads + policy, "head", {"by_type": {}, "head": 0, "other": 0}, PHASES)
    head_part = [item for item in chosen if item["class"] == "head"]
    assert len(head_part) == 135 and [item["n_head"] for item in head_part[:3]] == [299, 298, 297], "largest stake first"
    rest = [item for item in chosen if item["class"] == "tail"]
    assert len(rest) == 15 and {item["task_type"] for item in rest[:3]} == {"cross_view_match", "detection_triage", "pose_ownership"}
    assert [item["task_type"] for item in rest].count("pose_ownership") == 3, "one of each type in turn: nothing starves"
    assert len([item for item in chosen if item["class"] == "policy"]) == 2, "operator decisions are asked in every phase"
    assert len(held) == 65 + 78 and len(chosen) + len(held) == 295, "the others wait; none is dropped"


def test_contradicting_answers_are_asked_although_the_round_is_full_of_head_questions():
    conflicts = [candidate("answer_conflict", "answer_conflict", "head", n_head=k) for k in range(25)]
    heads = [candidate("identity_link", "reidentify", "head", n_head=100 + k) for k in range(10)]
    full = {"by_type": {"reidentify": 135}, "head": 135, "other": 15}
    chosen, held = stage_tasks.choose(conflicts + heads, "head", full, PHASES)
    budget = stage_tasks.ROUND_BUDGET["answer_conflict"]
    assert [item["task_type"] for item in chosen] == ["answer_conflict"] * budget, "their own budget, in every phase"
    assert len(held) == 25 - budget + 10
    chosen, _ = stage_tasks.choose(conflicts, "tail", {"by_type": {"answer_conflict": budget - 2}}, PHASES)
    assert len(chosen) == 2, "open ones count against it"


def test_tasks_already_open_count_against_the_round():
    heads = [candidate("identity_link", "reidentify", "head", n_head=100 + k) for k in range(200)]
    tails = [candidate("association", "cross_view_match", "tail") for _ in range(50)]
    chosen, _ = stage_tasks.choose(heads + tails, "head", {"by_type": {"reidentify": 130, "cross_view_match": 16}, "head": 130, "other": 16}, PHASES)
    assert len(chosen) == 5 and all(item["class"] == "head" for item in chosen), "5 head places left, the tail share is used up"


def test_audits_and_reopened_questions_come_first_in_the_tail_share():
    tails = [candidate("association", "cross_view_match", "tail", severity=9.0) for _ in range(30)]
    audits = [candidate("unassigned", "detection_triage", "tail", audit=True, x=k) for k in range(4)]
    reopened = [candidate("unassigned", "detection_triage", "tail", reopened=rank) for rank in (2, 0, 1)]
    chosen, _ = stage_tasks.choose(tails + reopened + audits, "head", {"by_type": {}, "head": 0, "other": 0}, PHASES)
    assert [item["audit"] for item in chosen[:4]] == [True] * 4 and len(chosen) == 15, "audits take places of the tail share"
    assert [item["reopened"] for item in chosen[4:7]] == [0, 1, 2], "nearest in evidence first"
    legacy, _ = stage_tasks.choose(tails + reopened, "tail", {"by_type": {}, "head": 0, "other": 0}, PHASES)
    assert [item["reopened"] for item in legacy[:3]] == [0, 1, 2]


def test_audits_of_the_triage_rule_are_always_asked():
    audits = [candidate("unassigned", "detection_triage", "tail", audit=True, x=k) for k in range(4)]
    tails = [candidate("association", "cross_view_match", "tail") for _ in range(30)]
    full = {"by_type": {"detection_triage": 25, "cross_view_match": 40}, "head": 135, "other": 15}
    for phase in ("head", "tail"):
        chosen, held = stage_tasks.choose(tails + audits, phase, full, PHASES)
        assert chosen == audits and len(held) == 30, "what the rule closed is vouched for only by their answers"


def test_the_tail_phase_is_the_budget_per_task_type():
    items = ([candidate("identity_link", "reidentify", "head", n_head=500) for _ in range(60)]
             + [candidate("unassigned", "detection_triage", "tail") for _ in range(60)])
    chosen, held = stage_tasks.choose(items, "tail", {"by_type": {"detection_triage": 5}, "head": 0, "other": 5}, PHASES)
    by_type = [item["task_type"] for item in chosen]
    assert by_type.count("reidentify") == stage_tasks.ROUND_BUDGET["reidentify"]
    assert by_type.count("detection_triage") == stage_tasks.ROUND_BUDGET["detection_triage"] - 5 and len(held) == 20 + 40


# --------------------------------------------------------------------------- the stage
class StubDetections:
    def lookup(self, key):
        return np.array([10.0, 20.0, 110.0, 220.0, 0.9]), None


@pytest.fixture()
def context(tmp_path):
    db = Database(tmp_path / "engine.sqlite3")
    yield SimpleNamespace(workspace=SimpleNamespace(detections=StubDetections(), dataset_id="unit"), round=1, db=db,
                          log=lambda *args, **kwargs: None)
    db.close()


def link(n, n_head, cls):
    return {"subject": f"identity_link:0/{n}/0", "severity": float(n), "detail": {
        "identity": n, "t": 300, "reference_keys": [f"0/{n}/0"], "feasible_candidates": 1, "why": "w",
        "candidates": [{"component": 4, "identity": 1, "gap_s": 3.0, "distance_m": 1.0, "keys": ["1/10/0"]}],
        "head": {"n_head": n_head, "n_stake": max(n_head, 10), "share": 1.0 if n_head else 0.0, "class": cls}}}


def piece(n):
    return {"subject": f"unassigned:0/{n}/0", "severity": 1000.0 + n, "detail": {
        "camera": "0", "detections": 40, "t": 100, "reference_keys": [f"0/{n}/0"], "why": "single camera",
        "head": {"n_head": 0, "n_stake": 40, "share": 0.0, "class": "tail"}}}


def solved(db, head):
    db.finish_stage(db.start_stage("solve", 1, "hash"), "done", metrics={"head": head})


def test_in_the_head_phase_the_stage_asks_head_questions_first_and_says_what_waits(context):
    db = context.db
    db.report_unknowns("solve", "identity_link", [link(n, 100 * n, "head") for n in range(1, 6)] + [link(9, 0, "tail")], 1)
    db.report_unknowns("solve", "unassigned", [piece(n) for n in range(40)], 1)
    solved(db, {"settled_share": 0.2})
    result = stage_tasks.run(context)
    assert result.metrics["phase"] == "head" and result.metrics["created_by_class"] == {"head": 5, "tail": 15}
    assert result.metrics["created"] == {"reidentify": 6, "detection_triage": 14}, "the tail share: the small link and 14 pieces"
    tasks = db.tasks(status="open")
    assert [task["subject"] for task in tasks[:5]] == [f"identity_link:0/{n}/0" for n in (5, 4, 3, 2, 1)], "largest stake first"
    assert tasks[0]["priority"] == stage_tasks.HEAD_PRIORITY + 500 and tasks[0]["payload"]["unknown"]["head"]["class"] == "head"
    record = stage_tasks.phase_status(db)
    assert record["phase"] == "head" and record["waiting"] == {"unassigned": 26} and record["settled_share"] == 0.2
    assert record["text"] == "Head phase: joining long tracks. 26 other questions wait (26 single-camera pieces)."
    assert len(db.unknowns(status="open", kind="unassigned")) == 40, "what waits stays open in the ledger"
    assert "head phase" in result.message


def test_when_the_head_is_settled_the_stage_asks_as_before(context):
    db = context.db
    db.report_unknowns("solve", "identity_link", [link(n, 100 * n, "head") for n in range(1, 6)], 1)
    db.report_unknowns("solve", "unassigned", [piece(n) for n in range(40)], 1)
    solved(db, {"settled_share": 0.9})
    result = stage_tasks.run(context)
    assert result.metrics["phase"] == "tail"
    assert result.metrics["created"] == {"detection_triage": stage_tasks.ROUND_BUDGET["detection_triage"], "reidentify": 5}
    assert all(task["priority"] < stage_tasks.HEAD_PRIORITY for task in db.tasks(status="open"))
    assert stage_tasks.phase_status(db)["text"].startswith("Tail phase")


def test_the_round_limit_counts_rounds_of_answers_in_the_head_phase(context):
    db = context.db
    db.report_unknowns("solve", "identity_link", [link(n, 100 * n, "head") for n in range(1, 4)], 1)
    solved(db, {"settled_share": 0.2})
    limit = PHASES["max_head_rounds"]
    db.set_meta(stage_tasks.PHASE_HISTORY_KEY, [{"round": -k, "phase": "head", "answers_applied": 5} for k in range(1, limit)]
                + [{"round": -50, "phase": "head", "answers_applied": 0}])  # a round nobody answered in does not count
    assert stage_tasks.run(context).metrics["phase"] == "head"
    db.set_meta(stage_tasks.PHASE_HISTORY_KEY, [{"round": -k, "phase": "head", "answers_applied": 5} for k in range(1, limit + 1)])
    result = stage_tasks.run(context)
    assert result.metrics["phase"] == "tail" and "limit" in result.metrics["phase_why"]


def test_a_solve_from_before_the_measure_is_asked_as_before(context):
    db = context.db
    bare = link(1, 0, "tail")
    del bare["detail"]["head"]
    db.report_unknowns("solve", "identity_link", [bare], 1)
    db.finish_stage(db.start_stage("solve", 1, "hash"), "done", metrics={})
    result = stage_tasks.run(context)
    assert result.metrics["phase"] == "tail" and result.metrics["created"] == {"reidentify": 1}
    assert "unknown" in db.tasks(status="open")[0]["payload"] and "head" not in db.tasks(status="open")[0]["payload"]["unknown"]

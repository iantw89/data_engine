"""Which questions are open (stages/tasks.py): a budget per task type, each type's questions in the ledger's order
(largest label volume first); what does not fit waits in the ledger. Which question is asked first changes no label.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from data_engine.db import Database
from data_engine.stages import tasks as stage_tasks


def candidate(kind, task_type, severity=1.0, **extra):
    return {"subject": f"{kind}:{severity}:{len(extra)}", "kind": kind, "task_type": task_type, "severity": severity,
            "audit": False, "reopened": None, **extra}


def test_each_task_type_has_its_budget_and_what_is_open_counts_against_it():
    items = ([candidate("identity_link", "reidentify") for _ in range(60)]
             + [candidate("unassigned", "detection_triage") for _ in range(60)])
    chosen, held = stage_tasks.choose(items, {"by_type": {"detection_triage": 5}})
    by_type = [item["task_type"] for item in chosen]
    assert by_type.count("reidentify") == stage_tasks.ROUND_BUDGET["reidentify"]
    assert by_type.count("detection_triage") == stage_tasks.ROUND_BUDGET["detection_triage"] - 5
    assert len(held) == 120 - len(chosen)


def test_questions_the_triage_rule_reopened_come_first_nearest_in_evidence_first():
    tails = [candidate("association", "cross_view_match", severity=9.0) for _ in range(30)]
    reopened = [candidate("unassigned", "detection_triage", reopened=rank) for rank in (2, 0, 1)]
    chosen, _ = stage_tasks.choose(tails + reopened, {"by_type": {}})
    assert [item["reopened"] for item in chosen[:3]] == [0, 1, 2]


def test_audits_of_the_triage_rule_are_always_asked():
    audits = [candidate("unassigned", "detection_triage", audit=True, x=k) for k in range(4)]
    tails = [candidate("association", "cross_view_match") for _ in range(30)]
    full = {"by_type": {"detection_triage": 25, "cross_view_match": 40}}
    chosen, held = stage_tasks.choose(tails + audits, full)
    assert chosen == audits and len(held) == 30, "what the rule closed is vouched for only by their answers"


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


def link(n):
    return {"subject": f"identity_link:0/{n}/0", "severity": float(n), "detail": {
        "identity": n, "t": 300, "reference_keys": [f"0/{n}/0"], "feasible_candidates": 1, "why": "w",
        "candidates": [{"component": 4, "identity": 1, "gap_s": 3.0, "distance_m": 1.0, "keys": ["1/10/0"]}]}}


def tracklet(n):
    return {"subject": f"unassigned:0/{n}/0", "severity": 1000.0 + n, "detail": {
        "camera": "0", "detections": 40, "t": 100, "reference_keys": [f"0/{n}/0"], "why": "single camera"}}


def test_the_stage_opens_each_type_up_to_its_budget_largest_label_volume_first(context):
    db = context.db
    db.report_unknowns("solve", "identity_link", [link(n) for n in range(1, 6)], 1)
    db.report_unknowns("solve", "unassigned", [tracklet(n) for n in range(40)], 1)
    result = stage_tasks.run(context)
    budget = stage_tasks.ROUND_BUDGET["detection_triage"]
    assert result.metrics["created"] == {"detection_triage": budget, "reidentify": 5}
    assert result.metrics["waiting_by_kind"] == {"unassigned": 40 - budget}
    assert result.metrics["waiting_text"] == f"{40 - budget} more questions wait for room ({40 - budget} single-camera pieces)."
    links = sorted((task for task in db.tasks(status="open") if task["type"] == "reidentify"), key=lambda task: -task["priority"])
    assert [task["priority"] for task in links] == [5.0, 4.0, 3.0, 2.0, 1.0], "the order is the label volume at stake"
    assert len(db.unknowns(status="open", kind="unassigned")) == 40, "what waits stays open in the ledger"

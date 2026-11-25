"""Single-camera triage closed by rule, with an audit (tasks/triage_rule.py).

The rule records what a reviewer's "a person" records - and nothing more - as a machine decision, only after a
warm-up of agreeing answers on the recording; a share stays asked as an audit; a failed audit suspends it and
re-opens what it closed; a human answer always wins.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from data_engine.config import RECIPE, Site
from data_engine.engine import Engine
from data_engine.solve.scene import CameraScene, Scene
from data_engine.stages import solve as solve_stage
from data_engine.stages import tasks as stage_tasks
from data_engine.store import CameraDetections
from data_engine.tasks import triage_rule
from data_engine.tasks.apply import apply_task_answer
from data_engine.workspace import Workspace

DATASET = "unit_20250101000000_20250101010000"


class StubDetections:
    def lookup(self, key):
        return np.array([10.0, 20.0, 110.0, 220.0, 0.9]), None


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    monkeypatch.setitem(RECIPE, "triage_rule", {**RECIPE["triage_rule"], "warmup": 3})
    monkeypatch.setattr(triage_rule, "audit_sample", lambda dataset, subject, share=None: "audit" in subject)
    ws = Workspace(DATASET, Site({"data_root": str(tmp_path)}))
    yield ws
    ws.db.close()


def context(workspace, round_number=1):
    return SimpleNamespace(workspace=SimpleNamespace(detections=StubDetections(), dataset_id=workspace.dataset_id),
                           round=round_number, db=workspace.db, log=lambda *args, **kwargs: None)


TIMES: dict[str, int] = {}


def tracklet(name, *, cut=0.0, camera="0", t=None, place=(0.5, 0.5, 0.2), measured=True):
    """A single-camera tracklet as the solve reports it (subject, the keys an answer binds, the border-cut share).
    Every tracklet has its own detections (its own time, unless given)."""
    t = TIMES.setdefault(name, 1000 + 10 * len(TIMES)) if t is None else TIMES.setdefault(name, t)
    detail = {"camera": camera, "detections": 40, "t": t, "reference_keys": [f"{camera}/{t}/0"],
              "member_keys": [f"{camera}/{t}/0", f"{camera}/{t + 5}/0"], "why": "single camera",
              "head": {"n_head": 0, "n_stake": 40, "share": 0.0, "class": "tail"}}
    if measured:
        detail["triage"] = {"detections": 40, "border_cut": int(40 * cut), "border_cut_share": cut, "place": list(place)}
    return {"subject": f"unassigned:{name}", "severity": 40.0, "detail": detail}


def report(workspace, tracklets, round_number=1):
    workspace.db.report_unknowns("solve", "unassigned", tracklets, round_number)


def ask_and_answer(workspace, name, answer, round_number=1, **options):
    """A reviewer answers the triage question about a tracklet; the answer is applied as the engine applies it."""
    db = workspace.db
    unknown = next((u for u in db.unknowns(status=None, kind="unassigned") if u["subject"] == f"unassigned:{name}"), None)
    if unknown is None:
        report(workspace, [u for u in db.unknowns(kind="unassigned")] + [tracklet(name, **options)], round_number)
        unknown = next(u for u in db.unknowns(kind="unassigned") if u["subject"] == f"unassigned:{name}")
    task = next((t for t in db.tasks(status="open") if t["subject"] == unknown["subject"]), None)
    if task is None:
        task_type, payload = stage_tasks.unassigned_task(context(workspace), unknown)
        payload["unknown"] = stage_tasks.unknown_info(unknown)
        task = db.task(db.add_task(task_type, unknown["subject"], payload, priority=1.0, round_number=round_number,
                                   unknown_ids=[unknown["id"]]))
    db.answer_task(task["id"], answer, "reviewer")
    apply_task_answer(workspace, db.task(task["id"]), round_number + 1)
    db.set_task_status(task["id"], "applied", applied_round=round_number + 1)
    return db.task(task["id"])


PERSON = {"images": {}, "verdict": "person"}
NOT_PERSON = {"images": {}, "verdict": "not_person"}
UNSURE = {"images": {}, "verdict": "unsure"}


def warm_up(workspace, n=3):
    for k in range(n):
        ask_and_answer(workspace, f"w{k}", PERSON, t=10 + k)
    return triage_rule.review(workspace, 2)


def closures(workspace, active_only=True):
    return [c for c in workspace.db.constraints("undeterminable", active_only=active_only) if triage_rule.is_closure(c)]


def unknown_of(workspace, name):
    return next(u for u in workspace.db.unknowns(status=None, kind="unassigned") if u["subject"] == f"unassigned:{name}")


# --------------------------------------------------------------------------- what counts as an answer
def test_what_a_reviewer_said():
    def said(answer):
        return triage_rule.outcome({"answer": answer})
    assert said(PERSON) == "person" and said(NOT_PERSON) == "not_person" and said(UNSURE) == "undecided"
    assert said({"images": {"0/1/0": {"exclude": "other_person"}}, "verdict": "person"}) == "person", "by-catch, not an exception"
    assert said({"images": {"0/1/0": {"exclude": "not_person"}}, "verdict": "person"}) == "not_person", "the rule would have kept it"
    assert said({"images": {"0/1/0": {"exclude": "unsure"}}, "verdict": None}) == "undecided"
    assert said({"reference_ok": False}) == "not_person" and said({"reference_ok": True, "none_of_these": True}) == "person"


def test_the_audit_sample_is_reproducible_and_about_the_share(monkeypatch):
    monkeypatch.undo()  # the real hash
    subjects = [f"unassigned:felix-{k % 7}/{k}/0" for k in range(4000)]
    first = [triage_rule.audit_sample("felix", subject) for subject in subjects]
    assert first == [triage_rule.audit_sample("felix", subject) for subject in subjects]
    assert 0.08 < sum(first) / len(first) < 0.12
    assert first != [triage_rule.audit_sample("golden", subject) for subject in subjects], "the dataset is part of the draw"


# --------------------------------------------------------------------------- warm-up
def test_the_rule_starts_only_after_the_warm_up_of_agreeing_answers(workspace):
    report(workspace, [tracklet("a")])
    assert warm_up(workspace, 2)["state"] == "collecting"
    assert triage_rule.adopt(workspace.db, DATASET, 2, workspace.db.unknowns(kind="unassigned"))["closed"] == 0
    assert unknown_of(workspace, "a")["status"] == "open"
    ask_and_answer(workspace, "w2", UNSURE, t=12)
    assert triage_rule.review(workspace, 3)["state"] == "collecting", "an unsure answer is not an agreeing one"
    ask_and_answer(workspace, "w3", PERSON, t=13)
    found = triage_rule.review(workspace, 4)
    assert found["state"] == "adopting" and found["agreeing_in_a_row"] == 3 and found["exceptions"] == []
    assert 0.6 < found["error_bound_95"] < 0.64, "0 exceptions in 3 answers bound little: the recipe asks for 60"
    row = workspace.db.adoption(triage_rule.RULE)
    assert row["state"] == "adopting" and row["history"][-1]["to"] == "adopting"


def test_an_exception_starts_the_warm_up_again(workspace):
    warm_up(workspace, 2)
    ask_and_answer(workspace, "n", NOT_PERSON, t=50)
    ask_and_answer(workspace, "w5", PERSON, t=51)
    ask_and_answer(workspace, "w6", PERSON, t=52)
    found = triage_rule.review(workspace, 3)
    assert found["state"] == "collecting" and found["agreeing_in_a_row"] == 2 and len(found["exceptions"]) == 1


def test_the_recipe_asks_for_a_warm_up_that_bounds_the_error_at_five_percent(monkeypatch):
    monkeypatch.undo()
    assert 1 - 0.05 ** (1 / RECIPE["triage_rule"]["warmup"]) <= 0.05
    assert RECIPE["triage_rule"]["audit_share"] == 0.1


# --------------------------------------------------------------------------- what a closure is
def test_a_closure_records_what_a_person_answer_records_as_a_machine_decision(workspace):
    warm_up(workspace)
    human = [c for c in workspace.db.constraints() if c["source"] == "human"][-1]
    report(workspace, [tracklet("a")])
    before = {c["id"] for c in workspace.db.constraints()}
    result = triage_rule.adopt(workspace.db, DATASET, 2, workspace.db.unknowns(kind="unassigned"))
    assert result["closed"] == 1
    new = [c for c in workspace.db.constraints() if c["id"] not in before]
    assert len(new) == 1, "one record; nothing is joined, split or rejected"
    closure = new[0]
    assert closure["kind"] == human["kind"] == "undeterminable"
    assert closure["a"] == tracklet("a")["detail"]["member_keys"] and closure["b"] == []
    assert closure["detail"]["reason"] == human["detail"]["reason"] == "single_view_person"
    assert closure["source"] == "machine:triage_rule:v1" != human["source"] and closure["task_id"] is None
    assert closure["detail"]["rule"] == "triage_rule" and closure["detail"]["unknown"] == "unassigned:a"
    closed = unknown_of(workspace, "a")
    assert closed["status"] == "resolved" and closed["resolution"] == "machine:triage_rule:v1"
    assert workspace.db.adoption("triage_rule")["evidence"]["closed"] == 1


def test_the_solve_takes_a_closure_as_it_takes_the_human_answer_and_no_stage_goes_out_of_date(workspace):
    warm_up(workspace)
    report(workspace, [tracklet("a")])
    engine = Engine(workspace)
    digest = engine._constraint_digest(("undeterminable", "same"))
    triage_rule.adopt(workspace.db, DATASET, 2, workspace.db.unknowns(kind="unassigned"))
    assert engine._constraint_digest(("undeterminable", "same")) == digest, "it closes a question; no label depends on it"
    scene = Scene(None, [], np.zeros((10, 0), np.int32), np.arange(10) / 10.0, 0.3)
    _, info = solve_stage.load_constraints(context(workspace), scene)
    assert set(tracklet("a")["detail"]["member_keys"]) <= info["resolved_keys"], "the piece is not asked about again"
    workspace.db.report_unknowns("solve", "unassigned", [], 3)  # the next solve no longer reports it
    assert unknown_of(workspace, "a")["resolution"] == "machine:triage_rule:v1", "and it stays the rule's closure"


def test_what_the_rule_leaves_to_people(workspace):
    warm_up(workspace)
    report(workspace, [tracklet("plain"), tracklet("cut", cut=0.5), tracklet("audit-1"), tracklet("unmeasured", measured=False),
                       tracklet("barely-cut", cut=0.2), {"subject": "unassigned:short:0", "severity": 9.0,
                                                      "detail": {"camera": "0", "detections": 9, "policy_question": True, "why": "w"}}])
    ask_and_answer(workspace, "asked", UNSURE, t=70)  # a person answered it: never the rule's
    result = triage_rule.adopt(workspace.db, DATASET, 2, workspace.db.unknowns(kind="unassigned"))
    assert result["closed"] == 2 and result["audits"] == {"unassigned:audit-1"}
    assert result["left"] == {"cut by the image border": 1, "audit sample": 1, "not measured by the solve yet": 1,
                              "a person answered it": 1}
    assert {c["detail"]["unknown"] for c in closures(workspace)} == {"unassigned:plain", "unassigned:barely-cut"}
    assert unknown_of(workspace, "cut")["status"] == "open" and unknown_of(workspace, "short:0")["status"] == "open"


def test_the_tasks_stage_closes_asks_the_audits_and_withdraws_what_it_closed(workspace):
    warm_up(workspace)
    report(workspace, [tracklet("a"), tracklet("b"), tracklet("audit-1"), tracklet("cut", cut=1.0)])
    db = workspace.db
    asked_before = db.add_task("detection_triage", "unassigned:a", {"ui": "reference_candidates", "title": "t"}, priority=1.0,
                               round_number=1, unknown_ids=[unknown_of(workspace, "a")["id"]])
    result = stage_tasks.run(context(workspace, 2))
    assert result.metrics["triage_rule"] == {"state": "adopting", "closed": 2, "audits": 1,
                                             "left_to_people": {"audit sample": 1, "cut by the image border": 1}}
    assert db.task(asked_before)["status"] == "superseded", "a question the rule closed is withdrawn"
    open_tasks = {task["subject"]: task for task in db.tasks(status="open")}
    assert set(open_tasks) == {"unassigned:audit-1", "unassigned:cut"}
    audit = open_tasks["unassigned:audit-1"]["payload"]["unknown"]["audit"]
    assert audit == {"rule": "triage_rule", "version": 1, "expected": "person"}
    assert "audit" not in open_tasks["unassigned:cut"]["payload"]["unknown"]
    assert "audit" not in str(open_tasks["unassigned:audit-1"]["payload"]["evidence"]).lower(), "the reviewer is not told"
    assert "closed 2 single-camera pieces" in result.message


# --------------------------------------------------------------------------- audit
def adopting_round(workspace, tracklets, round_number):
    report(workspace, [u for u in workspace.db.unknowns(kind="unassigned")] + tracklets, round_number)
    return stage_tasks.run(context(workspace, round_number))


def test_a_passed_audit_keeps_the_rule_and_vouches_for_what_was_closed(workspace):
    warm_up(workspace)
    adopting_round(workspace, [tracklet("a"), tracklet("audit-1")], 2)
    ask_and_answer(workspace, "audit-1", PERSON, 2)
    found = triage_rule.review(workspace, 3)
    assert found["state"] == "adopting" and len(found["audits"]["passed"]) == 1 and len(closures(workspace)) == 1


@pytest.mark.parametrize("answer, said", [(NOT_PERSON, "not_person"), (UNSURE, "undecided")])
def test_a_failed_audit_suspends_the_rule_and_reopens_what_it_closed_since_the_last_passed_one(workspace, answer, said):
    warm_up(workspace)
    adopting_round(workspace, [tracklet("old-1"), tracklet("old-2"), tracklet("audit-old")], 2)
    ask_and_answer(workspace, "audit-old", PERSON, 2)
    assert triage_rule.review(workspace, 3)["state"] == "adopting"
    adopting_round(workspace, [tracklet("far", camera="1"), tracklet("near", place=(0.52, 0.5, 0.2), t=300),
                               tracklet("nearer", place=(0.51, 0.5, 0.2), t=200), tracklet("audit-new", place=(0.5, 0.5, 0.2), t=190)], 3)
    assert len(closures(workspace)) == 5
    ask_and_answer(workspace, "audit-new", answer, 3)
    found = triage_rule.review(workspace, 4)
    assert found["state"] == "suspended"
    assert {c["detail"]["unknown"] for c in closures(workspace)} == {"unassigned:old-1", "unassigned:old-2"}, \
        "what was closed before the last passed audit was drawn stays closed"
    withdrawn = [c for c in closures(workspace, active_only=False) if not c["active"]]
    assert len(withdrawn) == 3 and all("audit task" in c["detail"]["revoked"] for c in withdrawn), "kept, inactive, with the reason"
    assert all(unknown_of(workspace, name)["status"] == "open" for name in ("far", "near", "nearer"))
    row = workspace.db.adoption("triage_rule")
    assert row["evidence"]["reopened"] == {"unassigned:nearer": 0, "unassigned:near": 1, "unassigned:far": 2}, \
        "nearest in evidence first: same camera and place, then time; another camera last"
    assert row["evidence"]["suspended_by"]["said"] == said and row["history"][-1]["to"] == "suspended"
    events = [dict(e) for e in workspace.db.query("SELECT level, message FROM events WHERE message LIKE 'TRIAGE RULE SUSPENDED%'")]
    assert len(events) == 1 and events[0]["level"] == "error", "reported prominently"
    summary = triage_rule.summary(workspace.db)
    assert summary["state"] == "suspended" and summary["suspended_by"]["reopened"] == 3 and summary["waiting_reopened"] == 3
    # suspended: it decides nothing, and the questions it had closed are asked again, nearest first
    result = adopting_round(workspace, [tracklet("later")], 4)
    assert result.metrics["triage_rule"]["closed"] == 0 and unknown_of(workspace, "later")["status"] == "open"
    tasks = [task for task in workspace.db.tasks(status="open") if task["round"] == 4]
    reopened = [task for task in tasks if task["payload"]["unknown"].get("reopened")]
    assert {task["subject"] for task in reopened} == {"unassigned:nearer", "unassigned:near", "unassigned:far"}
    assert "re-opened" in reopened[0]["payload"]["evidence"]
    assert triage_rule.review(workspace, 5)["state"] == "suspended", "until an operator resumes it"


def test_without_a_passed_audit_everything_the_rule_closed_is_reopened(workspace):
    warm_up(workspace)
    adopting_round(workspace, [tracklet("a"), tracklet("b"), tracklet("audit-1")], 2)
    ask_and_answer(workspace, "audit-1", NOT_PERSON, 2)
    assert triage_rule.review(workspace, 3)["state"] == "suspended" and closures(workspace) == []
    assert unknown_of(workspace, "a")["status"] == unknown_of(workspace, "b")["status"] == "open"


def test_not_a_person_to_any_question_of_the_class_suspends_the_rule(workspace):
    warm_up(workspace)
    adopting_round(workspace, [tracklet("a"), tracklet("cut", cut=1.0)], 2)
    ask_and_answer(workspace, "cut", NOT_PERSON, 2)  # a tracklet the rule leaves to people is still its evidence
    found = triage_rule.review(workspace, 3)
    assert found["state"] == "suspended" and found["agreeing_in_a_row"] == 0 and closures(workspace) == []


def test_resume_is_an_operator_decision_and_needs_the_warm_up_again(workspace):
    warm_up(workspace)
    adopting_round(workspace, [tracklet("a"), tracklet("audit-1")], 2)
    ask_and_answer(workspace, "audit-1", NOT_PERSON, 2)
    triage_rule.review(workspace, 3)
    assert triage_rule.resume(workspace).startswith("resumed")
    assert triage_rule.review(workspace, 4)["state"] == "collecting", "the exception broke the run of agreeing answers"
    for k in range(3):
        ask_and_answer(workspace, f"again{k}", PERSON, 4, t=400 + k)
    assert triage_rule.review(workspace, 5)["state"] == "adopting"
    assert triage_rule.resume(workspace).startswith("nothing to resume")


def test_revoke_switches_the_rule_off_and_reopens_everything(workspace):
    warm_up(workspace)
    adopting_round(workspace, [tracklet("a"), tracklet("b")], 2)
    assert triage_rule.revoke(workspace) == "revoked: 2 question(s) the rule had closed are open again"
    assert closures(workspace) == [] and len(closures(workspace, active_only=False)) == 2
    assert unknown_of(workspace, "a")["status"] == "open"
    assert triage_rule.review(workspace, 3)["state"] == "revoked"
    assert adopting_round(workspace, [], 3).metrics["triage_rule"]["closed"] == 0


# --------------------------------------------------------------------------- a human answer always wins
def test_a_human_answer_about_a_closed_tracklet_withdraws_the_closure(workspace):
    warm_up(workspace)
    adopting_round(workspace, [tracklet("a"), tracklet("b")], 2)
    key = tracklet("a")["detail"]["member_keys"][0]
    said = workspace.db.add_constraint("different", [key], ["1/5/0"], source="human", round_number=3, task_id=None,
                                       detail={"image_flag": "other_person"})
    found = triage_rule.review(workspace, 3)
    assert found["state"] == "adopting", "a 'someone else' is no exception: the rule never said who the piece shows"
    assert {c["detail"]["unknown"] for c in closures(workspace)} == {"unassigned:b"}
    gone = next(c for c in closures(workspace, active_only=False) if not c["active"])
    assert gone["superseded_by"] == said and unknown_of(workspace, "a")["status"] == "open"
    report(workspace, [tracklet("a")], 3)
    assert triage_rule.adopt(workspace.db, DATASET, 3, workspace.db.unknowns(kind="unassigned"))["closed"] == 0, \
        "a piece a person spoke about is not closed by the rule again"


def test_a_human_not_a_person_about_a_closed_tracklet_suspends_the_rule(workspace):
    warm_up(workspace)
    adopting_round(workspace, [tracklet("a"), tracklet("b")], 2)
    workspace.db.add_constraint("not_person", [tracklet("a")["detail"]["member_keys"][1]], None, source="human", round_number=3)
    assert triage_rule.review(workspace, 3)["state"] == "suspended" and closures(workspace) == []


def test_what_reviewers_said_before_a_closure_does_not_withdraw_it(workspace):
    warm_up(workspace)
    key = tracklet("a")["detail"]["member_keys"][0]
    workspace.db.add_constraint("different", [key], ["1/5/0"], source="human", round_number=1)
    adopting_round(workspace, [tracklet("a")], 2)
    triage_rule.review(workspace, 3)
    assert len(closures(workspace)) == 1


# --------------------------------------------------------------------------- never a training label
def test_what_the_rule_closed_is_never_a_training_label():
    from data_engine.reid_finetune import sample

    t = np.arange(40, dtype=np.int32)
    start = np.searchsorted(t, np.arange(41)).astype(np.int64)
    boxes = np.tile(np.array([500.0, 300.0, 600.0, 600.0, 0.9], np.float32), (40, 1))
    points = np.zeros((40, 17, 3), np.float32)
    points[:, :, 0], points[:, :, 1], points[:, :, 2] = 550.0, np.linspace(305, 595, 17), 0.9
    raw_tracklet = np.where(t < 20, 7, 8).astype(np.int32)  # two single-camera tracklets
    camera = CameraScene(0, "0", None, CameraDetections("0", 40, start, boxes, points, np.ones(40, bool)), np.ones(40, bool),
                         raw_tracklet, t, start.copy(), np.arange(40))
    scene = Scene(SimpleNamespace(dataset=SimpleNamespace(cameras={"0": SimpleNamespace(width=1920, height=1080)})),
                  [camera], np.zeros((40, 1), np.int32), t / 10.0, 0.3)
    closed = sample.rule_closed_rows(scene, {"0/5/0", "9/9/9"})
    assert closed[0].tolist() == list(range(20)), "every detection of the closed piece, and only that piece"
    # even if a later solution gave those detections a linked track, the sample leaves them out
    linked_track = [np.zeros(40, np.int64)]
    recipe = {**RECIPE["reid_finetune"], "step_frames": 1}
    picked = sample.choose(scene, linked_track, np.zeros(40, np.int64), t, recipe, exclude=sample.merge_rows({0: np.array([30])}, closed))
    assert sorted(picked.picked[:, 1].tolist()) == [row for row in range(20, 40) if row != 30]
    # and without a linked track nothing is ever picked (single-camera tracklets have none)
    assert len(sample.choose(scene, [np.full(40, -1, np.int64)], np.zeros(0, np.int64), np.zeros(0, np.int64), recipe).picked) == 0


# --------------------------------------------------------------------------- engine and command line
def test_the_engine_reviews_the_rule_when_a_round_starts_and_reports_it(workspace):
    warm_up(workspace, 2)
    ask_and_answer(workspace, "w9", PERSON, t=90)
    engine = Engine(workspace)
    engine.advance(until="ingest")  # the round starts; the stages do not matter here
    assert workspace.db.adoption("triage_rule")["state"] == "adopting"
    status = engine.status()
    assert status["rules"][0]["state"] == "adopting" and status["rules"][0]["source"] == "machine:triage_rule:v1"
    assert "task_phase" not in status and status["head"] is None


def test_the_command_line_shows_and_changes_the_rule(workspace, monkeypatch, capsys):
    from data_engine import cli

    monkeypatch.setattr(cli, "_site", lambda: workspace.site)
    warm_up(workspace)
    adopting_round(workspace, [tracklet("a")], 2)
    assert cli.main(["triage-rule", DATASET]) == cli.OK
    out = capsys.readouterr().out
    assert "adopting" in out and "closed:    1 unknowns" in out and "3 reviewer answers 'a person' in a row" in out
    assert cli.main(["triage-rule", DATASET, "--revoke"]) == cli.OK
    assert "revoked" in capsys.readouterr().out and closures(workspace) == []
    assert cli.main(["triage-rule", "nope"]) == cli.REFUSED

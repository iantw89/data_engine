"""A cross-camera match with one candidate found by projected pose shows that candidate pre-selected
(stages/tasks.py: preselected; web/validate.py; the task runner). Nothing is answered without the reviewer, and
the stored answer says whether the pre-selection was kept.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from webclient import admin_client
from data_engine.config import RECIPE, Site
from data_engine.stages import tasks as stage_tasks
from data_engine.tasks.apply import apply_task_answer
from data_engine.web import app as web_app
from data_engine.web.validate import AnswerError, validate_answer
from data_engine.workspace import Workspace

DATASET = "unit_20250101000000_20250101010000"
REF = ["0/10/0", "0/20/1"]


class StubDetections:
    def lookup(self, key):
        return np.array([10.0, 20.0, 110.0, 220.0, 0.9]), None


CONTEXT = SimpleNamespace(workspace=SimpleNamespace(detections=StubDetections()), round=1)


def by_pose(identity=1, component=4, matching=34, compared=41, keys=("1/10/0",)):
    return {"component": component, "identity": identity, "evidence": "projected 3D pose", "frames_matching": matching,
            "frames_compared": compared, "keys": list(keys)}


def detail(candidates, more=0):
    return {"camera": "0", "detections": 30, "t": 100, "span_t": [90, 120], "reference_keys": REF, "candidates": candidates,
            "more_candidates": more}


def test_the_class_is_one_candidate_by_projected_pose_with_enough_matching_frames():
    found = stage_tasks.preselected(detail([by_pose()]))
    assert found["class"] == "cross_view_one_candidate_by_pose" and found["version"] == 1
    assert (found["frames_matching"], found["frames_compared"]) == (34, 41) and "34 of 41 frames match" in found["why"]
    recipe = RECIPE["preselect"]["cross_view"]
    assert (recipe["min_frames"], recipe["min_share"]) == (10, 0.5), "the class the answers were counted for"
    assert stage_tasks.preselected(detail([by_pose(matching=5, compared=10)])) is not None, "exactly at the limits"


@pytest.mark.parametrize("candidates, more, why", [
    ([by_pose(), by_pose(identity=2, component=5, keys=("2/10/0",))], 0, "two candidates"),
    ([by_pose()], 1, "a candidate is held back"),
    ([by_pose(compared=9, matching=9)], 0, "too few frames compared"),
    ([by_pose(compared=40, matching=19)], 0, "under half of the frames match"),
    ([{"component": 4, "identity": 1, "evidence": "two-view geometry", "share_within_gate": 0.9, "samples": 40, "keys": ["1/10/0"]}], 0,
     "found by two-view geometry"),
    ([], 0, "no candidate"),
])
def test_what_is_not_in_the_class(candidates, more, why):
    assert stage_tasks.preselected(detail(candidates, more)) is None, why


def test_two_pieces_of_one_tracked_person_are_one_candidate():
    one_person = [by_pose(), by_pose(component=9, matching=3, compared=4, keys=("2/11/0",))]
    assert stage_tasks.preselected(detail(one_person)) is not None


def test_the_class_can_be_switched_off(monkeypatch):
    monkeypatch.setitem(RECIPE, "preselect", {"cross_view": {**RECIPE["preselect"]["cross_view"], "enabled": False}})
    assert stage_tasks.preselected(detail([by_pose()])) is None
    assert "preselect" not in stage_tasks.association_task(CONTEXT, {"detail": detail([by_pose()])})[1]


def payload_of(candidates, more=0):
    return stage_tasks.association_task(CONTEXT, {"detail": detail(candidates, more)})[1]


def test_the_task_says_what_is_pre_selected_and_why():
    payload = payload_of([by_pose()])
    assert payload["preselect"]["candidates"] == {"B": "same"}
    assert payload["preselect"]["class"] == "cross_view_one_candidate_by_pose" and payload["preselect"]["why"]
    assert "preselect" not in payload_of([by_pose(compared=9, matching=9)])


def test_the_stored_answer_says_whether_the_pre_selection_was_kept():
    payload = payload_of([by_pose()])
    kept = validate_answer("reference_candidates", payload, {"images": {}, "candidates": {"B": "same"}, "preselected": True})
    assert kept["preselected"] == {"class": "cross_view_one_candidate_by_pose", "version": 1, "offered": {"B": "same"},
                                   "confirmed": True}
    changed = validate_answer("reference_candidates", payload, {"images": {}, "candidates": {"B": "different"}, "preselected": True})
    assert changed["candidates"] == {"B": "different"} and changed["preselected"]["confirmed"] is False
    flagged = validate_answer("reference_candidates", payload, {
        "images": {"1/10/0": {"exclude": "not_person"}}, "candidates": {"B": None}, "preselected": True})
    assert flagged["preselected"]["confirmed"] is False and flagged["images"], "its image was taken out: nothing was confirmed"
    with_flag = validate_answer("reference_candidates", payload, {
        "images": {"0/20/1": {"exclude": "unsure"}}, "candidates": {"B": "same"}, "preselected": True})
    assert with_flag["preselected"]["confirmed"] is True and with_flag["images"] == {"0/20/1": {"exclude": "unsure", "bad_pose": False}}
    unprompted = validate_answer("reference_candidates", payload, {"images": {}, "candidates": {"B": "same"}})
    assert "preselected" not in unprompted, "a page that did not show the pre-selection: an unprompted answer"
    plain = payload_of([by_pose(compared=9, matching=9)])
    claimed = validate_answer("reference_candidates", plain, {"images": {}, "candidates": {"B": "same"}, "preselected": True})
    assert "preselected" not in claimed, "nothing was pre-selected in this task"
    with pytest.raises(AnswerError):  # the reviewer still has to answer: a pre-selection is not an answer
        validate_answer("reference_candidates", payload, {"images": {}, "candidates": {}, "preselected": True})


@pytest.fixture()
def env(tmp_path):
    site = Site({"data_root": str(tmp_path)})
    workspace = Workspace(DATASET, site)
    db = workspace.db
    round_number = db.open_round("init")
    task_id = db.add_task("cross_view_match", "association:0/10/0", payload_of([by_pose()]), priority=5, round_number=round_number)
    db.close_round(round_number, {})
    db.set_meta(stage_tasks.PHASE_KEY, {"round": 0, "phase": "head", "why": "w", "text": "Head phase: joining long tracks."})
    db.close()
    client = admin_client(site)
    yield client, task_id, site
    client.close()


def test_a_confirmed_pre_selection_goes_through_the_api_like_any_answer_and_is_recorded(env):
    client, task_id, site = env
    shown = client.get(f"/api/datasets/{DATASET}/tasks/next").json()
    assert shown["task"]["payload"]["preselect"]["candidates"] == {"B": "same"}
    assert shown["task"]["status"] == "open" and shown["task"]["answer"] is None, "nothing is answered by the engine"
    assert shown["phase"]["phase"] == "head" and shown["phase"]["text"].startswith("Head phase"), "the phase is shown above the task"
    sent = client.post(f"/api/datasets/{DATASET}/tasks/{task_id}/answer",
                       json={"answer": {"images": {}, "candidates": {"B": "same"}, "preselected": True}, "user": "reviewer"})
    assert sent.status_code == 200
    stored = sent.json()["task"]["answer"]
    assert stored["candidates"] == {"B": "same"} and stored["preselected"]["confirmed"] is True
    workspace = Workspace(DATASET, site)
    try:
        task = workspace.db.task(task_id)
        assert apply_task_answer(workspace, task, 1) == {"constraints": 1, "decided": True}
        same = workspace.db.constraints("same")
        assert len(same) == 1 and same[0]["source"] == "human" and same[0]["a"] == REF and same[0]["b"] == ["1/10/0"]
    finally:
        workspace.db.close()


def test_status_reports_head_phase_and_rules(env):
    client, _, _ = env
    status = client.get(f"/api/datasets/{DATASET}/status").json()
    assert status["task_phase"]["phase"] == "head" and status["head"] is None
    assert status["rules"][0]["rule"] == "triage_rule" and status["rules"][0]["state"] == "collecting"

"""Answers that make one person of two tracks measured apart at the same time.

The answer is accepted (a track can be wrong) and says what it contradicts; the solver holds the join that
would put one identity in two places; a question shows the moment the two tracks are apart.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from test_solve_identity import T, frames_of

from data_engine.config import RECIPE
from data_engine.solve.identity import link_components, summarise
from data_engine.stages import tasks as stage_tasks
from data_engine.tasks.apply import apply_task_answer
from data_engine.web.validate import validate_answer
from data_engine.workspace import Workspace

# B and C are tracked at the same time, 3 m apart; A appears later where B was.
B, C, A = 0, 1, 2
SPEC = {B: {"t0": 0, "t1": 100, "xy": (0.0, 0.0)}, C: {"t0": 20, "t1": 120, "xy": (3.0, 0.0)},
        A: {"t0": 200, "t1": 260, "xy": (0.0, 0.0)}}


def linked(spec=SPEC, *, with_frames=True, **kwargs):
    frames = frames_of(spec)
    return link_components(summarise(frames, 3), RECIPE, T=T, frames=frames if with_frames else None, **kwargs)


def test_a_join_that_puts_one_person_in_two_places_is_held():
    links = linked(must_link=[(A, B), (A, C)])
    assert links.identity[A] == links.identity[B] != links.identity[C], "one of the two is joined, the other held"
    [held] = links.conflicts
    assert (held["from"], held["to"], held["x"], held["y"]) == (A, C, B, C)
    assert held["distance_m"] == 3.0 and held["seconds"] == 8.0 and held["span_t"] == [20, 99] and 20 <= held["t"] <= 99
    assert [(link["from"], link["to"]) for link in links.accepted] == [(A, B)]
    # said directly about the two tracks: held as well
    direct = linked(must_link=[(B, C)])
    assert direct.identity[B] != direct.identity[C] and direct.conflicts[0]["from"] == B and direct.conflicts[0]["x"] == B


def test_it_is_applied_once_a_person_confirmed_it_at_that_moment():
    links = linked(must_link=[(A, B), (A, C)], together=[(C, B)])
    assert links.conflicts == [] and len({int(links.identity[i]) for i in (A, B, C)}) == 1


def test_one_person_tracked_twice_at_one_place_is_no_contradiction():
    spec = {**SPEC, C: {"t0": 20, "t1": 120, "xy": (0.2, 0.0)}}
    links = linked(spec, must_link=[(A, B), (A, C)])
    assert links.conflicts == [] and len({int(links.identity[i]) for i in (A, B, C)}) == 1
    # tracks that never share an instant cannot contradict each other either
    spec = {**SPEC, C: {"t0": 120, "t1": 180, "xy": (3.0, 0.0)}}
    assert linked(spec, must_link=[(A, B), (A, C)]).conflicts == []
    # without positions there is nothing to check
    assert linked(with_frames=False, must_link=[(A, B), (A, C)]).conflicts == []


# --------------------------------------------------------------------------- the answer and the question
REF = ["0/10/0", "0/20/1"]
AT_B = ["1/50/0", "2/50/1"]
AT_C = ["1/50/3", "3/50/0"]


class Detections:
    def lookup(self, key):
        return np.array([10.0, 20.0, 110.0, 220.0, 0.9]), None


@pytest.fixture()
def workspace(tmp_path):
    ws = Workspace("x", root=tmp_path)
    yield ws
    ws.db.close()


def context_of(workspace):
    return SimpleNamespace(workspace=SimpleNamespace(detections=Detections()), round=1, db=workspace.db)


def test_two_candidates_the_engine_tracks_apart_can_both_be_the_reference(workspace):
    unknown = {"detail": {"identity": 3, "t": 300, "reference_keys": REF, "feasible_candidates": 2, "why": "w",
                          "cannot_both": [{"components": [4, 5], "seconds": 55.0, "distance_m": 3.2}],
                          "candidates": [{"component": 4, "identity": 1, "gap_s": 3.0, "distance_m": 1.0, "keys": AT_B},
                                         {"component": 5, "identity": 2, "gap_s": 4.0, "distance_m": 2.0, "keys": AT_C}]}}
    task_type, payload = stage_tasks.identity_task(context_of(workspace), unknown)
    cleaned = validate_answer(payload["ui"], payload, {"candidates": {"B": "same", "C": "same"}})
    why = "they are tracked at the same time for 55.0 s, 3.2 m apart: two people"
    assert cleaned["contradicts"] == [{"ids": ["B", "C"], "why": why}]
    assert "contradicts" not in validate_answer(payload["ui"], payload, {"candidates": {"B": "same", "C": "different"}})
    task_id = workspace.db.add_task(task_type, "s", payload, priority=1.0, round_number=1)
    workspace.db.answer_task(task_id, cleaned, "ian")
    assert apply_task_answer(workspace, workspace.db.task(task_id), 2) == {"constraints": 2, "decided": True}
    rows = [(row["kind"], row["a"], row["b"]) for row in workspace.db.constraints()]
    assert rows == [("same", REF, AT_B), ("same", REF, AT_C)]


def conflict(workspace, direct=False):
    detail = {"t": 50, "span_t": [20, 99], "seconds": 8.0, "distance_m": 3.0, "reference_identity": 3, "direct": direct,
              "reference_keys": AT_B if direct else REF, "why": "w",
              "candidates": [{"component": 5, "identity": 2, "keys": AT_C}] if direct else
              [{"component": 4, "identity": 1, "keys": AT_B}, {"component": 5, "identity": 2, "keys": AT_C}]}
    return stage_tasks.conflict_task(context_of(workspace), {"detail": detail})


def answered(workspace, built, answer, subject="s"):
    task_type, payload = built
    task_id = workspace.db.add_task(task_type, subject, payload, priority=1.0, round_number=1)
    workspace.db.answer_task(task_id, validate_answer(payload["ui"], payload, answer), "ian")
    result = apply_task_answer(workspace, workspace.db.task(task_id), 2)
    rows = [(row["kind"], row["a"], row["b"], bool(row["detail"].get("despite_apart"))) for row in workspace.db.constraints()]
    return result, rows


def test_the_question_about_the_moment_two_tracks_are_apart(workspace):
    task_type, payload = conflict(workspace)
    assert task_type == "reidentify" and payload["conflict"] and payload["more_candidates"] == 0 and payload["multiple"]
    assert [c["id"] for c in payload["candidates"]] == ["B", "C"] and "3.0 m apart" in payload["cannot_both"][0]["why"]
    # one of them is the person there: the other is kept apart from the reference at that time
    result, rows = answered(workspace, conflict(workspace), {"candidates": {"B": "same", "C": "different"}})
    assert result == {"constraints": 2, "decided": True}
    assert rows == [("same", REF, AT_B, True), ("different", REF, AT_C, False)]


def test_neither_keeps_both_apart_and_closes_nothing_else(workspace):
    result, rows = answered(workspace, conflict(workspace), {"candidates": {"B": "different", "C": "different"}})
    assert result == {"constraints": 2, "decided": True}
    assert rows == [("different", REF, AT_B, False), ("different", REF, AT_C, False)], "no closure as a new person"


def test_both_at_that_moment_is_one_person_tracked_twice(workspace):
    result, rows = answered(workspace, conflict(workspace), {"candidates": {"B": "same", "C": "same"}})
    assert result["decided"] and rows == [("same", REF, AT_B, True), ("same", REF, AT_C, True), ("same", AT_B, AT_C, True)]
    # two tracks an answer joined directly: one candidate, the reference is the other track at that moment
    result, rows = answered(workspace, conflict(workspace, direct=True), {"candidates": {"B": "same"}}, subject="d")
    assert rows[-1] == ("same", AT_B, AT_C, True)
    result, rows = answered(workspace, conflict(workspace, direct=True), {"candidates": {"B": "unsure"}}, subject="u")
    assert result == {"constraints": 0, "decided": False}

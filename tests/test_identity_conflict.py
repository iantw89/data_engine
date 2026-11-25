"""Answers that make one person of two tracks measured apart at the same time.

The answer is accepted (a track can be wrong) and says what it contradicts; the solver holds the join that
would put one linked track in two places; a question shows the moment the two tracks are apart.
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
    assert links.linked_track[A] == links.linked_track[B] != links.linked_track[C], "one of the two is joined, the other held"
    [held] = links.conflicts
    assert (held["from"], held["to"], held["x"], held["y"]) == (A, C, B, C)
    assert held["distance_m"] == 3.0 and held["seconds"] == 8.0 and held["span_t"] == [20, 99] and 20 <= held["t"] <= 99
    assert [(link["from"], link["to"]) for link in links.accepted] == [(A, B)]
    # said directly about the two tracks: held as well
    direct = linked(must_link=[(B, C)])
    assert direct.linked_track[B] != direct.linked_track[C] and direct.conflicts[0]["from"] == B and direct.conflicts[0]["x"] == B


def test_an_answer_also_joins_a_track_too_short_to_be_linked_by_motion():
    """Three measured positions are too few for the machine's own linking; a person's answer still counts."""
    spec = {B: {"t0": 0, "t1": 100, "xy": (0.0, 0.0)}, C: {"t0": 150, "t1": 153, "xy": (3.0, 0.0)},
            A: {"t0": 200, "t1": 260, "xy": (6.0, 0.0)}}
    assert len({int(i) for i in linked(spec).linked_track}) == 3
    links = linked(spec, must_link=[(A, C)])
    assert links.linked_track[A] == links.linked_track[C] != links.linked_track[B]
    assert [(link["from"], link["to"], link["source"]) for link in links.accepted] == [(A, C, "human")]


def test_it_is_applied_once_a_person_confirmed_it_at_that_moment():
    links = linked(must_link=[(A, B), (A, C)], together=[(C, B)])
    assert links.conflicts == [] and len({int(links.linked_track[i]) for i in (A, B, C)}) == 1


def test_one_person_tracked_twice_at_one_place_is_no_contradiction():
    spec = {**SPEC, C: {"t0": 20, "t1": 120, "xy": (0.2, 0.0)}}
    links = linked(spec, must_link=[(A, B), (A, C)])
    assert links.conflicts == [] and len({int(links.linked_track[i]) for i in (A, B, C)}) == 1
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


END_C = ["4/118/0", "5/119/1"]  # where the reviewer judged track C to be the reference's person (the held answer)


def conflict(workspace):
    """A: the images that were judged (part of track B by now). B and C: the two tracks at the moment they are
    apart. C was said to be A's person at END_C; that join is held."""
    detail = {"t": 50, "span_t": [20, 99], "seconds": 8.0, "distance_m": 3.0, "reference_keys": REF, "why": "w",
              "said_same_keys": END_C,
              "candidates": [{"component": 4, "identity": 1, "keys": AT_B, "state": "joined", "judged_keys": REF},
                             {"component": 5, "identity": 2, "keys": AT_C, "state": "held", "judged_keys": END_C}]}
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
    assert [c["judged_keys"] for c in payload["candidates"]] == [REF, END_C]
    assert [p["highlight"][0] for p in payload["context_panels"]] == END_C, "the images of the held answer are shown"
    # B is the person there, C is not. C was A's person at END_C (the held answer), so C changes person between
    # this moment and END_C: that is recorded, and it is what lets the solver separate C where it is wrong.
    result, rows = answered(workspace, conflict(workspace), {"candidates": {"B": "same", "C": "different"}})
    assert result == {"constraints": 3, "decided": True}
    assert rows == [("same", REF, AT_B, True), ("different", REF, AT_C, False), ("different", END_C, AT_C, False)]


def test_the_track_the_reference_belongs_to_can_be_the_wrong_one(workspace):
    """A is not the person of its own track at that moment: the track changes person between there and A."""
    result, rows = answered(workspace, conflict(workspace), {"candidates": {"B": "different", "C": "same"}})
    assert rows == [("different", REF, AT_B, False), ("same", REF, AT_C, True)]


def test_neither_keeps_both_apart_and_closes_nothing_else(workspace):
    result, rows = answered(workspace, conflict(workspace), {"candidates": {"B": "different", "C": "different"}})
    assert result == {"constraints": 3, "decided": True}
    assert rows == [("different", REF, AT_B, False), ("different", REF, AT_C, False),
                    ("different", END_C, AT_C, False)], "no closure as a new person"


def test_both_at_that_moment_is_one_person_tracked_twice(workspace):
    result, rows = answered(workspace, conflict(workspace), {"candidates": {"B": "same", "C": "same"}})
    assert result["decided"] and rows == [("same", REF, AT_B, True), ("same", REF, AT_C, True), ("same", AT_B, AT_C, True)]
    result, rows = answered(workspace, conflict(workspace), {"candidates": {"B": "unsure", "C": "unsure"}}, subject="u")
    assert result == {"constraints": 0, "decided": False}


def test_a_same_is_never_joined_over_a_different():
    """A person said A is C at one place and A is not C at another: C has to be separated before anything is joined."""
    links = linked(must_link=[(A, C)], cannot_link=[(A, C)])
    assert links.linked_track[A] != links.linked_track[C]
    assert links.conflicts == [{"from": A, "to": C, "kind": "different"}]
    assert not [link for link in links.accepted if link.get("source") == "human"]


# --------------------------------------------------------------------------- through the whole solve
from synthetic_scene import HAVE_CALIBRATION, SceneBuilder, stationary  # noqa: E402

from data_engine.solve.pipeline import Constraints, solve  # noqa: E402

needs_calibration = pytest.mark.skipif(not HAVE_CALIBRATION, reason="standard calibration not available")


def three_tracks():
    """Two people in the room at once, seen by different cameras; later someone appears elsewhere."""
    sim = SceneBuilder(300, seed=1)
    first = sim.add_person(stationary((-100, -50), 300))
    second = sim.add_person(stationary((150, 0), 300, phase0=2))
    later = sim.add_person(stationary((0, 100), 300, phase0=1))
    sim.see(first, ["0", "1"], 0, 100), sim.see(second, ["2", "3"], 0, 120), sim.see(later, ["0", "2", "3"], 200, 300)
    scene = sim.build()
    a = [scene.endpoint(later, "0", 210)]
    b, c = [scene.endpoint(first, "0", 90)], [scene.endpoint(second, "2", 110)]
    return scene, (first, second, later), a, b, c


def linked_track_at(solved, scene, pid, cam, t):
    camera, row = scene.endpoint(pid, cam, t)
    return int(solved.linked_track_of_label[solved.labels.label[camera][row]])


@needs_calibration
def test_two_re_identification_answers_that_contradict_do_not_merge_two_people():
    scene, (first, second, later), a, b, c = three_tracks()
    both = [(a, b), (a, c)]
    solved = solve(scene.scene, RECIPE, constraints=Constraints(same=both, across_time=both), log=lambda *args: None)
    who = {name: linked_track_at(solved, scene, pid, cam, t)
           for name, pid, cam, t in (("first", first, "0", 50), ("second", second, "2", 50), ("later", later, "0", 250))}
    assert who["first"] != who["second"], "two people in two places stay two people"
    assert who["later"] in (who["first"], who["second"]), "one of the answers is applied"
    [held] = [conflict for conflict in solved.links.conflicts if conflict.get("kind") != "different"]
    assert held["distance_m"] > 5 and held["seconds"] >= 9
    # a single answer is simply applied
    one = solve(scene.scene, RECIPE, constraints=Constraints(same=[(a, c)], across_time=[(a, c)]), log=lambda *args: None)
    assert linked_track_at(one, scene, later, "0", 250) == linked_track_at(one, scene, second, "2", 50) and one.links.conflicts == []


@needs_calibration
def test_forced_into_the_grouping_of_detections_the_same_answers_merge_the_two_people():
    """Why re-identification answers are applied where linked tracks are linked: as must-links of the association
    (before any position is known) nothing stops them."""
    scene, (first, second, later), a, b, c = three_tracks()
    solved = solve(scene.scene, RECIPE, constraints=Constraints(same=[(a, b), (a, c)]), log=lambda *args: None)
    assert linked_track_at(solved, scene, first, "0", 50) == linked_track_at(solved, scene, second, "2", 50)

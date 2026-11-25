"""Two answers that contradict each other are asked about: which of the four statements is wrong?

``solve/contradiction.py`` names the two answers, ``stages/solve.answer_conflicts`` makes the unknown,
``stages/tasks.contradiction_task`` the question and ``tasks/apply`` records the answer. A "different" is never
joined over and never dropped by the engine: only a person takes an answer back, and the old answer stays.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from synthetic_scene import HAVE_CALIBRATION, SceneBuilder, stationary

from data_engine.config import RECIPE
from data_engine.solve import contradiction
from data_engine.solve.pipeline import solve
from data_engine.stages import solve as stage
from data_engine.stages import tasks as stage_tasks
from data_engine.tasks.apply import apply_task_answer, outcome
from data_engine.taxonomy import KINDS, TASK_TYPES
from data_engine.web.validate import AnswerError, validate_answer
from data_engine.workspace import Workspace

quiet = dict(log=lambda *args: None)


def row(number, kind, a, b, **detail):
    return {"id": number, "kind": kind, "a": a, "b": b, "source": "human", "task_id": 100 + number, "round": 1,
            "detail": detail, "active": 1}


# --------------------------------------------------------------------------- which two answers
WHERE = {"x1": "P", "x2": "P", "x3": "P", "y1": "Q", "y2": "Q", "y3": "Q", "y4": "Q", "z1": "R"}


def test_the_two_answers_of_a_pair_of_tracks_are_named():
    rows = [row(1, "same", ["x1"], ["y1", "y3", "y4"]), row(2, "different", ["y2"], ["x2", "x3"]),
            row(3, "same", ["x1"], ["z1"]), {**row(4, "different", ["x1"], ["y1"]), "source": "machine:rule"}]
    [found] = contradiction.find(rows, WHERE.get, [("P", "Q"), ("Q", "P")])  # reported in both directions: one entry
    assert found["tracks"] == ("P", "Q") and found["shared"] == {"first": False, "second": False}
    assert (found["same"]["constraint"], found["same"]["a"], found["same"]["b"]) == (1, ["x1"], ["y1", "y4"])  # first and last
    different = found["different"]
    assert (different["constraint"], different["a"], different["b"]) == (2, ["x2", "x3"], ["y2"])  # C in P, D in Q
    assert (different["all_a"], different["all_b"]) == (["x2", "x3"], ["y2"]), "turned to (first track, second track)"
    assert not contradiction.find(rows, WHERE.get, [("P", "R")]), "no 'different' between them: not this kind of conflict"


def test_a_detection_both_answers_name_is_shown_once():
    rows = [row(1, "same", ["x1"], ["y1"]), row(2, "different", ["x1"], ["y2"], image_flag="other_person")]
    [found] = contradiction.find(rows, WHERE.get, [("P", "Q")])
    assert found["shared"] == {"first": True, "second": False} and found["different"]["flag"]
    assert found["same"]["a"] == found["different"]["a"] == ["x1"] and found["different"]["b"] == ["y2"]


def test_a_contradiction_a_person_explained_is_not_asked_again():
    rows = [row(1, "same", ["x1"], ["y1"]), row(2, "split", ["x2"], ["y2"])]
    assert "different" in contradiction.find(rows, WHERE.get, [("P", "Q")])[0]
    # "A and C are different people": the first track holds two people; what is left is to separate it
    [found] = contradiction.find(rows + [row(3, "different", ["x1"], ["x2"])], WHERE.get, [("P", "Q")])
    assert found == {"tracks": ("P", "Q"), "explained": True, "same": {"constraint": 1, "a": ["x1"], "b": ["y1"]}}
    # another pair of answers between the same two tracks is still a question
    more = rows + [row(3, "different", ["x1"], ["x2"]), row(4, "different", ["x3"], ["y3"])]
    assert contradiction.find(more, WHERE.get, [("P", "Q")])[0]["different"]["constraint"] == 4


def test_what_a_withdrawn_different_still_says():
    assert contradiction.remainder(["k"], ["r1", "r2", "r3"], ["k"], ["r1", "r3"]) == [(["k"], ["r2"])]
    assert contradiction.remainder(["a1", "a2"], ["b1"], ["a1"], ["b1"]) == [(["a2"], ["b1"])]
    assert contradiction.remainder(["a1"], ["b1"], ["a1"], ["b1"]) == []


# --------------------------------------------------------------------------- the question and its answers
class StubDetections:
    def lookup(self, key):
        return np.array([10.0, 20.0, 110.0, 220.0, 0.9]), None


@pytest.fixture()
def workspace(tmp_path):
    ws = Workspace("x", root=tmp_path)
    yield ws
    ws.db.close()


@pytest.fixture()
def context(workspace):
    return SimpleNamespace(workspace=SimpleNamespace(detections=StubDetections()), round=1, db=workspace.db)


A, B, C, D = ["0/10/0", "0/20/0"], ["1/10/0"], ["0/30/0"], ["1/40/0", "1/50/0"]


def question(workspace, context, *, shared_first=False, more_different=()):
    """The two answers in the database, and the question about them."""
    db = workspace.db
    same = db.add_constraint("same", A, B, source="human", round_number=1, detail={"task_type": "reidentify"})
    c = A[:1] if shared_first else C
    different = db.add_constraint("different", c, D + list(more_different), source="human", round_number=1,
                                  detail={"task_type": "swap_check"})
    detail = {"conflict": "same_vs_different", "t": 100, "tracks": [3, None], "detections": [900, 40],
              "why": "w", "shared": {"first": shared_first, "second": False},
              "groups": {"A": A[:1] if shared_first else A, "B": B, "C": c, "D": D},
              "same": {"constraint": same, "kind": "same", "a": A, "b": B},
              "different": {"constraint": different, "kind": "different", "flag": False, "a": c, "b": D,
                            "all_a": c, "all_b": D + list(more_different)}}
    detail["keys"] = list(dict.fromkeys(key for group in detail["groups"].values() for key in group))
    task_type, payload = stage_tasks.contradiction_task(context, {"detail": detail})
    return task_type, payload, same, different


def answered(workspace, task_type, payload, choice, subject="answer_conflict:x"):
    db = workspace.db
    task_id = db.add_task(task_type, subject, payload, priority=1.0, round_number=1)
    db.answer_task(task_id, validate_answer(payload["ui"], payload, {"choice": choice}), "ian")
    return db.task(task_id)


def active(workspace):
    return [(c["kind"], c["a"], c["b"]) for c in workspace.db.constraints()]


def test_the_question_shows_the_four_groups_and_offers_the_four_statements(workspace, context):
    task_type, payload, _, _ = question(workspace, context)
    assert task_type == "answer_conflict" == KINDS["answer_conflict"].task_type and payload["ui"] == TASK_TYPES[task_type].ui == "decision"
    assert [o["value"] for o in payload["options"]] == ["same_wrong", "different_wrong", "first_mixed", "second_mixed"]
    assert [[p["label"] for p in group["panels"]] for group in payload["panel_groups"]] == [["A", "A", "B"], ["C", "D", "D"]]
    colors = {p["label"]: p["color"] for p in payload["panels"]}
    assert colors["A"] == colors["C"] != colors["B"] == colors["D"], "one colour per track"
    assert "track 3" in payload["question"] and "a single-camera tracklet" in payload["question"]
    assert sorted(payload["reference_keys"]) == sorted(A + B + C + D)
    with pytest.raises(AnswerError):
        validate_answer("decision", payload, {"choice": "both"})


def test_where_both_answers_name_one_detection_that_track_cannot_be_wrong(workspace, context):
    _, payload, _, _ = question(workspace, context, shared_first=True)
    assert [o["value"] for o in payload["options"]] == ["same_wrong", "different_wrong", "second_mixed"]
    assert payload["options"][1]["label"] == "A and D are the same person"
    assert [[p["label"] for p in group["panels"]] for group in payload["panel_groups"]] == [["A", "B"], ["D", "D"]]
    with pytest.raises(AnswerError):
        validate_answer("decision", payload, {"choice": "first_mixed"})


def test_a_pair_that_cannot_be_asked_builds_no_task(context):
    with pytest.raises(ValueError):
        stage_tasks.contradiction_task(context, {"detail": {"not_askable": "explained", "keys": ["0/1/0", "1/1/0"]}})


def test_the_same_was_wrong(workspace, context):
    task_type, payload, same, different = question(workspace, context)
    result = apply_task_answer(workspace, answered(workspace, task_type, payload, "same_wrong"), 2)
    assert result == {"constraints": 1, "decided": True}
    assert active(workspace) == [("different", C, D), ("different", A, B)], "the 'same' is no longer active"
    old = [c for c in workspace.db.constraints(active_only=False) if c["id"] == same][0]
    new = workspace.db.constraints("different")[-1]
    assert not old["active"] and old["superseded_by"] == new["id"] and new["detail"]["withdraws"] == same
    assert new["source"] == "human", "taken back by a person; the old answer is kept for audit"


def test_the_different_was_wrong_and_what_it_said_about_other_detections_stands(workspace, context):
    task_type, payload, same, different = question(workspace, context, more_different=["1/60/0"])
    result = apply_task_answer(workspace, answered(workspace, task_type, payload, "different_wrong"), 2)
    assert result == {"constraints": 2, "decided": True}
    assert active(workspace) == [("same", A, B), ("same", C, D), ("different", C, ["1/60/0"])]
    old = [c for c in workspace.db.constraints(active_only=False) if c["id"] == different][0]
    assert not old["active"] and workspace.db.constraints("different")[0]["detail"]["carried_from"] == different


def test_a_track_holds_two_people_both_answers_stand(workspace, context):
    task_type, payload, _, _ = question(workspace, context)
    assert apply_task_answer(workspace, answered(workspace, task_type, payload, "first_mixed"), 2)["decided"]
    assert active(workspace) == [("same", A, B), ("different", C, D), ("different", A, C)]
    task_type, payload, _, _ = question(workspace, context)
    recorded = outcome(answered(workspace, task_type, payload, "second_mixed", "answer_conflict:y"))
    assert recorded["decided"] and [(c["kind"], c["a"], c["b"]) for c in recorded["constraints"]] == [("different", B, D)]


def test_unsure_records_nothing(workspace, context):
    task_type, payload, _, _ = question(workspace, context)
    before = active(workspace)
    assert apply_task_answer(workspace, answered(workspace, task_type, payload, "unsure"), 2) == {"constraints": 0, "decided": False}
    assert active(workspace) == before


def test_an_answer_already_taken_back_is_not_superseded_again(workspace, context):
    task_type, payload, same, _ = question(workspace, context)
    other = workspace.db.add_constraint("different", ["9/1/0"], ["9/2/0"], source="human", round_number=1)
    workspace.db.supersede_constraint(same, other)
    apply_task_answer(workspace, answered(workspace, task_type, payload, "same_wrong"), 2)
    old = [c for c in workspace.db.constraints(active_only=False) if c["id"] == same][0]
    assert old["superseded_by"] == other, "its provenance is kept"


# --------------------------------------------------------------------------- end to end, on a small scene
def reappears(workspace):
    """Someone tracked early (cameras 0, 1) and someone tracked later (cameras 0, 2, 3). A reviewer said the later
    one is the earlier one (re-identification) and, on other detections of the same two tracks, "different"."""
    sim = SceneBuilder(300, seed=1)
    first = sim.add_person(stationary((-100, -50), 300))
    later = sim.add_person(stationary((0, 100), 300, phase0=1))
    sim.see(first, ["0", "1"], 0, 100), sim.see(later, ["0", "2", "3"], 200, 300)
    scene = sim.build()
    scene.scene.workspace = SimpleNamespace(dataset=SimpleNamespace(
        cameras={camera.camera: SimpleNamespace(width=2048, height=1536) for camera in scene.scene.cameras}))

    def keys(who, camera, t):
        c, r = scene.endpoint(who, camera, t)
        return [scene.scene.cameras[c].detections.key(int(r))]

    groups = {"A": keys(later, "0", 210), "B": keys(first, "0", 90), "C": keys(later, "2", 250), "D": keys(first, "1", 50)}
    db = workspace.db
    db.add_constraint("same", groups["A"], groups["B"], source="human", round_number=1, detail={"task_type": "reidentify"})
    db.add_constraint("different", groups["C"], groups["D"], source="human", round_number=1, detail={"task_type": "reidentify"})
    return scene, first, later, groups


def solved_with_answers(workspace, scene):
    context = SimpleNamespace(db=workspace.db, log=lambda *a, **k: None)
    constraints, info = stage.load_constraints(context, scene.scene)
    solved = solve(scene.scene, RECIPE, constraints=constraints, **quiet)
    unknowns = stage.extract_unknowns(solved, info["resolved_keys"] | {"policy:review_short_identities"}, same=constraints.same)
    return solved, stage.answer_conflicts(workspace.db.constraints(), scene.scene, solved, unknowns["answer_conflict"])


def linked_track_at(solved, scene, who, camera, t):
    c, r = scene.endpoint(who, camera, t)
    return int(solved.linked_track_of_label[int(solved.labels.label[c][r])])


@pytest.mark.skipif(not HAVE_CALIBRATION, reason="standard calibration not available")
@pytest.mark.parametrize("choice", ["same_wrong", "different_wrong", "first_mixed"])
def test_the_answer_ends_the_contradiction(workspace, context, choice):
    scene, first, later, groups = reappears(workspace)
    solved, conflicts = solved_with_answers(workspace, scene)
    [unknown] = conflicts
    detail = unknown["detail"]
    assert detail["groups"] == groups and detail["shared"] == {"first": False, "second": False}
    assert unknown["subject"] == "answer_conflict:" + "|".join(group[0] for group in groups.values())
    assert linked_track_at(solved, scene, later, "0", 210) != linked_track_at(solved, scene, first, "0", 90), "the 'same' is held"
    task_type, payload = stage_tasks.contradiction_task(context, unknown)
    apply_task_answer(workspace, answered(workspace, task_type, payload, choice), 2)
    solved, conflicts = solved_with_answers(workspace, scene)
    assert not [u for u in conflicts if not u["detail"].get("not_askable")], "it is not asked again"
    one = linked_track_at(solved, scene, later, "0", 210) == linked_track_at(solved, scene, first, "0", 90)
    if choice == "same_wrong":
        assert not one and not conflicts
    elif choice == "different_wrong":
        assert one and not conflicts
        assert linked_track_at(solved, scene, later, "2", 250) == linked_track_at(solved, scene, first, "1", 50)
    else:  # the later track holds two people: A's detection and C's are kept apart
        assert linked_track_at(solved, scene, later, "0", 210) != linked_track_at(solved, scene, later, "2", 250) or conflicts

"""An applied answer closes its question - or what stands in its way is asked, not the question again.

The mechanisms found on the felix hour (experiments/reasks), each in a small scene:

* a person's "same" between two tracklets whose tracks share a camera for a few frames (a double detection while
  the single-camera tracker hands over) was dropped, and the tracklet was asked about again;
* "one person detected twice" / "two people" about a detection without a raw tracklet had no effect, and the same
  two poses were asked about again;
* the check after a solve: answered questions that are still open, human constraints the solution violates.

(The swap check's part is in test_swap_check.py.)
"""

from types import SimpleNamespace

import numpy as np
import pytest

from synthetic_scene import HAVE_CALIBRATION, SceneBuilder, stationary

from data_engine.config import RECIPE
from data_engine.solve import recover
from data_engine.solve.pipeline import Constraints, one_pose_test, solve
from data_engine.solve.tracks3d import triangulate_labels
from data_engine.stages import solve as stage
from data_engine.tasks.apply import outcome
from data_engine.workspace import Workspace

pytestmark = pytest.mark.skipif(not HAVE_CALIBRATION, reason="standard calibration not available")
T = 60
quiet = dict(log=lambda *args: None)


def label_of(solved, sim, pid, cam, t):
    c, r = sim.endpoint(pid, cam, t)
    return int(solved.labels.label[c][r])


# --------------------------------------------------------------------------- "same" across a double detection


def handover(second_at=(-100, -50), overlap=(28, 31)):
    """Person p in cameras 1 and 2 throughout. Camera 0 follows p with one raw tracklet until ``overlap[1]`` and with a
    second one from ``overlap[0]``: for the frames in between the camera holds two detections. The second
    raw tracklet is simulated as a "person" d standing at ``second_at`` - at p's own spot the two detections show
    one pose (the detector reported p twice); somewhere else they are two different poses."""
    sim = SceneBuilder(T, seed=1)
    p = sim.add_person(stationary((-100, -50), T))
    d = sim.add_person(stationary(second_at, T))
    sim.see(p, ["1", "2"]), sim.see(p, ["0"], 0, overlap[1]), sim.see(d, ["0"], overlap[0], T)
    return sim.build(), p, d


AT = {0: 10, 1: 45}  # a frame of camera 0's first tracklet (simulated person 0) and of its second (person 1)


def said_same(scene, p, d):
    """Two cross-camera answers, as on felix: each of camera 0's two tracklets is the person of cameras 1 and 2.
    (The machine keeps one tracklet of a camera per instant, so the first answer frees the other tracklet and that
    one is asked about next.)"""
    return Constraints(same=[([scene.endpoint(who, "0", AT[who])], [scene.endpoint(p, "1", AT[who]), scene.endpoint(p, "2", AT[who])])
                             for who in (p, d)])


def tracklet_labels(solved, scene, p, d):
    return [label_of(solved, scene, p, "0", AT[p]), label_of(solved, scene, d, "0", AT[d]), label_of(solved, scene, p, "1", 30)]


def test_a_same_is_applied_across_a_double_detection():
    scene, p, d = handover()
    solved = solve(scene.scene, RECIPE, constraints=said_same(scene, p, d), **quiet)
    assert len(set(tracklet_labels(solved, scene, p, d))) == 1  # both tracklets of camera 0 are in the person's track
    human = [entry for entry in solved.association.solution.accepted if entry.get("source") == "human"]
    assert any(entry.get("double_detections") for entry in human)
    assert not [entry for entry in solved.association.solution.blocked if entry.get("source") == "human"]
    held = stage.held_answers(solved)
    assert not held["pose_ownership"] and not held["answer_conflict"] and not held["atoms"]
    # the three frames with two detections of the person in camera 0 are reported as duplicates, one is used
    assert {c for c, _, _ in solved.duplicates} == {0} and len(solved.duplicates) == 3


def test_without_the_measurement_the_second_answer_was_dropped():
    """What happened before: one common frame in one camera, and the person's answer did nothing."""
    scene, p, d = handover()
    recipe = {**RECIPE, "association": {**RECIPE["association"], "double_detection": {"pose_tolerance": -1.0, "min_joints": 4}}}
    solved = solve(scene.scene, recipe, constraints=said_same(scene, p, d), **quiet)
    assert len(set(tracklet_labels(solved, scene, p, d))) == 2
    assert any(entry["reason"] == "human same vs same_camera_overlap" for entry in solved.association.solution.blocked)


def test_a_same_across_two_different_poses_is_applied_by_the_identity_step():
    """The association does not take the second tracklet into the track (two different poses of one camera at
    one instant are not one detection) - but who the tracklet shows was said by a person: the identity step joins
    it, it carries the linked track, and nothing is asked. Before, a single-camera tracklet never carried a linked track,
    whatever a person had said, and counted as free."""
    scene, p, d = handover(second_at=(-60, -50))  # 40 in to the side: clearly another pose in the shared frames
    solved = solve(scene.scene, RECIPE, constraints=said_same(scene, p, d), **quiet)
    labels = tracklet_labels(solved, scene, p, d)
    assert len(set(labels)) == 2  # two components: never forced into one
    blocked = [entry for entry in solved.association.solution.blocked if entry.get("source") == "human"]
    assert blocked and all(entry["reason"] == "human same vs same_camera_overlap" and entry["clash"] for entry in blocked)
    carries = stage.identified(scene.scene, solved)
    assert all(carries[label] for label in labels) and len({int(solved.linked_track_of_label[label]) for label in labels}) == 1
    tracklet = next(label for label in labels if label != labels[2])
    assert not stage.multi_camera(scene.scene, solved.labels)[tracklet]  # one camera only: it has the linked track from the answer
    held = stage.held_answers(solved)
    assert not held["pose_ownership"] and not held["answer_conflict"] and not held["atoms"]
    # "one person detected twice" about two detections of a shared frame takes the tracklet into the track itself
    twice = ([scene.endpoint(p, "0", 29)], [scene.endpoint(d, "0", 29)])
    answers = said_same(scene, p, d)
    answers.same.append(twice), answers.duplicate.append(twice)
    after = solve(scene.scene, RECIPE, constraints=answers, **quiet)
    assert len(set(tracklet_labels(after, scene, p, d))) == 1


def test_an_answer_nothing_could_apply_is_asked_about_as_pose_ownership():
    """Should the identity step not join the two tracks either, the two poses that stand in the way are the
    question - not the tracklet again."""
    scene, p, d = handover(second_at=(-60, -50))
    solved = solve(scene.scene, RECIPE, constraints=said_same(scene, p, d), **quiet)
    solved.links.accepted[:] = []  # as if the identity step had not applied the answer
    held = stage.held_answers(solved)
    [unknown] = held["pose_ownership"]
    detail = unknown["detail"]
    assert unknown["subject"].startswith("pose_ownership:") and detail["frames_shared"] == 3 and detail["held_answer"]
    camera = scene.scene.cameras[0]
    assert sorted(detail["keys"]) == sorted(camera.detections.key(int(scene.endpoint(who, "0", detail["t"])[1])) for who in (p, d))
    labels = tracklet_labels(solved, scene, p, d)
    free = p if labels[0] != labels[2] else d
    assert int(solved.labels.atom[0][scene.endpoint(free, "0", AT[free])[1]]) in held["atoms"]


def test_two_people_keeps_the_held_answer_out_as_a_contradiction_between_answers():
    scene, p, d = handover(second_at=(-60, -50))
    answers = said_same(scene, p, d)
    answers.different.append(([scene.endpoint(p, "0", 29)], [scene.endpoint(d, "0", 29)]))  # "two people" at t = 29
    solved = solve(scene.scene, RECIPE, constraints=answers, **quiet)
    labels = tracklet_labels(solved, scene, p, d)
    assert labels[0] != labels[1]  # a "different" is never joined over
    held = stage.held_answers(solved)
    assert not held["pose_ownership"]
    [conflict] = held["answer_conflict"]
    assert conflict["detail"]["conflict"] == "same_vs_different" and len(conflict["detail"]["keys"]) == 2


def test_one_pose_measures_every_shared_instant():
    scene, p, d = handover()
    camera = scene.scene.cameras[0]
    first, second = (int(camera.raw_tracklet[scene.endpoint(who, "0", t)[1]]) for who, t in ((p, 10), (d, 45)))
    rows = {first: scene.rows(p, "0"), second: scene.rows(d, "0")}
    atom_rows = [rows.get(atom, np.zeros(0, np.int64)) for atom in range(max(rows) + 1)]
    atom_camera = np.zeros(len(atom_rows), np.int16)
    one_pose = one_pose_test(scene.scene, atom_rows, atom_camera, RECIPE)
    assert one_pose(first, second) and one_pose(second, first)
    moved = camera.detections.keypoints.copy()
    row = scene.endpoint(d, "0", 30)[1]
    moved[row, :, :2] += 0.2 * (camera.detections.boxes[row, 3] - camera.detections.boxes[row, 1])  # one frame, 20% of the height
    camera.detections.keypoints = moved
    assert not one_pose(first, second)
    moved[row, :, 2] = 0.0  # ... or unreadable: a pair that cannot be measured does not pass
    assert not one_pose(first, second)


# --------------------------------------------------------------------------- pose ownership answers


def two_poses_one_spot():
    """Two components measured at one spot that share camera 0 (``merge_colocated`` refuses: pose ownership).
    As on felix, one of the two detections of camera 0 has no raw tracklet: it was attached by projection."""
    sim = SceneBuilder(T, seed=1)
    p = sim.add_person(stationary((-100, -50), T))
    d = sim.add_person(stationary((-99, -50), T, phase0=0.1))
    sim.see(p, ["0", "1", "2"]), sim.see(d, ["0", "3", "5"])
    scene = sim.build()
    label = [np.where(c.kept, scene.gt[c.index], -1).astype(np.int32) for c in scene.scene.cameras]
    atom = [c.raw_tracklet.copy() for c in scene.scene.cameras]
    atom[0][scene.rows(d, "0")] = -1
    labels = recover.Labels(label, atom)
    frames, _ = triangulate_labels(scene.scene, labels.label, RECIPE)
    pair = ([scene.endpoint(p, "0", 30)], [scene.endpoint(d, "0", 30)])
    return scene, labels, frames, pair


def test_pose_ownership_is_asked_while_nobody_answered():
    scene, labels, frames, _ = two_poses_one_spot()
    [refused] = recover.merge_colocated(scene.scene, labels, frames)
    assert refused["merged"] is False and refused["reason"] == "same_camera_overlap"


def test_one_person_twice_merges_the_two_tracks_although_a_detection_has_no_raw_tracklet():
    scene, labels, frames, pair = two_poses_one_spot()
    labels.said_duplicate = [pair]
    [merged] = recover.merge_colocated(scene.scene, labels, frames)
    assert merged["merged"] is True and merged["human_duplicate"] is True
    assert scene.report(labels.label)["components"] == 1
    frames, duplicates = triangulate_labels(scene.scene, labels.label, RECIPE)
    assert len(duplicates) == T and not recover.merge_colocated(scene.scene, labels, frames)  # nothing left to ask


def test_two_people_closes_the_question_for_good():
    scene, labels, frames, pair = two_poses_one_spot()
    labels.said_different = [pair]
    [refused] = recover.merge_colocated(scene.scene, labels, frames)
    assert refused["merged"] is False and refused["reason"] == "human_different"  # not a pose-ownership question
    labels.said_duplicate = [pair]  # a "different" is never weakened, whatever else was said
    assert recover.merge_colocated(scene.scene, labels, frames)[0]["reason"] == "human_different"


def test_a_detection_called_someone_else_is_not_attached_to_that_track_by_projection():
    sim = SceneBuilder(T, seed=1)
    p = sim.add_person(stationary((-100, -50), T))
    sim.see(p, ["0", "1", "2"])
    scene = sim.build()
    label = [np.where(c.kept, scene.gt[c.index], -1).astype(np.int32) for c in scene.scene.cameras]
    atom = [c.raw_tracklet.copy() for c in scene.scene.cameras]
    loose = scene.rows(p, "2")
    label[2][loose], atom[2][loose] = -1, -1  # camera 2's detections are untracked and free
    frames, _ = triangulate_labels(scene.scene, label, RECIPE)
    flagged = (2, int(loose[30]))
    labels = recover.Labels([x.copy() for x in label], [x.copy() for x in atom],
                            said_different=[([flagged], [scene.endpoint(p, "0", 30)])])
    attached = recover.projection_attach(scene.scene, labels, frames)
    assert attached["rows_attached"] == len(loose) - 1
    assert labels.label[2][flagged[1]] == -1 and labels.label[2][loose[10]] == p


# --------------------------------------------------------------------------- the check after a solve


class Detections:
    def lookup(self, key):
        return np.array([10.0, 20.0, 110.0, 220.0, 0.9]), None


@pytest.fixture()
def workspace(tmp_path):
    ws = Workspace("x", root=tmp_path)
    yield ws
    ws.db.close()


def applied(db, task_type, subject, payload, answer, constraints=()):
    task_id = db.add_task(task_type, subject, payload, priority=1.0, round_number=0)
    db.answer_task(task_id, answer, "tester")
    db.set_task_status(task_id, "applied", applied_round=1)
    for kind, a, b, detail in constraints:
        db.add_constraint(kind, a, b, source="human", round_number=1, task_id=task_id, detail=detail)
    return task_id


def keys_of(scene, endpoints):
    return [scene.scene.cameras[c].detections.key(int(r)) for c, r in endpoints]


def cross_view_payload(reference, candidate, more=0):
    return {"ui": "reference_candidates", "answer_model": 2, "mode": "match", "more_candidates": more,
            "reference": {"id": "A", "panels": [{"highlight": [key]} for key in reference]}, "reference_keys": reference,
            "candidates": [{"id": "B", "keys": candidate, "panels": [{"highlight": [key]} for key in candidate]}]}


def test_the_check_lists_an_answered_question_that_is_open_again_and_the_constraint_behind_it(workspace):
    scene, p, d = handover(second_at=(-60, -50))
    answers = said_same(scene, p, d)
    before = solve(scene.scene, RECIPE, **quiet)  # a solution in which the answers had no effect
    labels = tracklet_labels(before, scene, p, d)
    free = 0 if labels[0] != labels[2] else 1  # the answer about this tracklet of camera 0
    reference, candidate = (keys_of(scene, side) for side in answers.same[free])
    task = applied(workspace.db, "cross_view_match", f"association:{reference[0]}", cross_view_payload(reference, candidate),
                   {"candidates": {"B": "same"}}, [("same", reference, candidate, {"task_type": "cross_view_match"})])
    unknowns = {"association": [{"subject": f"association:{reference[0]}", "severity": 1.0,
                                 "detail": {"reference_keys": reference, "candidates": [{"why_open": "same_camera_overlap"}]}}]}
    check = stage.answer_check(workspace.db, scene.scene, before, unknowns)
    assert check["still_open"]["count"] == 1 and check["still_open"]["by_kind"] == {"association": 1}
    [entry] = check["still_open"]["items"]
    assert entry["task"] == task and entry["type"] == "cross_view_match" and "single-camera piece without identity" in entry["why"]
    assert check["constraints"]["violated"] == 1 and check["constraints"]["by_kind"] == {"same": 1}
    # the same question under another subject, anchored on a detection the reference showed, is the same question
    unknowns["association"][0]["subject"] = "association:0/1/1"
    assert stage.answer_check(workspace.db, scene.scene, before, unknowns)["still_open"]["count"] == 1
    # with the answers applied the tracklet carries the person's linked track: nothing answered is open, nothing violated
    solved = solve(scene.scene, RECIPE, constraints=answers, **quiet)
    check = stage.answer_check(workspace.db, scene.scene, solved, {"association": []})
    assert check["still_open"]["count"] == 0 and check["constraints"] == {"checked": 1, "violated": 0, "by_kind": {}, "items": []}


def test_a_question_the_answer_left_open_is_not_a_discrepancy(workspace):
    scene, p, d = handover()
    solved = solve(scene.scene, RECIPE, **quiet)
    reference, candidate = keys_of(scene, [scene.endpoint(d, "0", 45)]), keys_of(scene, [scene.endpoint(p, "1", 45)])
    unknowns = {"association": [{"subject": f"association:{reference[0]}", "severity": 1.0, "detail": {"reference_keys": reference}}]}
    for answer, more, why in (({"candidates": {"B": "unsure"}}, 0, "unsure"),
                              ({"candidates": {"B": "different"}}, 3, "further candidates")):
        task = applied(workspace.db, "cross_view_match", f"association:{reference[0]}", cross_view_payload(reference, candidate, more), answer)
        check = stage.answer_check(workspace.db, scene.scene, solved, unknowns)
        assert check["still_open"]["count"] == 0 and check["left_open"]["count"] == 1
        assert why in check["left_open"]["items"][-1]["why"]
        workspace.db.set_task_status(task, "superseded")


def test_violated_constraints_by_kind():
    scene, p, d = handover(second_at=(-60, -50))
    solved = solve(scene.scene, RECIPE, **quiet)  # p is one track; d's tracklet of camera 0 is a track of its own
    key = lambda who, cam, t: keys_of(scene, [scene.endpoint(who, cam, t)])  # noqa: E731
    rows = [
        {"id": 1, "kind": "same", "a": key(p, "0", 10), "b": key(p, "1", 10), "detail": {}, "task_id": 7},  # honoured
        {"id": 2, "kind": "same", "a": key(d, "0", 45), "b": key(p, "1", 45), "detail": {}, "task_id": 7},  # two tracks
        {"id": 3, "kind": "different", "a": key(p, "0", 10), "b": key(p, "2", 10), "detail": {"image_flag": "other_person"}, "task_id": 8},
        {"id": 4, "kind": "different", "a": key(d, "0", 45), "b": key(p, "2", 45), "detail": {}, "task_id": 8},  # honoured
        {"id": 5, "kind": "not_person", "a": key(p, "1", 20), "b": [], "detail": {"scope": "detection"}, "task_id": 9},
        {"id": 6, "kind": "duplicate", "a": key(p, "0", 29), "b": key(d, "0", 29), "detail": {}, "task_id": 9},
        {"id": 7, "kind": "undeterminable", "a": key(p, "0", 10), "b": [], "detail": {}, "task_id": 9},  # nothing to violate
        {"id": 8, "kind": "same", "a": ["9/1/1"], "b": key(p, "1", 45), "detail": {}, "task_id": 9},  # not a detection: not judged
    ]
    found = stage.violated_constraints(rows, scene.scene, solved)
    assert found["checked"] == 6 and found["violated"] == 4
    assert found["by_kind"] == {"same": 1, "different (someone else flag)": 1, "not_person": 1, "duplicate": 1}
    assert [item["id"] for item in found["items"]] == [2, 3, 5, 6]


def test_outcome_reads_an_answer_without_recording_it():
    reference, candidate = ["0/10/0"], ["1/10/0"]
    task = lambda answer, more=0: {"id": 1, "type": "cross_view_match", "subject": "s", "answer": answer,  # noqa: E731
                                   "payload": cross_view_payload(reference, candidate, more)}
    same = outcome(task({"candidates": {"B": "same"}}))
    assert same["decided"] and [c["kind"] for c in same["constraints"]] == ["same"]
    assert not outcome(task({"candidates": {"B": "unsure"}}))["decided"]
    assert not outcome(task({"candidates": {"B": "different"}}, more=2))["decided"]  # further candidates follow
    closed = outcome(task({"candidates": {"B": "different"}}))
    assert closed["decided"] and [c["kind"] for c in closed["constraints"]] == ["different", "undeterminable"]


def test_someone_else_in_a_triage_settles_the_triage_of_that_image(workspace):
    """"Someone else" is a clean detection of another person: its tracklet is not asked about as "a real person?" again."""
    scene, p, d = handover()
    flagged, rest = keys_of(scene, [scene.endpoint(d, "0", 45)]), keys_of(scene, [scene.endpoint(p, "0", 10)])
    workspace.db.add_constraint("different", flagged, rest, source="human", round_number=1,
                                detail={"task_type": "detection_triage", "image_flag": "other_person"})
    workspace.db.add_constraint("different", rest, flagged, source="human", round_number=1,
                                detail={"task_type": "reidentify", "image_flag": "other_person"})
    context = SimpleNamespace(db=workspace.db)
    _, info = stage.load_constraints(context, scene.scene)
    assert info["resolved_keys"] == set(flagged) == info["closed"]["piece"] and not info["closed"]["start"]
    # which question a closing answer closes: the tracklet's ("real person", "none of the tracked people") or the
    # track's start ("nobody tracked before") - a swap check's "neither" closes neither of the two
    for task_type, reason, key in (("detection_triage", "single_view_person", "0/1/0"), ("cross_view_match", "none_of_candidates", "0/2/0"),
                                   ("reidentify", "no_predecessor", "0/3/0"), ("swap_check", "neither_candidate", "0/4/0")):
        workspace.db.add_constraint("undeterminable", [key], None, source="human", round_number=1,
                                    detail={"task_type": task_type, "reason": reason})
    _, info = stage.load_constraints(context, scene.scene)
    assert info["closed"] == {"piece": set(flagged) | {"0/1/0", "0/2/0"}, "start": {"0/3/0"}}
    assert {"0/1/0", "0/2/0", "0/3/0", "0/4/0"} <= info["resolved_keys"]


# --------------------------------------------------------------------------- which questions are open


def asked_about(scene, unknowns, who) -> list[str]:
    """Kinds of the open cross-camera / triage questions about camera 0's tracklet of ``who``."""
    camera = scene.scene.cameras[0]
    mine = {camera.detections.key(int(row)) for row in scene.rows(who, "0")}
    return [kind for kind in ("association", "unassigned") for unknown in unknowns[kind]
            if mine & set(unknown["detail"].get("reference_keys") or [])]


def test_the_tracklet_a_person_assigned_is_not_asked_about_again():
    scene, p, d = handover(second_at=(-60, -50))
    scene.scene.workspace = SimpleNamespace(dataset=SimpleNamespace(
        cameras={camera.camera: SimpleNamespace(width=2048, height=1536) for camera in scene.scene.cameras}))
    machine = solve(scene.scene, RECIPE, **quiet)
    free = p if label_of(machine, scene, p, "0", AT[p]) != label_of(machine, scene, p, "1", 30) else d
    assert asked_about(scene, stage.extract_unknowns(machine, set()), free), "setup: the free piece is asked about"
    solved = solve(scene.scene, RECIPE, constraints=said_same(scene, p, d), **quiet)
    unknowns = stage.extract_unknowns(solved, set())
    assert not asked_about(scene, unknowns, p) and not asked_about(scene, unknowns, d)
    assert not [unknown for unknown in unknowns["pose_ownership"] if unknown["detail"].get("held_answer")]
    assert not unknowns["answer_conflict"]


def test_a_track_whose_join_is_held_by_a_different_is_listed_as_a_conflict_and_not_asked_about_again():
    """Re-identification: "A is the earlier person B" and, about other detections of the same two tracks,
    "different people". The different stands, the join is held - and "who is A?" is not asked a second time."""
    sim = SceneBuilder(300, seed=1)
    first = sim.add_person(stationary((-100, -50), 300))
    later = sim.add_person(stationary((0, 100), 300, phase0=1))
    sim.see(first, ["0", "1"], 0, 100), sim.see(later, ["0", "2", "3"], 200, 300)
    scene = sim.build()
    scene.scene.workspace = SimpleNamespace(dataset=SimpleNamespace(
        cameras={camera.camera: SimpleNamespace(width=2048, height=1536) for camera in scene.scene.cameras}))
    a, b = [scene.endpoint(later, "0", 210)], [scene.endpoint(first, "0", 90)]
    alone = solve(scene.scene, RECIPE, **quiet)
    asked = stage.extract_unknowns(alone, {"policy:review_short_identities"})["identity_link"]
    assert [u for u in asked if "policy" not in u["detail"]], "setup: who the later track is, is asked"
    same = [(a, b)]
    different = [([scene.endpoint(later, "2", 250)], [scene.endpoint(first, "1", 50)])]
    solved = solve(scene.scene, RECIPE, constraints=Constraints(same=same, across_time=same, different=different), **quiet)
    assert solved.links.conflicts and solved.links.conflicts[0]["kind"] == "different"
    unknowns = stage.extract_unknowns(solved, {"policy:review_short_identities"}, same=same)
    [conflict] = unknowns["answer_conflict"]
    camera = scene.scene.cameras[0]
    assert set(conflict["detail"]["keys"]) == {camera.detections.key(int(a[0][1])), camera.detections.key(int(b[0][1]))}
    assert not [u for u in unknowns["identity_link"] if "policy" not in u["detail"]]


def lone_person(fragment=None):
    """Someone only camera 0 sees (nothing to associate with), next to a person three cameras see."""
    sim = SceneBuilder(T, seed=1)
    p = sim.add_person(stationary((-100, -50), T))
    q = sim.add_person(stationary((150, 0), T, phase0=2))
    sim.see(p, ["0", "1", "2"]), sim.see(q, ["0"], fragment=fragment)
    scene = sim.build()
    scene.scene.workspace = SimpleNamespace(dataset=SimpleNamespace(
        cameras={camera.camera: SimpleNamespace(width=2048, height=1536) for camera in scene.scene.cameras}))
    return scene, q


def open_about(scene, solved, who, resolved=frozenset()):
    unknowns = stage.extract_unknowns(solved, set(resolved))
    return asked_about(scene, unknowns, who), unknowns


def test_a_closing_answer_holds_when_the_tracklets_are_cut_differently():
    """The question is recognised by a few representative detections of its tracklet. After another solve cut the
    tracklets differently those are other detections - the judged one still lies in the tracklet: not asked again."""
    scene, q = lone_person()
    solved = solve(scene.scene, RECIPE, **quiet)
    asked, unknowns = open_about(scene, solved, q)
    assert asked, "setup: the single-camera person is asked about"
    camera = scene.scene.cameras[0]
    shown = {key for kind in ("association", "unassigned") for unknown in unknowns[kind]
             for key in (unknown["detail"].get("reference_keys") or []) + (unknown["detail"].get("member_keys") or [])}
    other = next(camera.detections.key(int(row)) for row in scene.rows(q, "0") if camera.detections.key(int(row)) not in shown)
    assert not open_about(scene, solved, q, {other})[0]  # a judged detection that is not one of the representatives


def test_an_answer_about_one_tracklet_covers_the_chain_of_someone_who_stays_in_place():
    scene, q = lone_person(fragment=30)  # the same box in two consecutive single-camera tracklets
    solved = solve(scene.scene, RECIPE, **quiet)
    each = {"policy:review_individually:0"}  # (nobody is tracked in that part of the image: asked tracklet by tracklet)
    asked, unknowns = open_about(scene, solved, q, each)
    assert asked == ["unassigned"] and unknowns["unassigned"][0]["detail"]["pieces"] == 2, "setup: one question for the chain"
    camera = scene.scene.cameras[0]
    first_tracklet = camera.detections.key(int(scene.rows(q, "0", 0, 30)[7]))
    assert not open_about(scene, solved, q, each | {first_tracklet})[0]  # ... the second tracklet is not asked about alone

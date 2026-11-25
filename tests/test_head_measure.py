"""The head measure (solve/head.py): which detections are head, what a question puts at stake, how far the head
is settled and how many people the linked tracks could be.

Nothing here changes a label: the measure says how far people are settled.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from data_engine.config import RECIPE
from data_engine.solve import head as head_module
from data_engine.solve.scene import CameraScene, Scene
from data_engine.store import CameraDetections

SIZE = (1920, 1080)
T = 400
HEAD = RECIPE["head"]


def person(x=500.0, y=300.0, height=300.0, joints=17):
    box = np.array([x, y, x + height / 3, y + height, 0.9], np.float32)
    points = np.zeros((17, 3), np.float32)
    points[:, 0], points[:, 1] = x + height / 6, np.linspace(y + 5, y + height - 5, 17)
    points[:joints, 2] = 0.9
    return box, points


def build(tracks):
    """tracks: [(cameras, t0, t1, x, component, linked track, atom)] -> (scene, view). One detection per camera and
    instant of each track; detection keys are "<camera>/<t>/<position at that instant>"."""
    cameras, component, linked_track, atom = [], [], [], []
    for index in range(2):
        entries = sorted(((t, x, comp, who, tracklet) for cams, t0, t1, x, comp, who, tracklet in tracks if index in cams
                          for t in range(t0, t1)), key=lambda entry: (entry[0], entry[1]))
        t = np.array([entry[0] for entry in entries], np.int32)
        boxes = np.array([person(x=entry[1])[0] for entry in entries], np.float32).reshape(-1, 5)
        points = np.array([person(x=entry[1])[1] for entry in entries], np.float32).reshape(-1, 17, 3)
        start = np.searchsorted(t, np.arange(T + 1)).astype(np.int64)
        detections = CameraDetections(str(index), T, start, boxes, points, np.ones(T, bool))
        cameras.append(CameraScene(index, str(index), None, detections, np.ones(len(t), bool), np.zeros(len(t), np.int32), t,
                                   start.copy(), np.arange(len(t))))
        component.append(np.array([entry[2] for entry in entries], np.int64))
        linked_track.append(np.array([entry[3] for entry in entries], np.int64))
        atom.append(np.array([entry[4] for entry in entries], np.int64))
    workspace = SimpleNamespace(dataset=SimpleNamespace(cameras={
        camera.camera: SimpleNamespace(width=SIZE[0], height=SIZE[1]) for camera in cameras}))
    scene = Scene(workspace, cameras, np.zeros((T, 2), np.int32), np.arange(T) / 10.0, 0.3)
    return scene, head_module.View(scene, component, linked_track, atom)


# P: both cameras, 0..199. Q: both cameras, 200..399 (starts inside the recording). R: both cameras, 0..99, its box
# cut by the image border. S: camera 0 only, 0..49 (a single-camera tracklet, no linked track).
TRACKS = [((0, 1), 0, 200, 500.0, 0, 0, 10), ((0, 1), 200, 400, 900.0, 1, 1, 11), ((0, 1), 0, 100, 0.0, 2, 2, 12),
          ((0,), 0, 50, 1300.0, 3, -1, 13)]


@pytest.fixture()
def solution():
    scene, view = build(TRACKS)
    table = head_module.table(view, RECIPE["link_ranking"])
    return SimpleNamespace(scene=scene, view=view, table=table, index=head_module.Index(view, table))


def test_head_is_a_clear_view_seen_by_two_cameras_and_a_cut_box_never_is(solution):
    reason = solution.table.reason
    assert reason["head"] == 800, "P and Q in both cameras"
    assert reason["single_view"] == 50 and reason["border_cut"] == 200, "S is seen by one camera; R's box is cut"
    assert sum(reason.values()) == sum(int(used.sum()) for used in solution.table.used) == 1050
    assert solution.index.counts(0) == (400, 400) and solution.index.counts(2) == (200, 0)
    assert solution.index.counts(1, 200, 249) == (100, 100), "a time window of an identity"


def test_every_unknown_gets_its_head_detections_at_stake_and_a_class(solution):
    unknowns = {
        "identity_link": [{"subject": "identity_link:0/200/0", "detail": {"reference_keys": ["0/200/0"]}},
                          {"subject": "identity_link:0/0/0", "detail": {"reference_keys": ["0/0/0"]}}],  # R: cut, no head
        "identity_swap": [{"subject": "identity_swap:0/190/0", "detail": {"reference_keys": ["0/190/0"], "after_a_keys": ["0/195/0"],
                                                                         "after_b_keys": ["1/210/0"], "t": 190, "span_t": [190, 200]}}],
        "unassigned": [{"subject": "unassigned:0/0/2", "detail": {"member_keys": ["0/10/2"]}},
                       {"subject": "unassigned:short:0", "detail": {"policy_question": True}}],
        "association": [{"subject": "association:0/0/2", "detail": {"reference_keys": ["0/5/2"]}}],
        "alignment": [{"subject": "alignment:0", "detail": {}}],
    }
    named = head_module.annotate(unknowns, solution.view, solution.table, HEAD, solution.index)
    link, cut = (unknown["detail"]["head"] for unknown in unknowns["identity_link"])
    assert link == {"n_head": 400, "n_stake": 400, "share": 1.0, "class": "head"}, "the whole identity in question"
    assert cut["class"] == "tail" and cut["n_head"] == 0 and cut["n_stake"] == 200
    swap = unknowns["identity_swap"][0]["detail"]["head"]
    assert swap["class"] == "tail", "identities of 20 s are not long ones"
    assert swap["n_head"] == 20 + 400, "P's last second and Q, from the moment on"
    tracklet = unknowns["unassigned"][0]["detail"]
    assert tracklet["head"] == {"n_head": 0, "n_stake": 50, "share": 0.0, "class": "tail"}
    assert tracklet["triage"]["detections"] == 50 and tracklet["triage"]["border_cut_share"] == 0.0
    assert unknowns["unassigned"][1]["detail"]["head"]["class"] == "policy" == unknowns["alignment"][0]["detail"]["head"]["class"]
    assert unknowns["association"][0]["detail"]["head"]["class"] == "tail"
    assert named == {"unsettled": {0, 1, 2}, "open_head": {1}}, "the identities open identity questions are about"


def test_a_swap_between_long_linked_tracks_is_a_head_question(solution, monkeypatch):
    unknowns = {"identity_swap": [{"subject": "identity_swap:0/190/0", "detail": {
        "reference_keys": ["0/190/0"], "after_b_keys": ["1/210/0"], "span_t": [190, 200]}}]}
    head_module.annotate(unknowns, solution.view, solution.table, {**HEAD, "long_identity_s": 15.0}, solution.index)
    assert unknowns["identity_swap"][0]["detail"]["head"]["class"] == "head"


def test_a_single_camera_tracklet_cut_by_the_border_says_so():
    scene, view = build([((0, 1), 0, 100, 500.0, 0, 0, 10), ((0,), 0, 40, 0.0, 1, -1, 11)])
    table = head_module.table(view, RECIPE["link_ranking"])
    unknowns = {"unassigned": [{"subject": "unassigned:0/0/0", "detail": {"member_keys": ["0/3/0"]}}]}
    head_module.annotate(unknowns, view, table, HEAD)
    assert unknowns["unassigned"][0]["detail"]["triage"]["border_cut_share"] == 1.0


def test_coverage_is_the_head_in_linked_tracks_no_open_identity_question_is_about(solution):
    named = {"unsettled": {1}, "open_head": {1}}
    found = head_module.coverage(solution.index, solution.table, named, HEAD, {"lower": 2, "upper": 3})
    assert found["head"] == 800 and found["settled"] == 400 and found["settled_share"] == 0.5
    assert found["open_head_share"] == 0.5 and found["open_other_share"] == 0.0
    assert found["identities"] == 3 and found["identities_settled"] == 2
    assert found["in_identities_of"] == {"60s": 0.0, "300s": 0.0, "1200s": 0.0}, "nobody is tracked for a minute here"
    assert found["in_largest"] == {"2 (people, lower bound)": 1.0, "3 (people, upper bound)": 1.0}
    everything = head_module.coverage(solution.index, solution.table, {"unsettled": set(), "open_head": set()}, HEAD)
    assert everything["settled_share"] == 1.0, "a short track is settled once no question is about it"


def measured(tracks):
    """(linked track, t, root in inches) of [(linked track, t0, t1, x_m)]."""
    linked_track, t, root = [], [], []
    for who, t0, t1, x in tracks:
        for instant in range(t0, t1):
            linked_track.append(who), t.append(instant), root.append([x / 0.0254, 0.0, 40.0])
    return np.array(linked_track), np.array(t), np.array(root, np.float64)


def test_the_people_range_is_the_linked_tracks_at_most_and_the_fewest_chains_at_least(solution):
    # P then Q at the same spot can be one person; R is measured 5 m from P at the same time: somebody else
    tracks = measured([(0, 0, 200, 0.0), (1, 200, 400, 0.0), (2, 0, 100, 5.0)])
    found = head_module.people_range(solution.index, tracks, [], RECIPE)
    assert (found["lower"], found["upper"]) == (2, 3) and found["pairs"]["measured_apart"] == 1
    assert found["at_once_max"] == 2 and found["identities_with_head"] == 2
    # a reviewer's "different" takes a way of being one person away: the range narrows from below
    said = head_module.people_range(solution.index, tracks, [(0, 1), (2, 1)], RECIPE)
    assert (said["lower"], said["upper"]) == (3, 3) and said["pairs"]["called_different"] == 2


def test_a_track_that_starts_out_of_reach_of_where_another_ended_is_another_person(solution):
    near = measured([(0, 0, 200, 0.0), (1, 200, 400, 2.0), (2, 0, 100, 5.0)])
    far = measured([(0, 0, 200, 0.0), (1, 200, 400, 60.0), (2, 0, 100, 5.0)])  # 60 m in a tenth of a second
    assert head_module.people_range(solution.index, near, [], RECIPE)["lower"] == 2
    found = head_module.people_range(solution.index, far, [], RECIPE)
    assert found["pairs"]["out_of_reach"] == 1
    assert found["lower"] == 2, "Q can still be R, who ended 10 s earlier: someone can come back"


def test_a_group_leaving_and_a_group_arriving_are_not_assumed_to_be_the_same_number_of_people():
    # four people at once, all leave; four others arrive later: at least 4, at most 8 - no fixed count is assumed
    tracks = [((0, 1), 0, 100, 300.0 + 250 * k, k, k, k) for k in range(4)] + \
             [((0, 1), 200, 300, 300.0 + 250 * k, 4 + k, 4 + k, 4 + k) for k in range(4)]
    scene, view = build(tracks)
    index = head_module.Index(view, head_module.table(view, RECIPE["link_ranking"]))
    positions = measured([(k, 0, 100, 2.0 * k) for k in range(4)] + [(4 + k, 200, 300, 2.0 * k) for k in range(4)])
    found = head_module.people_range(index, positions, [], RECIPE)
    assert (found["lower"], found["upper"], found["at_once_max"]) == (4, 8, 4)
    answered = head_module.people_range(index, positions, [(a, 4 + b) for a in range(4) for b in range(4)], RECIPE)
    assert answered["lower"] == 8, "'none of the earlier people' for every arrival: eight people"


def test_measure_fills_the_block_the_solve_stage_writes(solution):
    unknowns = {"identity_link": [{"subject": "identity_link:0/200/0", "detail": {"reference_keys": ["0/200/0"]}}],
                "unassigned": [{"subject": "unassigned:0/0/2", "detail": {"member_keys": ["0/10/2"]}}]}
    tracks = measured([(0, 0, 200, 0.0), (1, 200, 400, 0.0), (2, 0, 100, 5.0)])
    different = [([(0, 0)], [(0, int(np.flatnonzero(solution.view.linked_track[0] == 1)[0]))])]  # a detection of P against one of Q
    found = head_module.measure(solution.view, unknowns, tracks, different, RECIPE)
    assert found["settled_share"] == 0.5 and found["open_head_unknowns"] == 1
    assert found["people"]["lower"] == 2 and found["people"]["pairs"]["called_different"] == 1
    assert found["open_unknowns"]["head"]["by_kind"] == {"identity_link": 1} and found["open_unknowns"]["tail"]["unknowns"] == 1
    assert unknowns["identity_link"][0]["detail"]["head"]["class"] == "head"


# --------------------------------------------------------------------------- in the solve stage
def test_the_solve_stage_measures_the_head_of_a_real_solve(tmp_path):
    import json

    from synthetic_scene import HAVE_CALIBRATION, IMG_H, IMG_W, SceneBuilder, stationary

    if not HAVE_CALIBRATION:
        pytest.skip("standard calibration not available")
    from data_engine.solve.pipeline import Constraints, solve
    from data_engine.stages import solve as solve_stage

    sim = SceneBuilder(80, seed=1)
    first, second = sim.add_person(stationary((-100, -50), 80)), sim.add_person(stationary((60, 40), 80))
    sim.see(first, ["0", "1", "2"])
    sim.see(second, ["0", "1", "2"], 20, 80)
    scene = sim.build()
    constraints = Constraints()
    solved = solve(scene.scene, RECIPE, constraints=constraints, log=lambda *args: None)
    solved.scene.workspace = SimpleNamespace(dataset=SimpleNamespace(cameras={
        camera.camera: SimpleNamespace(width=IMG_W, height=IMG_H) for camera in solved.scene.cameras}))
    (tmp_path / "solve.json").write_text(json.dumps({"events": []}), encoding="utf-8")
    context = SimpleNamespace(workspace=SimpleNamespace(round_dir=lambda number: tmp_path), round=3, log=lambda *args, **kwargs: None)
    key = scene.scene.cameras[0].detections.key(scene.endpoint(second, "0", 20)[1])
    unknowns = {"identity_link": [{"subject": f"identity_link:{key}", "severity": 1.0, "detail": {"reference_keys": [key]}}]}
    found = solve_stage.head_measure(context, solved, unknowns, constraints)
    assert found["people"] == json.loads((tmp_path / "solve.json").read_text(encoding="utf-8"))["head"]["people"]
    assert (found["people"]["lower"], found["people"]["upper"]) == (2, 2), "two people measured apart at the same time"
    assert found["head"] > 0 and 0.0 < found["settled_share"] < 1.0, "the second person's start is an open question"
    assert unknowns["identity_link"][0]["detail"]["head"]["n_stake"] == 180

    def broken(*args, **kwargs):
        raise RuntimeError("no")
    original, head_module.measure = head_module.measure, broken
    try:
        assert solve_stage.head_measure(context, solved, unknowns, constraints) is None, "it never fails the solve"
    finally:
        head_module.measure = original

"""Reviewer answers as hints for Autofit, and the two passes as one evidence id (autofit_hints.py)."""
from __future__ import annotations

import numpy as np
from test_link_ranking import camera_of, person, scene_of

from data_engine import autofit_hints
from data_engine.config import RECIPE
from data_engine.stages import solve as solve_stage

REPLAY = RECIPE["autofit_replay"]


def scene_with(first, second=None):
    """Camera 0: the detections given (one raw tracklet unless told otherwise). Camera 1: one person, frames 0..59."""
    cameras = [camera_of(first, index=0), camera_of(second or [(t, *person(x=900.0)) for t in range(60)], index=1)]
    cameras[0].raw_tracklet = np.zeros(len(cameras[0].t), np.int32)
    cameras[1].raw_tracklet = np.full(len(cameras[1].t), 5, np.int32)
    return scene_of(cameras)


def key(scene, camera, row):
    return scene.cameras[camera].detections.key(row)


def answer(kind, a, b=None, **detail):
    return {"kind": kind, "a": a, "b": b or [], "detail": detail, "source": "human"}


def alone(frames=60):
    return [(t, *person()) for t in range(frames)]


def test_a_statement_covers_the_safe_range_of_its_raw_tracklet():
    """Clear of other boxes from frame 0 to 29; at frame 30 someone walks into the box."""
    crowded = []
    for t in range(60):
        crowded.append((t, *person()))
        if 30 <= t < 40:
            crowded.append((t, *person(x=540.0)))
    scene = scene_with(crowded)
    camera = scene.cameras[0]
    camera.raw_tracklet = np.where(camera.detections.boxes[:, 0] < 520, 0, 1).astype(np.int32)
    judged = int(np.flatnonzero((camera.t == 10) & (camera.raw_tracklet == 0))[0])
    arrays, summary = autofit_hints.build(scene, [answer("different", [key(scene, 0, judged)], [key(scene, 1, 10)])], REPLAY)
    group = arrays["group_0"]
    mine = np.flatnonzero(group == group[judged])
    assert sorted(camera.t[mine]) == list(range(30)), "up to, not into, the frames where another box overlaps"
    assert summary["different_pairs"] == 1 and summary["groups"] == 2
    assert tuple(arrays["different"][0]) == tuple(sorted((int(group[judged]), int(arrays["group_1"][10]))))
    # a detection that is itself overlapped has no range: the statement holds for it alone
    inside = int(np.flatnonzero((camera.t == 33) & (camera.raw_tracklet == 0))[0])
    arrays, _ = autofit_hints.build(scene, [answer("different", [key(scene, 0, inside)], [key(scene, 1, 33)])], REPLAY)
    assert int((arrays["group_0"] >= 0).sum()) == 1


def test_a_range_stops_at_a_gap_and_at_a_confirmed_cut():
    gapped = [(t, *person()) for t in range(60) if not 20 <= t < 30]  # ten frames missing
    scene = scene_with(gapped)
    row = int(np.flatnonzero(scene.cameras[0].t == 5)[0])
    arrays, _ = autofit_hints.build(scene, [answer("different", [key(scene, 0, row)], [key(scene, 1, 5)])], REPLAY)
    assert sorted(scene.cameras[0].t[arrays["group_0"] >= 0]) == list(range(20))
    # a reviewer confirmed that the raw tracklet changes person at frame 40 (window 2): nothing is spread across it
    scene = scene_with(alone())
    cut = answer("split", [key(scene, 0, 30)], [key(scene, 0, 40)])
    arrays, summary = autofit_hints.build(scene, [cut], REPLAY)
    group = arrays["group_0"]
    assert set(group[:40]) == {group[30]} and set(group[40:]) == {group[40]} and group[30] != group[40]
    assert summary["different_pairs"] == 1, "the two sides of the cut are different people"


def test_rejected_detections_are_left_out_and_same_answers_share_a_group():
    scene = scene_with(alone())
    answers = [answer("not_person", [key(scene, 0, 3)], scope="detection", problem="mixed_pose"),
               answer("bad_pose", [key(scene, 0, 7)]),
               answer("not_person", [key(scene, 1, 0)], problem="not_person"),  # judged from samples: its whole raw tracklet
               answer("same", [key(scene, 0, 20)], [key(scene, 1, 20)], task_type="cross_view_match")]
    arrays, summary = autofit_hints.build(scene, answers, REPLAY)
    assert np.flatnonzero(arrays["drop_0"]).tolist() == [3, 7] and arrays["drop_1"].all()
    assert summary["dropped_by_reason"] == {"mixed_pose": 1, "bad_pose": 1, "not_person": 1}
    assert arrays["group_0"][20] == arrays["group_1"][20] >= 0, "one person at one moment: one group"
    assert len(arrays["different"]) == 0 and int(arrays["bind"]) == 0
    assert not autofit_hints.empty(arrays)


def test_re_identification_and_contradictions_give_no_hint():
    scene = scene_with(alone())
    across = answer("same", [key(scene, 0, 5)], [key(scene, 1, 50)], task_type="reidentify")
    arrays, _ = autofit_hints.build(scene, [across], REPLAY)
    assert arrays["group_0"][5] != arrays["group_1"][50], "joining identities across time is not the tracker's business"
    assert autofit_hints.empty(arrays), "groups without a 'different' and without a rejected detection change nothing"
    # the same two stretches called both the same and different: no 'different' is passed on
    both = [answer("same", [key(scene, 0, 5)], [key(scene, 1, 5)], task_type="swap_check"),
            answer("different", [key(scene, 0, 6)], [key(scene, 1, 6)])]
    arrays, summary = autofit_hints.build(scene, both, REPLAY)
    assert len(arrays["different"]) == 0 and summary["said_same_and_different"] == 1
    assert autofit_hints.build(scene, [], REPLAY)[1]["groups"] == 0 and autofit_hints.empty(autofit_hints.build(scene, [], REPLAY)[0])


def test_the_digest_follows_the_content():
    scene = scene_with(alone())
    one = autofit_hints.build(scene, [answer("different", [key(scene, 0, 5)], [key(scene, 1, 5)])], REPLAY)[0]
    again = autofit_hints.build(scene, [answer("different", [key(scene, 0, 5)], [key(scene, 1, 5)])], REPLAY)[0]
    other = autofit_hints.build(scene, [answer("bad_pose", [key(scene, 0, 5)])], REPLAY)[0]
    assert autofit_hints.digest(one) == autofit_hints.digest(again) != autofit_hints.digest(other)


def test_two_passes_share_an_id_only_where_both_agree():
    """Forward keeps one track where backward has two (it lost the person at frame 3); a detection only one
    pass tracked gets no id; the ids mean the same in both cameras."""
    forward = [np.array([7, 7, 7, 7, 7, 7]), np.array([7, 7, 7, 9])]
    backward = [np.array([1, 1, 1, 2, 2, -1]), np.array([1, 1, 2, 3])]
    first, second = autofit_hints.combine(forward, backward)
    assert first[0] == first[1] == first[2] != first[3] == first[4] and first[5] == -1
    assert second[0] == second[1] == first[0], "the same pair of tracks is the same id in every camera"
    assert second[2] == first[3] and second[3] not in (first[0], first[3], -1)
    assert len({int(i) for i in np.concatenate([first, second]) if i >= 0}) == 3
    # nothing tracked by both: no evidence at all
    assert all((ids == -1).all() for ids in autofit_hints.combine([np.array([1, -1])], [np.array([-1, 4])]))


def test_the_solver_reads_one_or_both_passes(tmp_path):
    scene = scene_with(alone(4), [(t, *person(x=900.0)) for t in range(4)])
    np.savez(tmp_path / "forward.npz", **{"raw_0": np.array([3, 3, 3, 3]), "raw_1": np.array([3, 3, 3, 3])})
    np.savez(tmp_path / "backward.npz", **{"raw_0": np.array([8, 8, 9, 9]), "raw_1": np.array([8, 8, 9, 9, 9, 9])})
    single = solve_stage.autofit_evidence(scene, tmp_path / "forward.npz")
    assert [ids.tolist() for ids in single] == [[3, 3, 3, 3], [3, 3, 3, 3]]
    both = solve_stage.autofit_evidence(scene, tmp_path / "forward.npz", tmp_path / "backward.npz")
    assert both[0][0] == both[0][1] == both[1][0] != both[0][2] == both[1][3]
    missing = solve_stage.autofit_evidence(scene, tmp_path / "forward.npz", tmp_path / "nothing.npz")
    assert [ids.tolist() for ids in missing] == [ids.tolist() for ids in single], "no backward pass yet: forward alone"


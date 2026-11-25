"""The time slider's server side: the frames around a review image along the person's raw tracklet (timeline.py)."""
from __future__ import annotations

import types

import numpy as np

from data_engine.store import CameraDetections
from data_engine.timeline import panel_timeline


def workspace_with(tmp_path, detections, *, frame_count=40, fps=10.0):
    """``detections``: (frame, raw tracklet id or -1, x0) in any order; the box is 10 wide and 20 high at y 5."""
    detections = sorted(detections)
    counts = np.bincount([frame for frame, _, _ in detections], minlength=frame_count)
    boxes = np.array([[x, 5, x + 10, 25, 0.9] for _, _, x in detections], np.float32).reshape(-1, 5)
    store = CameraDetections("c0", frame_count, np.concatenate(([0], np.cumsum(counts))), boxes,
                             np.zeros((len(detections), 17, 3), np.float32), np.ones(frame_count, bool))
    ids = np.array([raw_tracklet for _, raw_tracklet, _ in detections], np.int32)
    (tmp_path / "tracklets").mkdir(exist_ok=True)
    np.savez(tmp_path / "tracklets" / "c0.npz", kept=ids >= 0, tracklet=ids, tracker=ids)
    return types.SimpleNamespace(
        detections=types.SimpleNamespace(camera=lambda name: store), path=lambda *parts: tmp_path.joinpath(*parts),
        dataset=types.SimpleNamespace(cameras={"c0": types.SimpleNamespace(fps=fps)}))


def panel(frame, index=0, box=(100, 5, 110, 25)):
    return {"camera": "c0", "frame": frame, "box": list(box), "highlight": [f"c0/{frame}/{index}"], "others": True}


def by_k(result):
    return {step["k"]: step for step in result["steps"]}


def test_the_image_follows_its_raw_tracklet_and_never_another(tmp_path):
    # raw tracklet 7 walks right from frame 10 to 14 (not detected in 12); raw tracklet 8 stands at x=500 all the time
    walk = [(10, 7, 100), (11, 7, 110), (13, 7, 130), (14, 7, 140)]
    other = [(frame, 8, 500) for frame in range(8, 17)]
    workspace = workspace_with(tmp_path, walk + other)
    steps = by_k(panel_timeline(workspace, panel(11), seconds=0.5, step=0.1))
    assert sorted(steps) == [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]
    assert steps[0] == {"k": 0, "frame": 11, "key": "c0/11/0", "box": [100.0, 5.0, 110.0, 25.0]}, "the panel as it is"
    assert (steps[-1]["frame"], steps[-1]["key"], steps[-1]["box"][0]) == (10, "c0/10/0", 100.0)
    assert (steps[2]["key"], steps[2]["box"][0]) == ("c0/13/0", 130.0) and steps[3]["key"] == "c0/14/0"
    # a gap inside the raw tracklet: no detection, the crop stays at the nearest one in time
    assert steps[1]["frame"] == 12 and steps[1]["key"] is None and steps[1]["box"][0] in (110.0, 130.0)
    # before the raw tracklet starts and after it ends: no detection, the first / last known spot
    assert all(steps[k]["key"] is None and steps[k]["box"][0] == 100.0 for k in (-5, -2))
    assert steps[5]["frame"] == 16 and steps[5]["key"] is None and steps[5]["box"][0] == 140.0
    assert all(step["box"][0] != 500.0 for step in steps.values()), "the other person's tracklet is never followed"


def test_steps_stop_at_the_ends_of_the_recording(tmp_path):
    workspace = workspace_with(tmp_path, [(1, 3, 100), (2, 3, 105)], frame_count=5)
    result = panel_timeline(workspace, panel(1), seconds=1.0, step=0.1)
    assert [step["frame"] for step in result["steps"]] == [0, 1, 2, 3, 4] and result["tracklet"] == 3


def test_a_detection_in_no_raw_tracklet_keeps_its_window(tmp_path):
    workspace = workspace_with(tmp_path, [(5, -1, 100), (6, 4, 300)])
    result = panel_timeline(workspace, panel(5), seconds=0.2, step=0.1)
    assert result["tracklet"] is None
    assert [(step["frame"], step["key"], step["box"][0]) for step in result["steps"]] == [
        (3, None, 100.0), (4, None, 100.0), (5, "c0/5/0", 100.0), (6, None, 100.0), (7, None, 100.0)]
    # a panel that highlights nothing is moved in time only
    bare = {"camera": "c0", "frame": 5, "box": [1, 2, 3, 4], "highlight": []}
    assert all(step["key"] is None and step["box"] == [1.0, 2.0, 3.0, 4.0] for step in panel_timeline(workspace, bare, seconds=0.2)["steps"])


def test_a_step_is_a_tenth_of_a_second_at_the_cameras_frame_rate(tmp_path):
    workspace = workspace_with(tmp_path, [(20, 2, 100)], frame_count=60, fps=25.0)
    steps = by_k(panel_timeline(workspace, panel(20), seconds=0.4, step=0.1))
    assert [steps[k]["frame"] for k in (-4, -2, 0, 2, 4)] == [10, 15, 20, 25, 30]

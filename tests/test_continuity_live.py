"""Continuity questions opened from a page (tasks/continuity.py): a crop marked "not this person" on a person's page
whose single-camera track keeps detections in the person, and a suspected inconsistency where one raw tracklet has
detections of both people. The question is an ordinary continuity task; it stays open until answered."""
import numpy as np
from types import SimpleNamespace

from test_cluster import workspace  # noqa: F401  (the fixture: a workspace with the fake index)
from test_review import build, page, shown
from data_engine.stages import tasks as stage_tasks
from data_engine.tasks import continuity, review

FRAMES = np.arange(0, 205, 5)  # one raw tracklet, a detection every 5 frames (0.5 s)


class Rows:
    def __init__(self, camera, frames):
        self.camera, self.frame_of_row = camera, np.asarray(frames)

    def key(self, row):
        return f"{self.camera}/{int(self.frame_of_row[row])}/{row}"

    def row_of_key(self, key):
        return int(key.split("/")[2])


def fake(monkeypatch, linked, raw=None, camera="c"):
    raw = np.zeros(len(FRAMES), np.int64) if raw is None else np.asarray(raw)
    rows = Rows(camera, FRAMES)
    monkeypatch.setattr(continuity, "_arrays", lambda ws, index, cam: (raw, np.asarray(linked), FRAMES))
    return SimpleNamespace(detections=SimpleNamespace(camera=lambda cam: rows)), SimpleNamespace(cameras=[camera]), rows


def test_a_marked_crop_whose_track_stays_in_the_person_raises_one_strip_with_the_crop_in_it(monkeypatch):
    ws, index, rows = fake(monkeypatch, linked=[5] * len(FRAMES))
    [strip] = continuity.around_marked(ws, index, [rows.key(20)], {5})
    assert rows.key(20) in strip["keys"] and strip["flagged_keys"] == [rows.key(20)]
    assert len(strip["keys"]) == continuity.CROPS and strip["left_in_track"] == len(FRAMES) - 1
    assert strip["subject"] == f"tracklet_purity:{strip['keys'][0]}|{strip['keys'][-1]}"


def test_a_marked_crop_whose_neighbours_are_not_in_the_person_raises_nothing(monkeypatch):
    linked = [9] * len(FRAMES)
    linked[20] = 5
    ws, index, rows = fake(monkeypatch, linked=linked)
    assert continuity.around_marked(ws, index, [rows.key(20)], {5}) == []


def test_a_tracklet_with_detections_in_both_people_is_shown_around_the_change(monkeypatch):
    linked = [8] * 20 + [5] * (len(FRAMES) - 20)
    ws, index, rows = fake(monkeypatch, linked=linked)
    [strip] = continuity.between(ws, index, {8}, {5})
    assert rows.key(19) in strip["keys"] and rows.key(20) in strip["keys"], "the last of one and the first of the other"
    assert strip["span_frames"][0] >= 100 - continuity.REACH // 2 and strip["span_frames"][1] <= 100 + continuity.REACH // 2
    assert continuity.between(ws, index, {8}, {7}) == [], "no tracklet holds both"


def test_back_and_forth_within_one_stretch_is_one_strip(monkeypatch):
    linked = [8] * 20 + [5] * 2 + [8] * 2 + [5] * (len(FRAMES) - 24)
    ws, index, _rows = fake(monkeypatch, linked=linked)
    assert len(continuity.between(ws, index, {8}, {5})) == 1


def test_the_question_is_opened_once_survives_the_round_and_goes_with_its_review(workspace, monkeypatch):  # noqa: F811
    monkeypatch.setattr(stage_tasks, "panel", lambda context, key, label="", **more: {"highlight": [key], "label": label})
    index, _task = build(workspace, monkeypatch)
    person = page(workspace, index, 10)
    crop = person["tracks"][0]["keys"][0]
    marks = review.record(workspace, index, "vera", 10, crops=[crop], shown=shown(person))
    strip = {"camera": "0", "keys": [crop, "0/9/9"], "flagged_keys": [crop], "detections": 12, "left_in_track": 11,
             "span_frames": [0, 30], "t": 15, "why": "test", "subject": f"tracklet_purity:{crop}|0/9/9"}
    first = continuity.open_task(workspace, strip, user="vera", origin={"from": "person_review", "review": marks["id"]})
    again = continuity.open_task(workspace, strip, user="vera", origin={"from": "person_review", "review": marks["id"]})
    task = workspace.db.task(first)
    assert again == first and task["type"] == "continuity" and task["status"] == "open"
    assert task["payload"]["ui"] == "strip" and task["payload"]["panels"][0]["label"] == "1 flagged"
    assert task["payload"]["asked_live"] == {"from": "person_review", "review": marks["id"], "by": "vera"}
    review.undo(workspace, marks["id"], "vera", admin=False)
    assert workspace.db.task(first)["status"] == "superseded", "taken back with the marks that opened it"


def test_an_inconsistency_is_not_listed_while_its_strip_waits(workspace):  # noqa: F811
    workspace.db.add_task("continuity", "tracklet_purity:a|b", {"ui": "strip", "asked_live": {"item": "clash:x"}},
                          priority=30.0, round_number=0)
    assert continuity.asked_for(workspace.db, "clash:x") and not continuity.asked_for(workspace.db, "clash:y")


def test_a_box_with_almost_no_pose_is_not_tracked():
    from data_engine.stages.tracklets import pose_gate
    keypoints = np.zeros((3, 17, 3))
    keypoints[0, :5, 2] = 0.9   # five confident joints
    keypoints[1, :1, 2] = 0.9   # one: the orange ring
    keypoints[2, :2, 2] = 0.31  # two, just above the peak
    assert pose_gate([0, 1, 2], keypoints, 0.3, 2) == [0, 2]
    assert pose_gate([0, 1, 2], keypoints, 0.3, 0) == [0, 1, 2] and pose_gate([], keypoints, 0.3, 2) == []


def test_a_tracklet_running_through_the_change_of_a_track_that_looks_like_two_people(monkeypatch):
    ws, index, rows = fake(monkeypatch, linked=[5] * len(FRAMES))
    [strip] = continuity.through(ws, index, 5, {"c": 100})
    assert strip["span_frames"][0] < 100 <= strip["span_frames"][1]
    assert continuity.through(ws, index, 5, {"c": 400}) == [], "no detection of the track around that moment"
    assert continuity.through(ws, index, 6, {"c": 100}) == [], "another track"


def test_a_build_people_flag_asks_about_its_track_now_and_goes_with_the_answer(workspace, monkeypatch):  # noqa: F811
    from test_cluster import answer
    from data_engine.tasks import cluster

    monkeypatch.setattr(stage_tasks, "panel", lambda context, key, label="", **more: {"highlight": [key], "label": label})
    screen = cluster.open_or_next(workspace)
    payload = screen["payload"]
    reference, candidate = payload["reference"], payload["candidates"][0]
    ref_crop, cand_crop = reference["panels"][0]["highlight"][0], candidate["keys"][0]
    calls = []

    def around(ws, index, marked, person_tracks, **_):
        calls.append((list(marked), set(person_tracks)))
        key = marked[0]
        return [{"camera": "0", "keys": [key, "0/9/9"], "flagged_keys": [key], "detections": 12, "left_in_track": 11,
                 "span_frames": [0, 30], "t": 15, "why": "test", "subject": f"tracklet_purity:{key}|0/9/9"}]

    monkeypatch.setattr(continuity, "around_marked", around)
    index = cluster.load_index(workspace)
    values = {str(c["id"]): "unsure" for c in payload["candidates"]}
    task = answer(workspace, screen, values, images={ref_crop: {"exclude": "other_person"}, cand_crop: {"exclude": None, "bad_pose": True}})
    asked = continuity.after_screen(workspace, index, task, user="vera")
    assert calls == [([ref_crop], set(reference["tracks"]))], "a flag out of the group asks, with its group's tracks; a bad pose does not"
    [opened] = [workspace.db.task(i) for i in asked]
    assert opened["type"] == "continuity" and opened["payload"]["asked_live"] == {"from": "cluster", "screen": task["id"], "by": "vera"}

    # answered again without the flag: the question goes; a candidate's 'mixed' asks about the candidate's tracks
    calls.clear()
    task = answer(workspace, task, values, images={cand_crop: {"exclude": "mixed"}})
    again = continuity.after_screen(workspace, index, task, user="vera")
    assert workspace.db.task(opened["id"])["status"] == "superseded"
    assert calls == [([cand_crop], set(candidate["tracks"]))] and len(again) == 1
    assert continuity.withdraw_screen(workspace, task["id"]) == 1, "reopening the screen takes its questions back"


def test_one_person_or_two_is_one_question_whichever_way_the_pair_is_reached():
    from data_engine.stages.solve import ownership_order

    one = ownership_order(["golden-3/900/5", "golden-3/900/10"], [7, 3])
    other = ownership_order(["golden-3/900/10", "golden-3/900/5"], [3, 7])
    assert one == other == (["golden-3/900/10", "golden-3/900/5"], [3, 7])

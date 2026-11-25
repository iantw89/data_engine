"""The recording-specific ReID model (reid_finetune/): what it is trained on and what it is shown. No GPU needed.

It learns only what the engine knows (same linked track; linked tracks that coexist or that a reviewer called different),
and it sees each person with the other people's bodies blanked.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from data_engine.config import RECIPE
from data_engine.reid_finetune import regions, sample
from data_engine.reid_finetune.context import FrameContext
from data_engine.solve.scene import CameraScene, Scene
from data_engine.store import CameraDetections

SIZE = (1920, 1080)
FINETUNE = RECIPE["reid_finetune"]


def standing(x=500.0, y=300.0, height=300.0, peak=0.9):
    """Box (x0, y0, x1, y1, score) and COCO skeleton of a person standing with the middle of the body at ``x``."""
    w = height / 3
    points = np.zeros((17, 3), np.float32)
    rel = {0: (0, 0.07), 1: (-0.1, 0.05), 2: (0.1, 0.05), 3: (-0.2, 0.07), 4: (0.2, 0.07), 5: (-0.4, 0.2), 6: (0.4, 0.2),
           7: (-0.45, 0.36), 8: (0.45, 0.36), 9: (-0.45, 0.5), 10: (0.45, 0.5), 11: (-0.25, 0.52), 12: (0.25, 0.52),
           13: (-0.25, 0.74), 14: (0.25, 0.74), 15: (-0.25, 0.95), 16: (0.25, 0.95)}
    for joint, (dx, dy) in rel.items():
        points[joint] = (x + dx * w, y + dy * height, peak)
    return np.array([x - w / 2, y, x + w / 2, y + height, 0.9], np.float32), points


def as_person(box, points, depth=float("nan")):
    return regions.Person(points, box[:4], depth)


def frame():
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (SIZE[1], SIZE[0], 3), dtype=np.uint8)


# --------------------------------------------------------------------------- what the model is shown
def test_alone_in_the_box_nothing_is_blanked():
    crop, others = regions.crop_and_mask(frame(), as_person(*standing()), [])
    assert crop.shape == (384, 128, 3) and others.shape == (384, 128) and not others.any()
    assert np.array_equal(regions.model_input(crop, others), regions.model_input(crop, None))


def test_another_persons_body_is_blanked_and_ones_own_is_kept():
    me, other = as_person(*standing(x=500)), as_person(*standing(x=560))  # the other stands 60 px to the right
    crop, others = regions.crop_and_mask(frame(), me, [other])
    assert others[:, 100:].mean() > 10, "the right edge of the box holds a part of the other person"
    assert not others[150:200, 54:74].any(), "the person's own torso is never blanked"
    assert not others[:, :30].any(), "nobody is to the left"
    x = regions.model_input(crop, others)
    solid = others == 255
    assert solid.any() and np.allclose(x[:, solid], regions.MEAN_BGR[::-1, None]), "blanked pixels are the mean colour"
    assert np.array_equal(x[:, others == 0], crop[..., ::-1].transpose(2, 0, 1)[:, others == 0].astype(np.float32))


def test_a_person_in_front_hides_what_they_cover_and_a_person_behind_does_not():
    box, points = standing(x=500)
    other_box, other_points = standing(x=520)  # almost on top of the person
    behind = regions.crop_and_mask(frame(), as_person(box, points, depth=3.0), [as_person(other_box, other_points, depth=5.0)])[1]
    front = regions.crop_and_mask(frame(), as_person(box, points, depth=5.0), [as_person(other_box, other_points, depth=3.0)])[1]
    torso = (slice(150, 200), slice(56, 72))
    assert not behind[torso].any(), "someone behind does not hide the person's torso"
    assert front[torso].mean() > 100, "someone in front does"
    # without 3D positions the lower feet are in front
    lower = regions.crop_and_mask(frame(), as_person(box, points), [as_person(*standing(x=520, y=330))])[1]
    assert lower[torso].mean() > 100


def test_a_box_too_small_to_use_gives_nothing():
    box, points = standing(height=6.0)
    assert regions.crop_and_mask(frame(), as_person(box, points), []) is None


def test_keypoints_that_were_not_found_draw_nothing():
    box, points = standing(x=560, peak=0.1)  # the other person's pose was not found
    crop, others = regions.crop_and_mask(frame(), as_person(*standing(x=500)), [as_person(box, points)])
    assert not others.any()


# --------------------------------------------------------------------------- who is in the frame
def camera_of(entries, index=0, frames=400, kept=None):
    """entries: [(t, box, keypoints)] in time order."""
    t = np.array([entry[0] for entry in entries], np.int32)
    boxes = np.array([entry[1] for entry in entries], np.float32).reshape(-1, 5)
    points = np.array([entry[2] for entry in entries], np.float32).reshape(-1, 17, 3)
    start = np.searchsorted(t, np.arange(frames + 1)).astype(np.int64)
    detections = CameraDetections(str(index), frames, start, boxes, points, np.ones(frames, bool))
    kept = np.ones(len(t), bool) if kept is None else np.asarray(kept, bool)
    order = np.flatnonzero(kept)
    return CameraScene(index, str(index), None, detections, kept, np.zeros(len(t), np.int32), t,
                       np.searchsorted(t[order], np.arange(frames + 1)).astype(np.int64), order)


def scene_of(cameras):
    workspace = SimpleNamespace(dataset=SimpleNamespace(cameras={
        camera.camera: SimpleNamespace(width=SIZE[0], height=SIZE[1]) for camera in cameras}))
    return Scene(workspace, cameras, np.zeros((400, len(cameras)), np.int32), np.arange(400) / 10.0, 0.3)


def test_only_kept_detections_of_the_same_frame_that_touch_the_box_are_the_others():
    camera = camera_of([(0, *standing(x=500)), (0, *standing(x=560)), (0, *standing(x=1500)), (0, *standing(x=440)),
                        (1, *standing(x=560))], kept=[True, True, True, False, True])
    context = FrameContext(scene_of([camera]))
    assert context.overlappers(0, 0).tolist() == [1], "far away, rejected and another frame are not in the box"
    me, others = context.people(0, 0)
    assert len(others) == 1 and np.isnan(me.depth)


def test_a_skeleton_reported_as_wrong_draws_nothing():
    camera = camera_of([(0, *standing(x=500)), (0, *standing(x=560))])
    scene = scene_of([camera])
    believed = regions.crop_and_mask(frame(), *FrameContext(scene).people(0, 0))[1]
    assert believed.any(), "the neighbour's body is blanked"
    context = FrameContext(scene, bad_pose=[(0, 1)])  # a reviewer: the neighbour's keypoints are wrong
    me, others = context.people(0, 0)
    assert others == [] and not regions.crop_and_mask(frame(), me, others)[1].any(), "a wrong skeleton blanks nothing"
    wrong_self, others = FrameContext(scene, bad_pose=[(0, 0)]).people(0, 0)
    assert not (wrong_self.points[:, 2] > 0).any() and len(others) == 1, "nor does it protect anything"


def test_detections_a_reviewer_reported_on_are_not_learnt_from():
    constraints = SimpleNamespace(bad_pose=[(0, 5)], demoted=[(0, 7), (1, 2)], not_person=[(1, 9)],
                                  flagged=[([(0, 11)], [(0, 1), (0, 2)])])
    left_out = sample.untrusted_rows(constraints)
    assert left_out[0].tolist() == [5, 7, 11] and left_out[1].tolist() == [2, 9], (
        "wrong pose, worse pose of a duplicate, not a person, an image flagged as somebody else - not the rest of its group")


# --------------------------------------------------------------------------- what it is trained on
def recording():
    """Linked track 0 and 1 are seen together (apart in the image); linked track 2 appears after both have gone."""
    entries, linked_track = [], []
    for t in (0, 30, 60):
        entries += [(t, *standing(x=400)), (t, *standing(x=1200))]
        linked_track += [0, 1]
    entries.append((75, *standing(x=400)))  # not on a sampled frame
    linked_track.append(0)
    for t in (90, 120):
        entries.append((t, *standing(x=800)))
        linked_track.append(2)
    scene = scene_of([camera_of(entries)])
    linked_track = np.array(linked_track)
    return scene, [linked_track], linked_track, np.array([entry[0] for entry in entries])


def test_same_is_one_linked_track_different_is_coexistence_and_the_rest_is_unknown():
    scene, linked_track_of, track_linked_track, track_t = recording()
    recipe = {**FINETUNE, "coexist_frames": 3}
    chosen = sample.choose(scene, linked_track_of, track_linked_track, track_t, recipe)
    assert chosen.ids.tolist() == [0, 1, 2]
    assert chosen.picked[:, 3].tolist() == [0, 0, 30, 30, 60, 60, 90, 120], "every 30th sync frame"
    assert chosen.label.tolist() == [0, 1, 0, 1, 0, 1, 2, 2]
    assert chosen.different.tolist() == [[False, True, False], [True, False, False], [False, False, False]], \
        "0 and 1 coexist; 2 never coexists with anyone: unknown, never a negative"
    assert sample.choose(scene, linked_track_of, track_linked_track, track_t, {**recipe, "coexist_frames": 4}).different.sum() == 0


def test_a_reviewers_different_makes_two_linked_tracks_known_negatives():
    scene, linked_track_of, track_linked_track, track_t = recording()
    human = [([(0, 0)], [(0, 7)])]  # a detection of linked track 0 and one of linked track 2
    chosen = sample.choose(scene, linked_track_of, track_linked_track, track_t, FINETUNE, human_different=human)
    assert chosen.different[0, 2] and chosen.different[2, 0] and not chosen.different[1, 2]
    same_person = [([(0, 0)], [(0, 2)])]  # both of linked track 0: the solution has the last word, nothing changes
    assert not sample.choose(scene, linked_track_of, track_linked_track, track_t, FINETUNE, human_different=same_person).different[0, 0]


def test_unclear_excluded_and_unidentified_detections_are_not_trained_on():
    scene, linked_track_of, track_linked_track, track_t = recording()
    chosen = sample.choose(scene, linked_track_of, track_linked_track, track_t, FINETUNE, exclude={0: np.array([0, 2])})
    assert 0 not in chosen.picked[:, 1] and 2 not in chosen.picked[:, 1]
    linked_track_of[0][7] = -1  # a detection without linked track
    assert 7 not in sample.choose(scene, linked_track_of, track_linked_track, track_t, FINETUNE).picked[:, 1]
    # two people whose boxes overlap: the label of either crop is not trusted
    close = scene_of([camera_of([(0, *standing(x=400)), (0, *standing(x=430))])])
    assert len(sample.choose(close, [np.array([0, 1])], np.array([0, 1]), np.array([0, 0]), FINETUNE).picked) == 0
    part = sample.choose(scene, linked_track_of, track_linked_track, track_t, FINETUNE, t_range=(0, 60))
    assert part.picked[:, 3].max() == 30 and part.ids.tolist() == [0, 1]


def test_the_sample_is_bounded():
    scene, linked_track_of, track_linked_track, track_t = recording()
    chosen = sample.choose(scene, linked_track_of, track_linked_track, track_t, {**FINETUNE, "max_crops": 4})
    assert len(chosen.picked) == 4


def test_kept_crops_are_found_again_and_only_new_ones_are_asked_for(tmp_path):
    from data_engine.reid_finetune.model import CropStore

    store = CropStore(tmp_path / "reid_crops")
    assert store.missing("c0", np.array([5, 2])).tolist() == [2, 5]
    images = np.arange(2 * 384 * 128 * 3, dtype=np.uint8).reshape(2, 384, 128, 3)
    others = np.zeros((2, 384, 128), np.uint8)
    others[1] = 255
    store.add("c0", np.array([5, 2]), images, others, np.array([True, False]))
    assert store.missing("c0", np.array([2, 5, 9])).tolist() == [9], "a crop that could not be cut is not tried again"
    store.add("c0", np.array([9, 1]), images[::-1], others, np.array([True, True]))
    assert store.rows("c0").tolist() == [1, 2, 5, 9] and store.missing("c1", np.array([1])).tolist() == [1]
    got_images, got_others, valid = store.get("c0", np.array([5, 1, 2]))
    assert valid.tolist() == [True, True, False]
    assert np.array_equal(got_images[0], images[0]) and np.array_equal(got_images[1], images[0])
    assert not got_others[0].any() and got_others[1].all()


def test_the_recordings_model_orders_link_candidates_only_where_the_workspace_has_one(monkeypatch):
    from data_engine import appearance
    from data_engine.reid_finetune import model as recording
    from data_engine.stages import solve as solve_stage

    general, own = object(), object()
    monkeypatch.setattr(appearance, "embedder", lambda *a, **k: general)
    monkeypatch.setattr(recording, "embedder", lambda *a, **k: own)
    context = SimpleNamespace(workspace=SimpleNamespace(), log=lambda *a, **k: None)
    scene = SimpleNamespace(cameras=[])
    monkeypatch.setattr(recording, "manifest", lambda workspace: None)
    embed, recipe = solve_stage.link_appearance(context, scene)
    assert embed is general and recipe is RECIPE["link_ranking"], "no model trained: fast-reid, the recipe as it is"
    monkeypatch.setattr(recording, "manifest", lambda workspace: {"labels_from": "r003", "crops_used": 10, "identities": 2})
    embed, recipe = solve_stage.link_appearance(context, scene)
    assert embed is own and recipe["appearance"] == RECIPE["link_ranking"]["recording_model"]["appearance"]
    assert recipe["min_joints"] == RECIPE["link_ranking"]["min_joints"], "the same clear views"
    monkeypatch.setattr(recording, "embedder", lambda *a, **k: None)  # e.g. no GPU
    assert solve_stage.link_appearance(context, scene)[0] is general
    monkeypatch.setitem(RECIPE["link_ranking"], "recording_model", {**RECIPE["link_ranking"]["recording_model"], "use": False})
    monkeypatch.setattr(recording, "embedder", lambda *a, **k: own)
    assert solve_stage.link_appearance(context, scene)[0] is general, "switched off in the recipe"


def test_both_orders_are_recorded_where_the_recordings_model_orders(monkeypatch):
    from data_engine import appearance
    from data_engine.stages import solve as solve_stage

    context = SimpleNamespace(workspace=SimpleNamespace(), log=lambda *a, **k: None)
    scene = SimpleNamespace(cameras=[])
    ranked = {7: [{"component": 3, "score": 2.0}, {"component": 5, "score": 1.0}]}
    solve_stage.note_both_orders(context, scene, None, ranked, RECIPE["link_ranking"])
    assert [(o["place"], o["ordered_by"]) for o in ranked[7]] == [(1, "fast_reid"), (2, "fast_reid")]
    assert "place_general" not in ranked[7][0], "one order only: nothing to compare"
    monkeypatch.setattr(appearance, "embedder", lambda *a, **k: object())
    monkeypatch.setattr(solve_stage, "rank_link_candidates", lambda solved, embed, log, recipe: {
        7: [{"component": 5, "similarity": 0.8}, {"component": 9}, {"component": 3, "similarity": 0.2}]})
    own = {**RECIPE["link_ranking"], "appearance": RECIPE["link_ranking"]["recording_model"]["appearance"]}
    solve_stage.note_both_orders(context, scene, None, ranked, own)
    assert [(o["component"], o["place"], o["place_general"], o["similarity_general"], o["ordered_by"]) for o in ranked[7]] == [
        (3, 1, 3, 0.2, "recording_model"), (5, 2, 1, 0.8, "recording_model")]
    monkeypatch.setattr(appearance, "embedder", lambda *a, **k: 1 / 0)  # fast-reid unavailable: the solve goes on
    solve_stage.note_both_orders(context, scene, None, {7: [{"component": 3}]}, own)


def test_the_question_keeps_both_places_of_every_candidate():
    """The task is what is stored with the answer: without the places in its payload an answer measures nothing."""
    from data_engine.stages import tasks as stage_tasks

    class Detections:
        def lookup(self, key):
            return np.array([10.0, 20.0, 110.0, 220.0, 0.9]), None

    context = SimpleNamespace(workspace=SimpleNamespace(detections=Detections()), round=1)
    candidate = {"component": 4, "identity": 1, "gap_s": 3.0, "distance_m": 1.0, "keys": ["1/10/0"], "score": 2.0,
                 "similarity": 0.7, "place": 1, "ordered_by": "recording_model", "place_general": 3, "similarity_general": 0.4}
    unknown = {"detail": {"identity": 3, "t": 300, "reference_keys": ["0/10/0"], "feasible_candidates": 1, "why": "w",
                          "candidates": [candidate]}}
    _, payload = stage_tasks.identity_task(context, unknown)
    ranking = payload["candidates"][0]["ranking"]
    assert (ranking["place"], ranking["ordered_by"], ranking["place_general"], ranking["similarity_general"]) == (
        1, "recording_model", 3, 0.4)


def test_the_command_exists():
    from data_engine import cli

    args = cli.build_parser().parse_args(["reid-finetune", "some_dataset", "--round", "3"])
    assert args.func is cli.cmd_reid_finetune and args.round == 3 and args.seed == 0

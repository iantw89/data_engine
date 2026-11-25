"""Three rules about who is one person (owner, 2026-11-23; experiments/identity_rules/RESULTS.md). No GPU needed.

* Two tracks at the same time are not two people by that alone: only tracks MEASURED APART are (the solve's test).
  A track tracked together with a person without being measured apart may be that person tracked twice - by
  cameras whose views the association did not merge - and is offered, joined and trained on accordingly.
* A join made by the machine rule is never feedback: the recording's model is trained on what people and geometry
  vouch for, as if the join had not been made.
* The join rule is on for recordings created from the recipe's date on, and where an operator switches it on.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from test_cluster import SETTINGS, make_index
from test_reid_finetune import FINETUNE, camera_of, recording, scene_of, standing

from data_engine.config import RECIPE
from data_engine.db import Database
from data_engine.reid_finetune import sample
from data_engine.solve import cluster_index
from data_engine.solve.cluster_index import ClusterIndex
from data_engine.tasks import cluster, reid_join

INCH = 0.0254


def tracks_of(*entries):
    """entries: (linked track, first t, last t, x in metres or None for "no 3D position")."""
    linked_track, t, root = [], [], []
    for who, first, last, x in entries:
        for instant in range(first, last + 1):
            linked_track.append(who), t.append(instant)
            root.append([np.nan] * 3 if x is None else [x / INCH, 0.0, 0.0])
    return np.array(linked_track), np.array(t), np.array(root)


# --------------------------------------------------------------------------- what the training sample knows
def test_two_tracks_at_the_same_time_are_different_only_when_measured_apart():
    scene, linked_track_of, _linked_track, _t = recording()
    # 0 and 1 stand 2.5 m apart for six seconds; 2 is tracked while 0 is, ten centimetres from it
    linked_track, t, root = tracks_of((0, 0, 59, 0.0), (1, 0, 59, 2.5), (2, 30, 80, 0.1))
    chosen = sample.choose(scene, linked_track_of, linked_track, t, FINETUNE, track_root=root)
    assert chosen.ids.tolist() == [0, 1, 2]
    assert chosen.overlap[0, 1] and chosen.overlap[0, 2] and chosen.overlap[1, 2], "all three are tracked at the same time"
    assert chosen.different[0, 1] and chosen.different[1, 2], "measured apart: two people"
    assert not chosen.different[0, 2] and not chosen.different[2, 0], "at one place: perhaps one person tracked twice - unknown"
    assert chosen.distance[0, 2] == pytest.approx(0.1, abs=1e-3) and chosen.distance[0, 1] == pytest.approx(2.5, abs=1e-3)
    assert chosen.counts()["pairs_known_different"] == 2 and chosen.counts()["pairs_tracked_at_the_same_time"] == 3


def test_tracks_that_are_not_measured_together_are_unknown_to_each_other():
    scene, linked_track_of, _linked_track, _t = recording()
    linked_track, t, root = tracks_of((0, 0, 59, 0.0), (1, 0, 59, None), (2, 56, 80, 3.0))
    chosen = sample.choose(scene, linked_track_of, linked_track, t, FINETUNE, track_root=root)
    assert chosen.overlap[0, 1] and not chosen.different[0, 1] and np.isnan(chosen.distance[0, 1]), "one has no 3D position"
    assert not chosen.overlap[0, 2] and not chosen.different[0, 2], "four common instants: below coexist_frames"
    assert not chosen.different.any()


def test_without_positions_tracked_at_the_same_time_still_means_different():
    """Experiments written before 2026-11-23 call ``choose`` without positions: they keep their result."""
    scene, linked_track_of, _linked_track, _t = recording()
    linked_track, t, _root = tracks_of((0, 0, 59, 0.0), (1, 0, 59, 2.5), (2, 30, 80, 0.1))
    chosen = sample.choose(scene, linked_track_of, linked_track, t, FINETUNE)
    assert chosen.different[0, 2] and chosen.distance is None and (chosen.overlap == chosen.different).all()


def test_a_reviewers_different_still_counts_between_tracks_that_are_not_measured_apart():
    scene, linked_track_of, _linked_track, _t = recording()
    linked_track, t, root = tracks_of((0, 0, 59, 0.0), (1, 0, 59, 2.5), (2, 30, 80, 0.1))
    human = [([(0, 0)], [(0, 7)])]  # a detection of linked track 0 and one of linked track 2
    chosen = sample.choose(scene, linked_track_of, linked_track, t, FINETUNE, track_root=root, human_different=human)
    assert chosen.different[0, 2] and chosen.different[2, 0]


def side_by_side(x_other: float):
    """One camera, six instants, two detections in each: one at x = 400, one at ``x_other`` (boxes 300 px tall).
    Track 0 holds the first of each instant, track 1 the second; neither has a 3D position."""
    entries = []
    for t in range(6):
        entries += [(t, *standing(x=400)), (t, *standing(x=x_other))]
    scene = scene_of([camera_of(entries)])
    linked_track = np.array([0, 1] * 6)
    t = np.repeat(np.arange(6), 2)
    rows = np.arange(12).reshape(-1, 1)
    return scene, [linked_track], linked_track, t, rows, np.full((12, 3), np.nan)


def test_two_people_side_by_side_in_one_image_are_seen_apart_without_any_3d_position():
    scene, linked_track_of, linked_track, t, rows, root = side_by_side(1200.0)
    recipe = {**FINETUNE, "step_frames": 1}
    chosen = sample.choose(scene, linked_track_of, linked_track, t, recipe, track_root=root, track_rows=rows)
    assert chosen.overlap[0, 1] and np.isnan(chosen.distance[0, 1]), "tracked together, never measured in 3D"
    assert chosen.heights[0, 1] == pytest.approx(800 / 300, rel=0.05) and chosen.different[0, 1], "2.7 body heights apart in the image"
    without = sample.choose(scene, linked_track_of, linked_track, t, recipe, track_root=root)
    assert not without.different.any(), "without the detections' rows only the 3D test is made"


def test_one_person_detected_twice_in_one_image_is_not_seen_apart():
    from data_engine.solve import same_time

    scene, _linked_track_of, linked_track, t, rows, root = side_by_side(430.0)  # the second box sits on the first
    found = same_time.measure(scene, linked_track, t, rows, root, np.array([0, 1]), coexist_frames=5, min_common=5,
                              apart_m=0.5, apart_heights=FINETUNE["apart_heights"])
    assert found.overlap[0, 1] and found.heights[0, 1] < 0.2 and not found.apart.any(), "perhaps one person tracked twice"
    assert found.twice()[0, 1]
    assert FINETUNE["apart_heights"] >= 1.0, "between 0.3 and 1 body heights the labelled pairs are mixed: that stays unknown"


# --------------------------------------------------------------------------- a machine join is not feedback
def test_a_linked_track_a_machine_join_holds_together_is_cut_back_into_what_people_and_geometry_vouch_for():
    # linked track 5: components 1 - 2 linked by motion, 3 joined to them by the rule; linked track 6: component 4
    linked_track_of = [np.array([5, 5, 5, 6, -1, 5]), np.array([5, 6])]
    component_of = [np.array([1, 2, 3, 4, -1, -1]), np.array([3, 4])]
    track_linked_track, track_component = np.array([5, 5, 5, 6, 6]), np.array([1, 2, 3, 4, 4])
    links = [{"from": 1, "to": 2, "source": "unique_continuation"},
             {"from": 2, "to": 3, "source": "machine:reid_join", "constraint": 9}]
    new_of, new_track, origin = sample.without_machine_joins(linked_track_of, component_of, track_linked_track, track_component, links)
    first, second = int(new_of[0][0]), int(new_of[0][2])
    assert new_of[0][1] == first and first != second and {first, second}.isdisjoint({5, 6}), "1 and 2 are one part, 3 another"
    assert new_of[1][0] == second and new_track.tolist() == [first, first, second, 6, 6]
    assert new_of[0][3] == 6 and new_of[1][1] == 6 and new_of[0][4] == -1, "an identity without a machine join is as it was"
    assert new_of[0][5] == -1, "a detection of the joined identity that lies in no component: nothing vouches for it"
    assert origin == {first: 5, second: 5}
    assert linked_track_of[0].tolist() == [5, 5, 5, 6, -1, 5], "the arrays given are not changed"
    same_of, same_track, none = sample.without_machine_joins(linked_track_of, component_of, track_linked_track, track_component, links[:1])
    assert same_of[0].tolist() == linked_track_of[0].tolist() and same_track.tolist() == track_linked_track.tolist() and none == {}


def test_a_reviewers_join_is_knowledge_and_keeps_the_linked_track_together():
    linked_track_of, component_of = [np.array([5, 5])], [np.array([1, 2])]
    links = [{"from": 1, "to": 2, "source": "human"}, {"from": 1, "to": 2, "source": "machine:reid_join", "constraint": 3}]
    new_of, _track, origin = sample.without_machine_joins(linked_track_of, component_of, np.array([5, 5]), np.array([1, 2]), links)
    assert new_of[0][0] == new_of[0][1] and set(origin.values()) == {5}, "what a person also said stays one person"


def write_round(directory, scene, linked_track, component, links, tracks):
    directory.mkdir()
    name = scene.cameras[0].camera
    np.savez(directory / "solution.npz", **{f"identity_{name}": linked_track, f"component_{name}": component})
    track_linked_track, track_component, track_t, root = tracks
    np.savez(directory / "tracks3d.npz", identity=track_linked_track, component=track_component, t=track_t, root=root)
    (directory / "solve.json").write_text(json.dumps({"links": links}), encoding="utf-8")
    return directory


def test_the_model_is_trained_as_if_the_machine_join_had_not_been_made(tmp_path):
    """The same recording solved twice: once the rule joined the late track (component 2) to the first person
    (component 0), once it did not. The training sample is the same - crops, who is one person, who is different."""
    scene, _linked_track_of, entry_linked_track, entry_t = recording()
    component = entry_linked_track.copy()  # one component per person of ``recording`` (0, 1 seen together; 2 later)
    track_component = np.concatenate([np.full(60, 0), np.full(60, 1), np.full(31, 2)])
    track_t = np.concatenate([np.arange(60), np.arange(60), np.arange(90, 121)])
    root = np.concatenate([np.tile([0.0, 0, 0], (60, 1)), np.tile([100.0, 0, 0], (60, 1)), np.tile([40.0, 0, 0], (31, 1))])
    plain = write_round(tmp_path / "plain", scene, entry_linked_track, component, [], (track_component, track_component, track_t, root))
    joined_linked_track = np.where(entry_linked_track == 2, 0, entry_linked_track)
    joined = write_round(tmp_path / "joined", scene, joined_linked_track, component,
                         [{"from": 0, "to": 2, "source": "machine:reid_join", "constraint": 1}],
                         (np.where(track_component == 2, 0, track_component), track_component, track_t, root))
    a, b = sample.from_round(scene, plain, FINETUNE), sample.from_round(scene, joined, FINETUNE)
    assert a.picked[:, [0, 1, 3]].tolist() == b.picked[:, [0, 1, 3]].tolist(), "the same crops"
    same_a, same_b = a.label[:, None] == a.label[None, :], b.label[:, None] == b.label[None, :]
    assert (same_a == same_b).all(), "the same crops are one person"
    assert (a.different[np.ix_(a.label, a.label)] == b.different[np.ix_(b.label, b.label)]).all(), "the same crops are known negatives"
    assert len(b.ids) == 3 and not b.different[np.ix_(b.label[:1], b.label[-1:])].any(), "the joined parts stay unknown to each other"
    # ... while taking the solution's linked tracks as they are would have made one person of the two parts
    with np.load(joined / "solution.npz") as solution, np.load(joined / "tracks3d.npz") as tracks:
        naive = sample.choose(scene, [solution["identity_0"]], tracks["identity"], tracks["t"], FINETUNE, track_root=tracks["root"])
    assert len(naive.ids) == 2


# --------------------------------------------------------------------------- Build people
TWICE = [(10, "P", 0, 100, 900), (11, "P", 60, 160, 50), (12, "P", 400, 500, 40), (20, "Q", 0, 150, 500), (30, "R", 50, 90, 10)]


def timed_index(tracks=TWICE, apart=((0, 3), (0, 4), (1, 3), (1, 4), (3, 4))) -> ClusterIndex:
    """The fake index as it is written since 2026-11-23: ``overlap`` is the time overlap; only ``apart`` pairs are
    measured apart. Tracks 10 and 11 are tracked together for four seconds and never measured apart."""
    index = make_index(tracks)
    index.overlap = index.coexist.copy()
    index.coexist = np.zeros_like(index.overlap)
    index.distance = np.full(index.overlap.shape, np.nan, np.float32)
    for a, b in apart:
        index.coexist[a, b] = index.coexist[b, a] = True
        index.distance[a, b] = index.distance[b, a] = 3.0
    return index


def test_a_track_tracked_together_with_the_person_but_not_measured_apart_is_offered_and_says_so():
    index = timed_index()
    screen = cluster.next_screen(cluster.State(index), SETTINGS)
    offered = {int(index.track[c["tracks"][0]]): c for c in screen["candidates"]}
    assert int(index.track[screen["anchor"][0]]) == 10
    assert offered[11]["same_time"] and not offered[11]["decoy"], "tracked while 10 is, never measured apart: perhaps 10 tracked twice"
    assert not offered[12]["same_time"] and not offered[12]["decoy"]
    [decoy] = [c for c in screen["candidates"] if c["decoy"]]
    assert int(index.track[decoy["tracks"][0]]) in (20, 30), "the check track is one that IS seen apart from the person"


def test_a_reviewers_join_of_two_such_tracks_is_made_and_one_of_tracks_measured_apart_is_held():
    index = timed_index()
    state = cluster.State(index, screens=[{"anchor": [0], "in": [[1], [3]], "out": [], "unsure": []}])
    assert state.find(0) == state.find(1), "one person tracked twice: joined, as the solve joins it"
    assert state.find(0) != state.find(3) and len(state.held) == 1, "measured apart at the same time: held, as the solve holds it"
    assert state.twice([0], [1]) and not state.twice([0], [3]) and state.coexists([0], [3])


def test_an_index_written_before_only_knows_tracked_at_the_same_time_and_holds_as_before():
    index = make_index(TWICE)  # no ``overlap``: ``coexist`` is the time overlap
    assert index.overlap is None and index.same_time()[0, 1] and not index.twice().any()
    state = cluster.State(index, screens=[{"anchor": [0], "in": [[1]], "out": [], "unsure": []}])
    assert state.find(0) != state.find(1) and state.held == [(0, 1)]


def test_the_index_keeps_what_is_known_about_two_tracks_at_the_same_time(tmp_path):
    index = timed_index()
    index.save(tmp_path, {})
    loaded = ClusterIndex.load(tmp_path)
    assert (loaded.overlap == index.overlap).all() and (loaded.coexist == index.coexist).all()
    assert np.array_equal(loaded.distance, index.distance, equal_nan=True)
    assert int(loaded.twice().sum() // 2) == int(index.overlap.sum() // 2) - 5


def test_an_old_index_is_given_the_tables_without_embedding_anything(tmp_path):
    index = make_index(TWICE)
    index.save(tmp_path, {"tracks": len(index)})
    linked_track, t, root = tracks_of((10, 0, 100, 0.0), (11, 60, 160, 0.2), (12, 400, 500, 0.0), (20, 0, 150, 4.0), (30, 50, 90, None))
    np.savez(tmp_path / "tracks3d.npz", identity=linked_track, t=t, root=root)
    done = cluster_index.retime(None, None, tmp_path, log=lambda *args: None)
    loaded = ClusterIndex.load(tmp_path)
    assert done is not None and loaded.overlap is not None
    assert np.allclose(loaded.vectors, index.vectors, atol=1e-2) and loaded.crop_key == index.crop_key, "no crop changes"
    assert loaded.overlap[0, 1] and not loaded.coexist[0, 1] and loaded.distance[0, 1] == pytest.approx(0.2, abs=1e-3)
    assert loaded.coexist[0, 3] and loaded.coexist[1, 3], "four metres apart for seconds: two people"
    assert loaded.overlap[0, 4] and not loaded.coexist[0, 4], "30 has no 3D position: not measured apart, unknown"
    assert json.loads((tmp_path / cluster_index.META).read_text())["tracks"] == len(index)


# --------------------------------------------------------------------------- the join rule
def test_the_rule_leaves_every_pair_tracked_at_the_same_time_to_people():
    index = timed_index()
    index.generic = make_index(TWICE, noise=0.2, seed=5).vectors
    settings = {**RECIPE["reid_join"], "enabled": True, "min_crops": 4, "generic_min": 0.7}
    found = reid_join.sims(index)
    ok = reid_join.passes(found, index, settings)
    assert found.own[0, 1] > 0.95 and not ok[0, 1], "alike, but tracked at the same time - measured apart or not"
    assert ok[0, 2] and ok[1, 2], "alike and never tracked together: joined"
    made = reid_join.propose(index, cluster.State(index), {**settings, "audit_share": 0.0, "audit_share_near": 0.0}).made
    assert [sorted(join.a + join.b) for join in made] == [[0, 2]], "12 joins 10; 11 would bring a same-time pair in: left to people"


class Workspace:
    def __init__(self, path):
        self.db = Database(path)


def test_the_rule_is_on_for_recordings_created_from_the_recipes_date_on(tmp_path, monkeypatch):
    assert RECIPE["reid_join"]["enabled"] is True and RECIPE["reid_join"]["new_recordings_from"] == "2026-11-23"
    new = Workspace(tmp_path / "new.sqlite3")
    assert new.db.get_meta("workspace_created") is not None and reid_join.enabled(new.db)
    old = Workspace(tmp_path / "old.sqlite3")
    old.db.execute("DELETE FROM meta WHERE key = 'workspace_created'")  # a database made before 2026-11-23 has no such entry
    assert not reid_join.enabled(old.db) and "created before 2026-11-23" in reid_join.why_off(old.db)
    assert reid_join.summary(old.db)["state"] == "off" and reid_join.review(old, 3) == {"state": "off"}
    assert Database(tmp_path / "old.sqlite3").get_meta("workspace_created") is None, "opening it again does not make it new"
    before = Workspace(tmp_path / "before.sqlite3")
    before.db.set_meta("workspace_created", time.mktime(time.strptime("2026-11-22", "%Y-%m-%d")))
    assert not reid_join.enabled(before.db)
    monkeypatch.setitem(RECIPE["reid_join"], "enabled", False)
    assert not reid_join.enabled(new.db) and reid_join.why_off(new.db) == "switched off in the recipe"


def test_an_operator_switches_it_on_or_off_for_one_recording(tmp_path):
    old = Workspace(tmp_path / "old.sqlite3")
    old.db.execute("DELETE FROM meta WHERE key = 'workspace_created'")
    assert "switched on" in reid_join.set_switch(old, True, by="tester") and reid_join.enabled(old.db)
    assert reid_join.summary(old.db)["state"] == "collecting"
    assert "switched off" in reid_join.set_switch(old, False, by="tester") and not reid_join.enabled(old.db)
    assert "by tester" in reid_join.why_off(old.db)
    new = Workspace(tmp_path / "new.sqlite3")
    reid_join.set_switch(new, False)
    assert not reid_join.enabled(new.db), "an operator's decision goes before the date"


def test_no_stage_reads_the_rules_recipe_so_the_switch_makes_nothing_stale():
    from data_engine.engine import STAGES

    assert not [stage.name for stage in STAGES if {"reid_join", "reid_finetune", "cluster"} & set(stage.recipe)]

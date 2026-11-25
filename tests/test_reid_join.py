"""Tracks joined across a gap by appearance (tasks/reid_join.py): an audited machine rule, on for new recordings.

It joins two groups of tracks only when the recording's own model AND the generic model call every pair of their
tracks alike, never against anything a reviewer said, never two groups tracked at the same time. What it records
is a machine decision that gives way to any human answer, a sample of its joins stays asked, and a pair it would
join that a reviewer rules out suspends it.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from synthetic_scene import HAVE_CALIBRATION, SceneBuilder, stationary
from test_cluster import Detections, TRACKS, answer, by_track, make_index

from data_engine.config import RECIPE
from data_engine.solve.cluster_index import ClusterIndex
from data_engine.solve.pipeline import solve
from data_engine.stages import solve as stage
from data_engine.tasks import cluster, reid_join
from data_engine.workspace import Workspace

quiet = dict(log=lambda *args: None)
ON = {**RECIPE["reid_join"], "enabled": True, "warmup": 2, "audit_share": 0.0, "audit_share_near": 0.0, "min_crops": 4,
      "generic_min": 0.7}
P, Q = [0, 1, 2, 3], [4, 5, 6]  # positions of the tracks of persons P and Q in TRACKS; 7 is R


def both(tracks=TRACKS, **options) -> ClusterIndex:
    """The fake index with the generic model's vectors beside the recording's (weaker, but they agree)."""
    index = make_index(tracks, **options)
    index.generic = make_index(tracks, noise=0.2, seed=5).vectors
    return index


def groups(state) -> list[list[int]]:
    return sorted(members for members in state.groups().values() if len(members) > 1)


def run(index, state=None, **settings):
    state = state if state is not None else cluster.State(index)
    proposal = reid_join.propose(index, state, {**ON, **settings}, dataset_id="x")
    return proposal, cluster.State(index, machine=[(join.a[0], join.b[0]) for join in proposal.made])


# --------------------------------------------------------------------------- what it joins
def test_the_owner_switched_it_on_for_new_recordings_and_its_thresholds_are_not_below_the_measured_rule():
    # (2026-11-23: on for recordings created from then on - tests/test_identity_rules.py)
    assert RECIPE["reid_join"]["enabled"] is True and RECIPE["reid_join"]["new_recordings_from"]
    assert RECIPE["reid_join"]["recording_min"] >= 0.95 and RECIPE["reid_join"]["generic_min"] >= 0.7, "never below the measured rule"
    assert RECIPE["reid_join"]["max_rejected"] == 0 and RECIPE["reid_join"]["warmup"] >= 20


def test_tracks_both_models_call_alike_are_joined_and_nothing_else():
    index = both()
    proposal, state = run(index)
    assert groups(state) == [P, Q], "one person each; R, alone, stays alone"
    assert len(proposal.made) == 5 and not proposal.audits and not proposal.rejected
    assert all(join.recording >= 0.95 and join.generic >= 0.7 for join in proposal.made)
    again, _ = run(index)
    assert [(j.a, j.b) for j in again.made] == [(j.a, j.b) for j in proposal.made], "the same state gives the same joins"


def test_the_recordings_model_alone_does_not_join():
    index = both()
    index.generic[index.crops_of(3)] = make_index(noise=0.2, seed=5).vectors[index.crops_of(7)]  # track 13 looks like R to the generic model
    _, state = run(index)
    assert groups(state) == [[0, 1, 2], Q], "the generic model does not agree about track 13: it stays a question"
    index = both()
    index.generic = None
    assert reid_join.propose(index, cluster.State(index), ON).why, "an index without generic vectors: the rule is idle"


def test_every_pair_of_tracks_of_two_groups_has_to_pass():
    index = both()
    # track 12 is unlike track 10 by the recording's model, like the others
    v = index.vectors.copy()
    v[index.crops_of(2)] = 0.75 * v[index.crops_of(1)] + 0.66 * make_index().vectors[index.crops_of(7)]
    index.vectors = v / np.linalg.norm(v, axis=1, keepdims=True)
    found = reid_join.sims(index)
    assert found.own[0, 2] < 0.95, "the fixture: 10 and 12 do not pass"
    _, state = run(index)
    assert state.find(2) != state.find(0), "complete linkage: not joined through 11 or 13 either"


def test_a_track_needs_enough_clear_crops():
    index = both()
    _, state = run(index, min_crops=5)
    assert groups(state) == [], "four crops each in the fixture"


def test_never_two_groups_tracked_at_the_same_time():
    tracks = TRACKS + [(14, "P", 50, 90, 10)]  # looks like P, tracked while 10 is: one person tracked twice, or a mix
    index = both(tracks)
    assert index.coexist[0, 8]
    _, state = run(index)
    assert state.find(8) != state.find(0), "appearance says the same person, the tracks say two: not the rule's to join"
    assert not any(index.coexist[np.ix_(members, members)].any() for members in state.groups().values())


def test_a_reviewers_different_is_never_joined_over_also_not_through_other_joins():
    index = both()
    human = cluster.State(index, different=[(0, 2)])
    proposal, _ = run(index, human)
    state = cluster.State(index, different=[(0, 2)], machine=[(j.a[0], j.b[0]) for j in proposal.made])
    assert state.find(0) != state.find(2), "10 and 12 were called different people"
    assert not state.held, "a join the machine cannot make is not a held answer"
    assert proposal.rejected == [(0, 2)], "a pair it would join that a reviewer ruled out is counted against the rule"
    # with what reviewers joined: 10+11 are one person by a reviewer; 12 is different from 11 -> not joined to that person
    human = cluster.State(index, same=[(0, 1)], different=[(1, 2)])
    proposal, _ = run(index, human)
    state = cluster.State(index, same=[(0, 1)], different=[(1, 2)], machine=[(j.a[0], j.b[0]) for j in proposal.made])
    assert state.find(2) != state.find(0) and state.find(3) in (state.find(0), state.find(2))


def test_what_a_reviewer_left_undecided_is_left_to_people():
    index = both()
    human = cluster.State(index, screens=[{"anchor": [0], "in": [], "out": [], "unsure": [[1]]}])
    proposal, _ = run(index, human)
    assert not any({0, 1} <= set(join.a + join.b) for join in proposal.made)


def test_a_share_of_the_joins_is_left_to_people_and_asked_first():
    index = both()
    proposal, state = run(index, audit_share=1.0, audit_share_near=1.0)
    assert not proposal.made and proposal.audits and groups(state) == [], "every join sampled: nothing is made"
    none, _ = run(index, audit_share=0.0, audit_share_near=0.0)
    assert not none.audits
    # the audited pair stays an ordinary Build-people question, and its group comes first
    settings = {**RECIPE["cluster"], "candidates": 3, "decoys": 0}
    asked = [k for join in proposal.audits for k in join.a + join.b]
    first = cluster.next_screen(cluster.State(index, audits=[k for k in asked if k in Q]), settings)
    assert first["anchor"] == [4], "Q before the larger P: a join of Q is in the audit sample"
    assert cluster.next_screen(cluster.State(index), settings)["anchor"] == [0]
    # reproducible, and about the share
    assert reid_join.audit_sample("x", "a", "b", 0.3) == reid_join.audit_sample("x", "b", "a", 0.3)
    hits = sum(reid_join.audit_sample("x", f"0/{i}/0", f"1/{i}/1", 0.2) for i in range(2000))
    assert 320 < hits < 480


def test_a_sampled_join_is_not_made_behind_the_reviewers_back():
    index = both()
    sampled = {(0, 1)}

    def fake(dataset_id, key_a, key_b, share):
        pair = tuple(sorted(int(key.split("/")[2]) for key in (key_a, key_b)))
        return pair in sampled

    original, reid_join.audit_sample = reid_join.audit_sample, fake
    try:
        proposal, state = run(index, audit_share=0.5)
    finally:
        reid_join.audit_sample = original
    assert [(j.a, j.b) for j in proposal.audits] == [([0], [1])]
    assert state.find(0) != state.find(1), "10 and 11 are not joined through 12 or 13 either: the question is the reviewer's"


def test_the_bound_on_the_share_of_wrong_joins():
    assert reid_join.bound(0) is None and reid_join.bound(60) == pytest.approx(0.0487, abs=1e-3)
    assert 0.04 < reid_join.bound(99, 1) < 0.06 and reid_join.bound(99, 1) > reid_join.bound(100)


def test_the_index_keeps_the_generic_vectors(tmp_path):
    index = both()
    index.save(tmp_path, {})
    again = ClusterIndex.load(tmp_path)
    assert again.generic is not None and np.allclose(again.generic, index.generic, atol=2e-3)
    plain = make_index()
    plain.save(tmp_path, {})
    assert ClusterIndex.load(tmp_path).generic is None, "an index written before: read as before"


# --------------------------------------------------------------------------- on a workspace
@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    ws = Workspace("x", root=tmp_path)
    index = both()
    directory = ws.round_dir(0)
    linked_track = {name: np.full(1000, -1, np.int64) for name in index.cameras}
    for k, row, camera in zip(index.crop_track, index.crop_row, index.crop_camera):
        linked_track[index.cameras[camera]][row] = index.track[k]
    np.savez(directory / "solution.npz", **{f"identity_{name}": values for name, values in linked_track.items()})
    index.save(directory, {})
    ws.__dict__["detections"] = Detections(index)
    cluster._INDEX_CACHE.clear()
    cluster._OVERVIEW.clear()
    monkeypatch.setitem(RECIPE["cluster"], "candidates", 3)
    monkeypatch.setitem(RECIPE["cluster"], "decoys", 0)
    for name, value in ON.items():
        monkeypatch.setitem(RECIPE["reid_join"], name, value)
    yield ws
    ws.db.close()


def machine(workspace, active_only=True):
    return reid_join.joins(workspace.db, active_only=active_only)


def warm_up(workspace):
    """A reviewer rules 11, 12 and 13 in for the person of track 10: three pairs the rule would have joined."""
    task = cluster.open_or_next(workspace)
    tiles = by_track(task)
    answer(workspace, task, {tiles[11]: "in", tiles[12]: "in", tiles[13]: "in"})
    return task


def test_switched_off_nothing_happens(workspace, monkeypatch):
    monkeypatch.setitem(RECIPE["reid_join"], "enabled", False)
    warm_up(workspace)
    assert reid_join.review(workspace, 1) == {"state": "off"} and reid_join.adopt(workspace, 1)["joined"] == 0
    index = cluster.load_index(workspace)
    assert not cluster.state_of(workspace, index).machine and not machine(workspace) and workspace.db.adoption("reid_join") is None
    assert reid_join.summary(workspace.db, workspace)["state"] == "off"


def test_it_joins_nothing_before_reviewers_have_confirmed_the_warm_up(workspace):
    index = cluster.load_index(workspace)
    assert reid_join.review(workspace, 1)["state"] == "collecting" and reid_join.adopt(workspace, 1)["joined"] == 0
    assert not cluster.state_of(workspace, index).machine
    warm_up(workspace)
    assert reid_join.summary(workspace.db, workspace)["agreeing_in_a_row"] == 3, "counted as soon as it is answered"
    assert not cluster.state_of(workspace, index).machine, "but the state changes with a round"
    assert reid_join.review(workspace, 2)["state"] == "adopting"
    assert reid_join.review(workspace, 3)["confirmed"] == 3, "an answer is counted once"


def test_without_a_warm_up_it_adopts_at_once(workspace, monkeypatch):
    monkeypatch.setitem(RECIPE["reid_join"], "warmup", 0)
    assert reid_join.review(workspace, 1)["state"] == "adopting" and reid_join.adopt(workspace, 1)["joined"] == 5


def test_its_joins_are_machine_decisions_about_the_crops_compared(workspace):
    index = cluster.load_index(workspace)
    warm_up(workspace)
    reid_join.review(workspace, 1)
    state = cluster.state_of(workspace, index)
    assert groups(state) == [P, Q] and len(state.machine) == 2, "the screens and the lane chart see the joins at once"
    assert cluster.overview(workspace)["machine"] == {"joins": 2}
    assert not machine(workspace), "nothing is recorded before a round"
    result = reid_join.adopt(workspace, 1)
    made = machine(workspace)
    assert result == {"state": "adopting", "joined": 2, "audits": 0} and len(made) == 2
    for constraint in made:
        assert constraint["source"] == "machine:reid_join:v1" and constraint["kind"] == "same" and constraint["task_id"] is None
        detail = constraint["detail"]
        assert detail["across_time"] and detail["similarity"]["recording"] >= 0.95 and detail["similarity"]["generic"] >= 0.7
        assert set(constraint["a"] + constraint["b"]) <= set(index.crop_key), "keyed by detection keys, not by track numbers"
        assert not detail.get("ledger_only"), "it changes labels: the solve has to run"
    assert reid_join.adopt(workspace, 2)["joined"] == 0 and len(machine(workspace)) == 2, "not recorded twice"
    assert groups(cluster.state_of(workspace, index)) == [P, Q]
    assert groups(cluster.state_of(workspace, index, machine=False)) == [P], "what reviewers said, alone"
    info = reid_join.summary(workspace.db, workspace)
    assert info["state"] == "adopting" and info["joined"] == 2 and info["confirmed"] == 3 and info["error_bound_95"] > 0.5


def test_the_person_is_not_asked_about_what_the_rule_joined(workspace, monkeypatch):
    index = cluster.load_index(workspace)
    warm_up(workspace)
    # without the rule the next screen asks whether 21 and 22 are the person of track 20
    asked = cluster.next_screen(cluster.state_of(workspace, index, machine=False))
    assert [int(index.track[k]) for k in asked["anchor"]] == [20]
    assert sorted(int(index.track[c["tracks"][0]]) for c in asked["candidates"]) == [21, 22]
    reid_join.review(workspace, 1)
    assert cluster.open_or_next(workspace) is None, "the rule joined them: nothing is left to ask in this recording"
    lanes = cluster.overview(workspace, min_seconds=0)["lanes"]
    assert sorted(lane["tracks"] for lane in lanes) == [1, 3, 4], "and the lane chart shows Q as one person of three tracks"


def test_a_screen_finishes_its_person_also_when_its_crops_show_only_some_of_the_tracks(workspace, monkeypatch):
    """With joins of the rule in the state, a screen finishes the person it was about - the whole person, whatever
    tracks its few anchor crops happened to come from - and is not asked again."""
    monkeypatch.setitem(RECIPE["cluster"], "anchor_crops", 1)  # one crop: of one of the person's four tracks
    index = cluster.load_index(workspace)
    warm_up(workspace)
    reid_join.review(workspace, 1)
    state = cluster.state_of(workspace, index)
    assert state.machine and cluster.next_screen(state) is None
    task_payload = cluster.payload(workspace, index, {"anchor": P, "candidates": [], "cannot_both": [], "screen": 2, "pass": 1})
    assert len(task_payload["reference_keys"]) == 1 and task_payload["cluster"]["anchor_tracks"] == [10, 11, 12, 13]
    task_id = workspace.db.add_task("cluster", "cluster:again:2", task_payload, priority=1.0, round_number=0)
    workspace.db.answer_task(task_id, {"candidates": {}, "images": {}}, "ian")
    state = cluster.state_of(workspace, index)
    assert state.find(0) in state.finished, "nothing was added on a screen about all four tracks: the person is finished"


def test_a_reviewers_answer_wins_at_once_and_suspends_the_rule_at_the_next_round(workspace):
    index = cluster.load_index(workspace)
    warm_up(workspace)
    reid_join.review(workspace, 1)
    reid_join.adopt(workspace, 1)
    assert cluster.state_of(workspace, index).find(6) == cluster.state_of(workspace, index).find(4)
    # a reviewer says track 22 is not the person of track 20 (a person review, or any later answer)
    said = workspace.db.add_constraint("different", [index.crop_key[int(index.crops_of(4)[0])]], [index.crop_key[int(index.crops_of(6)[0])]],
                                       source="human", round_number=2, detail={"task_type": "person_review"})
    cluster._OVERVIEW.clear()
    state = cluster.state_of(workspace, index)
    assert state.find(6) != state.find(4), "the recorded join gives way without anybody superseding it"
    outcome = reid_join.review(workspace, 2)
    assert outcome["state"] == "suspended" and outcome["rejected"] == 1
    assert not machine(workspace) and len(machine(workspace, active_only=False)) == 2, "withdrawn, kept with the reason"
    assert all("revoked" in constraint["detail"] for constraint in machine(workspace, active_only=False))
    assert workspace.db.constraint_active(said), "the reviewer's answer stands"
    assert not cluster.state_of(workspace, index).machine and reid_join.adopt(workspace, 2)["joined"] == 0
    info = reid_join.summary(workspace.db, workspace)
    assert info["state"] == "suspended" and "ruled out" in info["suspended_by"]["what"] and info["withdrawn"] == 2
    # an operator may let it start again; it needs the warm-up anew, and never joins that pair
    assert reid_join.resume(workspace).startswith("resumed")
    assert reid_join.review(workspace, 3)["state"] == "collecting"


def test_a_different_inside_a_track_the_rule_made_is_seen_after_the_solve_applied_the_join(workspace):
    """Once a solve has applied a join, its tracks are ONE track of the next index. A reviewer who then says two
    of its crops are different people contradicts the join all the same: it is judged on the index it was made on."""
    old = cluster.load_index(workspace)
    warm_up(workspace)
    reid_join.review(workspace, 1)
    assert reid_join.adopt(workspace, 1)["joined"] == 2
    # the next round's solution: the tracks 20, 21 and 22 are one linked track, and so they are one track of its index
    merged = {4: 4, 5: 4, 6: 4, 7: 5}
    place = np.array([merged.get(int(k), int(k)) for k in old.crop_track])
    first = np.array([old.first[k] for k in (0, 1, 2, 3, 4, 7)])
    last = np.array([old.last[0], old.last[1], old.last[2], old.last[3], old.last[6], old.last[7]])
    coexist = (first[:, None] <= last[None, :]) & (first[None, :] <= last[:, None]) & ~np.eye(6, dtype=bool)
    following = ClusterIndex(round=1, weights_sha256="w", cameras=old.cameras, track=np.array([10, 11, 12, 13, 20, 30]),
                             first=first, last=last, detections=np.array([1800, 100, 80, 60, 1160, 20]),
                             head=np.array([900, 50, 40, 30, 580, 10]), coexist=coexist, crop_track=place,
                             crop_camera=old.crop_camera, crop_row=old.crop_row, crop_t=old.crop_t, crop_key=old.crop_key,
                             vectors=old.vectors, generic=old.generic)
    directory = workspace.round_dir(1)
    linked_track = {name: np.full(1000, -1, np.int64) for name in old.cameras}
    for k, row, camera in zip(place, old.crop_row, old.crop_camera):
        linked_track[old.cameras[camera]][row] = following.track[k]
    np.savez(directory / "solution.npz", **{f"identity_{name}": values for name, values in linked_track.items()})
    following.save(directory, {})
    cluster._INDEX_CACHE.clear()
    cluster._OVERVIEW.clear()
    index = cluster.load_index(workspace)
    assert index.round == 1 and len(index) == 6 and not reid_join.pending_edges(workspace, index), "the joins are applied"
    assert reid_join.review(workspace, 2)["state"] == "adopting" and len(machine(workspace)) == 2
    # a reviewer: this crop (of what was track 22) is not the person of that crop (of what was track 20)
    workspace.db.add_constraint("different", [old.crop_key[int(old.crops_of(6)[0])]], [old.crop_key[int(old.crops_of(4)[0])]],
                                source="human", round_number=3, detail={"task_type": "person_review"})
    outcome = reid_join.review(workspace, 3)
    assert outcome["state"] == "suspended" and outcome["rejected"] == 1 and outcome["withdrawn"] == 2
    assert not machine(workspace), "both joins of that person are withdrawn: nothing says which of them was wrong"


def test_a_pair_it_would_join_that_a_reviewer_rules_out_on_a_screen_suspends_it(workspace):
    index = cluster.load_index(workspace)
    task = cluster.open_or_next(workspace)
    tiles = by_track(task)
    answer(workspace, task, {tiles[11]: "in", tiles[12]: "in", tiles[13]: "out"})
    assert reid_join.review(workspace, 1)["state"] == "suspended", "before it ever joined: its warm-up found an exception"
    assert not cluster.state_of(workspace, index).machine
    assert len(reid_join.summary(workspace.db, workspace)["rejected"]) == 1


def test_a_join_the_solve_could_not_apply_is_withdrawn(workspace):
    index = cluster.load_index(workspace)
    warm_up(workspace)
    reid_join.review(workspace, 1)
    reid_join.adopt(workspace, 1)
    held = machine(workspace)[0]
    (workspace.round_dir(0) / "solve.json").write_text(json.dumps({"events": [
        {"step": "identity", "machine_links_held": [{"from": 1, "to": 2, "constraint": held["id"], "kind": "apart"}]}]}))
    reid_join.review(workspace, 2)
    assert held["id"] not in {c["id"] for c in machine(workspace)} and len(machine(workspace)) == 1
    assert "measured apart" in next(c for c in machine(workspace, active_only=False) if c["id"] == held["id"])["detail"]["revoked"]
    state = cluster.state_of(workspace, index)
    tracks = index.tracks_of_keys(workspace, held["a"]) + index.tracks_of_keys(workspace, held["b"])
    assert len({state.find(k) for k in tracks}) > 1, "and it is not joined again: its tracks are left to people"


def test_revoke_withdraws_everything(workspace):
    warm_up(workspace)
    reid_join.review(workspace, 1)
    reid_join.adopt(workspace, 1)
    assert reid_join.revoke(workspace).startswith("revoked: 2")
    assert not machine(workspace) and reid_join.summary(workspace.db)["state"] == "revoked"
    assert reid_join.review(workspace, 2)["state"] == "revoked"


# --------------------------------------------------------------------------- the solve
def scene_with_three(tmp_path):
    ws = Workspace("e", root=tmp_path)
    sim = SceneBuilder(300, seed=1)
    early = sim.add_person(stationary((-100, -50), 300))
    later = sim.add_person(stationary((0, 100), 300, phase0=1))
    other = sim.add_person(stationary((150, -100), 300, phase0=2))
    sim.see(early, ["0", "1"], 0, 100), sim.see(later, ["0", "2", "3"], 200, 300), sim.see(other, ["1", "2", "3"], 0, 300)
    scene = sim.build()
    scene.scene.workspace = SimpleNamespace(dataset=SimpleNamespace(
        cameras={camera.camera: SimpleNamespace(width=2048, height=1536) for camera in scene.scene.cameras}))

    def keys(who, camera, t):
        c, r = scene.endpoint(who, camera, t)
        return [scene.scene.cameras[c].detections.key(int(r))]

    def linked_track(who, camera, t, solved):
        c, r = scene.endpoint(who, camera, t)
        return int(solved.linked_track_of_label[int(solved.labels.label[c][r])])

    return ws, scene, keys, linked_track, (early, later, other)


@pytest.mark.skipif(not HAVE_CALIBRATION, reason="standard calibration not available")
@pytest.mark.parametrize("case", ["join", "against a different", "two places"])
def test_a_round_applies_a_machine_join_only_where_nothing_stands_against_it(tmp_path, case):
    ws, scene, keys, linked_track, (early, later, other) = scene_with_three(tmp_path)
    first = keys(early, "0", 50) + keys(early, "1", 80)
    second = keys(other, "1", 60) if case == "two places" else keys(later, "0", 250) + keys(later, "2", 220)
    made = ws.db.add_constraint("same", first, second, source=reid_join.source(), round_number=1,
                                detail={"rule": "reid_join", "across_time": True})
    if case == "against a different":
        ws.db.add_constraint("different", keys(early, "1", 30), keys(later, "3", 280), source="human", round_number=1,
                             detail={"task_type": "cluster"})
    constraints, _ = stage.load_constraints(SimpleNamespace(db=ws.db, log=lambda *a, **k: None), scene.scene)
    assert constraints.machine_ids == [made] and not constraints.same and not constraints.across_time, "not a reviewer's same"
    solved = solve(scene.scene, RECIPE, constraints=constraints, **quiet)
    one = linked_track(early, "0", 50, solved) == (linked_track(other, "1", 60, solved) if case == "two places" else linked_track(later, "0", 250, solved))
    assert not solved.links.conflicts, "never a held answer: nobody is asked about a machine's join"
    if case == "join":
        assert one and [link for link in solved.links.accepted if link.get("source") == "machine:reid_join"][0]["constraint"] == made
        assert not solved.links.machine_held
    else:
        assert not one
        held = solved.links.machine_held
        assert held and {entry["constraint"] for entry in held} == {made}
        assert {entry["kind"] for entry in held} == {"different" if case == "against a different" else "apart"}
    ws.db.close()

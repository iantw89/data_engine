"""Build a person (tasks/cluster.py, solve/cluster_index.py): screens that gather the tracks of one person.

The generator only selects and orders what is shown. Every join and every "different" is the reviewer's answer on
the crops shown; a "same" joins linked tracks like a re-identification answer, and a join between tracks that are
tracked at the same time is held by the solver, never made.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from synthetic_scene import HAVE_CALIBRATION, SceneBuilder, stationary

from webclient import admin_client
from data_engine.config import RECIPE
from data_engine.solve import cluster_index
from data_engine.solve.cluster_index import ClusterIndex
from data_engine.solve.pipeline import solve
from data_engine.stages import solve as stage
from data_engine.tasks import cluster
from data_engine.tasks.apply import apply_task_answer, outcome
from data_engine.taxonomy import TASK_TYPES, UI_KINDS
from data_engine.web.validate import AnswerError, validate_answer
from data_engine.workspace import Workspace

quiet = dict(log=lambda *args: None)
SETTINGS = {**RECIPE["cluster"], "score": "mean", "candidates": 3, "decoys": 1}

# linked track, person, first, last, head detections
TRACKS = [(10, "P", 0, 100, 900), (11, "P", 200, 300, 50), (12, "P", 400, 500, 40), (13, "P", 600, 700, 30),
          (20, "Q", 0, 150, 500), (21, "Q", 250, 350, 60), (22, "Q", 650, 700, 20), (30, "R", 50, 90, 10)]
AXIS = {"P": 0, "Q": 1, "R": 2}


def make_index(tracks=TRACKS, crops=4, dim=6, noise=0.05, seed=0) -> ClusterIndex:
    """Tracks of people whose crops point along their person's axis; two tracks coexist where their times overlap.
    Crop ``j`` of track ``k`` is detection ``<camera j % 2>/<first + j>/<k>``."""
    rng = np.random.default_rng(seed)
    n = len(tracks)
    vectors, crop_track, crop_camera, crop_row, crop_t, keys = [], [], [], [], [], []
    for k, (_linked_track, person, first, _last, _head) in enumerate(tracks):
        for j in range(crops):
            v = rng.normal(0, noise, dim)
            v[AXIS[person]] += 1.0
            vectors.append(v / np.linalg.norm(v))
            crop_track.append(k), crop_camera.append(j % 2), crop_row.append(k * 100 + j), crop_t.append(first + j)
            keys.append(f"{j % 2}/{first + j}/{k}")
    first = np.array([t[2] for t in tracks])
    last = np.array([t[3] for t in tracks])
    coexist = (first[:, None] <= last[None, :]) & (first[None, :] <= last[:, None]) & ~np.eye(n, dtype=bool)
    return ClusterIndex(round=0, weights_sha256="w", cameras=["0", "1"], track=np.array([t[0] for t in tracks]),
                        first=first, last=last, detections=np.array([t[4] * 2 for t in tracks]),
                        head=np.array([t[4] for t in tracks]), coexist=coexist, crop_track=np.array(crop_track),
                        crop_camera=np.array(crop_camera), crop_row=np.array(crop_row), crop_t=np.array(crop_t),
                        crop_key=keys, vectors=np.array(vectors, np.float32))


def ids(index, tracks) -> list[int]:
    return sorted(int(index.track[k]) for k in tracks)


def shown(index, screen) -> list[int]:
    return [int(index.track[c["tracks"][0]]) for c in screen["candidates"] if not c["decoy"]]


# --------------------------------------------------------------------------- the generator
def test_the_first_screen_is_about_the_largest_track_and_offers_what_can_be_the_same_person():
    index = make_index()
    screen = cluster.next_screen(cluster.State(index), SETTINGS)
    assert ids(index, screen["anchor"]) == [10] and screen["screen"] == 1, "most head detections first"
    assert sorted(shown(index, screen)) == [11, 12, 13], "the three most alike, none tracked at the same time as the anchor"
    [decoy] = [c for c in screen["candidates"] if c["decoy"]]
    assert ids(index, decoy["tracks"]) in ([20], [30]), "one track that IS tracked at the same time, shown like the others"
    assert cluster.next_screen(cluster.State(index), SETTINGS) == screen, "the same state gives the same screen"
    assert not [c for c in cluster.next_screen(cluster.State(index), {**SETTINGS, "decoys": 0})["candidates"] if c["decoy"]]


def test_what_is_ruled_in_joins_at_once_and_the_next_screen_is_about_the_same_person():
    index = make_index()
    first = {"anchor": [0], "in": [[1], [2]], "out": [], "unsure": [[3]]}
    state = cluster.State(index, screens=[first])
    screen = cluster.next_screen(state, SETTINGS)
    assert ids(index, screen["anchor"]) == [10, 11, 12] and screen["screen"] == 2
    offered = shown(index, screen)
    assert 13 not in offered, "left unmarked for this person: not offered to it again in this pass"
    assert set(offered) <= {21, 22}, "tracks at the same time as any track of the person are never candidates"
    # nothing is ruled in on that screen: the person is finished, the next largest group follows
    state = cluster.State(index, screens=[first, {"anchor": [0], "in": [], "out": [[5]], "unsure": [[6]]}])
    screen = cluster.next_screen(state, SETTINGS)
    assert ids(index, screen["anchor"]) == [20]
    assert 10 not in shown(index, screen) and 11 not in shown(index, screen), "kept apart by the 'out' (21 against the person)"


def test_out_and_human_constraints_keep_tracks_apart_and_same_groups_them():
    index = make_index()
    state = cluster.State(index, same=[(0, 1)], different=[(0, 2)])
    screen = cluster.next_screen(state, SETTINGS)
    assert ids(index, screen["anchor"]) == [10, 11]
    assert 12 not in shown(index, screen), "a reviewer's 'different' is never offered again"
    assert 13 in shown(index, screen)


def test_a_join_between_tracks_tracked_at_the_same_time_is_not_made_here():
    index = make_index()
    state = cluster.State(index, screens=[{"anchor": [0], "in": [[4]], "out": [], "unsure": []}])  # the decoy, ruled in
    assert state.find(0) != state.find(4) and state.held == [(0, 4)]
    assert 0 in state.finished or state.find(0) in state.finished, "nothing was joined: the screen added nothing"
    two = cluster.State(index, same=[(0, 4)])
    assert two.find(0) != two.find(4)
    # nor one that a reviewer's "different" stands against (two answers that contradict each other)
    both = cluster.State(index, same=[(0, 1)], different=[(0, 1)])
    assert both.find(0) != both.find(1) and both.held == [(0, 1)]


def test_two_candidates_tracked_at_the_same_time_are_marked_and_everyone_gets_a_turn():
    index = make_index()
    screen = cluster.next_screen(cluster.State(index), {**SETTINGS, "candidates": 7, "decoys": 0})
    tracks = [ids(index, c["tracks"])[0] for c in screen["candidates"]]
    pairs = {frozenset((tracks[i], tracks[j])) for i, j in screen["cannot_both"]}
    assert frozenset((21, 11)) in pairs and frozenset((13, 22)) in pairs
    # skipping a screen finishes its anchor for the pass; when nobody is left there is no screen
    state = cluster.State(index)
    seen = []
    for _ in range(20):
        screen = cluster.next_screen(state, SETTINGS)
        if screen is None:
            break
        seen.append(ids(index, screen["anchor"])[0])
        state.apply({"anchor": screen["anchor"], "skipped": True})
    assert seen[:2] == [10, 20] and len(seen) == len(set(seen)) == len(TRACKS) and cluster.next_screen(state, SETTINGS) is None


def test_another_pass_offers_what_was_left_undecided_and_nothing_else():
    """A reviewer gets to know the people of a recording as the work goes on: what was left open can be gone through
    again without a round. Everything ruled in or out stays; tracks that were never left open are not brought up."""
    index = make_index()
    first = {"anchor": [0], "in": [[1]], "out": [[2]], "unsure": [[3]]}  # 11 in, 12 out, 13 left
    state = cluster.State(index, screens=[first, {"anchor": [0], "in": [], "out": [], "unsure": []}])
    assert state.find(0) in state.finished and state.undecided() == 1 and state.passes == 1
    again = cluster.State(index, screens=[first, {"anchor": [0], "in": [], "out": [], "unsure": []}, {"restart": True}])
    assert again.passes == 2 and again.undecided() == 1 and not again.finished
    assert again.find(0) == again.find(1) and frozenset((0, 2)) in again.apart, "what was said stays"
    screen = cluster.next_screen(again, SETTINGS)
    assert ids(index, screen["anchor"]) == [10, 11] and screen["pass"] == 2
    assert [ids(index, c["tracks"]) for c in screen["candidates"]] == [[13]], "only the track left open; no decoy, nobody new"
    # left open again: it stays undecided, and is offered again by a further pass; ruled in: nothing is left
    again.apply({"anchor": screen["anchor"], "in": [], "out": [], "unsure": [[3]]})
    assert cluster.next_screen(again, SETTINGS) is None and again.undecided() == 1
    again.new_pass()
    screen = cluster.next_screen(again, SETTINGS)
    assert again.passes == 3 and [ids(index, c["tracks"]) for c in screen["candidates"]] == [[13]]
    again.apply({"anchor": screen["anchor"], "in": [[3]], "out": [], "unsure": []})
    assert again.find(3) == again.find(0) and again.undecided() == 0 and cluster.next_screen(again, SETTINGS) is None


def test_scores_and_the_spread_of_crops():
    index = make_index()
    for how in cluster_index.SCORES:
        assert index.score([0], [1], how) > index.score([0], [5], how), how
    with pytest.raises(ValueError):
        index.score([0], [1], "nope")
    held = np.array([True, False, True, False, False, True, False, False])
    assert cluster_index.spread(held[:3], 4).tolist() == [0, 1, 2], "few crops: all"
    assert cluster_index.spread(held, 2).tolist() == [0, 5], "crops the store holds first, evenly"
    assert cluster_index.spread(held, 5).tolist() == [0, 1, 2, 5, 7], "filled up evenly from the others"


def test_the_index_is_stored_next_to_the_solution(tmp_path):
    index = make_index()
    index.save(tmp_path, {"tracks": len(index)})
    again = ClusterIndex.load(tmp_path)
    assert again.track.tolist() == index.track.tolist() and again.crop_key == index.crop_key and again.round == 0
    assert np.allclose(again.vectors, index.vectors, atol=2e-3) and again.coexist.tolist() == index.coexist.tolist()
    assert ClusterIndex.load(tmp_path / "nothing") is None


# --------------------------------------------------------------------------- the task: payload, validation, answer
class Detections:
    """Every key of the fake index is a detection: its row is ``<track position> * 100 + <crop>``."""

    def __init__(self, index):
        self.rows = {key: int(row) for key, row in zip(index.crop_key, index.crop_row)}

    def lookup(self, key):
        return np.array([10.0, 20.0, 110.0, 220.0, 0.9]), None

    def camera(self, name):
        rows = self.rows
        return SimpleNamespace(row_of_key=lambda key: rows[key] if key in rows and key.split("/")[0] == name else (_ for _ in ()).throw(KeyError(key)))


@pytest.fixture()
def workspace(tmp_path):
    """A workspace whose latest round holds the fake index and a solution that gives every crop its track."""
    ws = Workspace("x", root=tmp_path)
    index = make_index()
    directory = ws.round_dir(0)
    linked_track = {name: np.full(1000, -1, np.int64) for name in index.cameras}
    for k, row, camera in zip(index.crop_track, index.crop_row, index.crop_camera):
        linked_track[index.cameras[camera]][row] = index.track[k]
    np.savez(directory / "solution.npz", **{f"identity_{name}": values for name, values in linked_track.items()})
    index.save(directory, {})
    ws.__dict__["detections"] = Detections(index)
    cluster._INDEX_CACHE.clear()
    yield ws
    ws.db.close()


def answer(workspace, task, candidates, images=None, user="ian"):
    cleaned = validate_answer(task["payload"]["ui"], task["payload"], {"candidates": candidates, "images": images or {}})
    workspace.db.answer_task(task["id"], cleaned, user)
    return workspace.db.task(task["id"])


def by_track(task) -> dict[int, str]:
    return {c["track"]: str(c["id"]) for c in task["payload"]["candidates"]}


def test_a_screen_is_a_task_made_on_demand(workspace, monkeypatch):
    monkeypatch.setitem(RECIPE["cluster"], "candidates", 3)
    assert cluster.available(workspace) == {"available": True, "round": 0, "tracks": len(TRACKS)}
    task = cluster.open_or_next(workspace)
    payload = task["payload"]
    assert task["type"] == "cluster" == cluster.TASK_TYPE and payload["ui"] == TASK_TYPES["cluster"].ui == "cluster" in UI_KINDS
    assert task["subject"] == f"cluster:{payload['cluster']['anchor_key']}:1" and payload["reference"]["tracks"] == [10]
    assert cluster.open_or_next(workspace)["id"] == task["id"], "an open screen is returned again, not made twice"
    tiles = by_track(task)
    assert {11, 12, 13} <= set(tiles) and len(payload["candidates"]) == 4
    [decoy] = [c for c in payload["candidates"] if c.get("decoy")]
    for candidate in payload["candidates"]:
        assert len(candidate["panels"]) == 2 == len(candidate["keys"]) and len(candidate["more"]) == 2
        assert {p["camera"] for p in candidate["panels"]} == {"0", "1"}, "two crops, of different cameras where there are"
    # ruled in: the next screen is about the same person, with what was ruled in
    answer(workspace, task, {tiles[11]: "in", tiles[12]: "in", str(decoy["id"]): "out"})
    second = cluster.open_or_next(workspace)
    assert second["id"] != task["id"] and second["payload"]["reference"]["tracks"] == [10, 11, 12]
    assert second["subject"].endswith(":2") and second["payload"]["cluster"]["screen"] == 2
    assert 13 not in by_track(second), "left unmarked: not offered to this person again"
    # nothing ruled in: the person is finished and the next one follows; a skipped screen finishes its person too
    answer(workspace, second, {})
    third = cluster.open_or_next(workspace)
    assert third["payload"]["reference"]["tracks"] == [20]
    workspace.db.set_task_status(third["id"], "skipped")
    assert cluster.open_or_next(workspace)["payload"]["reference"]["tracks"][0] not in (10, 20)


def test_a_crop_flagged_on_a_screen_is_not_shown_on_the_next_one(workspace, monkeypatch):
    monkeypatch.setitem(RECIPE["cluster"], "candidates", 3)
    monkeypatch.setitem(RECIPE["cluster"], "anchor_crops", 2)
    task = cluster.open_or_next(workspace)
    flagged = task["payload"]["reference_keys"][0]
    answer(workspace, task, {by_track(task)[11]: "in"}, images={flagged: {"bad_pose": True}})
    following = cluster.open_or_next(workspace)
    shown_keys = following["payload"]["reference_keys"] + [k for c in following["payload"]["candidates"] for k in c["keys"]]
    assert following["payload"]["reference"]["tracks"] == [10, 11] and flagged not in shown_keys
    assert following["payload"]["reference"]["flagged_before"] == 1, "the screen says that a crop of it was flagged before"
    assert all(c["flagged_before"] == 0 for c in following["payload"]["candidates"])


def test_the_undecided_are_gone_through_again_on_request(workspace, monkeypatch):
    monkeypatch.setitem(RECIPE["cluster"], "candidates", 3)
    task = cluster.open_or_next(workspace)
    left = {track for track in by_track(task) if track != 11}  # shown with this person and left open
    assert not cluster.look_again(workspace), "not while a screen is open"
    answer(workspace, task, {by_track(task)[11]: "in"})  # the others are left open
    for _ in range(30):  # every further screen is left as it is: the pass runs out
        task = cluster.open_or_next(workspace)
        if task is None:
            break
        assert task["payload"]["cluster"]["pass"] == 1
        if 10 in task["payload"]["reference"]["tracks"]:
            left |= set(by_track(task))
        assert not cluster.look_again(workspace), "not while the pass has screens left"
        answer(workspace, task, {})
    assert task is None
    before = cluster.progress(workspace)
    assert before["pass"] == 1 and before["undecided"] > 0
    joined = [c for c in workspace.db.constraints()]
    assert cluster.look_again(workspace, "ian")
    assert workspace.db.get_meta(cluster.RESTARTS)["round"] == 0 and len(workspace.db.constraints()) == len(joined)
    task = cluster.open_or_next(workspace)
    info = task["payload"]
    assert info["cluster"]["pass"] == 2 and info["title"].endswith("the undecided again")
    assert info["reference"]["tracks"] == [10, 11], "the person as built so far"
    offered = {c["track"] for c in info["candidates"]}
    assert offered and offered <= left, "only tracks that were left open for this person"
    assert cluster.progress(workspace) == {"pass": 2, "undecided": before["undecided"]}


def test_the_dashboard_sees_the_people_as_built_so_far(workspace, monkeypatch):
    """The head area's lanes and coverage move with every answered screen, before any round applies it."""
    monkeypatch.setitem(RECIPE["cluster"], "candidates", 3)
    head = {track: n for track, _person, _first, _last, n in TRACKS}
    start = cluster.overview(workspace, min_seconds=9.0)  # the fake tracks last 4 to 15 seconds
    assert start["available"] and start["coverage"] == {"head": sum(head.values()), "built": 0,
                                                        "main_not_built": sum(head.values()) - head[30] - head[22],
                                                        "pieces": head[30] + head[22]}
    assert [lane["track"] for lane in start["lanes"]][0] == 20 and not any(lane["built"] for lane in start["lanes"])
    assert start["pieces"]["with_clear_views"] == 2 and start["pieces"]["without_clear_views"] == 0
    assert start["to_build"] == len(TRACKS), "everybody still has a screen coming"
    task = cluster.open_or_next(workspace)
    answer(workspace, task, {by_track(task)[11]: "in"})
    joined = cluster.overview(workspace, min_seconds=9.0)
    [lane] = [lane for lane in joined["lanes"] if lane["track"] == 10]
    assert lane["tracks"] == 2 and lane["segments"] == [[0.0, 10.1], [20.0, 30.1]] and lane["tracked_s"] == 20.2
    assert lane["head"] == head[10] + head[11] and not lane["built"] and joined["coverage"]["built"] == 0
    answer(workspace, cluster.open_or_next(workspace), {})  # nothing more for this person
    built = cluster.overview(workspace, min_seconds=9.0)
    [lane] = [lane for lane in built["lanes"] if lane["track"] == 10]
    assert lane["built"] and built["coverage"]["built"] == head[10] + head[11] and built["undecided"] > 0
    assert built["to_build"] == len(TRACKS) - 2, "the person built (two tracks) has no screen coming in this pass"
    assert built["coverage"]["built"] + built["coverage"]["main_not_built"] + built["coverage"]["pieces"] == sum(head.values())


def test_a_screen_of_an_older_solution_is_withdrawn(workspace):
    task = cluster.open_or_next(workspace)
    stale = dict(task["payload"], cluster={**task["payload"]["cluster"], "round": -5})
    workspace.db.update_task(task["id"], stale, priority=1.0)
    fresh = cluster.open_or_next(workspace)
    assert fresh["id"] != task["id"] and workspace.db.task(task["id"])["status"] == "superseded"


def test_without_an_index_there_is_no_screen(tmp_path):
    ws = Workspace("y", root=tmp_path)
    cluster._INDEX_CACHE.clear()
    assert cluster.available(ws) == {"available": False} and cluster.open_or_next(ws) is None
    ws.db.close()


def test_the_answer_is_validated(workspace):
    task = cluster.open_or_next(workspace)
    payload, tiles = task["payload"], by_track(task)
    cleaned = validate_answer("cluster", payload, {"candidates": {tiles[11]: "in"}})
    assert cleaned["candidates"][tiles[11]] == "in" and set(cleaned["candidates"].values()) == {"in", "unsure"}, "left out = unsure"
    [decoy] = [c for c in payload["candidates"] if c.get("decoy")]
    said = validate_answer("cluster", payload, {"candidates": {str(decoy["id"]): "in"}})
    assert said["decoys"] == {"shown": [str(decoy["id"])], "ruled_in": [str(decoy["id"])], "ruled_out": []}, "recorded, not refused"
    for bad in ({"candidates": {"99": "in"}}, {"candidates": {tiles[11]: "same"}}, {"images": {"0/1/1": {"exclude": "mixed"}}},
                {"images": {payload["candidates"][0]["keys"][0]: {"exclude": "sideways"}}}):
        with pytest.raises(AnswerError):
            validate_answer("cluster", payload, bad)
    # "someone else" needs one always-shown crop of that track left
    first = next(c for c in payload["candidates"] if c["track"] == 11)
    popup = first["more"][0]["highlight"][0]
    validate_answer("cluster", payload, {"images": {popup: {"exclude": "other_person"}}})
    with pytest.raises(AnswerError):
        validate_answer("cluster", payload, {"images": {**{key: {"exclude": "unsure"} for key in first["keys"]},
                                                        popup: {"exclude": "other_person"}}})


def test_what_an_answer_records(workspace):
    task = cluster.open_or_next(workspace)
    payload, tiles = task["payload"], by_track(task)
    anchor = payload["reference_keys"]
    first, second = (next(c for c in payload["candidates"] if c["track"] == track) for track in (11, 12))
    [decoy] = [c for c in payload["candidates"] if c.get("decoy")]
    popup = first["more"][0]["highlight"][0]
    task = answer(workspace, task, {tiles[11]: "in", tiles[12]: "out", str(decoy["id"]): "in"},
                  images={popup: {"exclude": "other_person"}, second["keys"][0]: {"exclude": "mixed"},
                          anchor[0]: {"bad_pose": True}, second["more"][0]["highlight"][0]: {"exclude": "unsure"}})
    result = apply_task_answer(workspace, task, 1)
    assert result["decided"]
    rows = [(c["kind"], c["a"], c["b"], {k: v for k, v in c["detail"].items() if k not in ("answered_by", "task_type")})
            for c in workspace.db.constraints()]
    assert ("same", anchor, first["keys"], {}) in rows
    assert ("different", anchor, second["keys"][1:], {}) in rows, "the verdict binds the crops that were not taken out"
    assert ("same", anchor, decoy["keys"], {"decoy": True}) in rows, "a decoy ruled in is recorded as said, and marked"
    assert ("different", [popup], first["keys"], {"image_flag": "other_person", "group": tiles[11]}) in rows
    assert ("not_person", [second["keys"][0]], [], {"problem": "mixed_pose", "scope": "detection"}) in rows
    assert ("bad_pose", [anchor[0]], [], {}) in rows and len(rows) == 6 == result["constraints"], "unsure and unmarked record nothing"
    assert all(c["detail"]["task_type"] == "cluster" and c["source"] == "human" for c in workspace.db.constraints())
    assert [c["kind"] for c in outcome(task)["constraints"]].count("same") == 2


def test_a_popup_crop_left_unflagged_says_nothing(workspace):
    """The popup shows more of a track than a reviewer checks one by one (the owner, 2026-11-22): a crop left alone
    there is no approval of the track's grouping. It is named by no constraint, whatever is said about its track."""
    task = cluster.open_or_next(workspace)
    payload, tiles = task["payload"], by_track(task)
    popups = {panel["highlight"][0] for c in payload["candidates"] for panel in c["more"]}
    judged = set(payload["reference_keys"]) | {key for c in payload["candidates"] for key in c["keys"]}
    assert popups and not popups & judged
    task = answer(workspace, task, {cid: "in" if n % 2 else "out" for n, cid in enumerate(tiles.values())})
    assert apply_task_answer(workspace, task, 1)["constraints"] == len(tiles)
    named = {key for c in workspace.db.constraints() for key in list(c["a"]) + list(c["b"] or [])}
    assert named <= judged and not named & popups


def test_applied_answers_carry_into_the_next_index_as_constraints(workspace):
    """After a round the answers are constraints: 'out' still keeps the two apart, whatever the tracks are then."""
    task = cluster.open_or_next(workspace)
    tiles = by_track(task)
    task = answer(workspace, task, {tiles[12]: "out"})
    apply_task_answer(workspace, task, 1)
    workspace.db.set_task_status(task["id"], "applied", applied_round=1)
    index = cluster.load_index(workspace)
    state = cluster.state_of(workspace, index)
    assert frozenset((0, 2)) in state.apart and not state.finished, "a new pass: nobody is finished"
    assert 12 not in by_track(cluster.open_or_next(workspace))


# --------------------------------------------------------------------------- the solver
def test_a_cluster_same_joins_linked_tracks_not_detections(tmp_path):
    ws = Workspace("z", root=tmp_path)
    sim = SceneBuilder(60, seed=1)
    p = sim.add_person(stationary((-100, -50), 60))
    sim.see(p, ["0", "1"])
    scene = sim.build()
    a, b = ([scene.scene.cameras[c].detections.key(int(r))] for c, r in (scene.endpoint(p, "0", 10), scene.endpoint(p, "1", 40)))
    for task_type in ("cluster", "reidentify", "cross_view_match"):
        ws.db.add_constraint("same", a, b, source="human", round_number=1, detail={"task_type": task_type})
    constraints, _ = stage.load_constraints(SimpleNamespace(db=ws.db), scene.scene)
    assert len(constraints.same) == 3 and len(constraints.across_time) == 2, "like a re-identification answer"
    ws.db.close()


def cluster_task(reference, candidates):
    """A cluster task as the generator makes it, from detection keys."""
    panel = lambda key: {"highlight": [key]}  # noqa: E731
    return {"ui": "cluster", "reference": {"id": "A", "panels": [panel(key) for key in reference]}, "reference_keys": reference,
            "candidates": [{"id": str(i + 1), "track": i, "keys": keys, "panels": [panel(key) for key in keys], "more": [],
                            **({"decoy": True} if decoy else {})} for i, (keys, decoy) in enumerate(candidates)],
            "cannot_both": [], "cluster": {"round": 0}}


def linked_track_at(solved, scene, who, camera, t):
    c, r = scene.endpoint(who, camera, t)
    return int(solved.linked_track_of_label[int(solved.labels.label[c][r])])


@pytest.mark.skipif(not HAVE_CALIBRATION, reason="standard calibration not available")
@pytest.mark.parametrize("said", ["in", "out", "decoy"])
def test_a_round_does_what_the_screen_said(tmp_path, said):
    """One person tracked early and again later, and somebody else who is there the whole time."""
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

    anchor = keys(early, "0", 50) + keys(early, "1", 80)
    payload = cluster_task(anchor, [(keys(later, "0", 250) + keys(later, "2", 220), False), (keys(other, "1", 60), True)])
    values = {"in": {"1": "in"}, "out": {"1": "out"}, "decoy": {"2": "in"}}[said]
    task_id = ws.db.add_task("cluster", "cluster:x:1", payload, priority=1.0, round_number=0)
    ws.db.answer_task(task_id, validate_answer("cluster", payload, {"candidates": values}), "ian")
    apply_task_answer(ws, ws.db.task(task_id), 1)
    constraints, _ = stage.load_constraints(SimpleNamespace(db=ws.db, log=lambda *a, **k: None), scene.scene)
    solved = solve(scene.scene, RECIPE, constraints=constraints, **quiet)
    one = linked_track_at(solved, scene, early, "0", 50) == linked_track_at(solved, scene, later, "0", 250)
    if said == "in":
        assert one, "the two tracks are one identity"
    elif said == "out":
        assert not one and len(constraints.different) == 1
    else:
        assert linked_track_at(solved, scene, early, "0", 50) != linked_track_at(solved, scene, other, "1", 60), "never one person in two places"
        assert solved.links.conflicts, "the join is held: the engine asks about the moment the two are apart"
    ws.db.close()


# --------------------------------------------------------------------------- the web server
DATASET = "unit_20250101000000_20250101010000"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from data_engine.config import Site
    from data_engine.web import app as web_app

    site = Site({"data_root": str(tmp_path)})
    ws = Workspace(DATASET, site)
    index = make_index()
    ws.db.close_round(ws.db.open_round("init"), {})
    directory = ws.round_dir(0)
    linked_track = {name: np.full(1000, -1, np.int64) for name in index.cameras}
    for k, row, camera in zip(index.crop_track, index.crop_row, index.crop_camera):
        linked_track[index.cameras[camera]][row] = index.track[k]
    np.savez(directory / "solution.npz", **{f"identity_{name}": values for name, values in linked_track.items()})
    index.save(directory, {})
    ws.db.add_task("visibility_check", "d1", {"ui": "decision", "title": "t", "question": "q", "panels": [],
                                               "options": [{"value": "visible", "label": "Visible"}]}, priority=1, round_number=0)
    ws.db.close()
    cluster._INDEX_CACHE.clear()
    monkeypatch.setitem(RECIPE["cluster"], "candidates", 2)
    monkeypatch.setattr(web_app.RenderRegistry, "get", lambda self, dataset_id: SimpleNamespace(detections=Detections(index)))
    test_client = admin_client(site)
    yield test_client
    test_client.close()


def test_the_server_makes_the_next_screen_on_demand(client):
    url = lambda path: f"/api/datasets/{DATASET}{path}"  # noqa: E731
    listed = client.get(url("/tasks/next")).json()
    assert listed["cluster"]["available"] and listed["task"]["type"] == "visibility_check", "the task list does not hold screens"
    first = client.get(url("/cluster/next")).json()
    task = first["task"]
    assert task["type"] == "cluster" and task["ui"] == "cluster" and task["payload"]["reference"]["tracks"] == [10]
    assert client.get(url("/tasks/next?type=cluster")).json()["task"]["id"] == task["id"], "the same open screen"
    assert client.get(url("/tasks/next")).json()["task"]["type"] == "visibility_check", "never in the queue of all types"
    chosen = next(c for c in task["payload"]["candidates"] if not c.get("decoy"))
    sent = client.post(url(f"/tasks/{task['id']}/answer"), json={"answer": {"candidates": {chosen["id"]: "in"}}, "user": "ian"})
    assert sent.status_code == 200 and sent.json()["task"]["answer"]["candidates"][chosen["id"]] == "in"
    assert client.post(url(f"/tasks/{task['id']}/answer"), json={"answer": {"candidates": {"77": "in"}}}).status_code == 422
    second = client.get(url("/cluster/next")).json()["task"]
    assert second["id"] != task["id"] and second["payload"]["reference"]["tracks"] == [10, chosen["track"]]
    # the first answer is taken back: the screen made from it is withdrawn, and the first screen is open again
    assert client.post(url(f"/tasks/{task['id']}/reopen"), json={"user": "ian"}).status_code == 200
    assert client.get(url(f"/tasks/{second['id']}")).json()["status"] == "superseded"
    assert client.get(url("/cluster/next")).json()["task"]["id"] == task["id"]
    # skipping a screen finishes its person for the pass
    assert client.post(url(f"/tasks/{task['id']}/skip")).status_code == 200
    assert client.get(url("/cluster/next")).json()["task"]["payload"]["reference"]["tracks"] == [20]
    names = [t["name"] for t in client.get("/api/taxonomy").json()["task_types"]]
    assert "cluster" in names and "cluster" in client.get("/api/taxonomy").json()["ui_kinds"]
    again = client.post(url("/cluster/again"), json={"user": "ian"}).json()
    assert again["started"] is False and again["task"] is not None, "another pass starts only when this one is through"

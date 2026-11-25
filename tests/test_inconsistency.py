"""Suspected inconsistencies (tasks/inconsistency.py): the detector's kinds, and every way an item is resolved.

A suspicion is never a fact and decides nothing: a verdict is a new answered task, applied by a round like any
other answer; an earlier answer is superseded only by it, never edited."""
import numpy as np
import pytest

from test_cluster import Detections, TRACKS, answer, by_track, make_index
from data_engine.config import RECIPE
from data_engine.tasks import cluster, inconsistency
from data_engine.tasks.apply import apply_task_answer
from data_engine.workspace import Workspace

P10, P11, P12, P13, Q20, Q21, Q22, R30 = range(8)  # positions of TRACKS: persons P, Q, R


@pytest.fixture()
def workspace(tmp_path, monkeypatch):
    """The fake index with eight crops a track and the generic model's vectors beside the recording's."""
    ws = Workspace("x", root=tmp_path)
    index = make_index(crops=8)
    index.generic = make_index(crops=8, noise=0.1, seed=5).vectors
    directory = ws.round_dir(0)
    linked_track = {name: np.full(1000, -1, np.int64) for name in index.cameras}
    for k, row, camera in zip(index.crop_track, index.crop_row, index.crop_camera):
        linked_track[index.cameras[camera]][row] = index.track[k]
    np.savez(directory / "solution.npz", **{f"identity_{name}": values for name, values in linked_track.items()})
    index.save(directory, {})
    ws.__dict__["detections"] = Detections(index)
    cluster._INDEX_CACHE.clear()
    inconsistency._FOUND.clear()
    monkeypatch.setitem(RECIPE["cluster"], "candidates", 3)
    monkeypatch.setitem(RECIPE["reid_join"], "generic_min", 0.7)
    yield ws
    ws.db.close()


def keys(index, k, count=3):
    return [index.crop_key[int(c)] for c in index.crops_of(k)][:count]


def say(ws, kind, a, b, task_type="reidentify", by="ian", **detail):
    return ws.db.add_constraint(kind, a, b, source="human", round_number=0, detail={"task_type": task_type, "answered_by": by, **detail})


def items(ws, user=""):
    return inconsistency.listing(ws, user)


def one(ws, kind):
    found = [item for item in items(ws) if item["kind"] == kind]
    assert len(found) == 1, [(item["kind"], item["tracks"]) for item in items(ws)]
    return found[0]


def resolve(ws, item, choice, user="vera", statement=None):
    seen = inconsistency.view(ws, item["id"], user, admin=True)
    shown = {}
    if choice == "wrong":
        said = next(a for a in seen["answers"] if a["sid"] == (statement or seen["answers"][0]["sid"]))
        statement, shown = said["sid"], {"a": said["a"]["keys"], "b": said["b"]["keys"]}
    elif choice == "split":
        shown = {"before": seen["track_view"]["before"]["keys"], "after": seen["track_view"]["after"]["keys"]}
    elif choice == "other_person":
        shown = {"others": seen["crop_view"]["others"]["keys"]}
    return inconsistency.resolve(ws, user, item["id"], choice, statement=statement, shown=shown)


def apply_all(ws, order=None):
    tasks = sorted(ws.db.tasks(status="answered"), key=lambda task: task["id"])
    for task in (order(tasks) if order else tasks):
        apply_task_answer(ws, ws.db.task(task["id"]), 1)
        ws.db.set_task_status(task["id"], "applied", applied_round=1)


def active(ws, kind):
    return [row for row in ws.db.constraints(kind) if row["source"] == "human"]


def test_nothing_is_suspected_where_the_answers_agree(workspace):
    index = cluster.load_index(workspace)
    say(workspace, "same", keys(index, P10), keys(index, P11))
    say(workspace, "different", keys(index, P10), keys(index, Q21))
    assert items(workspace) == [] and inconsistency.summary(workspace) == {"available": True, "count": 0, "by_kind": {}}


def test_a_different_that_a_join_contradicts_is_listed_and_the_one_that_looks_wrong_is_the_suspect(workspace):
    index = cluster.load_index(workspace)
    task = cluster.open_or_next(workspace)
    answer(workspace, task, {by_track(task)[12]: "in"})  # a Build-people screen: 12 is the person of 10 (not applied yet)
    wrong = say(workspace, "different", keys(index, P10), keys(index, P11), by="ana")  # one person, called two
    say(workspace, "same", keys(index, P11), keys(index, P12))
    assert cluster.state_of(workspace, index).held, "the join is held: a 'different' stands"
    item = one(workspace, "clash")
    assert item["tracks"] == [10, 11] and item["looks"] == "same" and item["clashes"] == 2
    seen = inconsistency.view(workspace, item["id"], "vera", admin=False)
    suspect, *others = seen["answers"]
    assert suspect["suspect"] and suspect["kind"] == "different" and not suspect["pending"]
    assert [other["kind"] for other in others] == ["same", "same"] and sorted(other["pending"] for other in others) == [False, True]
    assert suspect["by"] is None and not suspect["mine"], "whose answer it was is not a labeler's to know"
    assert inconsistency.view(workspace, item["id"], "ana", admin=False)["answers"][0]["by"] == "ana"
    assert inconsistency.view(workspace, item["id"], "root", admin=True)["answers"][0]["by"] == "ana"
    assert [panel["highlight"] for panel in suspect["a"]["panels"]] == [[key] for key in keys(index, P10)]
    # the verdict: the 'different' was wrong
    verdict = resolve(workspace, item, "wrong")
    assert verdict["status"] == "answered" and verdict["type"] == "inconsistency" and verdict["answered_by"] == "vera"
    assert items(workspace) == [], "the item goes at once: a later answer has taken the 'different' back"
    assert inconsistency.pending_withdrawn(workspace.db) == {wrong}
    assert workspace.db.constraint_active(wrong), "nothing is edited before a round: the earlier answer is still there"
    apply_all(workspace)
    rows = workspace.db.constraints(active_only=False)
    old = next(row for row in rows if row["id"] == wrong)
    new = next(row for row in rows if row["id"] == old["superseded_by"])
    assert not old["active"] and new["kind"] == "same" and new["source"] == "human" and new["detail"]["answered_by"] == "vera"
    assert set(new["a"]) | set(new["b"]) == set(keys(index, P10)) | set(keys(index, P11)) and new["detail"]["withdraws"] == wrong
    assert new["detail"]["task_type"] == "reidentify" and new["detail"]["origin_task_type"] == "inconsistency",         "a join across a gap: of identities, as a re-identification answer (stages/solve.py tells by the task type)"
    assert not active(workspace, "different") and items(workspace) == []
    state = cluster.state_of(workspace, index)
    assert state.find(P10) == state.find(P11) == state.find(P12) and not state.held


def test_a_different_taken_back_stops_counting_in_build_people_at_once(workspace):
    """Before any round: the verdict "this 'different' was wrong" releases the join it held (cluster.state_of)."""
    index = cluster.load_index(workspace)
    task = cluster.open_or_next(workspace)
    answer(workspace, task, {by_track(task)[12]: "in"})
    wrong = say(workspace, "different", keys(index, P10), keys(index, P11), by="ana")
    say(workspace, "same", keys(index, P11), keys(index, P12))
    before = cluster.state_of(workspace, index)
    assert before.held and frozenset((P10, P11)) in before.apart
    resolve(workspace, one(workspace, "clash"), "wrong")
    assert workspace.db.constraint_active(wrong), "the earlier answer is still in the database"
    after = cluster.state_of(workspace, index)
    assert frozenset((P10, P11)) not in after.apart and not after.held
    assert after.find(P10) == after.find(P11) == after.find(P12), "the join it held is made"


def test_a_verdicts_same_joins_linked_tracks_not_detections(tmp_path):
    """stages/solve.load_constraints: a "same" recorded by a verdict is an identity link, never a must-link of the
    association - whatever task type it carries (old verdicts: "inconsistency"; now: "reidentify")."""
    from types import SimpleNamespace

    from synthetic_scene import SceneBuilder, stationary

    from data_engine.stages import solve as stage
    from data_engine.workspace import Workspace

    ws = Workspace("z", root=tmp_path)
    sim = SceneBuilder(60, seed=1)
    p = sim.add_person(stationary((-100, -50), 60))
    sim.see(p, ["0", "1"])
    scene = sim.build()
    a, b = ([scene.scene.cameras[c].detections.key(int(r))] for c, r in (scene.endpoint(p, "0", 10), scene.endpoint(p, "1", 40)))
    for task_type in ("inconsistency", "reidentify", "cross_view_match"):
        ws.db.add_constraint("same", a, b, source="human", round_number=1, detail={"task_type": task_type})
    constraints, _ = stage.load_constraints(SimpleNamespace(db=ws.db), scene.scene)
    assert len(constraints.same) == 3 and len(constraints.across_time) == 2
    ws.db.close()


def test_a_join_that_looks_wrong_is_the_suspect_and_taking_it_back_supersedes_it(workspace):
    index = cluster.load_index(workspace)
    say(workspace, "same", keys(index, P10), keys(index, P11))
    bad = say(workspace, "same", keys(index, P10), keys(index, Q21))  # two people, called one
    say(workspace, "different", keys(index, P11), keys(index, Q21))
    item = one(workspace, "clash")
    assert item["tracks"] == [10, 21] and item["looks"] == "different" and item["clashes"] == 2
    seen = inconsistency.view(workspace, item["id"], admin=True)
    assert [a["kind"] for a in seen["answers"]][0] == "same" and len(seen["answers"]) == 3
    resolve(workspace, item, "wrong")
    assert items(workspace) == []
    apply_all(workspace)  # (the old 'same' is a constraint until the round has superseded it)
    assert not workspace.db.constraint_active(bad)
    different = [row for row in active(workspace, "different") if row["detail"].get("withdraws") == bad]
    assert len(different) == 1 and set(different[0]["a"]) == set(keys(index, P10)) and set(different[0]["b"]) == set(keys(index, Q21))
    state = cluster.state_of(workspace, index)
    assert state.find(P10) == state.find(P11) != state.find(Q21) and items(workspace) == []


def test_the_suspect_confirmed_puts_the_clash_to_the_next_answer(workspace):
    index = cluster.load_index(workspace)
    say(workspace, "same", keys(index, P10), keys(index, P11))
    say(workspace, "same", keys(index, P10), keys(index, Q21))
    say(workspace, "different", keys(index, P11), keys(index, Q21))
    first = one(workspace, "clash")
    resolve(workspace, first, "stands", user="vera")
    second = one(workspace, "clash")
    assert second["id"] != first["id"] and second["suspect"] != first["suspect"]
    assert not active(workspace, "different")[0]["detail"].get("inconsistency"), "'stands' records no evidence"
    resolve(workspace, second, "stands")
    resolve(workspace, one(workspace, "clash"), "stands")
    assert items(workspace) == [], "every answer was confirmed: nothing is left to suspect (a track holds two people)"
    apply_all(workspace)
    assert items(workspace) == [] and len(active(workspace, "same")) == 2 and len(active(workspace, "different")) == 1


@pytest.mark.parametrize("verdict_first", [True, False])
def test_a_pending_join_taken_back_keeps_the_two_apart_at_once_whichever_is_applied_first(workspace, verdict_first, monkeypatch):
    monkeypatch.setitem(RECIPE["cluster"], "candidates", 8)
    index = cluster.load_index(workspace)
    task = cluster.open_or_next(workspace)
    answer(workspace, task, {by_track(task)[21]: "in"})  # a wrong join on a screen, not applied yet
    say(workspace, "same", keys(index, P10), keys(index, P11))
    say(workspace, "different", keys(index, P11), keys(index, Q21))
    item = one(workspace, "clash")
    seen = inconsistency.view(workspace, item["id"], admin=True)
    pending = next(a for a in seen["answers"] if a["kind"] == "same" and a["pending"])
    resolve(workspace, item, "wrong", statement=pending["sid"])
    assert items(workspace) == []
    state = cluster.state_of(workspace, index)
    assert state.find(P10) != state.find(Q21), "kept apart before any round (review.marks carries the verdict)"
    apply_all(workspace, order=(lambda tasks: tasks[::-1]) if verdict_first else None)
    joins = [row for row in workspace.db.constraints("same", active_only=False) if row["task_id"] == task["id"]]
    assert joins and not any(row["active"] for row in joins), "the screen's join is superseded by the verdict's 'different'"
    assert all(row["superseded_by"] for row in joins)
    state = cluster.state_of(workspace, index)
    assert state.find(P10) != state.find(Q21) and items(workspace) == []


def test_a_join_held_for_being_at_the_same_time(workspace):
    index = cluster.load_index(workspace)
    task = cluster.open_or_next(workspace)
    [decoy] = [c for c in task["payload"]["candidates"] if c.get("decoy")]
    answer(workspace, task, {str(decoy["id"]): "in"})  # tracked at the same time as the anchor
    state = cluster.state_of(workspace, index)
    assert state.held and state.find(P10) != state.find(index.position()[decoy["track"]])
    item = one(workspace, "same_time")
    assert set(item["tracks"]) == {10, decoy["track"]} and item["overlap_s"] > 0
    seen = inconsistency.view(workspace, item["id"], admin=True)
    assert [option["value"] for option in seen["options"]] == ["stands", "unsure"] and seen["answers"][0]["option"]["value"] == "wrong"
    resolve(workspace, item, "stands")
    assert items(workspace) == [], "one person tracked twice: said, nothing recorded, not listed again"
    assert not [task for task in workspace.db.tasks(task_type="inconsistency") if task["payload"]["records"]]


def test_a_same_time_join_called_wrong_records_a_different(workspace):
    index = cluster.load_index(workspace)
    task = cluster.open_or_next(workspace)
    [decoy] = [c for c in task["payload"]["candidates"] if c.get("decoy")]
    answer(workspace, task, {str(decoy["id"]): "in"})
    resolve(workspace, one(workspace, "same_time"), "wrong")
    assert items(workspace) == []
    apply_all(workspace)
    assert len(active(workspace, "different")) == 1 and not active(workspace, "same")
    assert items(workspace) == []


def mixed(workspace, track=P12, other=Q20, crop=None):
    """Rewrite the stored index: ``track``'s later crops (or one ``crop`` of it) look like person ``other``."""
    index = cluster.load_index(workspace)
    crops = index.crops_of(track)
    source = index.crops_of(other)
    chosen = crops[len(crops) // 2:] if crop is None else crops[crop:crop + 1]
    index.vectors[chosen] = index.vectors[source[:len(chosen)]]
    index.save(index.directory, {})
    cluster._INDEX_CACHE.clear()
    inconsistency._FOUND.clear()
    return cluster.load_index(workspace)


def test_a_track_whose_halves_look_unlike_and_cutting_it(workspace):
    index = mixed(workspace)
    item = one(workspace, "two_people")
    assert item["track"] == 12 and item["cut"] == 4 and item["score"] < 0.45
    seen = inconsistency.view(workspace, item["id"], admin=True)
    before, after = seen["track_view"]["before"]["keys"], seen["track_view"]["after"]["keys"]
    assert before == keys(index, P12, 8)[:4] and after == keys(index, P12, 8)[4:]
    resolve(workspace, item, "split")
    apply_all(workspace)
    [cut] = workspace.db.constraints("split")
    assert cut["a"] == before and cut["b"] == after and cut["source"] == "human" and cut["detail"]["inconsistency"] == item["id"]


def test_a_track_called_one_person_is_not_listed_again(workspace):
    mixed(workspace)
    resolve(workspace, one(workspace, "two_people"), "stands")
    assert items(workspace) == []
    apply_all(workspace)
    assert items(workspace) == [] and not workspace.db.constraints("split")


@pytest.mark.parametrize("choice, kind", [("other_person", "different"), ("not_person", "not_person")])
def test_a_crop_unlike_its_track(workspace, choice, kind):
    index = mixed(workspace, crop=2)
    item = one(workspace, "odd_crop")
    odd = keys(index, P12, 8)[2]
    assert item["track"] == 12 and item["crop"] == odd
    resolve(workspace, item, choice)
    assert items(workspace) == [] and odd in cluster.state_of(workspace, index).avoid, "not shown on a screen again"
    apply_all(workspace)
    [row] = workspace.db.constraints(kind)
    assert row["a"] == [odd] and row["source"] == "human"
    if kind == "different":
        assert row["detail"]["image_flag"] == "other_person" and odd not in row["b"] and set(row["b"]) <= set(keys(index, P12, 8))
    assert items(workspace) == [], "a crop a person has judged is not raised again"


def test_unsure_hides_it_from_that_person_only_and_a_verdict_can_be_taken_back(workspace):
    mixed(workspace)
    item = one(workspace, "two_people")
    verdict = resolve(workspace, item, "unsure", user="ana")
    assert items(workspace, "ana") == [] and [i["id"] for i in items(workspace, "vera")] == [item["id"]]
    assert inconsistency.count(workspace, "ana") == 0 and inconsistency.count(workspace, "vera") == 1
    with pytest.raises(inconsistency.InconsistencyError):
        inconsistency.undo(workspace, verdict["id"], "vera", admin=False)
    assert [mark["can_undo"] for mark in inconsistency.recent(workspace, "vera", admin=False)] == [False]
    assert inconsistency.recent(workspace, "vera", admin=False)[0]["by"] is None
    assert inconsistency.undo(workspace, verdict["id"], "ana", admin=False)
    assert [i["id"] for i in items(workspace, "ana")] == [item["id"]] and not inconsistency.recent(workspace, "ana", admin=False)
    second = resolve(workspace, item, "split", user="ana")
    assert items(workspace, "vera") == []
    assert inconsistency.undo(workspace, second["id"], "root", admin=True), "the admin may take anybody's back"
    assert len(items(workspace, "vera")) == 1
    apply_all(workspace)
    assert not inconsistency.undo(workspace, second["id"], "root", admin=True), "not after a round"


def test_a_verdict_must_be_about_what_the_screen_showed(workspace):
    index = cluster.load_index(workspace)
    say(workspace, "different", keys(index, P10), keys(index, P11))
    say(workspace, "same", keys(index, P10), keys(index, P11, 2))
    item = one(workspace, "clash")
    with pytest.raises(inconsistency.InconsistencyError):
        inconsistency.resolve(workspace, "vera", item["id"], "wrong", statement="nope", shown={})
    with pytest.raises(inconsistency.InconsistencyError):
        inconsistency.resolve(workspace, "vera", item["id"], "wrong", statement=item["suspect"], shown={"a": ["0/999/9"], "b": keys(index, P11)})
    with pytest.raises(inconsistency.InconsistencyError):
        inconsistency.resolve(workspace, "vera", item["id"], "split", shown={})
    with pytest.raises(inconsistency.InconsistencyError):
        inconsistency.resolve(workspace, "vera", "clash:gone", "stands")
    assert not workspace.db.tasks(task_type="inconsistency")


def test_an_answer_against_what_both_models_see_is_listed_without_a_clash(workspace):
    index = cluster.load_index(workspace)
    say(workspace, "different", keys(index, P11), keys(index, P12))  # nothing contradicts it; it looks like one person
    item = one(workspace, "appearance")
    assert item["looks"] == "same" and item["clashes"] == 0 and item["tracks"] == [11, 12]
    say(workspace, "different", keys(index, P10), keys(index, Q20))  # tracked at the same time and unlike: fine
    assert len(items(workspace)) == 1


def test_switched_off_or_without_an_index_it_lists_nothing(workspace, tmp_path, monkeypatch):
    index = cluster.load_index(workspace)
    say(workspace, "different", keys(index, P11), keys(index, P12))
    monkeypatch.setitem(RECIPE["inconsistency"], "kinds", ["clash"])
    inconsistency._FOUND.clear()
    assert items(workspace) == []
    monkeypatch.setitem(RECIPE["inconsistency"], "enabled", False)
    assert items(workspace) == [] and inconsistency.count(workspace) == 0
    empty = Workspace("y", root=tmp_path)
    assert inconsistency.listing(empty) == [] and inconsistency.summary(empty)["count"] == 0
    empty.db.close()


# --------------------------------------------------------------------------- over the web, by role
DATASET = "unit_20250101000000_20250101010000"


@pytest.fixture()
def web(tmp_path, monkeypatch):
    """A dataset with the fake index and one contradiction (ana said "different", later joins say "same")."""
    from types import SimpleNamespace

    from webclient import client_for
    from data_engine.accounts import Accounts
    from data_engine.config import Site
    from data_engine.web import app as web_app

    site = Site({"data_root": str(tmp_path), "auto_rounds": False})
    ws = Workspace(DATASET, site)
    index = make_index(crops=8)
    index.generic = make_index(crops=8, noise=0.1, seed=5).vectors
    ws.db.close_round(ws.db.open_round("init"), {})
    directory = ws.round_dir(0)
    linked_track = {name: np.full(1000, -1, np.int64) for name in index.cameras}
    for k, row, camera in zip(index.crop_track, index.crop_row, index.crop_camera):
        linked_track[index.cameras[camera]][row] = index.track[k]
    np.savez(directory / "solution.npz", **{f"identity_{name}": values for name, values in linked_track.items()})
    index.save(directory, {})
    say(ws, "different", keys(index, P10), keys(index, P11), by="ana")
    say(ws, "same", keys(index, P10), keys(index, P11), by="luis", task_type="cluster")
    ws.db.close()
    cluster._INDEX_CACHE.clear()
    inconsistency._FOUND.clear()
    monkeypatch.setitem(RECIPE["reid_join"], "generic_min", 0.7)
    monkeypatch.setattr(web_app.RenderRegistry, "get", lambda self, dataset_id: SimpleNamespace(detections=Detections(index)))
    clients = {name: client_for(site, name, role) for name, role in
               (("root", "admin"), ("vera", "validator"), ("ana", "labeler"), ("luis", "labeler"))}

    def assign(**changes):
        with Accounts(site.data_root) as book:
            return book.assign(DATASET, by="root", **changes)

    yield clients, assign
    for client in clients.values():
        client.close()


def url(path):
    return f"/api/datasets/{DATASET}{path}"


def test_everybody_who_may_see_the_dataset_sees_the_list_and_who_may_work_on_it_gives_a_verdict(web):
    clients, assign = web
    root, vera, ana, luis = (clients[name] for name in ("root", "vera", "ana", "luis"))
    assign(stage="people", labeler="ana", validator="vera")
    listed = ana.get(url("/inconsistencies"))
    assert listed.status_code == 200
    data = listed.json()
    assert data["count"] == 1 and data["by_kind"] == {"clash": 1} and data["can_resolve"] and data["items"][0]["tracks"] == [10, 11]
    assert "strength" not in data["items"][0] and "strength" in root.get(url("/inconsistencies")).json()["items"][0]
    assert luis.get(url("/inconsistencies")).status_code == 404 and vera.get(url("/inconsistencies")).status_code == 404, "not theirs (yet)"
    item = data["items"][0]["id"]
    seen = ana.get(url("/inconsistencies/item"), params={"item": item}).json()
    suspect = seen["answers"][0]
    text = str(seen)
    assert suspect["mine"] and suspect["by"] == "ana" and seen["answers"][1]["by"] is None and "luis" not in text
    assert "own" not in suspect and "generic" not in suspect and "task_type" not in suspect and ":\\\\" not in text and "sqlite" not in text
    admin_view = root.get(url("/inconsistencies/item"), params={"item": item}).json()
    assert admin_view["answers"][1]["by"] == "luis" and admin_view["answers"][0]["own"] > 0.9
    assert ana.get(url("/inconsistencies/item"), params={"item": "clash:nope"}).status_code == 404
    # the count where the open work is summed up
    assert ana.get(url("/work")).json()["inconsistencies"] == 1 and ana.get(url("/people")).json()["inconsistencies"] == 1
    assert root.get(url("/status")).json()["inconsistencies"] == {"available": True, "count": 1, "by_kind": {"clash": 1}}
    assert all(row["type"] != "inconsistency" for row in ana.get(url("/work")).json()["types"]), "never a queue"
    # a verdict: only with the images that were shown, only by who may work on the dataset now
    body = {"item": item, "choice": "wrong", "statement": suspect["sid"], "shown": {"a": suspect["a"]["keys"], "b": suspect["b"]["keys"]}}
    assert luis.post(url("/inconsistencies/resolve"), json=body).status_code == 404
    assert ana.post(url("/inconsistencies/resolve"), json={**body, "shown": {}}).status_code == 422
    done = ana.post(url("/inconsistencies/resolve"), json=body)
    assert done.status_code == 200 and done.json()["count"] == 0
    after = ana.get(url("/inconsistencies")).json()
    assert after["count"] == 0 and [mark["choice"] for mark in after["pending"]] == ["wrong"] and after["pending"][0]["mine"]
    task = done.json()["task"]
    # the labeler's step is over: they can still look, a verdict is no longer theirs; the validator's check begins
    assign(stage="check")
    assert ana.post(url(f"/inconsistencies/{task}/undo")).status_code == 404
    seen_by_vera = vera.get(url("/inconsistencies")).json()
    assert seen_by_vera["can_resolve"] and seen_by_vera["pending"][0]["by"] is None and not seen_by_vera["pending"][0]["can_undo"]
    assert vera.post(url(f"/inconsistencies/{task}/undo")).status_code == 403, "somebody else's verdict"
    assert root.post(url(f"/inconsistencies/{task}/undo")).json() == {"undone": True}
    assert vera.get(url("/inconsistencies")).json()["count"] == 1
    for path in (f"/d/{DATASET}/inconsistencies",):
        assert vera.get(path).status_code == 200 and luis.get(path, follow_redirects=False).status_code in (200, 303)


def test_a_labeler_never_gets_the_admins_routes_through_the_section(web):
    clients, assign = web
    assign(stage="people", labeler="ana", validator="vera")
    ana = clients["ana"]
    assert ana.get(url("/signals")).status_code in (403, 404) and ana.get(url("/status")).status_code in (403, 404)

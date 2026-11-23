"""Person review (tasks/review.py): a person's page, and taking a track or a crop out of the person again - a later
human answer, never an edit of an earlier one. Per-person signals for the admin (tasks/signals.py)."""
import pytest

from test_cluster import answer, by_track, workspace  # noqa: F401  (the fixture: a workspace with the fake index)
from data_engine.config import RECIPE
from data_engine.tasks import cluster, review, signals
from data_engine.tasks.apply import apply_task_answer


def build(workspace, monkeypatch, joins=(11, 12)):
    """The largest person (track 10) with ``joins`` ruled in on its first screen; returns (index, that task)."""
    monkeypatch.setitem(RECIPE["cluster"], "candidates", 3)
    task = cluster.open_or_next(workspace)
    tiles = by_track(task)
    task = answer(workspace, task, {tiles[track]: "in" for track in joins})
    return cluster.load_index(workspace), task


def page(workspace, index, track):
    return review.person(workspace, index, cluster.state_of(workspace, index), track)


def shown(person):
    return {item["track"]: item["keys"] for item in person["tracks"]}


def group(workspace, index, track):
    state = cluster.state_of(workspace, index)
    return sorted(int(index.track[k]) for k in state.members(index.position()[track]))


def test_a_persons_page_shows_its_tracks_in_time_order(workspace, monkeypatch):
    index, _task = build(workspace, monkeypatch)
    person = page(workspace, index, 11)
    assert [item["track"] for item in person["tracks"]] == [10, 11, 12] and person["track"] == 10
    assert all(len(item["panels"]) == len(item["keys"]) == 4 for item in person["tracks"]), "the fake tracks have 4 crops"
    assert person["tracks"][0]["first_s"] == 0.0 and person["tracks"][1]["first_s"] == 20.0 and not person["marks"]
    assert page(workspace, index, 999) is None
    alone = page(workspace, index, 20)
    assert [item["track"] for item in alone["tracks"]] == [20]


def test_a_track_taken_out_leaves_the_person_at_once_and_the_others_stay(workspace, monkeypatch):
    index, _task = build(workspace, monkeypatch)
    person = page(workspace, index, 10)
    task = review.record(workspace, index, "vera", 10, remove_tracks=[12], shown=shown(person))
    assert task["status"] == "answered" and task["answered_by"] == "vera" and task["type"] == "person_review"
    assert task["payload"]["removed"][0]["track"] == 12 and task["payload"]["keep"] == []
    assert group(workspace, index, 10) == [10, 11] and group(workspace, index, 12) == [12]
    assert [mark["removed"] for mark in page(workspace, index, 10)["marks"]] == [[12]]
    # the next screens do not offer it to that person again
    following = cluster.open_or_next(workspace)
    assert following["payload"]["reference"]["tracks"] == [10, 11] and 12 not in by_track(following)
    lanes = {lane["track"]: lane["tracks"] for lane in cluster.overview(workspace, min_seconds=9.0)["lanes"]}
    assert lanes[10] == 2 and lanes[12] == 1


def test_taking_out_the_track_the_others_were_joined_through_keeps_them_together(workspace, monkeypatch):
    """11 and 12 were each said to be the same person as 10. With 10 taken out nothing else says they are one
    person - the reviewer does: the page showed the three as one person and only 10 was taken out."""
    index, _task = build(workspace, monkeypatch)
    task = review.record(workspace, index, "vera", 11, remove_tracks=[10], shown=shown(page(workspace, index, 11)))
    assert len(task["payload"]["keep"]) == 1
    assert group(workspace, index, 11) == [11, 12] and group(workspace, index, 10) == [10]


def test_a_round_records_the_review_and_takes_the_join_back(workspace, monkeypatch):
    index, first = build(workspace, monkeypatch)
    # a second screen about the person built so far (its crops are of 10, 11 and 12) rules one more track in
    second = cluster.open_or_next(workspace)
    assert second["payload"]["reference"]["tracks"] == [10, 11, 12]
    more = next(c["track"] for c in second["payload"]["candidates"] if not c.get("decoy"))
    second = answer(workspace, second, {by_track(second)[more]: "in"})
    person = page(workspace, index, 10)
    assert sorted(item["track"] for item in person["tracks"]) == sorted([10, 11, 12, more])
    marked = review.record(workspace, index, "vera", 11, remove_tracks=[10], shown=shown(person))
    rest = sorted([11, 12, more])
    assert group(workspace, index, 11) == rest and group(workspace, index, 10) == [10]
    for task in (first, second, marked):
        apply_task_answer(workspace, workspace.db.task(task["id"]), 1)
        workspace.db.set_task_status(task["id"], "applied", applied_round=1)
    rows = workspace.db.constraints(active_only=False)
    keys_of_10 = set(marked["payload"]["removed"][0]["all"])
    active = [row for row in rows if row["active"]]
    assert not [row for row in active if row["kind"] == "same" and (set(row["a"]) | set(row["b"])) & keys_of_10], \
        "no active join names a crop of the track taken out"
    taken_back = [row for row in rows if not row["active"]]
    assert len(taken_back) == 3 and all(row["kind"] == "same" and row["superseded_by"] for row in taken_back)
    different = [row for row in active if row["kind"] == "different"]
    assert len(different) == 1 and different[0]["detail"]["review"] == "not_this_person" and different[0]["detail"]["answered_by"] == "vera"
    assert set(different[0]["b"]) <= keys_of_10 and not set(different[0]["a"]) & keys_of_10
    kept = [row for row in active if row["kind"] == "same" and row["detail"].get("kept_by_review")]
    carried = [row for row in active if row["kind"] == "same" and row["detail"].get("carried_from")]
    assert len(kept) == 1 and carried, "the rest is kept together, and what the second screen said about the others is said again"
    assert all(row["detail"]["task_type"] == "person_review" for row in kept + carried + different)
    # the state made from the constraints alone (a new pass) is the same grouping
    assert group(workspace, index, 11) == rest and group(workspace, index, 10) == [10]


def test_a_crop_marked_is_recorded_like_someone_else_and_not_shown_again(workspace, monkeypatch):
    index, _task = build(workspace, monkeypatch)
    person = page(workspace, index, 10)
    crop = person["tracks"][1]["keys"][0]
    task = review.record(workspace, index, "ana", 10, crops=[crop], shown=shown(person))
    assert task["payload"]["crops"] == [{"key": crop, "track": 11, "others": person["tracks"][1]["keys"][1:]}]
    assert crop in cluster.state_of(workspace, index).avoid and group(workspace, index, 10) == [10, 11, 12]
    assert crop not in page(workspace, index, 10)["tracks"][1]["keys"]
    assert apply_task_answer(workspace, task, 1)["constraints"] == 1
    [row] = [row for row in workspace.db.constraints("different")]
    assert row["a"] == [crop] and row["b"] == person["tracks"][1]["keys"][1:] and row["detail"]["image_flag"] == "other_person"


def test_marks_that_cannot_be_taken(workspace, monkeypatch):
    index, _task = build(workspace, monkeypatch)
    person = page(workspace, index, 10)
    seen = shown(person)
    for bad in (dict(remove_tracks=[10, 11, 12]), dict(remove_tracks=[20]), dict(), dict(crops=["0/1/999"]),
                dict(crops=person["tracks"][0]["keys"]), dict(remove_tracks=[12], shown={12: ["not/a/key"]})):
        with pytest.raises(review.ReviewError):
            review.record(workspace, index, "vera", 10, **{"shown": seen, **bad})
    with pytest.raises(review.ReviewError):
        review.record(workspace, index, "vera", 999, remove_tracks=[12], shown=seen)
    assert not workspace.db.tasks(task_type="person_review")


def test_a_review_can_be_taken_back_before_a_round(workspace, monkeypatch):
    index, _task = build(workspace, monkeypatch)
    task = review.record(workspace, index, "vera", 10, remove_tracks=[12], shown=shown(page(workspace, index, 10)))
    with pytest.raises(review.ReviewError):
        review.undo(workspace, task["id"], "ana", admin=False)
    assert review.undo(workspace, task["id"], "vera", admin=False) and group(workspace, index, 10) == [10, 11, 12]
    assert not review.undo(workspace, task["id"], "vera", admin=False), "already taken back"
    again = review.record(workspace, index, "vera", 10, remove_tracks=[12], shown=shown(page(workspace, index, 10)))
    assert review.undo(workspace, again["id"], "root", admin=True)


def test_signals_count_what_each_person_did(workspace, monkeypatch):
    index, task = build(workspace, monkeypatch)
    workspace.db.execute("UPDATE tasks SET answered_by = 'ana' WHERE id = ?", (task["id"],))
    review.record(workspace, index, "vera", 10, remove_tracks=[12], shown=shown(page(workspace, index, 10)))
    skipped = cluster.open_or_next(workspace)
    workspace.db.set_task_status(skipped["id"], "skipped")
    workspace.db.execute("UPDATE tasks SET answered_by = 'ana', answered = 1.0 WHERE id = ?", (skipped["id"],))
    people = {who["name"]: who for who in signals.per_person(workspace.db)}
    ana, vera = people["ana"], people["vera"]
    assert ana["answered"] == 1 and ana["set_aside"] == 1 and ana["by_type"]["cluster"] == {"answered": 1, "set_aside": 1}
    assert ana["build"]["screens"] == 1 and ana["build"]["in"] == 2 and ana["build"]["left"] == 2 and ana["build"]["check_shown"] == 1
    assert vera["reviews"] == {"tracks_taken_out": 1, "crops_marked": 0} and vera["build"]["screens"] == 0

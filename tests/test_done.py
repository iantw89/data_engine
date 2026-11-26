"""When a person is done (tasks/done.py): complete, pure, covered, solved - each with its estimate.

The fake index of test_cluster: person P is tracks 10, 11, 12, 13 one after the other (instants 0-100, 200-300,
400-500, 600-700; clear views 900, 50, 40, 30), Q is 20, 21, 22 and R is 30; tracks that overlap in time are
certainly two people."""
import pytest

from test_inconsistency import P10, P11, P12, P13, Q21, keys, workspace  # noqa: F401 (fixture)
from test_live import answered_same
from data_engine.config import RECIPE
from data_engine.tasks import cluster, done, live


@pytest.fixture(autouse=True)
def _fresh():
    live._PENDING.clear()
    live._REFRESHED.clear()
    done._ASSESSED.clear()
    yield


def person_of(ws, k):
    found = done.assess(ws)
    return found["people"][found["by_track"][k]], found


def join_p(ws, index):
    for other in (P11, P12, P13):
        answered_same(ws, keys(index, P10), keys(index, other), subject=f"identity_link:join:{other}")


def test_a_track_that_others_could_still_be_is_not_complete(workspace):
    index = cluster.load_index(workspace)
    person, _ = person_of(workspace, P10)
    complete = person.checks["complete"]
    assert not complete["ok"] and complete["undecided"] >= 3, "the other tracks of P look like it and are undecided"
    assert {item["track"] for item in complete["likeliest"]} >= {11, 12, 13}
    assert 0 < complete["estimate"] < 1 and not person.done


def test_a_person_with_every_tracklet_decided_and_nothing_open_is_done_but_for_the_solve(workspace):
    index = cluster.load_index(workspace)
    join_p(workspace, index)
    person, found = person_of(workspace, P10)
    checks = person.checks
    assert checks["complete"]["ok"], checks["complete"]
    assert checks["pure"]["ok"] and checks["covered"]["ok"]
    assert not checks["solved"]["ok"] and checks["solved"]["identities"] == 4
    assert checks["solved"]["estimate"] == round(900 / 1020, 4), "what the last solve has as this person already"
    assert not person.done and person.estimate == pytest.approx(1.0)
    assert found["summary"]["by_check"]["complete"] > 0 and found["summary"]["done_share"] < 1


def test_an_open_question_about_who_it_is_or_about_its_inside_keeps_it_open(workspace):
    index = cluster.load_index(workspace)
    join_p(workspace, index)
    workspace.db.report_unknowns("solve", "identity_conflict", [{"subject": "identity_conflict:x", "severity": 1.0,
                                                                  "detail": {"reference_keys": keys(index, P12)}}], 0)
    workspace.db.report_unknowns("solve", "identity_swap", [{"subject": "identity_swap:y", "severity": 1.0, "detail": {
        "reference_keys": keys(index, P10, 1), "head": {"n_head": 450, "n_stake": 500}}}], 0)
    person, _ = person_of(workspace, P10)
    assert not person.checks["complete"]["ok"] and person.checks["complete"]["questions"][0]["kind"] == "identity_conflict"
    pure = person.checks["pure"]
    assert not pure["ok"] and pure["questions"][0]["kind"] == "identity_swap"
    assert pure["estimate"] == round(1 - 450 / 1020, 4), "the clear views a question is about are not known to be pure"


def test_a_long_gap_in_the_timeline_is_open_until_explained(workspace, monkeypatch):
    index = cluster.load_index(workspace)
    join_p(workspace, index)
    monkeypatch.setitem(RECIPE, "done", {"gap_s": 5.0})
    person, _ = person_of(workspace, P10)
    covered = person.checks["covered"]
    assert not covered["ok"] and len(covered["gaps"]) == 3 and covered["gaps"][0]["reason"] is None
    assert covered["estimate"] == round((101 * 4) / 701, 4), "tracked instants of the span"


def test_the_board_and_the_person_page_carry_the_checks(workspace):
    from data_engine.tasks import review

    index = cluster.load_index(workspace)
    join_p(workspace, index)
    board = cluster.overview(workspace, min_seconds=0)
    lane = next(item for item in board["lanes"] if item["track"] == 10)
    assert set(lane["checks"]) == {"complete", "pure", "covered", "solved", "whole"} and "estimate" in lane and lane["done"] is False
    assert lane["status"] == "open" and "settled_s" in lane
    assert board["done"]["available"] and board["done"]["people"] >= 1
    page = review.person(workspace, index, cluster.state_of(workspace, index), 10)
    assert page["done"]["checks"]["complete"]["ok"] and page["done_summary"]["gap_s"] == 30.0
    assert page["done"]["ranges"] and page["done"]["status"] == "open"


def test_a_person_seen_only_part_of_the_recording_is_at_most_settled_within_its_time(workspace):
    """Someone who leaves the cameras' view and comes back later, perhaps in other clothes, is two people to every
    other check: a person not seen from the start of the recording to its end is never done."""
    index = cluster.load_index(workspace)
    answered_same(workspace, keys(index, P10), keys(index, P11), subject="identity_link:join:11")
    person, found = person_of(workspace, P10)
    whole = person.checks["whole"]
    assert not whole["ok"] and whole["first_s"] == 0.0 and whole["last_s"] == 30.1 and whole["recording_s"] == 70.1
    assert whole["estimate"] == round(301 / 701, 4)
    assert found["summary"]["by_check"]["whole"] < 1
    joined = done.Person(0, [0], 10, {name: {"ok": True, "estimate": 1.0} for name in ("complete", "pure", "covered", "solved")})
    joined.checks["whole"] = {"ok": False, "estimate": 0.4}
    assert joined.status == "settled_in_span" and not joined.done
    joined.checks["whole"]["ok"] = True
    assert joined.status == "done"


def test_the_ranges_say_which_stretches_of_a_timeline_are_settled():
    gap = 300  # 30 s at 10 Hz
    ranges, settled = done._ranges([(0, 999, []), (1100, 1999, []), (2500, 2999, ["identity_swap"]),
                                    (3000, 3999, ["other_identity"]), (4500, 5999, [])], gap)
    assert [(item["from_s"], item["to_s"], item["state"]) for item in ranges] == [
        (0.0, 200.0, "settled"), (200.0, 250.0, "gap"), (250.0, 300.0, "open"), (300.0, 400.0, "open"), (400.0, 450.0, "gap"), (450.0, 600.0, "settled")]
    assert ranges[2]["why"] == ["identity_swap"] and ranges[3]["why"] == ["other_identity"]
    assert [(item["from_s"], item["to_s"]) for item in settled] == [(0.0, 200.0), (450.0, 600.0)], "a brief miss joins"
    overlap, _ = done._ranges([(0, 99, []), (50, 149, ["tracklet_purity"])], gap)
    assert [(item["from_s"], item["to_s"], item["why"]) for item in overlap] == [
        (0.0, 5.0, []), (5.0, 15.0, ["tracklet_purity"])], "overlapping tracks: the instant takes every reason"


def test_a_track_start_keeps_a_person_open_only_where_build_people_does_not_gather_it(workspace, monkeypatch):
    """Build people replaces "Who came back?" (RECIPE["cluster"]["replaces_reidentify"]): a track start inside the
    room is not asked, and does not keep the person from complete - its undecided tracks do."""
    index = cluster.load_index(workspace)
    join_p(workspace, index)
    workspace.db.report_unknowns("solve", "identity_link", [{"subject": "identity_link:x", "severity": 1.0,
                                                              "detail": {"reference_keys": keys(index, P12)}}], 0)
    person, _ = person_of(workspace, P10)
    assert not [q for q in person.checks["complete"].get("questions") or [] if q["kind"] == "identity_link"]
    monkeypatch.setitem(RECIPE["cluster"], "replaces_reidentify", False)
    person, _ = person_of(workspace, P10)
    assert not person.checks["complete"]["ok"] and person.checks["complete"]["questions"][0]["kind"] == "identity_link"

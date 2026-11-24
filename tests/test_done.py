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


def test_a_person_with_every_piece_decided_and_nothing_open_is_done_but_for_the_solve(workspace):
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
    workspace.db.report_unknowns("solve", "identity_link", [{"subject": "identity_link:x", "severity": 1.0,
                                                              "detail": {"reference_keys": keys(index, P12)}}], 0)
    workspace.db.report_unknowns("solve", "identity_swap", [{"subject": "identity_swap:y", "severity": 1.0, "detail": {
        "reference_keys": keys(index, P10, 1), "head": {"n_head": 450, "n_stake": 500}}}], 0)
    person, _ = person_of(workspace, P10)
    assert not person.checks["complete"]["ok"] and person.checks["complete"]["questions"][0]["kind"] == "identity_link"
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
    assert set(lane["checks"]) == {"complete", "pure", "covered", "solved"} and "estimate" in lane and lane["done"] is False
    assert board["done"]["available"] and board["done"]["people"] >= 1
    page = review.person(workspace, index, cluster.state_of(workspace, index), 10)
    assert page["done"]["checks"]["complete"]["ok"] and page["done_summary"]["gap_s"] == 30.0

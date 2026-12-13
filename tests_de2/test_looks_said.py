"""Looks a person answers for: the "Did <name> change clothes?" question (questions kind ``looks``), the answer (edit
action ``looks``, State action ``looks``) and every reader of a person's looks.

Principles enforced (owner 2026-12-13):
- a short look (an arrival jacket worn a few minutes) is never used by the machine on its own: it is ASKED; a person's
  yes makes it a look everywhere, a no keeps the machine from that change, even one it would make on its own;
- more than two looks when the evidence fits and a person said so (a jacket, a sweater, a shirt), never more than
  LOOKS_MAX_SAID;
- nothing that reads looks goes stale: the cards, the similarity a suggestion uses, the "look at these first" list,
  the link ranking's rows and the question itself follow the answer and its undo;
- an answer holds for the person that holds its images, and "yes" holds the looks together as one person.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from de2 import appearance, config, edits, looks, propose, questions
from de2.questions import Engine
from synthetic import make_tiny
from test_looks_change import BASES, person, seq
from test_prompt_settle import vectors

for _g, _seed in (("j", 11), ("s", 12)):  # an arrival jacket, a sweater: looks of their own
    BASES.setdefault(_g, np.random.default_rng(_seed).normal(size=16))

USER = "ana"


@pytest.fixture(autouse=True)
def _inline(monkeypatch):
    monkeypatch.setattr(edits.FollowUps, "background", False)
    monkeypatch.setattr(Engine, "background", False)
    monkeypatch.setattr(questions, "_links", lambda st, i: [])
    monkeypatch.setattr(questions, "_attach", lambda st, tl: [])


# --------------------------------------------------------------------------- the rule (appearance.split_looks)
def bound_of(got, j=1):
    return got[j]["bound"]


def test_a_short_look_is_asked_about_but_not_used():
    args = person(seq("j", 2, 0, cams=(0, 1)) + seq("a", 40, 200))
    assert appearance.split_looks(*args) is None  # 2 of 42 tracklets: below LOOKS_MIN_SHARE
    got = appearance.split_looks(*args, ask=True)
    assert got is not None and [len(g["core"]) for g in got] == [2, 40] and got[1]["said"] is None


def test_a_yes_makes_the_change_a_look_and_a_no_removes_one_the_machine_makes():
    args = person(seq("j", 2, 0, cams=(0, 1)) + seq("a", 40, 200))
    b = bound_of(appearance.split_looks(*args, ask=True))
    got = appearance.split_looks(*args, said={"yes": [b + 50], "no": []})  # near where it is, before the next tracklet
    assert got is not None and [len(g["core"]) for g in got] == [2, 40]
    assert got[1]["said"] == "yes" and got[1]["bound"] == b + 50
    big = person(seq("a", 12, 0) + seq("b", 6, 1000))
    auto = appearance.split_looks(*big)
    assert auto is not None
    assert appearance.split_looks(*big, said={"yes": [], "no": [bound_of(auto) + config.LOOKS_SAID_TOL]}) is None
    assert appearance.split_looks(*big, said={"yes": [], "no": [bound_of(auto) + config.LOOKS_SAID_TOL + 1]}) is not None


def test_three_looks_a_person_confirmed_and_never_more_than_the_cap():
    spec = seq("j", 2, 0, cams=(0, 1)) + seq("s", 3, 200, cams=(1, 2)) + seq("a", 40, 400)
    args = person(spec)
    asked = appearance.split_looks(*args, ask=True)
    assert asked is not None and [len(g["core"]) for g in asked] == [2, 3, 40]
    said = {"yes": [g["bound"] for g in asked[1:]], "no": []}
    got = appearance.split_looks(*args, said=said)
    assert [len(g["core"]) for g in got] == [2, 3, 40] and all(g["said"] == "yes" for g in got[1:])
    many = person(seq("j", 3, 0, cams=(0, 1)) + seq("b", 3, 200, cams=(1, 2)) + seq("c", 3, 400, cams=(0, 2))
                  + seq("z", 3, 600, cams=(0, 1)) + seq("a", 40, 800))
    assert len(appearance.split_looks(*many, ask=True)) == config.LOOKS_MAX_SAID


def test_a_confirmed_change_is_a_cut_in_time_whose_wrong_side_tracklets_are_in_no_core():
    spec = seq("j", 4, 0, cams=(0, 1)) + seq("a", 30, 400)
    spec[20] = ("j", spec[20][1], spec[20][2], spec[20][3])  # looks like the jacket, seen later
    args = person(spec)
    got = appearance.split_looks(*args, said={"yes": [300], "no": []})
    assert got is not None and len(got) == 2
    assert 20 not in got[1]["core"] and 20 in got[1]["tracklets"]
    assert set(got[0]["core"]) == {0, 1, 2, 3}


# --------------------------------------------------------------------------- the answer and what reads it
J_N, A_N = 2, 40   # person X: 2 tracklets in an arrival jacket (cameras 0 and 1), then 40 in a shirt


@pytest.fixture()
def arrival(tmp_path: Path, monkeypatch):
    spans = [(k % 2, 40 * k, 40 * k + 29) for k in range(J_N)] + \
            [(k % 3, 400 + 40 * k, 400 + 40 * k + 29) for k in range(A_N)]
    edges = [(k, k + 1, 0.9) for k in range(J_N + A_N - 1)]
    st, d = make_tiny(tmp_path, spans, edges=edges)
    vectors(monkeypatch, st, {k: "j" for k in range(J_N)} | {J_N + k: "a" for k in range(A_N)})
    return st, d


def _jacket_vec(st):
    return looks._unit(looks._raw_tracklet_stats(st, [0])[0][0])


def answer(st, x, said, user=USER):
    got = looks.ask(st, x) or {"looks": looks.appearances(st, x), "bounds": [g["bound"] for g in looks.appearances(st, x)[1:]]}
    seen = [[int(st.dets_of(g["core"][0])[0])] for g in got["looks"]]
    return edits.commit(st, {"level": "identity", "action": "looks", "targets": [x], "identity": x,
                             "looks": {"said": said, "looks": seen, "bounds": got["bounds"]}}, user)


class _NoGeometry:
    """The link ranking's index without a 3D world: no positions (its appearance rows are what is tested here)."""
    C = 2

    def positions(self, i):
        from de2.geometry3d import Positions
        return Positions.empty(self.C)


def _index(st, monkeypatch):
    from de2 import appearance as app_mod, suspects
    det, vec, _ = suspects._vecs(st)
    monkeypatch.setattr(app_mod, "load", lambda state: {"recording": (np.asarray(det), np.asarray(vec))})
    idx = propose._Index(st, _NoGeometry())
    idx.refresh()
    return idx


def test_yes_makes_the_looks_used_everywhere_and_undo_takes_them_back(arrival, monkeypatch):
    st, d = arrival
    x = st.identity_of(0)
    key0 = looks.identity_key(st, x)
    assert looks.appearances(st, x) is None and looks.ask(st, x) is not None
    u = _jacket_vec(st)
    sim0 = looks.similarity(st, x, u)
    live = _index(st, monkeypatch)  # kept up to date through the answer and its undo (State.changed_since)
    assert len(live._pooled_vec["recording"][x]) == 1
    p = [q for q in questions.prompt_options(st, USER) if q["kind"] == "looks"]
    assert len(p) == 1 and p[0]["subject"]["identity"] == x and set(p[0]["subject"]["tracklets"]) == {0, 1}
    assert not questions.prompt_status(st, p[0]["id"], USER)["settled"]

    reply = answer(st, x, "yes")
    assert st.identity_of(0) == x
    assert looks.identity_key(st, x) != key0
    got = looks.appearances(st, x)
    assert got is not None and len(got) == 2 and got[1]["said"] == "yes"
    assert [lk["said"] for lk in looks.brief(st, x, 4)["looks"]] == [None, "yes"]
    assert looks.similarity(st, x, u) > 0.99 > sim0
    live.refresh()
    assert len(live._pooled_vec["recording"][x]) == 2  # the link ranking: one row per look
    assert np.array_equal(live._pooled_vec["recording"][x], _index(st, monkeypatch)._pooled_vec["recording"][x])
    assert looks.ask(st, x) is None
    status = questions.prompt_status(st, p[0]["id"], USER)
    assert status["settled"] and status["why"] == "prompt.settled.looks"
    # yes holds the looks together: a person's `same` between them (a regroup never cuts it)
    assert any(e["source"] == "human" for e in st.edges_of_tracklet(0, kind="same")) or \
        any(e["source"] == "human" for e in st.edges_of_tracklet(J_N, kind="same"))
    said = [edits.describe_statement(st.evidence(s))["code"] for s in reply["statements"]]
    assert said == ["edit.said.belong", "edit.said.looks_yes"]

    edits.undo(st, reply["answer"], USER)
    assert looks.appearances(st, x) is None and looks.ask(st, x) is not None
    live.refresh()
    assert len(live._pooled_vec["recording"][x]) == 1
    assert np.array_equal(live._pooled_vec["recording"][x], _index(st, monkeypatch)._pooled_vec["recording"][x])
    assert not questions.prompt_status(st, p[0]["id"], USER)["settled"]


def test_no_settles_the_question_and_keeps_one_look(arrival):
    st, d = arrival
    x = st.identity_of(0)
    pid = next(q["id"] for q in questions.prompt_options(st, USER) if q["kind"] == "looks")
    answer(st, x, "no")
    assert looks.appearances(st, x) is None and looks.ask(st, x) is None
    assert questions.prompt_status(st, pid, USER)["settled"]
    assert not any(e["source"] == "human" for t in range(J_N + A_N) for e in st.edges_of_tracklet(t, kind="same"))
    assert looks.said_looks(st, x)["no"] and not looks.said_looks(st, x)["yes"]


def test_the_latest_answer_about_a_change_wins(arrival):
    st, d = arrival
    x = st.identity_of(0)
    answer(st, x, "yes")
    assert looks.appearances(st, x) is not None
    looks_now = looks.appearances(st, x)
    seen = [[int(st.dets_of(g["core"][0])[0])] for g in looks_now]
    edits.commit(st, {"level": "identity", "action": "looks", "targets": [x], "identity": x,
                      "looks": {"said": "no", "looks": seen, "bounds": [looks_now[1]["bound"] + 50]}}, "ben")
    assert looks.appearances(st, x) is None
    assert looks.said_looks(st, x)["yes"] == [] and len(looks.said_looks(st, x)["ids"]) == 2


def test_an_answer_holds_for_the_person_holding_its_images(arrival):
    st, d = arrival
    x = st.identity_of(0)
    answer(st, x, "no")
    assert looks.said_looks(st, x) is not None
    # the jacket tracklets leave (a person's "not this person"): the answer goes with the majority of its images
    rest = [int(st.dets_of(J_N + k)[0]) for k in range(3)]
    edits.commit(st, {"level": "tracklet", "action": "not_this", "targets": [0, 1],
                      "seen": {"0": [int(st.dets_of(0)[0])], "1": [int(st.dets_of(1)[0])]}, "identity": x,
                      "rest": rest}, USER)
    holders = {i for i in (st.identity_of(0), st.identity_of(J_N)) if looks.said_looks(st, i)}
    assert len(holders) == 1  # one person holds it (seen: one image per look; tie: the lower id), never both


def test_a_stale_answer_is_refused(arrival):
    st, d = arrival
    x = st.identity_of(0)
    with pytest.raises(edits.EditError):
        edits.commit(st, {"level": "identity", "action": "looks", "targets": [x], "identity": x,
                          "looks": {"said": "yes", "looks": [[int(st.dets_of(0)[0])]], "bounds": []}}, USER)
    # an image that is not in the person the page showed: stale
    y = make_tiny  # (another person: tracklet 41's images are X's; a bogus identity id is refused)
    with pytest.raises(edits.EditError):
        edits.commit(st, {"level": "identity", "action": "looks", "targets": [x + 1000], "identity": x + 1000,
                          "looks": {"said": "no", "looks": [[int(st.dets_of(0)[0])], [int(st.dets_of(J_N)[0])]],
                                    "bounds": [300]}}, USER)
    del y

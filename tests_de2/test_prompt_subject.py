"""What settles a prompt, and what an open prompt shows (docs/REDESIGN.md 12.7, rule 1, "what settles" and "an open
prompt always shows what it asks").

A. A change prompt asks about ONE suspected point `at` in one tracklet. A person's statement ON THAT TRACKLET made with
   the point in view (its detections on both sides of `at`) answers it - a painted stretch (the owner's flow: one
   stretch "two people in one pose", the rest kept), a cut, one person all the way, a membership statement - and so
   does the loss of its substance (one side of the point all flagged out). A statement elsewhere does not: another
   tracklet, a stretch on one side of the point, a single image. Undo re-opens it by the same rule. A cut that did
   not answer it re-forms it on the part that still holds the point. The person prompt also ends with "one person all
   the way" said of its tracklet.
B. prompt/status of an OPEN prompt always names its subject (tracklets / candidates that exist now and fit the
   question) and the question still open (`remains`), for every kind, after every kind of partial answer."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from de2 import config, edits, looks, questions, suspects
from de2.questions import Engine
from de2.state import OUT
from synthetic import make_tiny

USER = "ana"
SPANS = [(c, 0, 29) for c in range(6)] + [(6, 40, 69), (7, 40, 69)]  # person X = tracklets 0..5; 6, 7 = others
EDGES = [(k, k + 1, 0.9) for k in range(5)]
AT = 15  # the suspected point: index in tracklet 0


@pytest.fixture(autouse=True)
def _inline(monkeypatch):
    monkeypatch.setattr(edits.FollowUps, "background", False)
    monkeypatch.setattr(Engine, "background", False)
    monkeypatch.setattr(questions, "_links", lambda st, i: [])
    monkeypatch.setattr(questions, "_attach", lambda st, tl: [])


@pytest.fixture()
def tiny(tmp_path: Path):
    return make_tiny(tmp_path, SPANS, edges=EDGES)


def status(st, pid, people=None, user=USER):
    return questions.prompt_status(st, pid, user, people)


def offered(st, pid):
    return pid in {p["id"] for p in questions.prompt_options(st, USER)}


def shows(st, got, kind):
    """B's invariant: an open prompt names a subject that exists now and fits the question, and what is still open."""
    assert not got["settled"] and got["prompt"] is not None
    p = got["prompt"]
    s, r = p["subject"], p["remains"]
    assert r["code"] == f"prompt.remains.{kind}" and isinstance(r["values"], dict)
    assert s["tracklets"] or s["candidates"]
    with st.lock:
        for t in s["tracklets"]:
            assert st.has_tracklet(t) and st.identity_of(t) == s["identity"]
        for i in s["candidates"]:
            assert st.has_identity(i) and i != s["identity"]
        if kind == "change":
            assert len(s["tracklets"]) == 1 and int(st.tracklet_of[s["at"]]) == s["tracklets"][0]
            assert int(st.dets_of(s["tracklets"][0])[0]) != s["at"]
        if kind == "purity":
            assert set(s["tracklets"]) == set(p["targets"]["tracklets"])
        if kind == "compare":
            assert s["candidates"] == [c["identity"] for c in p["targets"]["candidates"]]
            assert r["values"]["count"] == len(s["candidates"])
    return p


# --------------------------------------------------------------------------- A: change
@pytest.fixture()
def change(tiny, monkeypatch):
    st, d = tiny
    monkeypatch.setattr(config, "PROMPT_CHANGE_MIN_DETS", 10)
    monkeypatch.setattr(config, "PROMPT_CHANGE_SCAN", 1000)
    monkeypatch.setattr(suspects, "switch_rank", lambda s, ts, sides=(): [
        {"tracklet": int(t), "score": 0.9 if int(t) == 0 else 0.0, "at": AT if int(t) == 0 else None,
         "reasons": [{"code": "suspect.jump", "values": {"t": AT}}] if int(t) == 0 else []} for t in ts])
    Engine.of(st).warm()
    [p] = [q for q in questions.prompt_options(st, USER) if q["kind"] == "change"]
    assert p["id"] == "change:%d,%d,%d" % (d[0][0], d[0][-1], d[0][AT])
    return st, d, p["id"]


def paint(st, d, lo, hi, verdict="mixed", pid=None, t=0):
    """What the split session sends for one painted stretch (a range verdict; the rest kept: nothing else)."""
    return edits.commit(st, {"level": "detection", "action": verdict, "targets": [d[t][lo]],
                             "range": {"tracklet": t, "lo": lo, "hi": hi}, "prompt": pid}, USER)


def cut(st, d, at, seen, pid):
    return edits.commit(st, {"level": "tracklet", "action": "split", "targets": [0], "at": [d[0][at]],
                             "seen": {"0": [d[0][k] for k in seen]}, "prompt": pid, "accept": True}, USER)


def settles_and_undo_reopens(st, pid, answer, why=None):
    got = status(st, pid)
    assert got["settled"], got
    if why:
        assert got["why"] == why
    assert not offered(st, pid)
    edits.undo(st, answer["answer"], USER)
    shows(st, status(st, pid), "change")
    assert offered(st, pid)


def test_the_owners_flow_a_painted_stretch_over_the_point_answers_it(change):
    """golden @refix answer 763: in the split session of change:103439,125851,103517 the owner painted the stretch
    holding the point "two people in one pose" (its first 15 images) and kept the rest on the person: ONE range
    verdict. He looked at the point and said what is there: settled; undo re-opens it."""
    st, d, pid = change
    a = paint(st, d, 0, 17, pid=pid)
    settles_and_undo_reopens(st, pid, a, "prompt.settled.answered")
    # a stretch around the point that leaves both sides usable answers it too
    settles_and_undo_reopens(st, pid, paint(st, d, 10, 20, verdict="bad_pose", pid=pid), "prompt.settled.answered")


def test_every_statement_on_the_tracklet_with_the_point_in_view_answers_it(change):
    st, d, pid = change
    x = st.identity_of(0)
    # one person all the way (the split's 5, or Y)
    one = edits.commit(st, {"level": "tracklet", "action": "one_person", "targets": [0],
                            "seen": {"0": [d[0][2], d[0][AT], d[0][27]]}, "prompt": pid}, USER)
    settles_and_undo_reopens(st, pid, one, "prompt.settled.one_person")
    # a cut elsewhere made seeing both sides of the point: the person looked there and put the change elsewhere
    settles_and_undo_reopens(st, pid, cut(st, d, 22, [0, 10, 18, 22, 25], pid), "prompt.settled.answered")
    # a cut at the point itself
    settles_and_undo_reopens(st, pid, cut(st, d, AT, [AT], pid))
    # a membership statement about the whole tracklet (each side of one is ONE object), seen across the point
    out = edits.commit(st, {"level": "tracklet", "action": "not_this", "targets": [0], "seen": {"0": [d[0][3], d[0][25]]},
                            "identity": x, "rest": [d[1][0], d[2][0]], "prompt": pid}, USER)
    settles_and_undo_reopens(st, pid, out, "prompt.settled.answered")
    # not a person, the whole tracklet
    nop = edits.commit(st, {"level": "tracklet", "action": "not_person", "targets": [0], "seen": {"0": [d[0][3], d[0][25]]},
                            "prompt": pid}, USER)
    settles_and_undo_reopens(st, pid, nop)
    st.verify()


def test_an_answer_elsewhere_does_not_answer_it(change):
    st, d, pid = change
    for a in (paint(st, d, 0, 29, pid=pid, t=6),                # another tracklet, all of it
              paint(st, d, 3, 5, pid=pid),                      # a stretch before the point
              paint(st, d, 22, 24, verdict="unusable", pid=pid),  # a stretch after it
              edits.commit(st, {"level": "detection", "action": "mixed", "targets": [d[0][AT]], "prompt": pid}, USER),
              edits.commit(st, {"level": "detection", "action": "fine", "targets": [d[0][AT - 1], d[0][AT + 1]],
                                "prompt": pid}, USER)):         # single images, even at the point: not the tracklet
        assert a["answer"]
        p = shows(st, status(st, pid), "change")
        assert p["id"] == pid and offered(st, pid)
    st.verify()


def test_nothing_left_on_one_side_settles_it(change):
    st, d, pid = change
    a = edits.commit(st, {"level": "detection", "action": "unusable", "targets": [d[0][k] for k in range(AT)],
                          "prompt": pid}, USER)                  # every image before the point, one by one
    assert all(st.flags[d[0][k]] & OUT for k in range(AT))
    settles_and_undo_reopens(st, pid, a, "prompt.settled.one_side_out")


def test_a_cut_that_did_not_answer_it_re_asks_it_on_the_part_holding_the_point(change):
    st, d, pid = change
    # after the point, seeing only images after it: the part before keeps the id and the point
    late = cut(st, d, 22, [22, 25], pid)
    got = status(st, pid)
    p = shows(st, got, "change")
    assert p["subject"]["tracklets"] == [0] and p["id"] == "change:%d,%d,%d" % (d[0][0], d[0][21], d[0][AT])
    assert offered(st, p["id"]) and not offered(st, pid)
    assert status(st, p["id"])["prompt"]["id"] == p["id"]
    edits.undo(st, late["answer"], USER)
    assert status(st, pid)["prompt"]["id"] == pid
    # before the point, seeing only images before it: the point is in the new part (a new tracklet id)
    early = cut(st, d, 5, [5, 8], pid)
    p = shows(st, status(st, pid), "change")
    part = int(st.tracklet_of[d[0][AT]])
    assert part != 0 and p["subject"]["tracklets"] == [part] and p["subject"]["at"] == d[0][AT]
    assert p["id"] == "change:%d,%d,%d" % (d[0][5], d[0][29], d[0][AT])
    # answered on the part (painted over the point): settled, through either id
    a = edits.commit(st, {"level": "detection", "action": "mixed", "targets": [d[0][12]],
                          "range": {"tracklet": part, "lo": 7, "hi": 12}, "prompt": p["id"]}, USER)
    assert status(st, pid)["settled"] and status(st, p["id"])["settled"]
    edits.undo(st, a["answer"], USER)
    edits.undo(st, early["answer"], USER)
    shows(st, status(st, pid), "change")
    st.verify()


def test_skip_of_a_re_formed_change_prompt_sets_both_ids_aside(change):
    st, d, pid = change
    cut(st, d, 22, [22, 25], pid)
    now = status(st, pid)["prompt"]["id"]
    questions.prompt_skip(st, pid, USER)
    assert not offered(st, now) and not offered(st, pid)


# --------------------------------------------------------------------------- A: the other kinds
def test_person_prompt_ends_with_one_person_all_the_way(tmp_path):
    st, d = make_tiny(tmp_path, [(0, 0, 99), (1, 0, 99), (2, 200, 260), (0, 300, 330)], edges=[(0, 1, 0.9)])
    Engine.of(st).warm()
    [p] = [q for q in questions.prompt_options(st, USER) if q["kind"] == "person"][:1]
    pid, tl = p["id"], p["targets"]["tracklets"][0]
    shows(st, status(st, pid), "person")
    one = edits.commit(st, {"level": "tracklet", "action": "one_person", "targets": [tl],
                            "seen": {str(tl): list(p["targets"]["seen"])}, "prompt": pid}, USER)
    got = status(st, pid)
    assert got["settled"] and got["why"] == "prompt.settled.one_person" and not offered(st, pid)
    edits.undo(st, one["answer"], USER)
    shows(st, status(st, pid), "person")
    assert offered(st, pid)


# --------------------------------------------------------------------------- B: the invariant after partial answers
def vectors(monkeypatch, st, groups: dict):
    rng = np.random.default_rng(1)
    base = {}
    vec = np.zeros((st.n_det, 8), np.float32)
    for x in range(st.n_det):
        g = groups.get(int(st.tracklet_of[x]), "rest")
        if g not in base:
            base[g] = rng.normal(size=8)
        vec[x] = base[g] + 0.05 * rng.normal(size=8)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    held = (np.arange(st.n_det, dtype=np.int64), vec, None)
    monkeypatch.setattr(suspects, "_vecs", lambda s: held)
    suspects._vectors[st] = held
    looks._caches.pop(st, None)


def test_change_shows_its_tracklet_after_a_paint_and_after_a_cut_elsewhere(change):
    st, d, pid = change
    paint(st, d, 3, 6, pid=pid)
    p = shows(st, status(st, pid), "change")
    assert p["subject"] == {"identity": st.identity_of(0), "tracklets": [0], "candidates": [], "at": d[0][AT]}
    assert p["remains"]["values"]["camera"] == "cam0"
    cut(st, d, 25, [25, 27], pid)
    shows(st, status(st, pid), "change")


def test_purity_shows_the_suspects_still_open(tiny, monkeypatch):
    st, d = tiny
    monkeypatch.setattr(questions, "_imported", lambda s: True)
    vectors(monkeypatch, st, {0: "a", 1: "a", 2: "a", 3: "a", 4: "b", 5: "b"})
    Engine.of(st).warm()
    x = st.identity_of(0)
    [p] = [q for q in questions.prompt_options(st, USER) if q["kind"] == "purity"]
    pid = p["id"]
    assert sorted(p["subject"]["tracklets"]) == [4, 5]
    # one of the two said to be X: the other is what is still asked
    said = edits.commit(st, {"level": "tracklet", "action": "all_this", "targets": [4], "seen": {"4": [d[4][0]]},
                             "identity": x, "rest": [d[0][0], d[1][0]], "prompt": pid, "accept": True}, USER)
    q = shows(st, status(st, pid), "purity")
    assert q["subject"]["tracklets"] == [5] and q["remains"]["values"]["count"] == 1
    assert q["sentence"]["values"]["count"] == 1                   # the question sentence says what is true now
    edits.undo(st, said["answer"], USER)
    assert sorted(shows(st, status(st, pid), "purity")["subject"]["tracklets"]) == [4, 5]
    # one of the two moved into another person: the other is what is still asked, about the SAME person (the page says
    # which person it shows; one suspect each in two people must not turn it into a question about the other one)
    y = st.identity_of(6)
    edits.commit(st, {"level": "tracklet", "action": "belongs", "targets": [5], "seen": {"5": [d[5][0]]},
                      "identity": x, "rest": [d[0][0], d[1][0]], "other": {"identity": y, "seen": [d[6][0]]},
                      "prompt": pid, "accept": True}, USER)
    q = shows(st, status(st, pid, [x]), "purity")
    assert q["subject"]["tracklets"] == [4] and q["subject"]["identity"] == x
    # the last one moved out as well: settled
    edits.commit(st, {"level": "tracklet", "action": "not_this", "targets": [4], "seen": {"4": [d[4][0]]},
                      "identity": x, "rest": [d[0][0], d[1][0]], "prompt": pid}, USER)
    got = status(st, pid, [x])
    assert got["settled"] and got["why"] == "prompt.settled.all_this"
    st.verify()


def test_compare_shows_the_candidates_still_undecided(tiny, monkeypatch):
    st, d = tiny
    x, y, z = st.identity_of(0), st.identity_of(6), st.identity_of(7)
    monkeypatch.setattr(questions, "_links", lambda s, i: [{"identity": c, "p": 0.9, "n_clear": 30, "why": {}}
                                                           for c in (y, z)] if i == x else [])
    Engine.of(st).warm()
    [p] = [q for q in questions.prompt_options(st, USER) if q["kind"] == "compare"]
    pid = p["id"]
    people = [x] + [c["identity"] for c in p["targets"]["candidates"]]
    assert sorted(shows(st, status(st, pid, people), "compare")["subject"]["candidates"]) == sorted([y, z])
    edits.commit(st, {"level": "identity", "action": "apart", "targets": [y], "seen": [d[6][0]],
                      "other": {"identity": x, "seen": [d[0][0]]}, "prompt": pid}, USER)
    q = shows(st, status(st, pid, people), "compare")
    assert q["subject"]["candidates"] == [z] and q["remains"]["values"]["count"] == 1
    edits.commit(st, {"level": "identity", "action": "same_as", "targets": [z], "seen": [d[7][0]],
                      "other": {"identity": x, "seen": [d[0][0]]}, "prompt": pid, "accept": True}, USER)
    assert status(st, pid, people)["settled"]
    st.verify()


def test_a_lone_tracklet_said_not_the_same_is_not_offered_again(tiny, monkeypatch):
    """A compare whose candidate is a lone tracklet (the attach path): once a person said "not the same" it is settled
    (prompt/status) AND no longer offered (prompt/next) - before, the attach path skipped the check and the same card
    came back right after Done."""
    st, d = tiny
    x, y = st.identity_of(0), st.identity_of(6)
    monkeypatch.setattr(questions, "_attach", lambda s, tl: [{"identity": x, "score": 0.9, "n_match": 5,
                                                              "n_compared": 5, "n_overlap": 0}] if tl == 6 else [])
    Engine.of(st).warm()
    [p] = [q for q in questions.prompt_options(st, USER) if q["kind"] == "compare"]
    assert [c["identity"] for c in p["targets"]["candidates"]] == [y]
    edits.commit(st, {"level": "identity", "action": "apart", "targets": [y], "seen": [d[6][0]],
                      "other": {"identity": x, "seen": [d[0][0]]}, "prompt": p["id"]}, USER)
    assert status(st, p["id"])["settled"] and not offered(st, p["id"])
    assert not [q for q in questions.prompt_options(st, USER) if q["kind"] == "compare"]


def test_person_shows_its_tracklet_after_one_image(tmp_path):
    st, d = make_tiny(tmp_path, [(0, 0, 99), (1, 0, 99), (2, 200, 260), (0, 300, 330)], edges=[(0, 1, 0.9)])
    Engine.of(st).warm()
    [p] = [q for q in questions.prompt_options(st, USER) if q["kind"] == "person"][:1]
    edits.commit(st, {"level": "detection", "action": "fine", "targets": p["targets"]["seen"][:1], "prompt": p["id"]}, USER)
    q = shows(st, status(st, p["id"]), "person")
    assert q["subject"]["tracklets"] == p["targets"]["tracklets"]

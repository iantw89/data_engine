"""Questions (de2/questions.py) on the synthetic scene: each shape is generated when its condition holds, each answer
path, stale answers, unsure / skip persistence, undo of a whole answer, leverage ordering, conflicts first.

The scene has no calibration, so the proposers are replaced by truth-based fakes: ``links`` offers the identities of the
same person with p = 0.9 and a few others with p = 0.1; ``attach`` offers nothing unless a test says so."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from de2 import config, questions
from de2.questions import BadAnswer, Engine, Stale
from de2.state import State
from de2.workspace import Workspace
from synthetic import make_scene, make_tiny

USER = "ana"


def person_of(st, truth, identity) -> int:
    dets = np.concatenate([np.asarray(st.dets_of(t)) for t in st.tracklets_of(identity)])
    return Counter(truth.person_of_det[dets].tolist()).most_common(1)[0][0]


def fake_links(truth, others=2):
    def links(st, identity):
        me = person_of(st, truth, identity)
        rows = []
        for r in st.identities(config.QUESTION_MIN_CLEAR):
            if r["id"] == identity:
                continue
            same = person_of(st, truth, r["id"]) == me
            diff = any(e["source"] == "human" for e in st.edges_between(identity, r["id"], "different"))
            if diff:
                continue
            rows.append({"identity": r["id"], "p": 0.9 if same else 0.1, "n_clear": r["n_clear"], "why": {"fake": True}})
        rows.sort(key=lambda x: -x["p"])
        good = [x for x in rows if x["p"] > 0.5]
        return good + [x for x in rows if x["p"] < 0.5][:others]
    return links


@pytest.fixture
def loose(tmp_path, monkeypatch):
    """Every tracklet its own identity (no machine edges); links fake from the truth; no attach."""
    scene = make_scene(seed=3, n_people=5, n_switches=2)
    st = State.create(Workspace("loose", tmp_path / "loose"), scene.det, scene.tracklet_of, scene.tracklets, (),
                      source={"synthetic": True})
    monkeypatch.setattr(questions, "_links", fake_links(scene.truth))
    monkeypatch.setattr(questions, "_attach", lambda st, tl: [])
    monkeypatch.setattr(Engine, "background", False)
    calls = []

    def auto(st, tracklets, author):
        calls.append(sorted(tracklets))
        return {"attached": [], "outcome": None}
    monkeypatch.setattr(questions, "_auto_attach", auto)
    return st, scene.truth, calls


def ident(st, det):
    return st.identity_of(st.tracklet_of_det(det))


def ask(st, user=USER, shape="same"):
    eng = Engine.of(st)
    for q in eng.options(user):
        if shape is None or q["shape"] == shape:
            return q
    return None


def answer_truth(st, truth, q):
    ref = truth.person_of_det[q["reference"]["crops"][0]]
    return {"choices": {str(c["n"]): ("in" if truth.person_of_det[c["crops"][0]] == ref else "out")
                        for c in q["candidates"]}}


# --------------------------------------------------------------------------- same
def test_same_question_in_and_out(loose):
    st, truth, calls = loose
    q = ask(st)
    assert q["shape"] == "same" and 1 <= len(q["candidates"]) <= config.QUESTION_MAX_CANDIDATES
    eng = Engine.of(st)
    largest = [r["id"] for r in st.identities(config.QUESTION_MIN_CLEAR) if eng.candidates(r["id"], USER)]
    assert q["reference"]["identity"] in largest[:config.QUESTION_REFERENCES]   # among the largest with candidates
    ans = answer_truth(st, truth, q)
    ins = [c for c in q["candidates"] if ans["choices"][str(c["n"])] == "in"]
    outs = [c for c in q["candidates"] if ans["choices"][str(c["n"])] == "out"]
    assert ins and outs
    out = questions.answer(st, q["id"], ans, USER)
    ref = ident(st, q["reference"]["crops"][0])
    assert all(ident(st, c["crops"][0]) == ref for c in ins)
    assert all(ident(st, c["crops"][0]) != ref for c in outs)
    assert out["summary"]["code"] == "work.summary.joined" and out["summary"]["values"]["joined"] == len(ins)
    rows = [st.evidence(o["evidence_id"]) for o in out["outcomes"]]
    assert len(rows) == len(ins) + len(outs)
    assert {r["payload"]["context"]["answer"] for r in rows} == {out["answer"]}
    assert all(r["source"] == "human" and r["author"] == USER for r in rows)
    assert calls                                                     # auto-attach ran on the answer
    st.verify()


def test_next_keeps_the_reference_while_it_has_candidates(loose):
    st, truth, _ = loose
    q = ask(st)
    # answer only the first candidate, "not sure" the rest is not given: leave others unsure would exclude them, so
    # answer the first "in" and the others "out" except one left out of choices (= not sure)
    first = q["candidates"][0]
    questions.answer(st, q["id"], {"choices": {str(first["n"]): "in"}}, USER)
    # all other candidates were "not sure" for ana: next reference differs, or the same with new candidates
    nxt = ask(st)
    if nxt and ident(st, nxt["reference"]["crops"][0]) == ident(st, q["reference"]["crops"][0]):
        old = {ident(st, c["crops"][0]) for c in q["candidates"][1:]}
        assert not old & {c["identity"] for c in nxt["candidates"]}
    # a fresh user gets the same reference again with what is left (sticky for whoever builds it)
    q2 = ask(st, "ben")
    questions.answer(st, q2["id"], {"choices": {"1": answer_truth(st, truth, q2)["choices"]["1"]}}, "ben")
    ref_now = ident(st, q2["reference"]["crops"][0])
    if Engine.of(st).candidates(ref_now, "ben"):
        nxt = questions.next_question(st, "ben")
        assert nxt["shape"] == "same" and nxt["reference"]["identity"] == ref_now


def test_flags_on_crops(loose):
    st, truth, _ = loose
    q = ask(st)
    c1 = q["candidates"][0]
    bad = c1["crops"][0]
    pose = q["reference"]["crops"][1]
    out = questions.answer(st, q["id"], {"choices": {}, "flags": {str(bad): "not_object", str(pose): "bad_pose"}}, USER)
    assert st.flags[bad] & 1 and st.flags[pose] & 4
    kinds = sorted((st.evidence(o["evidence_id"])["payload"]["reason"]) for o in out["outcomes"])
    assert kinds == ["bad_pose", "not_object"]
    assert out["summary"]["code"] == "work.summary.flagged"
    st.verify()


def test_someone_else_on_a_lone_tracklet_asks_where_it_changes(loose):
    st, truth, _ = loose
    q = ask(st)
    c = next(c for c in q["candidates"] if len(st.tracklets_of(c["identity"])) == 1)
    d = c["crops"][-1]
    questions.answer(st, q["id"], {"choices": {}, "flags": {str(d): "someone_else"}}, USER)
    cut = ask(st, shape="cut")
    assert cut is not None and cut["tracklet"] == st.tracklet_of_det(d) and cut["hint"] == d
    assert d in cut["strip"] and cut["strip"] == sorted(cut["strip"], key=lambda x: st.det["frame"][x])


# --------------------------------------------------------------------------- stale, bad answers
def test_stale_answer_is_refused(loose):
    st, truth, _ = loose
    q = ask(st)
    a, b = q["candidates"][0], q["candidates"][1]
    st.say_same(a["crops"], b["crops"], "ben")                       # two candidates are now one identity
    with pytest.raises(Stale):
        questions.answer(st, q["id"], {"choices": {"1": "in"}}, USER)
    with pytest.raises(BadAnswer):
        questions.answer(st, "same:1,2", {"choices": {"9": "in"}}, USER)
    q = ask(st)
    with pytest.raises(BadAnswer):
        questions.answer(st, q["id"], {"choices": {"99": "in"}}, USER)
    with pytest.raises(BadAnswer):
        questions.answer(st, q["id"], {"choices": {"1": "maybe"}}, USER)
    with pytest.raises(BadAnswer):
        questions.answer(st, "nonsense", {}, USER)


# --------------------------------------------------------------------------- unsure, skip, set aside
def test_unsure_and_skip_persist_across_state_changes(loose):
    st, truth, _ = loose
    q = ask(st)
    questions.answer(st, q["id"], {"unsure": True}, USER)
    pairs = {(ident(st, q["reference"]["crops"][0]), ident(st, c["crops"][0])) for c in q["candidates"]}

    def offered(user):
        out = set()
        for x in Engine.of(st).options(user):
            if x["shape"] == "same":
                r = x["reference"]["identity"]
                out |= {(r, c["identity"]) for c in x["candidates"]}
        return out
    assert not pairs & offered(USER)
    assert pairs & offered("ben")                                    # unsure is per user
    # an unrelated change of state; the pairs stay set aside for ana (anchors, not ids)
    other = [r["id"] for r in st.identities(1)][-2:]
    st.say_different(st.dets_of(st.tracklets_of(other[0])[0])[:1], st.dets_of(st.tracklets_of(other[1])[0])[:1], "ben")
    Engine._by_state.pop(st, None)                                   # a fresh engine reads asked from the database
    assert not pairs & offered(USER)
    q2 = ask(st)
    row = questions.skip(st, q2["id"], USER)
    assert row["state"] == "skipped"
    assert q2["id"] not in [x["id"] for x in Engine.of(st).options(USER)]
    aside = questions.set_aside(st)
    assert {x["state"] for x in aside} == {"unsure", "skipped"} and all(x["by"] == USER for x in aside)
    questions.reopen(st, row["id"])
    assert q2["id"] in [x["id"] for x in Engine.of(st).options(USER)]


# --------------------------------------------------------------------------- undo
def groups(st):
    return sorted(sorted(st.tracklets_of(r["id"])) for r in st.identities(0))


def test_undo_retracts_the_whole_answer(loose):
    st, truth, _ = loose
    before = groups(st)
    q = ask(st)
    out = questions.answer(st, q["id"], answer_truth(st, truth, q), USER)
    assert groups(st) != before
    undone = questions.undo(st, out["answer"], USER)
    assert undone["summary"]["code"] == "work.summary.undone"
    assert groups(st) == before
    for o in out["outcomes"]:
        assert st.evidence(o["evidence_id"])["status"] == "retracted"
    with pytest.raises(questions.UnknownAnswer):
        questions.undo(st, out["answer"], USER)
    st.verify()


# --------------------------------------------------------------------------- conflicts
def two_people(st, truth):
    """Two identities of different people, both sizeable."""
    big = st.identities(config.QUESTION_MIN_CLEAR)
    a = big[0]["id"]
    pa = person_of(st, truth, a)
    b = next(r["id"] for r in big if person_of(st, truth, r["id"]) != pa)
    da = list(st.dets_of(st.tracklets_of(a)[0])[:2])
    db = list(st.dets_of(st.tracklets_of(b)[0])[:2])
    return da, db


def test_conflicts_come_first_and_earlier_wrong(loose):
    st, truth, _ = loose
    da, db = two_people(st, truth)
    first = st.say_different(da, db, "ben")
    held = st.say_same(da, db, "ben")
    assert held.status == "conflict"
    q = questions.next_question(st, USER)
    assert q["shape"] == "conflict" and q["evidence"] == held.evidence_id      # first, whatever the leverage
    assert q["conflict"]["evidence"] == [first.evidence_id] and "earlier_wrong" in q["choices"]
    assert "same_anyway" not in q["choices"]                         # only for a geometric conflict
    out = questions.answer(st, q["id"], {"choice": "earlier_wrong"}, USER)
    assert st.evidence(first.evidence_id)["status"] == "retracted"
    assert st.evidence(held.evidence_id)["status"] == "applied"
    assert ident(st, da[0]) == ident(st, db[0])
    assert out["summary"]["code"] == "work.summary.earlier_withdrawn"
    with pytest.raises(Stale):
        questions.answer(st, q["id"], {"choice": "mine_wrong"}, USER)
    st.verify()


def test_conflict_mine_wrong_closes_the_statement(loose):
    st, truth, _ = loose
    da, db = two_people(st, truth)
    st.say_different(da, db, "ben")
    held = st.say_same(da, db, "ben")
    q = questions.next_question(st, USER)
    out = questions.answer(st, q["id"], {"choice": "mine_wrong"}, USER)
    assert st.evidence(held.evidence_id)["status"] == "retracted"    # State.retract accepts a row in conflict
    assert out["summary"]["code"] == "work.summary.kept_earlier"
    assert not [x for x in Engine.of(st).options(USER) if x["shape"] == "conflict"]
    st.verify()


def test_conflict_same_anyway_forces_a_geometric_conflict(loose, monkeypatch):
    st, truth, _ = loose
    da, db = two_people(st, truth)
    pair = {st.tracklet_of_det(da[0]), st.tracklet_of_det(db[0])}

    def apart(state, ta, tb):
        if pair <= set(ta) | set(tb) and pair & set(ta) and pair & set(tb):
            return {"kind": "seen_apart", "detail": {}}
        return None
    monkeypatch.setattr(State, "checks", [apart])
    held = st.say_same(da, db, "ben")
    assert held.status == "conflict"
    q = questions.next_question(st, USER)
    assert q["choices"] == ["switch", "wrong_person", "mine_wrong", "same_anyway", "unsure"]
    questions.answer(st, q["id"], {"choice": "same_anyway"}, USER)
    assert st.evidence(held.evidence_id)["status"] == "applied" and ident(st, da[0]) == ident(st, db[0])


def test_same_tracklet_conflict_resolved_by_a_switch(loose):
    st, truth, _ = loose
    tl, switch = next(iter(truth.switches.items()))
    d = list(st.dets_of(tl))
    k = d.index(switch)
    a, b = d[:2], d[k:k + 2]
    held = st.say_different(a, b, "ben")
    assert held.status == "conflict" and held.conflict["kind"] == "same_tracklet"
    q = questions.next_question(st, USER)
    assert q["shape"] == "conflict" and q["choices"][0] == "switch"
    assert tl in [x["tracklet"] for x in q["tracklets"]]              # to look at it over time
    with pytest.raises(BadAnswer):
        questions.answer(st, q["id"], {"choice": "switch", "starts": [d[0]]}, USER)   # a first detection starts nothing
    with pytest.raises(BadAnswer):
        questions.answer(st, q["id"], {"choice": "switch"}, USER)
    out = questions.answer(st, q["id"], {"choice": "switch", "starts": [switch]}, USER)
    assert out["summary"]["code"] == "work.summary.switch_resolved"
    assert out["summary"]["values"]["time"] == questions._clock(int(st.det["t"][switch]))
    assert st.tracklet_of_det(switch) != tl
    assert st.evidence(held.evidence_id)["status"] in ("applied", "noop")   # both answers hold now
    assert not [x for x in Engine.of(st).options(USER) if x["shape"] == "conflict"]
    st.verify()


def test_every_conflict_offers_the_switch(loose):
    st, truth, _ = loose
    da, db = two_people(st, truth)
    st.say_different(da, db, "ben")
    held = st.say_same(da, db, "ben")
    q = questions.next_question(st, USER)
    assert q["choices"][0] == "switch" and len(q["tracklets"]) == 2
    # a cut that does not free the statement: said plainly, and the conflict is asked again
    tl = st.tracklet_of_det(da[0])
    at = int(st.dets_of(tl)[len(st.dets_of(tl)) // 2])
    out = questions.answer(st, q["id"], {"choice": "switch", "starts": [at]}, USER)
    assert out["summary"]["code"] == "work.summary.switch_still"
    assert out["notes"][0]["code"] == "conflict.explain.said_different"
    assert st.evidence(held.evidence_id)["status"] == "conflict"
    assert out["next"]["shape"] == "conflict" and out["next"]["evidence"] == held.evidence_id
    undone = questions.undo(st, out["answer"], USER)
    assert undone["summary"]["code"] == "work.summary.undone" and st.tracklet_of_det(at) == tl
    st.verify()


def test_someone_else_splits_at_once_and_frees_held_statements(loose):
    st, truth, _ = loose
    tl, switch = next(iter(truth.switches.items()))
    d = list(st.dets_of(tl))
    k = d.index(switch)
    held = st.say_different(d[:2], d[k:k + 2], "ben")
    assert held.status == "conflict"
    out = Engine.of(st).split(None, [switch], USER)
    assert out["summary"]["code"] == "work.summary.split" and out["summary"]["values"]["parts"] == 2
    assert st.tracklet_of_det(switch) != tl
    assert st.evidence(held.evidence_id)["status"] != "conflict"
    assert [n["code"] for n in out["notes"]] == ["work.note.retried"]
    cut_rows = [o["evidence_id"] for o in out["outcomes"] if st.evidence(o["evidence_id"])["kind"] == "cut"]
    questions.undo(st, out["answer"], USER)
    assert all(st.evidence(e)["status"] == "retracted" for e in cut_rows)
    assert st.evidence(held.evidence_id)["status"] != "retracted"     # someone else's statement is not undone
    st.verify()


def test_cut_all_one(loose):
    st, truth, _ = loose
    q = ask(st)
    c = next(c for c in q["candidates"] if len(st.tracklets_of(c["identity"])) == 1)
    d = c["crops"][0]
    questions.answer(st, q["id"], {"choices": {}, "flags": {str(d): "someone_else"}}, USER)
    cut = ask(st, shape="cut")
    out = questions.answer(st, cut["id"], {"all_one": True}, USER)
    assert out["summary"]["code"] == "work.summary.all_one"
    assert not [x for x in Engine.of(st).options(USER) if x["shape"] == "cut"]


# --------------------------------------------------------------------------- object
@pytest.fixture
def lonely(tmp_path, monkeypatch):
    spans = [(0, 0, 99), (1, 0, 99), (2, 200, 260), (0, 300, 330), (1, 400, 405)]
    st, dets = make_tiny(tmp_path, spans, edges=[(0, 1, 0.9)])
    monkeypatch.setattr(questions, "_links", lambda st, i: [])
    monkeypatch.setattr(questions, "_attach", lambda st, tl: [])
    monkeypatch.setattr(questions, "_auto_attach", lambda st, tls, author: {"attached": [], "outcome": None})
    monkeypatch.setattr(Engine, "background", False)
    return st, dets


def test_object_questions(lonely):
    st, dets = lonely
    shown = [q for q in Engine.of(st).options(USER) if q["shape"] == "object"]
    tls = [q["tracklet"] for q in shown]
    assert tls == [2, 3]                                             # sizeable lone tracklets, largest first
    assert [q["leverage"] for q in shown] == sorted((q["leverage"] for q in shown), reverse=True)
    out = questions.answer(st, shown[0]["id"], {"person": "yes", "one_camera": True}, USER)
    assert out["summary"]["code"] == "work.summary.person_one_camera" and out["outcomes"] == []
    assert out["next"]["tracklet"] == 3
    out = questions.answer(st, out["next"]["id"], {"person": "no"}, USER)
    assert st.tracklet_summary(3)["rejected"] == 1 and st.identity_of(3) is None
    assert out["next"] is None                                       # "yes" is not asked again, to anybody
    assert questions.next_question(st, "ben") is None
    st.verify()


def test_object_needs_no_attach_candidate(lonely, monkeypatch):
    st, dets = lonely
    one = st.identity_of(0)
    monkeypatch.setattr(questions, "_attach", lambda s, tl: [
        {"identity": one, "score": 0.9, "n_compared": 10, "n_match": 9, "n_overlap": 0, "anchor": None}] if tl == 2 else [])
    opts = Engine.of(st).options(USER)
    assert [q["tracklet"] for q in opts if q["shape"] == "object"] == [3]
    same = [q for q in opts if q["shape"] == "same"]
    assert same and same[0]["reference"]["identity"] == one
    assert [c["kind"] for c in same[0]["candidates"]] == ["tracklet"] and same[0]["candidates"][0]["tracklet"] == 2


# --------------------------------------------------------------------------- leverage, progress
def test_leverage_orders_the_questions(loose):
    st, truth, _ = loose
    opts = Engine.of(st).options(None)
    rest = [q for q in opts if q["shape"] != "conflict"]
    assert len(rest) >= 2
    levs = [q["leverage"] for q in rest]
    assert levs == sorted(levs, reverse=True)
    q = rest[0]
    if q["shape"] == "same":
        n_ref = st.identity_summary(q["reference"]["identity"])["n_clear"]
        expect = sum(min(c["n_clear"], n_ref) * (c["p"] + config.QUESTION_OUT_SETTLES * (1 - c["p"]))
                     for c in q["candidates"])
        seconds = config.QUESTION_SECONDS["same"] + config.QUESTION_SECONDS["same_per_candidate"] * len(q["candidates"])
        weight = n_ref / (n_ref + config.QUESTION_REF_HALF_CLEAR)
        assert q["settles"] == pytest.approx(expect, abs=0.1)
        assert q["leverage"] == pytest.approx(weight * expect / seconds, abs=1e-2)


def test_progress_numbers(loose):
    st, truth, _ = loose
    eng = Engine.of(st)
    eng.warm()
    p = questions.progress(st)
    assert p["people"] == len(st.identities(config.PEOPLE_MIN_CLEAR)) and p["conflicts"] == 0
    assert 0 <= p["settled_share"] <= 1 and p["left"]["same"] >= 1 and "same" in p["estimates"]
    assert eng.ready and eng.status["stage"] == "done"


def three_people(st, truth):
    """Tracklets of three different people, each the only tracklet of a sizeable identity."""
    out, seen = [], set()
    for r in st.identities(config.QUESTION_MIN_CLEAR):
        p = person_of(st, truth, r["id"])
        if p not in seen:
            seen.add(p)
            out.append(st.tracklets_of(r["id"])[0])
        if len(out) == 3:
            return out
    raise AssertionError("not enough people")


def test_wrong_person_takes_the_tracklet_out_and_both_hold(loose, monkeypatch):
    """Both answers are right because a tracklet sits in the wrong person (a machine link): taking it out lets both
    hold. P = {A, B} by a machine link, B wrongly; the cameras see B apart from Y; "A is Y" is held back by that."""
    st, truth, _ = loose
    A, B, Y = three_people(st, truth)
    da, db, dy = (list(st.dets_of(t)[:2]) for t in (A, B, Y))
    st.add_machine_edges("link", [(da[0], db[0], 0.5)])

    def apart(state, ta, tb):
        if (B in ta and Y in tb) or (B in tb and Y in ta):
            return {"kind": "seen_apart", "detail": {}}
        return None
    monkeypatch.setattr(State, "checks", [apart])
    held = st.say_same(da, dy, "ben")
    assert held.status == "conflict" and held.conflict["kind"] == "seen_apart"
    q = questions.next_question(st, USER)
    assert q["shape"] == "conflict" and q["choices"][:2] == ["switch", "wrong_person"]
    assert B in [x["tracklet"] for x in q["tracklets"]]               # a tracklet of a person involved
    with pytest.raises(BadAnswer):
        questions.answer(st, q["id"], {"choice": "wrong_person", "tracklet": 10 ** 6}, USER)
    out = questions.answer(st, q["id"], {"choice": "wrong_person", "tracklet": B}, USER)
    assert out["summary"]["code"] == "work.summary.moved"
    assert [n["code"] for n in out["notes"]][:2] == ["work.note.both_hold", "work.note.alone"]
    assert st.evidence(held.evidence_id)["status"] == "applied"
    assert st.identity_of(A) == st.identity_of(Y) != st.identity_of(B)
    st.verify()


def test_move_out_is_one_undoable_answer_and_names_human_links(loose):
    st, truth, _ = loose
    A, B, Y = three_people(st, truth)
    da, db, dy = (list(st.dets_of(t)[:2]) for t in (A, B, Y))
    st.add_machine_edges("link", [(da[0], db[0], 0.5)])
    before = st.identity_of(B)
    out = Engine.of(st).move_out(None, B, USER)
    assert out["summary"]["code"] == "work.summary.moved" and st.identity_of(B) != st.identity_of(A)
    assert [n["code"] for n in out["notes"]] == ["work.note.alone"]
    questions.undo(st, out["answer"], USER)
    assert st.identity_of(B) == st.identity_of(A) == before
    same = st.say_same(da, dy, "ben")
    st.say_same(dy, db, "ben")                                       # now people's answers hold B with A
    out = Engine.of(st).move_out(None, B, USER)
    assert out["summary"]["code"] == "work.summary.held_by_people" and out["held"]
    assert st.identity_of(B) == st.identity_of(A)
    st.verify()


def test_suspects_rank_a_switch_and_both_sides(loose, monkeypatch):
    from de2 import suspects
    st, truth, _ = loose
    tl, switch = next(iter(truth.switches.items()))
    d = np.asarray(st.dets_of(tl))
    k = int(np.flatnonzero(d == switch)[0])
    # appearance vectors: one direction before the switch, another after
    vec = np.zeros((st.n_det, 4), np.float32)
    vec[:, 0] = 1
    vec[d[k:], 0], vec[d[k:], 1] = 0, 1
    monkeypatch.setattr(suspects, "_vecs", lambda s: (np.arange(st.n_det), vec, None))
    other = st.tracklets_of(st.identities(1)[0]["id"])[0]
    ranked = suspects.switch_rank(st, [other, tl], sides=([int(d[0])], [int(d[-1])]))
    assert ranked[0]["tracklet"] == tl
    assert ranked[0]["at"] == k
    codes = [r["code"] for r in ranked[0]["reasons"]]
    assert "suspect.appearance" in codes and "suspect.both_sides" in codes

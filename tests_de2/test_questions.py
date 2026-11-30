"""Prompts (de2/questions.py) on the synthetic scene: each kind is offered when its condition holds and is answered
through the one edit path (de2.edits with a prompt id), stale prompts, the not sure / skip memory, undo, leverage order,
progress.

The scene has no calibration, so the proposers are replaced by truth-based fakes: ``links`` offers the identities of the
same person with p = 0.9 and a few others with p = 0.1; ``attach`` offers nothing unless a test says so."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from de2 import config, edits, questions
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
    monkeypatch.setattr(edits.FollowUps, "background", False)
    return st, scene.truth, []


def ident(st, det):
    return st.identity_of(st.tracklet_of_det(det))


def kinds(st, user=USER, kind=None):
    return [p for p in questions.prompt_options(st, user) if kind is None or p["kind"] == kind]


def compare_answer(st, truth, p):
    """The truth's answer to a compare prompt, as the Work page sends it (one batch, one answer)."""
    ref = p["targets"]
    pr = truth.person_of_det[ref["seen"][0]]
    reqs = []
    for c in ref["candidates"]:
        same = truth.person_of_det[c["seen"][0]] == pr
        reqs.append({"level": "identity", "action": "same_as" if same else "apart", "targets": [c["identity"]],
                     "seen": c["seen"], "other": {"identity": ref["identity"], "seen": ref["seen"]}})
    return {"requests": reqs, "prompt": p["id"], "accept": True}


# --------------------------------------------------------------------------- compare
def test_compare_prompt_answered_through_the_edit_path(loose):
    st, truth, _ = loose
    Engine.of(st).warm()
    p = kinds(st, kind="compare")[0]
    assert p["sentence"]["values"]["count"] == len(p["targets"]["candidates"])  # the N said = the cards shown
    out = edits.commit(st, compare_answer(st, truth, p), USER)
    assert out["answer"] and not out["asked"]                                  # an answer marks nothing answered
    assert questions.prompt_status(st, p["id"], USER)["settled"]               # every candidate decided: settled
    assert p["id"] not in {q["id"] for q in kinds(st)}
    ref = ident(st, p["targets"]["seen"][0])
    for c in p["targets"]["candidates"]:
        same = truth.person_of_det[c["seen"][0]] == truth.person_of_det[p["targets"]["seen"][0]]
        assert (ident(st, c["seen"][0]) == ref) == same
    edits.undo(st, out["answer"], USER)                                         # undone: the question is open again
    assert not questions.prompt_status(st, p["id"], USER)["settled"]
    st.verify()


def test_unsure_and_skip_are_remembered_per_user(loose):
    st, truth, _ = loose
    Engine.of(st).warm()
    p = kinds(st, kind="compare")[0]
    questions.prompt_unsure(st, p["id"], USER)
    assert p["id"] not in {q["id"] for q in kinds(st)}
    assert p["id"] in {q["id"] for q in kinds(st, "ben")}                        # another person is still asked
    q = kinds(st)[0]
    questions.prompt_skip(st, q["id"], USER)
    assert q["id"] not in {x["id"] for x in kinds(st)}


def test_a_stale_prompt_is_refused(loose):
    st, truth, _ = loose
    Engine.of(st).warm()
    p = kinds(st, kind="compare")[0]
    yes = [c for c in p["targets"]["candidates"]
           if truth.person_of_det[c["seen"][0]] == truth.person_of_det[p["targets"]["seen"][0]]]
    edits.commit(st, compare_answer(st, truth, p), USER)
    if yes:  # a candidate joined the reference: the prompt no longer describes the state
        with pytest.raises(Stale):
            questions.resolve_prompt(st, p["id"])
    with pytest.raises(BadAnswer):
        questions.resolve_prompt(st, "nonsense:1")


# --------------------------------------------------------------------------- person
@pytest.fixture
def lonely(tmp_path, monkeypatch):
    spans = [(0, 0, 99), (1, 0, 99), (2, 200, 260), (0, 300, 330), (1, 400, 405)]
    st, dets = make_tiny(tmp_path, spans, edges=[(0, 1, 0.9)])
    monkeypatch.setattr(questions, "_links", lambda st, i: [])
    monkeypatch.setattr(questions, "_attach", lambda st, tl: [])
    monkeypatch.setattr(Engine, "background", False)
    monkeypatch.setattr(edits.FollowUps, "background", False)
    return st, dets


def test_person_prompts_and_their_answers(lonely):
    st, dets = lonely
    Engine.of(st).warm()  # a prompt never waits for the proposers: they are warmed first
    shown = kinds(st, kind="person")
    assert [p["targets"]["tracklets"][0] for p in shown] == [2, 3]             # sizeable lone tracklets, largest first
    yes = shown[0]
    edits.commit(st, {"level": "detection", "action": "fine", "targets": yes["targets"]["seen"], "prompt": yes["id"]},
                 USER)
    no = kinds(st, kind="person")[0]
    assert no["targets"]["tracklets"] == [3]
    t = no["targets"]["tracklets"][0]
    edits.commit(st, {"level": "tracklet", "action": "not_person", "targets": [t],
                      "seen": {str(t): no["targets"]["seen"]}, "prompt": no["id"]}, USER)
    assert st.identity_of(3) is None and kinds(st, kind="person") == []
    assert kinds(st, "ben", kind="person") == []                               # answered: for everybody
    st.verify()


def test_person_needs_no_attach_candidate(lonely, monkeypatch):
    st, dets = lonely
    one = st.identity_of(0)
    monkeypatch.setattr(questions, "_attach", lambda s, tl: [
        {"identity": one, "score": 0.9, "n_compared": 10, "n_match": 9, "n_overlap": 0, "anchor": None}] if tl == 2 else [])
    Engine.of(st).warm()
    opts = kinds(st)
    assert [p["targets"]["tracklets"][0] for p in opts if p["kind"] == "person"] == [3]
    cmp_ = [p for p in opts if p["kind"] == "compare"]
    assert cmp_ and cmp_[0]["targets"]["identity"] == one
    assert [c["kind"] for c in cmp_[0]["targets"]["candidates"]] == ["tracklet"]


# --------------------------------------------------------------------------- leverage, progress
def test_leverage_orders_the_prompts(loose):
    st, truth, _ = loose
    Engine.of(st).warm()
    opts = kinds(st, None)
    assert len(opts) >= 2
    levs = [p["leverage"] for p in opts[1:]]
    assert levs == sorted(levs, reverse=True)


def test_progress_numbers(loose):
    st, truth, _ = loose
    eng = Engine.of(st)
    eng.warm()
    p = eng.progress()
    assert p["people"] == len(st.identities(config.PEOPLE_MIN_CLEAR)) and "conflicts" not in p
    assert 0 <= p["settled_share"] <= 1 and p["left"]["same"] >= 1 and "same" in p["estimates"]
    assert eng.ready and eng.status["stage"] == "done"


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

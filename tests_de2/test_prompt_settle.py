"""Rule 1 of the edit flows (docs/REDESIGN.md 12.7): a prompt ends when its question is SETTLED in the stored state,
never because an answer was committed while it was open. Per kind: an unrelated commit (carrying the prompt as its
context, as the Work page sends every commit) leaves it open; the answer that settles it ends it; its undo re-opens it;
an old 'answered' asked row does not hide a prompt whose question is still open. Also: a split session's mixed paints,
cuts and "someone else" are ONE answer with one undo and one context; the flagged-images banner is gone; the
two-cameras geometry warning has its own sentence; Undo's preview and the Recent answers list."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from de2 import config, edits, looks, questions, suspects
from de2.questions import Engine
from de2.state import MIXED, NOT_OBJECT
from synthetic import make_tiny, state_hash

USER = "ana"
SPANS = [(c, 0, 29) for c in range(6)] + [(6, 40, 69)]  # person X = tracklets 0..5; 6 = someone else
EDGES = [(k, k + 1, 0.9) for k in range(5)]


@pytest.fixture(autouse=True)
def _inline(monkeypatch):
    monkeypatch.setattr(edits.FollowUps, "background", False)
    monkeypatch.setattr(Engine, "background", False)
    monkeypatch.setattr(questions, "_links", lambda st, i: [])
    monkeypatch.setattr(questions, "_attach", lambda st, tl: [])


@pytest.fixture()
def tiny(tmp_path: Path):
    st, d = make_tiny(tmp_path, SPANS, edges=EDGES)
    return st, d


def vectors(monkeypatch, st, groups: dict):
    rng = np.random.default_rng(1)
    base = {}
    keep = list(range(st.n_det))
    vec = np.zeros((len(keep), 8), np.float32)
    for r, x in enumerate(keep):
        g = groups.get(int(st.tracklet_of[x]), "rest")
        if g not in base:
            base[g] = rng.normal(size=8)
        vec[r] = base[g] + 0.05 * rng.normal(size=8)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    held = (np.asarray(keep, np.int64), vec, None)
    monkeypatch.setattr(suspects, "_vecs", lambda s: held)
    suspects._vectors[st] = held
    looks._caches.pop(st, None)


def status(st, pid, people=None):
    return questions.prompt_status(st, pid, USER, people)


def offered(st, pid):
    return pid in {p["id"] for p in questions.prompt_options(st, USER)}


def unrelated(st, d, pid):
    """An edit made while the prompt is open that has nothing to do with its question: a verdict on one image of
    tracklet 6 (someone else, not in the prompt), carrying the prompt as context."""
    return edits.commit(st, {"level": "detection", "action": "unusable", "targets": [d[6][3]], "prompt": pid}, USER)


# --------------------------------------------------------------------------- purity (the owner's R1)
def test_purity_stays_through_an_unrelated_fix_ends_when_said_and_comes_back_on_undo(tiny, monkeypatch):
    st, d = tiny
    monkeypatch.setattr(questions, "_imported", lambda s: True)
    vectors(monkeypatch, st, {k: "a" for k in range(5)} | {5: "b"})
    Engine.of(st).warm()
    x = st.identity_of(0)
    [p] = [q for q in questions.prompt_options(st, USER) if q["kind"] == "purity"]
    pid = p["id"]
    out = unrelated(st, d, pid)
    assert out["answer"] and st.evidence(out["answer"])["payload"]["context"]["prompt"] == pid  # context only
    assert not status(st, pid)["settled"] and offered(st, pid)                 # R1: the prompt stays
    # an 'answered' row written by the old rule (an unrelated answer marked it answered): ignored
    st.asked_add("purity", {"key": "purity:" + pid.partition(":")[2], "prompt": pid}, "answered", USER, answer=out["answer"])
    Engine.of(st)._load_asked()
    assert offered(st, pid) and not status(st, pid)["settled"]
    # "They are all X": a statement that settles it
    said = edits.commit(st, {"level": "tracklet", "action": "all_this", "targets": [5], "seen": {"5": [d[5][0]]},
                             "identity": x, "rest": [d[0][0], d[1][0]], "prompt": pid, "accept": True}, USER)
    got = status(st, pid)
    assert got["settled"] and got["why"] == "prompt.settled.all_this" and not offered(st, pid)
    edits.undo(st, said["answer"], USER)                                       # undone: open again, nothing bookkept
    assert not status(st, pid)["settled"] and offered(st, pid)
    # moving the suspect out settles it too
    edits.commit(st, {"level": "tracklet", "action": "not_this", "targets": [5], "seen": {"5": [d[5][0]]},
                      "identity": x, "rest": [d[0][0], d[1][0]], "prompt": pid}, USER)
    assert status(st, pid)["settled"]
    st.verify()


# --------------------------------------------------------------------------- compare / suspicion / falloff
def test_compare_kinds_end_when_every_candidate_is_decided(tiny):
    st, d = tiny
    Engine.of(st).warm()
    x, y = st.identity_of(0), st.identity_of(6)
    [pid] = questions.raise_suspicion(st, "machine", [{"from": x, "identity": y}], "two_looks",
                                      values={"score": 0.5, "links": 1, "count": 1})
    assert offered(st, pid)
    unrelated(st, d, pid)
    got = status(st, pid)
    assert not got["settled"] and got["prompt"]["reason"] == "two_looks" and got["prompt"]["id"] == pid
    apart = edits.commit(st, {"level": "identity", "action": "apart", "targets": [y], "seen": [d[6][0]],
                              "other": {"identity": x, "seen": [d[0][0]]}, "prompt": pid}, USER)
    assert status(st, pid)["settled"] and status(st, pid)["why"] == "prompt.settled.decided" and not offered(st, pid)
    edits.undo(st, apart["answer"], USER)
    assert not status(st, pid)["settled"] and offered(st, pid)
    # joined: settled as well
    same = edits.commit(st, {"level": "identity", "action": "same_as", "targets": [y], "seen": [d[6][0]],
                             "other": {"identity": x, "seen": [d[0][0]]}, "prompt": pid, "accept": True}, USER)
    assert status(st, pid)["settled"]
    edits.undo(st, same["answer"], USER)
    # "not sure" of this pair sets it aside for this person only
    questions.prompt_unsure(st, pid, USER)
    assert status(st, pid)["settled"] and not questions.prompt_status(st, pid, "ben")["settled"]
    # withdrawn by the machine (the statement that raised it undone): settled for everybody
    [p2] = questions.raise_suspicion(st, "machine", [{"from": st.identity_of(6), "identity": st.identity_of(5)}], "two_looks",
                                     cause=12345, values={"score": 0.5, "links": 1, "count": 1})
    assert not questions.prompt_status(st, p2, "ben")["settled"]
    questions.withdraw_suspicions(st, 12345)
    got = questions.prompt_status(st, p2, "ben")
    assert got["settled"] and got["why"] == "prompt.settled.withdrawn"
    st.verify()


def test_a_falloff_prompt_is_withdrawn_with_its_answer(tmp_path, monkeypatch):
    # a hub tracklet holding two others: moving it out makes them fall off (raised as a prompt with this cause)
    st, d = make_tiny(tmp_path, [(0, 0, 29), (1, 0, 29), (2, 0, 29), (3, 40, 69)], edges=[(0, 1, 0.9), (0, 2, 0.9)])
    Engine.of(st).warm()
    x = st.identity_of(0)
    out = edits.commit(st, {"level": "tracklet", "action": "not_this", "targets": [0], "seen": {"0": [d[0][0]]},
                            "identity": x, "rest": [d[1][0], d[2][0]]}, USER)
    assert out["raised"]
    pid = out["raised"][0]
    assert not status(st, pid)["settled"] and offered(st, pid)
    unrelated2 = edits.commit(st, {"level": "detection", "action": "unusable", "targets": [d[3][2]], "prompt": pid}, USER)
    assert unrelated2["answer"] and not status(st, pid)["settled"]
    edits.undo(st, unrelated2["answer"], USER)
    edits.undo(st, out["answer"], USER)
    got = status(st, pid)
    assert got["settled"] and got["why"] in ("prompt.settled.withdrawn", "prompt.settled.gone")
    st.verify()


# --------------------------------------------------------------------------- change
def test_change_prompt_stays_through_a_painted_stretch_and_ends_with_one_person(tiny, monkeypatch):
    st, d = tiny
    monkeypatch.setattr(config, "PROMPT_CHANGE_MIN_DETS", 10)
    monkeypatch.setattr(config, "PROMPT_CHANGE_SCAN", 1000)
    monkeypatch.setattr(suspects, "switch_rank", lambda s, ts, sides=(): [
        {"tracklet": int(t), "score": 0.9 if int(t) == 0 else 0.0, "at": 15 if int(t) == 0 else None,
         "reasons": [{"code": "suspect.jump", "values": {"t": 15}}] if int(t) == 0 else []} for t in ts])
    Engine.of(st).warm()
    [p] = [q for q in questions.prompt_options(st, USER) if q["kind"] == "change"]
    pid = p["id"]
    unrelated(st, d, pid)
    assert not status(st, pid)["settled"]
    # a stretch of the tracklet painted (a range verdict: nothing cut) does not answer "does it change person?"
    rng = edits.commit(st, {"level": "detection", "action": "mixed", "targets": [d[0][3]], "range": {"tracklet": 0, "lo": 3, "hi": 6},
                            "prompt": pid}, USER)
    got = status(st, pid)
    assert not got["settled"] and got["prompt"]["focus"]["reasons"]                 # the reason it was raised with
    one = edits.commit(st, {"level": "tracklet", "action": "one_person", "targets": [0], "seen": {"0": [d[0][0], d[0][29]]},
                            "prompt": pid}, USER)
    assert status(st, pid)["settled"] and status(st, pid)["why"] == "prompt.settled.one_person" and not offered(st, pid)
    edits.undo(st, one["answer"], USER)
    assert not status(st, pid)["settled"]
    cut = edits.commit(st, {"level": "tracklet", "action": "split", "targets": [0], "at": [d[0][15]], "seen": {"0": [d[0][0], d[0][15]]},
                            "prompt": pid}, USER)
    assert status(st, pid)["settled"]
    edits.undo(st, cut["answer"], USER)
    edits.undo(st, rng["answer"], USER)
    assert not status(st, pid)["settled"]
    st.verify()


# --------------------------------------------------------------------------- person
def test_person_prompt_ends_with_yes_a_person_not_with_one_badge(tmp_path):
    st, d = make_tiny(tmp_path, [(0, 0, 99), (1, 0, 99), (2, 200, 260), (0, 300, 330), (1, 400, 405)], edges=[(0, 1, 0.9)])
    Engine.of(st).warm()
    [p] = [q for q in questions.prompt_options(st, USER) if q["kind"] == "person"][:1]
    pid = p["id"]
    seen = list(p["targets"]["seen"])
    one = edits.commit(st, {"level": "detection", "action": "fine", "targets": seen[:1], "prompt": pid}, USER)
    assert not status(st, pid)["settled"] and offered(st, pid)                  # one image is not the tracklet
    yes = edits.commit(st, {"level": "detection", "action": "fine", "targets": seen, "prompt": pid}, USER)
    assert status(st, pid)["settled"] and status(st, pid)["why"] == "prompt.settled.person" and not offered(st, pid)
    assert not offered(st, pid) and pid not in {q["id"] for q in questions.prompt_options(st, "ben")}  # for everybody
    edits.undo(st, yes["answer"], USER)
    assert not status(st, pid)["settled"] and offered(st, pid)
    edits.undo(st, one["answer"], USER)
    st.verify()


# --------------------------------------------------------------------------- the split session: one answer
def test_a_split_session_is_one_answer_one_undo_one_context(tiny):
    """What session.js sends on its one confirm: a painted split (A this person | B someone else, the mark of
    "someone else") and two range verdicts (two people in one pose inside A, not a person inside B): one answer, every
    statement with the same prompt context, one undo back to exactly the state before."""
    st, d = tiny
    x = st.identity_of(0)
    h0 = state_hash(st)
    t0 = d[0]
    body = {"requests": [
        {"level": "tracklet", "action": "split", "targets": [0], "seen": {"0": [t0[0], t0[5], t0[20], t0[25]]}, "at": [t0[20]],
         "identity": x, "rest": [d[1][0], d[2][0]],
         "parts": [{"paint": "A", "seen": [t0[0], t0[5]]}, {"paint": "B", "seen": [t0[20], t0[25]]}],
         "paints": {"A": {"kind": "stays"}, "B": {"kind": "unknown"}}},
        {"level": "detection", "action": "mixed", "targets": [t0[8]], "range": {"tracklet": 0, "lo": 8, "hi": 11}},
        {"level": "detection", "action": "not_object", "targets": [t0[22]], "range": {"tracklet": 0, "lo": 22, "hi": 24}},
    ], "prompt": "change:%d,%d,%d" % (t0[0], t0[-1], t0[20]), "accept": True}
    out = edits.commit(st, body, USER)
    rows = [st.evidence(s) for s in out["statements"]]
    assert len({r["answer"] for r in rows}) == 1 and len(rows) >= 3
    assert {(r["payload"].get("context") or {}).get("prompt") for r in rows} == {body["prompt"]}
    assert all(st.flags[x_] & MIXED for x_ in t0[8:12]) and all(st.flags[x_] & NOT_OBJECT for x_ in t0[22:25])
    assert st.tracklet_of[t0[22]] != st.tracklet_of[t0[0]]                     # the flagged image stays in its part
    assert st.tracklet_of[t0[8]] == st.tracklet_of[t0[0]]
    edits.undo(st, out["answer"], USER)
    assert state_hash(st) == h0
    st.verify()


def test_no_flagged_banner_and_the_two_camera_geometry_sentence(tiny):
    st, d = tiny
    assert not hasattr(edits, "_flagged_inside")
    pv = edits.preview(st, {"level": "identity", "action": "same_as", "targets": [st.identity_of(6)], "seen": [d[6][0]],
                            "other": {"identity": st.identity_of(0), "seen": [d[0][0]]}, "flagged": [d[6][1]]}, USER)
    assert "flagged" not in pv and not any("flagged" in n["code"] for n in pv["notes"])
    item = {"kind": "geometry", "check": "inconsistent", "gives_way": False,
            "detail": {"samples": 12, "t": 7, "example": {"a": [d[0][7]], "b": [d[1][7]]}}}
    got = edits._against(st, item, USER, {})
    v = got["sentence"]["values"]
    assert got["sentence"]["code"] == "edit.geometry.inconsistent" and got["camera"] is None
    assert v["camera_a"] != v["camera_b"] and v["samples"] == 12 and v["time"] != "-"
    assert [x["det"] for x in got["dets"]] == [d[0][7], d[1][7]]


def test_undo_preview_says_what_undo_would_do_or_why_not_and_recent_lists_answers(tiny):
    st, d = tiny
    x = st.identity_of(0)
    a = edits.commit(st, {"level": "tracklet", "action": "not_this", "targets": [5], "seen": {"5": [d[5][0]]},
                          "identity": x, "rest": [d[0][0]]}, USER)
    h1 = state_hash(st)
    pv = edits.undo_preview(st, a["answer"], USER)
    assert pv["possible"] and pv["sentence"]["code"] == "edit.undo_would" and pv["sentence"]["values"]["dets"] == 30
    assert state_hash(st) == h1                                                # the preview changed nothing
    # an answer given in reply to it (cause = it) blocks its undo: said, not hidden
    y = st.identity_of(5)
    b = edits.commit(st, {"level": "tracklet", "action": "belongs", "targets": [5], "seen": {"5": [d[5][1]]},
                          "identity": y, "rest": [], "other": {"identity": st.identity_of(6), "seen": [d[6][0]]},
                          "cause": a["answer"], "accept": True}, USER)
    blocked = edits.undo_preview(st, a["answer"], USER)
    assert not blocked["possible"] and blocked["why"]["code"] == "tools.undo_why.answered_after"
    assert not edits.undo_preview(st, a["answer"], "ben")["possible"]          # another person's answer
    rec = edits.recent(st, USER)["answers"]
    assert [r["answer"] for r in rec][:2] == [b["answer"], a["answer"]] and all(r["in_force"] for r in rec[:2])
    edits.undo(st, b["answer"], USER)
    assert not edits.recent(st, USER)["answers"][0]["in_force"]
    st.verify()

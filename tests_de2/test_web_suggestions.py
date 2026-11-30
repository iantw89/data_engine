"""The suggested selections (docs/REDESIGN.md 13) over HTTP: B look-alikes (strict rule, the caps, the half guard, no
vectors), C neighbours (the run around a flagged image, pre-selected only up to NEIGH_PRESELECT_MAX) and the range
verdict as ONE statement with one undo that does not cut the tracklet, A purity hints ("They are all <name>" recorded
as a statement; Work's prompts and the People / Person markers from one source), and what a labeler may fetch."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from de2 import config, edits, looks, questions, suspects
from de2.questions import Engine
from de2.state import MIXED
from de2.web.auth import Book
from synthetic import make_tiny, state_hash
from test_web_pages_tools import PASSWORD, call, client, no_internals, read

# person X = tracklets 0..5 (six cameras, t 0..29, machine links); 6 = someone else
SPANS = [(c, 0, 29) for c in range(6)] + [(6, 40, 69)]
EDGES = [(k, k + 1, 0.9) for k in range(5)]


@pytest.fixture(autouse=True)
def _inline(monkeypatch):
    monkeypatch.setattr(edits.FollowUps, "background", False)
    monkeypatch.setattr(Engine, "background", False)
    monkeypatch.setattr(config, "PEOPLE_MIN_CLEAR", 40)


@pytest.fixture()
def rec(tmp_path: Path):
    data = tmp_path / "data"
    data.mkdir()
    with Book(data) as book:
        book.add_user("boss", PASSWORD, "admin")
        book.add_user("ana", PASSWORD, "labeler", language="es")
        book.assign("tiny", "ana", by="boss")
    st, d = make_tiny(data, SPANS, edges=EDGES, name="tiny")
    return data, st, d


def vectors(monkeypatch, st, groups: dict, without=()):
    """One direction per group of tracklets (plus noise); the tracklets in `without` have no vector."""
    rng = np.random.default_rng(1)
    base = {}
    keep = [d for d in range(st.n_det) if int(st.tracklet_of[d]) not in set(without)]
    vec = np.zeros((len(keep), 8), np.float32)
    for r, d in enumerate(keep):
        g = groups.get(int(st.tracklet_of[d]), "rest")
        if g not in base:
            base[g] = rng.normal(size=8)
        vec[r] = base[g] + 0.05 * rng.normal(size=8)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    held = (np.asarray(keep, np.int64), vec, None)
    monkeypatch.setattr(suspects, "_vecs", lambda s: held)
    suspects._vectors[st] = held
    looks._caches.pop(st, None)


# --------------------------------------------------------------------------- B: look-alikes
def test_lookalikes_strict_rule_caps_and_no_vectors(rec, monkeypatch):
    data, st, d = rec
    c = client(data)
    vectors(monkeypatch, st, {0: "a", 1: "a", 2: "a", 3: "b", 4: "b", 5: "b"})
    got = read(c, "edit/lookalikes?tracklet=0")
    assert [r["tracklet"] for r in got["pre"]] == [1, 2] or [r["tracklet"] for r in got["pre"]] == [2, 1]
    assert not got["more"] and got["strict_total"] == 2 and got["strict_dets"] == 60 and not got["no_vectors"]
    assert {r["tracklet"] for r in got["listed"]}.isdisjoint({3, 4, 5})   # the other look is not even listed
    # over the cap: only the most similar are pre-ticked; the rest are listed unticked, counted
    monkeypatch.setattr(config, "LOOKALIKE_PRE_MAX", 1)
    looks._caches.pop(st, None)
    got = read(c, "edit/lookalikes?tracklet=0")
    assert len(got["pre"]) == 1 and len(got["more"]) == 1 and got["strict_total"] == 2
    assert got["caps"]["tracklets"] == 1
    monkeypatch.setattr(config, "LOOKALIKE_PRE_MAX", 30)
    # one look-alike too big for the detection cap is skipped, the next most similar is still ticked
    brief = looks._row_brief
    monkeypatch.setattr(looks, "_row_brief", lambda s, t: {**brief(s, t), "n": 1000} if int(t) == 1 else brief(s, t))
    monkeypatch.setattr(config, "LOOKALIKE_PRE_MAX_DETS", 500)
    looks._caches.pop(st, None)
    got = read(c, "edit/lookalikes?tracklet=0")
    assert [r["tracklet"] for r in got["pre"]] == [2] and [r["tracklet"] for r in got["more"]] == [1]
    monkeypatch.setattr(looks, "_row_brief", brief)
    monkeypatch.setattr(config, "LOOKALIKE_PRE_MAX_DETS", 5000)
    # the half guard: what would take more than half of the person's vectors is not pre-ticked
    vectors(monkeypatch, st, {0: "a", 1: "a", 2: "a", 3: "a", 4: "b", 5: "b"})
    got = read(c, "edit/lookalikes?tracklet=0")
    assert len(got["pre"]) == 2 and len(got["more"]) == 1 and got["half"]
    # a tracklet without vectors: nothing offered, said plainly
    vectors(monkeypatch, st, {0: "a", 1: "a"}, without=(0,))
    got = read(c, "edit/lookalikes?tracklet=0")
    assert got["no_vectors"] and not got["pre"] and not got["more"] and not got["listed"]
    no_internals(read(client(data, "ana"), "edit/lookalikes?tracklet=0"))


# --------------------------------------------------------------------------- C: neighbours + range verdict
class FakeStore:
    """Boxes and joints for the tiny scene: tracklet 0's images 10..19 are small and overlap tracklet 6's box."""

    def __init__(self, st, d):
        self.st, self.d = st, d
        n = st.n_det
        self.bx = np.tile(np.array([0, 0, 100, 200, 0.9]), (n, 1)).astype(np.float64)
        self.kp = np.zeros((n, 17, 3))
        self.kp[:, :, 2] = 0.9
        for i in d[0][10:20]:
            self.bx[i] = [10, 10, 60, 110, 0.9]
            self.kp[i, :, 2] = 0.0

    def observations(self, dets):
        dets = np.asarray(dets, np.int64)
        return self.bx[dets], self.kp[dets]

    def frame_dets(self, cam, frame):
        cols = self.st.det
        return np.flatnonzero((cols["cam"] == cam) & (cols["frame"] == frame))

    def boxes(self, dets):
        return self.bx[np.asarray(dets, np.int64)]


def test_neighbours_and_the_range_verdict_is_one_statement_with_one_undo(rec, monkeypatch):
    from de2 import detstore
    data, st, d = rec
    c = client(data)
    fake = FakeStore(st, d)
    monkeypatch.setattr(detstore.DetStore, "of", classmethod(lambda cls, ws, state=None: fake))
    nb = read(c, f"edit/neighbours?det={d[0][14]}&verdict=unusable")
    assert (nb["lo"], nb["hi"], nb["n"]) == (10, 19, 10) and nb["preselect"] and not nb["whole"]
    assert [m["kind"] for m in nb["marks"]] == ["start", "after"] and nb["reason"]["code"] == "look.neighbours.unusable"
    one = read(c, f"edit/neighbours?det={d[0][3]}&verdict=unusable")   # nobody looks the same: n == 1, no stretch
    assert one["n"] == 1 and not one["preselect"] and not one["marks"]
    monkeypatch.setattr(config, "NEIGH_PRESELECT_MAX", 5)               # a longer stretch is offered, never pre-selected
    assert not read(c, f"edit/neighbours?det={d[0][14]}&verdict=unusable")["preselect"]
    # the stretch as ONE statement: every image gets the verdict, the tracklet stays one, one undo
    h0, before, tl0 = state_hash(st), st.log(limit=1)[0]["id"], st.tracklet_of.copy()
    body = {"level": "detection", "action": "mixed", "targets": [d[0][10]], "range": {"tracklet": 0, "lo": 10, "hi": 19}}
    pv = call(c, "edit/preview", body)
    assert (pv.get("preview") or pv)["sentence"]["code"].startswith("edit.effect."), pv
    out = call(c, "edit/commit", body)
    rows = [r for r in st.log(limit=50) if r["id"] > before]
    assert len(rows) == 1 and rows[0]["kind"] == "verdict"
    assert all(st.flags[x] & MIXED for x in d[0][10:20]) and not any(st.flags[x] & MIXED for x in d[0][:10] + d[0][20:])
    assert np.array_equal(st.tracklet_of, tl0)                          # painted, not cut
    call(c, "edit/undo", {"answer": out["answer"]})
    assert state_hash(st) == h0
    # the page saw another tracklet: stale, nothing changes
    bad = {**body, "targets": [d[0][11]]}
    call(c, "edit/commit", bad, status=409)
    assert state_hash(st) == h0
    st.verify()


# --------------------------------------------------------------------------- A: purity hints
def test_purity_prompt_they_are_all_and_markers_from_one_source(rec, monkeypatch):
    data, st, d = rec
    monkeypatch.setattr(questions, "_imported", lambda s: True)
    vectors(monkeypatch, st, {k: "a" for k in range(5)} | {5: "b"})
    Engine.of(st).warm()
    c = client(data)
    x = st.identity_of(0)
    pur = read(c, f"edit/purity?identity={x}")
    assert pur["suspects"] == [5] and "score" not in read(client(data, "ana"), f"edit/purity?identity={x}")
    opened = read(c, f"prompt/open?identity={x}")
    ids = [p["id"] for p in opened["prompts"] if p["kind"] == "purity"]
    assert len(ids) == 1
    assert opened["prompts"][0]["sentence"]["values"]["identity_name"]
    assert read(c, "prompt/open")["by_identity"][str(x)] == len(opened["prompts"])
    work = {p["id"] for p in questions.prompt_options(st, "boss")}
    assert set(p["id"] for p in opened["prompts"]) <= work            # the same prompts Work serves
    shown = read(c, f"prompt/show?id={ids[0]}")["prompt"]
    assert shown["kind"] == "purity" and shown["targets"]["tracklets"] == [5]
    # "They are all X": recorded as ONE statement (a belong inside the person), nothing moves; the hint is answered
    h0, before = state_hash(st), st.log(limit=1)[0]["id"]
    out = call(c, "edit/commit", {"level": "tracklet", "action": "all_this", "targets": [5], "seen": {"5": [d[5][0]]},
                                  "identity": x, "rest": [d[0][0], d[1][0]], "prompt": ids[0], "accept": True})
    rows = [r for r in st.log(limit=50) if r["id"] > before]
    assert [r["kind"] for r in rows] == ["member"] and rows[0]["payload"]["relation"] == "same"
    assert st.identity_of(5) == x and out["result"]["code"].startswith("edit.result.all_this")
    assert ids[0] not in {p["id"] for p in read(c, f"prompt/open?identity={x}")["prompts"]}
    assert str(x) not in read(c, "prompt/open")["by_identity"] or \
        read(c, "prompt/open")["by_identity"][str(x)] == len(read(c, f"prompt/open?identity={x}")["prompts"])
    call(c, "edit/undo", {"answer": out["answer"]})
    assert state_hash(st) == h0
    # the other answer: "Not this person" on the suspect, through the same prompt
    out = call(c, "edit/commit", {"level": "tracklet", "action": "not_this", "targets": [5], "seen": {"5": [d[5][0]]},
                                  "identity": x, "rest": [d[0][0], d[1][0]], "prompt": ids[0]})
    assert st.identity_of(5) != x
    assert ids[0] not in {p["id"] for p in read(c, f"prompt/open?identity={x}")["prompts"]}
    st.verify()


def test_a_machine_suspicion_is_one_open_prompt_with_its_reason_in_work_people_and_person(rec):
    data, st, d = rec
    Engine.of(st).warm()
    c = client(data)
    x, y = st.identity_of(0), st.identity_of(6)
    pid = questions.raise_suspicion(st, "machine", [{"from": x, "identity": y}], "two_looks",
                                     values={"score": 0.5, "links": 1, "count": 1})
    assert len(pid) == 1
    whole = read(c, "prompt/open")
    assert whole["suspicions"] == {str(x): 1, str(y): 1}
    assert whole["by_identity"][str(x)] >= 1 and whole["by_identity"][str(y)] >= 1
    mine = [p for p in read(c, f"prompt/open?identity={y}")["prompts"] if p["id"] == pid[0]]
    assert len(mine) == 1 and mine[0]["reason"] == "two_looks" and mine[0]["at_stake"] > 0
    assert mine[0]["sentence"]["code"] == "prompt.suspect.two_looks"
    assert pid[0] in {p["id"] for p in questions.prompt_options(st, "boss")}   # the same prompt Work serves
    shown = read(c, f"prompt/show?id={pid[0]}")["prompt"]
    assert shown.get("reason") == "two_looks"


def test_a_person_breaking_into_many_large_parts_is_one_note():
    big = config.EDIT_FALLOFF_LARGE_DETS
    parts = [{"from": 5, "tracklets": [k], "dets": big + k, "large": True} for k in range(5)]
    parts += [{"from": 5, "tracklets": [9], "dets": 3, "large": False},
              {"from": 7, "tracklets": [8], "dets": big, "large": True}]
    notes = edits._falloff_notes(parts, done=False)
    codes = [n["code"] for n in notes]
    assert codes.count("edit.note.falloff_would_many") == 1 and codes.count("edit.note.falloff_would_split") == 1
    many = next(n for n in notes if n["code"].endswith("_many"))["values"]
    assert many["parts"] == 6 and many["dets"] == sum(big + k for k in range(5)) and many["biggest"] == big + 4
    assert {"code": "edit.note.falloff_would", "values": {"identity": 5, "count": 1, "dets": 3}} in notes


def test_people_can_be_listed_by_ids_in_order(rec):
    data, st, d = rec
    c = client(data)
    x = st.identity_of(0)
    got = read(c, f"people?ids={x}")
    assert [p["id"] for p in got["people"]] == [x] and got["total"] == 1
    assert read(c, "people?ids=999999")["people"] == []

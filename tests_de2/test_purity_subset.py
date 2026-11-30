""""They are all <name>" with only SOME suspects selected (owner's decision 2026-11-30): the answer covers ONLY the
selected suspects; the others stay open. The statement records exactly what the person vouched for: side a = the
selected suspects, side b = the rest of the person WITHOUT the suspects left unselected (`left_open`: their images
are left out of b even when the page sends them as rest, so no human `same` link reaches them); the prompt stays open
with them as its subject; vouching the last one settles it; undo re-opens it."""
from __future__ import annotations

from pathlib import Path

import pytest

from de2 import edits, questions
from de2.questions import Engine
from de2.state import EditError
from synthetic import make_tiny
from test_prompt_settle import EDGES, SPANS, USER, _inline, vectors  # noqa: F401  (autouse fixture)


@pytest.fixture()
def tiny(tmp_path: Path):
    return make_tiny(tmp_path, SPANS, edges=EDGES)


def status(st, pid, people=None):
    return questions.prompt_status(st, pid, USER, people)


def human_same(st, tracklet):
    return [e for e in st.edges_of_tracklet(tracklet, active=True, kind="same") if e["source"] == "human"]


def test_a_subset_is_vouched_the_rest_stays_open_and_undo_restores(tiny, monkeypatch):
    st, d = tiny
    monkeypatch.setattr(questions, "_imported", lambda s: True)
    vectors(monkeypatch, st, {0: "a", 1: "a", 2: "a", 3: "a", 4: "b", 5: "b"})
    Engine.of(st).warm()
    x = st.identity_of(0)
    [p] = [q for q in questions.prompt_options(st, USER) if q["kind"] == "purity"]
    pid = p["id"]
    assert sorted(p["subject"]["tracklets"]) == [4, 5]
    # the page selected 4 only; 5's images are on the screen too (an older page sent them as "rest")
    body = {"level": "tracklet", "action": "all_this", "targets": [4], "seen": {"4": [d[4][0], d[4][3]]}, "identity": x,
            "rest": [d[0][0], d[1][0], d[5][0]], "left_open": [5], "prompt": pid, "accept": True}
    pv = edits.preview(st, {**body, "accept": False}, USER)
    assert pv["sentence"]["code"] == "edit.effect.all_this_some" and pv["sentence"]["values"]["open"] == 1
    said = edits.commit(st, body, USER)
    assert said["result"]["code"] == "edit.result.all_this_some"
    rows = [r for r in st.log(limit=50) if r.get("answer") == said["answer"] and r["kind"] == "member"]
    assert len(rows) == 1
    pay = rows[0]["payload"]
    assert pay["relation"] == "same" and pay["a"]["tracklets"] == [4] and sorted(pay["b"]["tracklets"]) == [0, 1]
    assert d[5][0] not in pay["b"]["seen"]                     # what the person did NOT vouch for is not recorded
    assert human_same(st, 4) and not human_same(st, 5)
    q = status(st, pid, [x])
    assert not q["settled"] and q["prompt"]["subject"]["tracklets"] == [5]       # still open, about the other one
    assert q["prompt"]["remains"]["values"]["count"] == 1
    # the last one vouched: settled
    last = edits.commit(st, {**body, "targets": [5], "seen": {"5": [d[5][0]]}, "rest": [d[0][0]], "left_open": []}, USER)
    assert last["result"]["code"] == "edit.result.all_this"
    got = status(st, pid, [x])
    assert got["settled"] and got["why"] == "prompt.settled.all_this"
    # undo restores, one answer at a time
    edits.undo(st, last["answer"], USER)
    assert status(st, pid, [x])["prompt"]["subject"]["tracklets"] == [5]
    edits.undo(st, said["answer"], USER)
    assert sorted(status(st, pid, [x])["prompt"]["subject"]["tracklets"]) == [4, 5] and not human_same(st, 4)
    st.verify()


def test_every_suspect_selected_covers_all_and_a_contradiction_is_refused(tiny, monkeypatch):
    st, d = tiny
    monkeypatch.setattr(questions, "_imported", lambda s: True)
    vectors(monkeypatch, st, {0: "a", 1: "a", 2: "a", 3: "a", 4: "b", 5: "b"})
    Engine.of(st).warm()
    x = st.identity_of(0)
    [p] = [q for q in questions.prompt_options(st, USER) if q["kind"] == "purity"]
    base = {"level": "tracklet", "action": "all_this", "seen": {"4": [d[4][0]], "5": [d[5][0]]}, "identity": x,
            "rest": [d[0][0]], "prompt": p["id"], "accept": True}
    with pytest.raises(EditError) as e:
        edits.preview(st, {**base, "targets": [4, 5], "left_open": [5]}, USER)
    assert e.value.code == "edit.bad_request"
    with pytest.raises(EditError) as e:  # only unselected suspects' images as rest: nothing of the person is left
        edits.preview(st, {**base, "targets": [4], "seen": {"4": [d[4][0]]}, "rest": [d[5][0]], "left_open": [5]}, USER)
    assert e.value.code == "edit.nothing_left"
    said = edits.commit(st, {**base, "targets": [4, 5]}, USER)
    assert said["result"]["code"] == "edit.result.all_this"
    assert status(st, p["id"], [x])["settled"]
    st.verify()

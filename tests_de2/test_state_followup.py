"""de2.state: asked rows per answer, an answer's machine follow-up goes with its undo (and comes back with the redo),
answers given in reply block the undo of what they answer, the small public reads."""
import numpy as np
import pytest

from de2.state import EditError, State
from synthetic import fingerprint, make_tiny, state_hash


def side(d, t, k=0, identity=None):
    return {"tracklets": [t], "identity": identity, "seen": [d[t][k]]}


def scene(tmp_path):
    # 0 -0.9- 1 -0.1- 2 -0.9- 3 ; 4 alone, overlapping 2 and 3 in time on another camera
    return make_tiny(tmp_path, [(0, 0, 9), (1, 0, 9), (2, 10, 19), (3, 10, 19), (4, 30, 39)],
                     edges=[(0, 1, 0.9), (1, 2, 0.1), (2, 3, 0.9)])


def test_asked_rows_per_answer(tmp_path):
    st, d = scene(tmp_path)
    a1 = st.asked_add("prompt.compare", [3, 1], "answered", "ana", answer=7)
    a2 = st.asked_add("prompt.compare", [1, 3], "unsure", "ana")
    old = st.asked_set("prompt.compare", [1, 3], "skipped", "ana")  # the old upsert never touches appended rows
    assert len({a1, a2, old}) == 3
    st.asked_set("prompt.compare", [1, 3], "answered", "ana")
    said = st.asked_said([3, 1], by="ana")
    assert [r["id"] for r in said] == [old, a2, a1]
    assert said[1]["answer"] is None and said[2]["answer"] == 7 and "answer" not in said[0]
    assert said[2]["state"] == "answered" and said[1]["state"] == "unsure"
    assert st.asked_said([1, 3], by="ben") == [] and len(st.asked_said([1, 3], shape="prompt.compare")) == 3


def _cut_and_attach(st, d):
    a = st.commit([{"action": "cut", "tracklet": 1, "at": [d[1][5]]}], "u")
    [g] = a.detached
    o = st.add_machine_edges("attach", [(st.dets_of(g["tracklets"][0])[0], d[4][0], 0.8)], follows=a.answer)
    assert o.status == "applied"
    return a, g, o


def test_undo_takes_the_follow_up_and_redo_brings_it_back(tmp_path):
    st, d = scene(tmp_path)
    h0 = state_hash(st)
    a, g, o = _cut_and_attach(st, d)
    assert [r["id"] for r in st.followups(a.answer)] == [o.evidence_id]
    assert st.identity_of(g["tracklets"][0]) == st.identity_of(4)
    h1 = state_hash(st)
    u = st.undo(a.answer, "u")
    assert state_hash(st) == h0 and u.outcomes[0].changes["followups"] == [o.evidence_id]
    assert st.evidence(o.evidence_id)["status"] == "retracted" and st.followups(a.answer) == []
    st.verify()
    r = st.undo(u.answer, "u")  # redo: the cut and its follow-up again
    assert state_hash(st) == h1 and len(st.followups(r.answer)) == 1
    st.verify()
    st.undo(r.answer, "u")
    assert state_hash(st) == h0
    st.verify()


def test_follows_from_context_cause_and_unknown_answer(tmp_path):
    st, d = scene(tmp_path)
    a = st.commit([{"action": "belong", "a": side(d, 4), "b": side(d, 0)}], "u")
    o = st.add_machine_edges("attach", [(d[2][0], d[4][3], 0.7)], context={"cause": a.statements[0]})
    assert st.evidence(o.evidence_id)["follows"] == a.answer
    with pytest.raises(EditError):
        st.add_machine_edges("attach", [(d[2][0], d[4][3], 0.7)], follows=10 ** 6)


def test_a_reply_blocks_the_undo_of_what_it_answers(tmp_path):
    st, d = scene(tmp_path)
    a, g, o = _cut_and_attach(st, d)
    # the person changes the suggestion: the group is someone else (identity of 3), in reply to a
    b = st.commit([{"action": "belong", "a": side(d, g["tracklets"][0]), "b": side(d, 3)}], "u", accept=True,
                  context={"cause": a.answer})
    h = state_hash(st)
    with pytest.raises(EditError) as e:
        st.undo(a.answer, "u")
    assert e.value.values == {"why": "answered_after", "evidence": [b.answer]}
    assert state_hash(st) == h
    st.undo(b.answer, "u")
    st.undo(a.answer, "u")  # now it goes, with its follow-up
    assert st.evidence(o.evidence_id)["status"] == "retracted" and len(st.dets_of(1)) == 10
    st.verify()


@pytest.mark.parametrize("where", ["_recompute", "_rejoin", "_stage_arrays"])
def test_undo_with_follow_up_is_atomic(tmp_path, monkeypatch, where):
    st, d = scene(tmp_path)
    a, g, o = _cut_and_attach(st, d)
    before = fingerprint(st)
    real = getattr(State, where)
    calls = {"n": 0}

    def fake(*args, **kw):
        calls["n"] += 1
        if calls["n"] == 2 if where == "_recompute" else True:
            raise RuntimeError("injected")
        return real(*args, **kw)

    with monkeypatch.context() as m:
        m.setattr(State, where, fake)
        with pytest.raises(RuntimeError):
            st.undo(a.answer, "u")
    assert fingerprint(st) == before
    st.verify()
    st.undo(a.answer, "u")
    st.verify()


def test_public_reads(tmp_path):
    st, d = scene(tmp_path)
    v = st.version()
    nxt = st.next_tracklet_id()
    a = st.commit([{"action": "cut", "tracklet": 0, "at": [d[0][3], d[0][6]]},
                   {"action": "one_object", "tracklet": 4, "seen": [d[4][1], d[4][8]]},
                   {"action": "verdict", "dets": d[3][:2], "verdict": "unusable"}], "u")
    assert st.version() > v
    assert [st.tracklet_of_det(d[0][4]), st.tracklet_of_det(d[0][8])] == [nxt, nxt + 1]
    assert st.one_object_marks() == {a.statements[1]: [d[4][1], d[4][8]]}
    vf = st.verdicts_in_force()[a.statements[2]]
    assert vf["bit"] == 16 and vf["latest_wins"] and np.array_equal(vf["dets"], d[3][:2])
    es = st.edges_of_tracklet(1)
    assert {e["other"] for e in es} == {nxt + 1, 2} and all(e["active"] for e in es)  # 0's last part has the link
    assert st.edge(es[0]["id"]) == {k: v for k, v in es[0].items() if k != "other"} and st.edge(10 ** 6) is None
    assert st.edges_of_tracklet(0, kind="different") and not st.edges_of_tracklet(4)
    assert st.has_tracklet(nxt) and not st.has_tracklet(10 ** 6) and st.has_identity(st.identity_of(0))
    assert not st.has_identity(None)
    rows = st.statements()
    assert [r["id"] for r in rows] == sorted(a.statements, reverse=True)
    assert [r["kind"] for r in st.statements(sources=None, statuses=None, limit=1)] == ["verdict"]

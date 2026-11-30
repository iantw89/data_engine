"""de2.state range verdicts (one statement per painted stretch) and 'they are all this person' (belong inside one
identity: recorded human links)."""
import json

import numpy as np
import pytest

from de2.state import MIXED, NOT_OBJECT, UNUSABLE, EditError, Stale, statement_dets
from synthetic import fingerprint, make_tiny, state_hash


def scene(tmp_path):
    # tracklet 0 is long (40), linked to 1 (machine) and 2 (machine); 3 alone
    return make_tiny(tmp_path, [(0, 0, 39), (1, 0, 39), (2, 50, 59), (3, 0, 39)], edges=[(0, 1, 0.9), (0, 2, 0.8)])


def rng_act(d, first, last, verdict="mixed", exc=(), t=0, seen=None):
    return {"action": "verdict_range", "tracklet": t, "first": d[t][first], "last": d[t][last], "verdict": verdict,
            "except": [d[t][k] for k in exc], "seen": seen if seen is not None else [d[t][first], d[t][last]]}


def test_range_is_one_statement_does_not_cut_and_flags_the_stretch(tmp_path):
    st, d = scene(tmp_path)
    x = st.identity_of(0)
    h0 = state_hash(st)
    f0 = fingerprint(st)
    p = st.preview([rng_act(d, 10, 29, exc=(15,))], "u")
    assert fingerprint(st) == f0 and p["effect"]["dets"] == 19 and p["effect"]["cut"] == []
    a = st.commit([rng_act(d, 10, 29, exc=(15,))], "u")
    assert len(a.statements) == 1 and a.plan["effect"] == p["effect"]
    row = st.evidence(a.answer)
    assert row["kind"] == "verdict" and "dets" not in row["payload"] and row["payload"]["range"]["n"] == 19
    assert len(json.dumps(row["payload"])) < 1000
    flagged = [k for k in range(40) if st.flags[d[0][k]] & MIXED]
    assert flagged == [k for k in range(10, 30) if k != 15]
    assert len(st.dets_of(0)) == 40 and st.identity_of(0) == x and st.identity_of(1) == x  # not cut, still linked
    assert set(statement_dets(row["payload"]).tolist()) == {d[0][k] for k in flagged}
    badges = st.verdicts_of([d[0][9], d[0][10], d[0][15]])
    assert badges[d[0][10]] == {"flags": MIXED, "evidence": a.answer} and badges[d[0][9]]["evidence"] is None
    st.verify()
    st.undo(a.answer, "u")
    assert state_hash(st) == h0 and not st.flags[d[0]].any()
    st.verify()


def test_later_answers_win_per_detection_and_undo_restores(tmp_path):
    st, d = scene(tmp_path)
    a = st.commit([rng_act(d, 5, 34, verdict="not_object")], "u")
    h_a = state_hash(st)
    b = st.commit([{"action": "verdict", "dets": [d[0][20]], "verdict": "fine"}], "u")
    c = st.commit([rng_act(d, 30, 39, verdict="unusable")], "u")
    assert st.evidence(a.answer)["status"] == "applied"  # still in force on the rest
    assert st.flags[d[0][20]] == 0 and st.flags[d[0][31]] == UNUSABLE and st.flags[d[0][10]] == NOT_OBJECT
    assert st.flags[d[0][37]] == UNUSABLE and st.flags[d[0][4]] == 0
    full = st.commit([rng_act(d, 0, 39, verdict="fine")], "u")  # covers everything: all earlier ones give way
    assert sorted(full.superseded) == sorted([a.answer, b.answer, c.answer]) and not st.flags[d[0]].any()
    st.verify()
    st.undo(full.answer, "u")
    st.undo(c.answer, "u")
    st.undo(b.answer, "u")
    assert state_hash(st) == h_a
    st.verify()


def test_range_survives_later_cuts_and_composes_with_a_painted_split(tmp_path):
    st, d = scene(tmp_path)
    nxt = st.next_tracklet_id()
    edit = [{"action": "cut", "tracklet": 0, "at": [d[0][20]]},
            rng_act(d, 10, 29, verdict="mixed"),  # names the tracklet as it was: spans both parts
            {"action": "not_belong", "a": {"tracklets": [nxt], "seen": [d[0][35]]},
             "b": {"tracklets": [0], "seen": [d[0][2]]}}]
    h0 = state_hash(st)
    p = st.preview(edit, "u")
    a = st.commit(edit, "u")
    assert a.plan["effect"] == p["effect"] and len(a.statements) == 3
    assert [k for k in range(40) if st.flags[d[0][k]] & MIXED] == list(range(10, 30))
    assert st.tracklet_of_det(d[0][25]) == nxt and st.identity_of(nxt) != st.identity_of(0)
    rng_row = st.evidence(a.statements[1])
    covered = statement_dets(rng_row["payload"])
    st.commit([{"action": "cut", "tracklet": 0, "at": [d[0][15]]}], "u")  # a later cut changes nothing it covers
    st.close()
    from de2.state import State
    st = State.open(st.ws)
    assert np.array_equal(st.verdicts_in_force()[a.statements[1]]["dets"], covered)
    st.verify()
    st.undo(st.log(1)[0]["answer"], "u")
    h1 = state_hash(st)
    u = st.undo(a.answer, "u")
    assert state_hash(st) == h0
    st.undo(u.answer, "u")
    assert state_hash(st) == h1
    st.verify()


def test_redo_covers_what_the_answer_covered(tmp_path):
    st, d = scene(tmp_path)
    a = st.commit([rng_act(d, 10, 29, verdict="unusable")], "u")
    covered = statement_dets(st.evidence(a.answer)["payload"])
    u = st.undo(a.answer, "u")
    nxt = st.next_tracklet_id()
    st.commit([{"action": "cut", "tracklet": 0, "at": [d[0][20]]}], "u")  # the range now spans two tracklets
    r = st.undo(u.answer, "u")  # redo
    row = [st.evidence(s) for s in r.statements if st.evidence(s)["kind"] == "verdict"][0]
    assert np.array_equal(statement_dets(row["payload"]), covered)
    assert "_dets_z" not in row["payload"]["action"]
    assert [k for k in range(40) if st.flags[d[0][k]] & UNUSABLE] == list(range(10, 30))
    assert st.tracklet_of_det(d[0][25]) == nxt
    st.verify()


def test_range_in_one_long_tracklet_is_one_small_row(tmp_path):
    st, d = make_tiny(tmp_path, [(0, 0, 2999)])
    a = st.commit([{"action": "verdict_range", "tracklet": 0, "first": d[0][0], "last": d[0][2999],
                    "verdict": "not_object", "seen": [d[0][0], d[0][1500], d[0][2999]]}], "u")
    row = st.evidence(a.answer)
    assert row["payload"]["range"]["n"] == 3000 and len(json.dumps(row["payload"])) < 2000
    assert (st.flags[d[0]] & NOT_OBJECT).all() and len(st.dets_of(0)) == 3000
    st.verify()


def test_range_validation(tmp_path):
    st, d = scene(tmp_path)
    with pytest.raises(Stale):
        st.preview([{"action": "verdict_range", "tracklet": 1, "first": d[0][1], "last": d[0][5],
                     "verdict": "mixed"}], "u")
    with pytest.raises(EditError) as e:
        st.preview([{"action": "verdict_range", "tracklet": 0, "first": d[0][1], "last": d[0][5],
                     "verdict": "purple"}], "u")
    assert e.value.code == "edit.bad_verdict"
    with pytest.raises(EditError) as e:
        st.preview([rng_act(d, 3, 3, exc=(3,))], "u")
    assert e.value.code == "edit.empty_range"
    a = st.commit([rng_act(d, 29, 10)], "u")  # ends given the other way round
    assert st.evidence(a.answer)["payload"]["range"]["n"] == 20


def test_they_are_all_this_person_records_human_links(tmp_path):
    st, d = scene(tmp_path)
    x = st.identity_of(0)
    edit = [{"action": "belong", "a": {"tracklets": [1, 2], "identity": x, "seen": [d[1][3], d[2][4]]},
             "b": {"tracklets": [0], "identity": x, "seen": [d[0][7]]}}]
    p = st.preview(edit, "u")
    assert p["effect"]["dets"] == 0 and p["against"] == [] and p["actions"][0]["status"] == "noop"
    a = st.commit(edit, "u")
    assert [o.status for o in a.outcomes] == ["noop"]
    links = st.edges_of_evidence(a.answer)
    assert len(links) == 2 and all(e["active"] and e["source"] == "human" and e["kind"] == "same" for e in links)
    # the machine can no longer separate them: its links go, the person stays one
    machine = [e["id"] for t in (0,) for e in st.edges_of_tracklet(t) if e["source"].startswith("machine:")]
    st.retract_edges(machine, "m", source="machine:reconcile")
    assert st.identity_of(1) == st.identity_of(2) == st.identity_of(0)
    # a later person who says otherwise meets that statement
    p = st.preview([{"action": "not_belong", "a": {"tracklets": [2], "seen": [d[2][0]]},
                     "b": {"tracklets": [0], "seen": [d[0][0]]}}], "v")
    assert p["against"][0]["evidence"] == a.answer and p["needs_accept"]
    st.verify()

"""de2.state edits (docs/REDESIGN.md 12.1 / 12.2): preview / commit / undo, what stands against an answer."""
import numpy as np
import pytest

from de2 import state as state_mod
from de2.state import OUT, UNUSABLE, EditError, NeedsAccept, NeedsChoice, Stale, State
from synthetic import fingerprint, make_tiny, state_hash


def side(st, d, t, k=(0,), identity=False):
    """A side naming tracklet t, seen at the k-th detections of the tracklet's ORIGINAL detections list d[t]."""
    seen = [d[t][j] for j in k]
    tl = sorted({st.tracklet_of_det(x) for x in seen})
    return {"tracklets": tl, "identity": st.identity_of(tl[0]) if identity else None, "seen": seen}


def belong(st, d, x, y, **kw):
    return {"action": "belong", "a": side(st, d, x, kw.get("ka", (0,))), "b": side(st, d, y, kw.get("kb", (0,)))}


def not_belong(st, d, x, y, **kw):
    return {"action": "not_belong", "a": side(st, d, x, kw.get("ka", (0,))), "b": side(st, d, y, kw.get("kb", (0,)))}


def same_identity(st, *tls):
    return len({st.identity_of(t) for t in tls}) == 1


def scene3(tmp_path, edges=()):
    """Four tracklets on different cameras at the same time (no geometry registered) and one later."""
    return make_tiny(tmp_path, [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9), (0, 20, 29)], edges=edges)


# ---------------------------------------------------------------------------------------------- verdicts (12.1)
def test_unusable_is_out_and_fine_clears_latest_wins(tmp_path):
    st, d = scene3(tmp_path, edges=[(0, 1, 0.9)])
    assert OUT & UNUSABLE and OUT == 1 | 2 | 8 | 16 | 32  # 32: outside the valid area (machine only, test_valid_area.py)
    a = st.commit([{"action": "verdict", "dets": d[0], "verdict": "unusable"}], "u")
    assert all(st.flags[x] == UNUSABLE for x in d[0])
    assert st.identity_of(0) is None and st.tracklet_summary(0)["n_ok"] == 0
    b = st.commit([{"action": "verdict", "dets": d[0][:5], "verdict": "bad_pose"}], "u")
    assert [int(st.flags[x]) for x in d[0]] == [4] * 5 + [UNUSABLE] * 5
    assert st.evidence(a.answer)["status"] == "applied"  # still in force on the other five
    c = st.commit([{"action": "verdict", "dets": d[0][5:], "verdict": "fine"}], "u")
    assert st.evidence(a.answer)["status"] == "superseded" and st.evidence(a.answer)["superseded_by"] == c.answer
    assert [int(st.flags[x]) for x in d[0]] == [4] * 5 + [0] * 5
    assert same_identity(st, 0, 1)  # back in its identity (bad_pose keeps the identity)
    st.verify()
    st.undo(c.answer, "u")
    assert st.evidence(a.answer)["status"] == "applied"
    assert [int(st.flags[x]) for x in d[0]] == [4] * 5 + [UNUSABLE] * 5
    st.verify()
    st.undo(b.answer, "u")
    assert st.identity_of(0) is None
    st.undo(a.answer, "u")
    assert not st.flags[d[0]].any()
    st.verify()


def test_verdict_fine_supersedes_old_reject(tmp_path):
    st, d = scene3(tmp_path)
    r = st.reject(dets=d[2][:3], reason="mixed", author="u")
    c = st.commit([{"action": "verdict", "dets": d[2][:3], "verdict": "fine"}], "u")
    assert st.evidence(r.evidence_id)["status"] == "superseded" and not st.flags[d[2][:3]].any()
    st.verify()
    st.undo(c.answer, "u")
    assert (st.flags[d[2][:3]] == 2).all()
    st.verify()


def test_tracklet_not_object(tmp_path):
    st, d = scene3(tmp_path, edges=[(0, 1, 0.9)])
    a = st.commit([{"action": "tracklet_not_object", "tracklets": [1], "seen": [d[1][3]]}], "u")
    assert st.identity_of(1) is None and st.tracklet_summary(1)["rejected"]
    assert a.plan["effect"]["dets"] == 10
    st.verify()


# ---------------------------------------------------------------------------------------------- the 12.2 table
def test_nothing_against_applies(tmp_path):
    st, d = scene3(tmp_path)
    p = st.preview([belong(st, d, 0, 1)], "u")
    assert p["against"] == [] and not p["needs_accept"] and not p["needs_choice"]
    assert p["effect"]["dets"] == 10 and p["effect"]["merged"]
    a = st.commit([belong(st, d, 0, 1)], "u")
    assert same_identity(st, 0, 1) and a.plan["effect"] == p["effect"]
    assert [o.status for o in a.outcomes] == ["applied"]
    again = st.commit([belong(st, d, 0, 1)], "u")
    assert [o.status for o in again.outcomes] == ["noop"]
    st.verify()


def test_machine_links_only_are_cut_by_min_cut(tmp_path):
    st, d = scene3(tmp_path, edges=[(0, 1, 0.9), (1, 2, 0.2), (2, 3, 0.9)])
    assert same_identity(st, 0, 1, 2, 3)
    p = st.preview([not_belong(st, d, 0, 3)], "u")
    # the minimum cut (the weak 1-2 link) would carry 1 along with 0, which the statement did not name: 1 is cut from
    # 0 too and stays where its other links hold it (here: nowhere - it hung on 0 alone on that side)
    assert p["against"] == [] and sorted(e["score"] for e in p["machine"]["cut"]) == [0.2, 0.9]
    a = st.commit([not_belong(st, d, 0, 3)], "u")
    assert same_identity(st, 2, 3) and not same_identity(st, 0, 1) and not same_identity(st, 0, 3)
    assert not same_identity(st, 1, 3)
    st.verify()
    st.undo(a.answer, "u")
    assert same_identity(st, 0, 1, 2, 3)  # the machine link it cut is back
    st.verify()


def test_machine_different_gives_way_to_belong(tmp_path):
    st, d = scene3(tmp_path)
    st.add_machine_edges("x", [])
    o = st.say_different([d[0][0]], [d[1][0]], "m", source="machine:split")
    a = st.commit([belong(st, d, 0, 1)], "u")
    assert same_identity(st, 0, 1)
    assert [e["kind"] for e in a.plan["machine"]["cut"]] == ["different"]
    assert not any(e["active"] for e in st.edges_of_evidence(o.evidence_id))
    st.undo(a.answer, "u")
    assert all(e["active"] for e in st.edges_of_evidence(o.evidence_id))
    st.verify()


def test_one_earlier_statement_needs_accept_and_is_superseded_whole(tmp_path):
    st, d = scene3(tmp_path)
    s = st.commit([{"action": "belong", "a": side(st, d, 0), "b": {"tracklets": [1, 2], "identity": None,
                                                                    "seen": [d[1][0], d[2][0]]}}], "u")
    assert same_identity(st, 0, 1, 2)
    h = state_hash(st)
    p = st.preview([not_belong(st, d, 0, 1)], "u")
    [item] = p["against"]
    assert item["kind"] == "statement" and item["evidence"] == s.answer and item["relation"] == "direct"
    assert not item["differing_views"] and p["needs_accept"] and not p["needs_choice"]
    with pytest.raises(NeedsAccept) as e:
        st.commit([not_belong(st, d, 0, 1)], "u")
    assert e.value.plan["against"][0]["evidence"] == s.answer and state_hash(st) == h
    a = st.commit([not_belong(st, d, 0, 1)], "u", accept=[s.answer])
    row = st.evidence(s.answer)
    assert row["status"] == "superseded" and row["superseded_by"] == a.answer and a.superseded == [s.answer]
    assert not any(e["active"] for e in st.edges_of_evidence(s.answer))  # whole: tracklet 2 goes too
    assert not same_identity(st, 0, 1) and not same_identity(st, 0, 2)
    st.verify()
    st.undo(a.answer, "u")
    assert st.evidence(s.answer)["status"] == "applied" and st.evidence(s.answer)["superseded_by"] is None
    assert same_identity(st, 0, 1, 2) and state_hash(st) == h
    st.verify()


def test_differing_views(tmp_path):
    st, d = scene3(tmp_path)
    s = st.commit([belong(st, d, 0, 1, ka=(1,))], "u")  # saw tracklet 0 at its 2nd detection
    p = st.preview([not_belong(st, d, 0, 1, ka=(8,))], "u")  # now sees it at its 9th
    [item] = p["against"]
    assert item["evidence"] == s.answer and item["differing_views"] and item["tracklet"] == 0
    assert item["look"] == [d[0][8], d[0][1]]
    p = st.preview([not_belong(st, d, 0, 1, ka=(1, 8))], "u")  # saw the same detection: not differing
    assert not p["against"][0]["differing_views"]
    # the split offered first: cut between them, then say not_belong for the later part - both statements hold
    a = st.commit([{"action": "cut", "tracklet": 0, "at": [d[0][5]]}, not_belong(st, d, 0, 1, ka=(8,))], "u")
    assert a.superseded == [] and st.evidence(s.answer)["status"] == "applied"
    assert same_identity(st, 0, 1) and not same_identity(st, st.tracklet_of_det(d[0][8]), 1)
    st.verify()


def test_chain_needs_choice_minimal_and_give_way(tmp_path):
    st, d = scene3(tmp_path)
    ab = st.commit([belong(st, d, 0, 1)], "u")
    bc = st.commit([not_belong(st, d, 1, 2)], "u")
    cd = st.commit([belong(st, d, 2, 3)], "u")
    # a longer alternative path must not be chosen: 0=1 also through 4 (two statements)
    st.commit([belong(st, d, 0, 4)], "u")
    p = st.preview([belong(st, d, 0, 3)], "u")
    [chain] = [i for i in p["against"] if i["kind"] == "chain"]
    assert p["needs_choice"] and p["blocked"]
    assert [x["evidence"] for x in chain["links"]] == [ab.answer, None, cd.answer, bc.answer]
    assert chain["tracklets"] == [1, 0, 3, 2] and chain["links"][-1]["relation"] == "different"
    h = state_hash(st)
    with pytest.raises(NeedsChoice) as e:
        st.commit([belong(st, d, 0, 3)], "u", accept=True)
    assert e.value.plan["needs_choice"] and state_hash(st) == h
    a = st.commit([belong(st, d, 0, 3)], "u", give_way=[bc.answer])
    assert a.superseded == [bc.answer] and same_identity(st, 0, 1, 2, 3)
    st.verify()
    st.undo(a.answer, "u")
    assert state_hash(st) == h
    st.verify()


def test_geometry_needs_accept(tmp_path):
    st, d = scene3(tmp_path)
    State.checks.append(lambda s, ta, tb: {"kind": "seen_apart", "detail": {"t": 3}} if 3 in ta + tb else None)
    p = st.preview([belong(st, d, 0, 3)], "u")
    assert p["against"] == [{"kind": "geometry", "check": "seen_apart", "detail": {"t": 3}, "gives_way": True}]
    assert p["needs_accept"]
    with pytest.raises(NeedsAccept):
        st.commit([belong(st, d, 0, 3)], "u")
    st.commit([belong(st, d, 0, 3)], "u", accept=["geometry"])
    assert same_identity(st, 0, 3)
    st.verify()


def test_more_against_than_accepted_raises_with_fresh_plan(tmp_path):
    st, d = scene3(tmp_path)
    s1 = st.commit([not_belong(st, d, 0, 1)], "u")
    p = st.preview([belong(st, d, 0, 1), belong(st, d, 0, 2)], "u")
    assert [i["evidence"] for i in p["against"]] == [s1.answer]
    s2 = st.commit([not_belong(st, d, 0, 2)], "v")  # meanwhile someone else
    with pytest.raises(NeedsAccept) as e:
        st.commit([belong(st, d, 0, 1), belong(st, d, 0, 2)], "u", accept=[s1.answer])
    assert {i["evidence"] for i in e.value.plan["against"] if i["kind"] == "statement"} == {s1.answer, s2.answer}
    assert st.evidence(s1.answer)["status"] == "noop"  # in force (it changed no identity), not superseded
    a = st.commit([belong(st, d, 0, 1), belong(st, d, 0, 2)], "u", accept=[s1.answer, s2.answer])
    assert sorted(a.superseded) == [s1.answer, s2.answer] and len(a.statements) == 2
    assert len({st.evidence(i)["answer"] for i in a.statements}) == 1
    st.verify()


def test_cause_gives_way_without_accept(tmp_path):
    st, d = scene3(tmp_path)
    s = st.commit([belong(st, d, 0, 1)], "u")
    p = st.preview([not_belong(st, d, 0, 1)], "u", context={"cause": s.answer})
    assert p["against"][0]["evidence"] == s.answer and not p["needs_accept"]
    a = st.commit([not_belong(st, d, 0, 1)], "u", context={"cause": s.answer})
    assert a.superseded == [s.answer]
    st.verify()


def test_other_author_and_overrides_log(tmp_path):
    st, d = scene3(tmp_path)
    s = st.commit([belong(st, d, 0, 1)], "ana")
    p = st.preview([not_belong(st, d, 0, 1)], "ben")
    assert {"kind": "other_author", "evidence": s.answer, "author": "ana"} in p["against"]
    assert not any(i["kind"] == "other_author" for i in st.preview([not_belong(st, d, 0, 1)], "ana")["against"])
    a = st.commit([not_belong(st, d, 0, 1)], "ben", accept=True)
    [o] = st.overrides()
    assert (o["evidence"], o["author"], o["by"], o["by_author"], o["other_author"], o["undone"]) == \
        (s.answer, "ana", a.answer, "ben", True, False)
    assert st.overrides(other_only=True) == [o] and st.overrides(author="carl") == []
    st.undo(a.answer, "ben")
    assert st.overrides()[0]["undone"]


def test_flips_are_flagged(tmp_path):
    st, d = scene3(tmp_path)
    st.commit([belong(st, d, 0, 1)], "u")
    p1 = st.preview([not_belong(st, d, 0, 1)], "u")
    assert p1["flipped"] == 0
    st.commit([not_belong(st, d, 0, 1)], "u", accept=True)
    p2 = st.preview([belong(st, d, 0, 1)], "u")
    assert p2["flipped"] == 2
    st.commit([belong(st, d, 0, 1)], "u", accept=True)
    assert st.preview([not_belong(st, d, 0, 1)], "u")["flipped"] == 3


def test_stale_page_is_refused(tmp_path):
    st, d = scene3(tmp_path, edges=[(0, 1, 0.9)])
    page = belong(st, d, 0, 2, ka=(8,))
    page_ident = {"action": "belong", "a": side(st, d, 0, identity=True), "b": side(st, d, 2)}
    st.commit([{"action": "cut", "tracklet": 0, "at": [d[0][5]]}], "u")
    with pytest.raises(Stale):  # detection 8 of tracklet 0 now lies in the new part
        st.preview([page], "u")
    with pytest.raises(Stale):
        st.commit([page], "u")
    st.commit([not_belong(st, d, 1, 0)], "u")  # tracklet 0 leaves identity of 1
    with pytest.raises(Stale) as e:
        st.preview([page_ident], "u")
    assert e.value.code == "edit.stale"
    with pytest.raises(EditError) as e:
        st.preview([{"action": "belong", "a": {"tracklets": [1, 3], "seen": [d[1][0]]}, "b": side(st, d, 2)}], "u")
    assert e.value.code == "edit.unseen_tracklet"
    with pytest.raises(EditError) as e:
        st.preview([{"action": "not_belong", "a": side(st, d, 3), "b": side(st, d, 3, (4,))}], "u")
    assert e.value.code == "edit.same_tracklet"
    with pytest.raises(EditError) as e:
        st.preview([{"action": "cut", "tracklet": 3, "at": [d[3][0]]}], "u")
    assert e.value.code == "edit.cut_at_start"


def test_statement_follows_seen_detections_through_cuts(tmp_path):
    st, d = scene3(tmp_path)
    s = st.commit([belong(st, d, 0, 1, ka=(8,))], "u")  # saw tracklet 0 only late
    c = st.commit([{"action": "cut", "tracklet": 0, "at": [d[0][5]]}], "u")
    assert c.superseded == [] and c.plan["against"] == []
    late = st.tracklet_of_det(d[0][8])
    assert late != 0 and same_identity(st, late, 1) and not same_identity(st, 0, 1)
    assert all(0 not in (e["ta"], e["tb"]) for e in st.edges_of_evidence(s.answer) if e["active"])
    # a statement that saw both parts: it follows to both, so the cut stands against it
    s2 = st.commit([belong(st, d, 2, 3, ka=(1, 8))], "u")
    p = st.preview([{"action": "cut", "tracklet": 2, "at": [d[2][5]]}], "u")
    [item] = [i for i in p["against"] if i["kind"] == "statement"]
    assert item["evidence"] == s2.answer
    a = st.commit([{"action": "cut", "tracklet": 2, "at": [d[2][5]]}], "u", accept=True)
    assert a.superseded == [s2.answer]
    st.verify()
    st.undo(a.answer, "u")  # re-joined; s2 back; the edge it got at the cut goes
    assert st.evidence(s2.answer)["status"] == "applied" and len(st.dets_of(2)) == 10
    st.verify()
    # two cut points between the seen detections: A, B, A - nothing contradicts the statement (the first and last
    # parts are one person, the middle one another); a not_belong stays with both parts it saw
    nb = st.commit([not_belong(st, d, 2, 4, ka=(1, 8))], "u")
    a = st.commit([{"action": "cut", "tracklet": 2, "at": [d[2][3], d[2][6]]}], "u")
    parts = [st.tracklet_of_det(d[2][j]) for j in (1, 4, 8)]
    assert len(set(parts)) == 3 and a.superseded == [] and a.plan["against"] == []
    assert same_identity(st, parts[0], parts[2], 3) and not same_identity(st, parts[0], parts[1])
    for t in (parts[0], parts[2]):  # both parts with seen detections keep the not_belong
        assert any(t in (e["ta"], e["tb"]) and e["active"] for e in st.edges_of_evidence(nb.answer))
    assert not any(parts[1] in (e["ta"], e["tb"]) and e["active"] for e in st.edges_of_evidence(nb.answer))
    st.verify()


def test_one_object_and_cut(tmp_path):
    st, d = scene3(tmp_path)
    o = st.commit([{"action": "one_object", "tracklet": 3, "seen": [d[3][1], d[3][8]]}], "u")
    assert st.preview([{"action": "cut", "tracklet": 3, "at": [d[3][9]]}], "u")["against"] == []
    p = st.preview([{"action": "cut", "tracklet": 3, "at": [d[3][5]]}], "u")
    assert p["against"][0]["evidence"] == o.answer and p["needs_accept"]
    with pytest.raises(NeedsAccept):
        st.commit([{"action": "cut", "tracklet": 3, "at": [d[3][5]]}], "u")
    a = st.commit([{"action": "cut", "tracklet": 3, "at": [d[3][5]]}], "u", accept=True)
    assert st.evidence(o.answer)["status"] == "superseded"
    st.undo(a.answer, "u")
    assert st.evidence(o.answer)["status"] == "applied"
    st.verify()


def test_self_contradictory_edit(tmp_path):
    st, d = scene3(tmp_path)
    with pytest.raises(EditError) as e:
        st.commit([belong(st, d, 0, 1), not_belong(st, d, 0, 1)], "u")
    assert e.value.code == "edit.self_contradictory"
    st.verify()


def test_multi_target_not_belong_the_rest_seen_keeps_id_and_label(tmp_path):
    """Owner's decision 2026-12-01 (docs/REDESIGN.md 15.1): the number and name follow the part holding the rest the
    person SAW as the person (side b), not the larger part (side a here: 3 tracklets against 1)."""
    st, d = make_tiny(tmp_path, [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9), (4, 0, 9)],
                      edges=[(0, 1, 0.9), (1, 2, 0.9), (2, 3, 0.9), (3, 4, 0.9)])
    x = st.identity_of(0)
    st.commit([{"action": "rename", "identity": x, "label": "Ana"}], "u")
    a_side = {"tracklets": [0, 1, 2], "identity": x, "seen": [d[0][0], d[1][0], d[2][0]]}
    edit = [{"action": "not_belong", "a": a_side, "b": side(st, d, 4, identity=True)}]
    p = st.preview(edit, "u")
    assert p["keeps"] == [{"evidence": None, "identity": x, "label": "Ana", "side": "b"}]
    a = st.commit(edit, "u")
    assert st.identity_of(4) == x and st.identity_summary(x)["label"] == "Ana" and st.identity_of(0) != x
    assert a.plan["keeps"][0]["side"] == "b"
    st.verify()


def test_detached_groups_keep_their_links(tmp_path):
    st, d = make_tiny(tmp_path, [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9)],
                      edges=[(0, 1, 0.9), (1, 2, 0.1), (2, 3, 0.9)])
    x = st.identity_of(0)
    a = st.commit([{"action": "cut", "tracklet": 1, "at": [d[1][5]]}], "u")
    # tracklet 1's later part goes with 2 and 3, its earlier part with 0; the larger side (25 detections) keeps the
    # id, so the group that left together is {0, 1} with the link it holds
    later = st.tracklet_of_det(d[1][5])
    assert st.identity_of(later) == x and same_identity(st, later, 2, 3)
    assert [g["tracklets"] for g in a.detached] == [[0, 1]] and a.detached[0]["from"] == [x]
    assert a.changes["detached"] == [0, 1] and a.plan["machine"]["cut"] == []
    st.verify()


def test_rename_and_undo(tmp_path):
    st, d = scene3(tmp_path)
    x = st.identity_of(2)
    a = st.commit([{"action": "rename", "identity": x, "label": "Bo"}], "u")
    assert st.identity_summary(x)["label"] == "Bo" and a.changes["identities"] == [x]
    st.undo(a.answer, "u")
    assert st.identity_summary(x)["label"] is None


def test_undo_refuses_when_a_later_statement_depends_on_a_cut(tmp_path):
    st, d = scene3(tmp_path)
    c = st.commit([{"action": "cut", "tracklet": 0, "at": [d[0][5]]}], "u")
    later = st.commit([belong(st, d, 0, 1, ka=(8,))], "u")
    h = state_hash(st)
    with pytest.raises(EditError) as e:
        st.undo(c.answer, "u")
    assert e.value.code == "edit.undo_blocked" and e.value.values["evidence"] == [later.answer]
    assert state_hash(st) == h
    st.undo(later.answer, "u")
    st.undo(c.answer, "u")
    assert len(st.dets_of(0)) == 10
    st.verify()


def test_undo_refuses_a_restored_statement_against_a_later_one(tmp_path):
    st, d = scene3(tmp_path)
    s = st.commit([not_belong(st, d, 0, 1)], "u")
    a = st.commit([belong(st, d, 0, 1)], "u", accept=True)
    b = st.commit([belong(st, d, 1, 2), belong(st, d, 0, 3)], "u")  # later statements, consistent with a
    st.undo(b.answer, "u")
    b = st.commit([belong(st, d, 0, 2)], "u")
    st.commit([belong(st, d, 2, 1)], "u")  # 0=2=1 now without a: restoring s (0 != 1) contradicts these
    h = state_hash(st)
    with pytest.raises(EditError) as e:
        st.undo(a.answer, "u")
    assert e.value.code == "edit.undo_blocked" and e.value.values["why"] == "contradiction"
    assert state_hash(st) == h and st.evidence(s.answer)["status"] == "superseded"
    st.verify()


def test_undo_of_undo_reapplies(tmp_path):
    st, d = scene3(tmp_path, edges=[(1, 2, 0.5)])
    s = st.commit([belong(st, d, 0, 1)], "u")
    h0 = state_hash(st)
    a = st.commit([not_belong(st, d, 0, 1), {"action": "cut", "tracklet": 3, "at": [d[3][4]]}], "u", accept=True)
    assert a.superseded == [s.answer]
    h_after = state_hash(st)
    u = st.undo(a.answer, "u")
    assert state_hash(st) == h0
    with pytest.raises(EditError):
        st.undo(a.answer, "u")  # already undone
    r = st.undo(u.answer, "u")
    assert r.answer not in (a.answer, u.answer) and r.superseded == [s.answer]
    assert not same_identity(st, 0, 1) and len(st.dets_of(3)) == 4
    assert st.evidence(u.answer)["status"] == "retracted"
    st.verify()
    with pytest.raises(EditError):
        st.undo(u.answer, "u")  # already re-applied
    st.undo(r.answer, "u")
    assert state_hash(st) == h0 and h_after != h0
    st.verify()


def test_retract_of_an_answer_row_is_refused(tmp_path):
    st, d = scene3(tmp_path)
    a = st.commit([belong(st, d, 0, 1)], "u")
    with pytest.raises(EditError) as e:
        st.retract(a.answer, "u")
    assert e.value.code == "edit.use_undo"


def test_preview_changes_nothing(tmp_path):
    st, d = scene3(tmp_path, edges=[(0, 1, 0.9), (1, 2, 0.2)])
    st.commit([not_belong(st, d, 3, 4)], "u")
    f = fingerprint(st)
    for edit in ([belong(st, d, 3, 4)], [not_belong(st, d, 0, 2)],
                 [{"action": "cut", "tracklet": 1, "at": [d[1][3], d[1][7]]}, belong(st, d, 3, 1, kb=(9,))],
                 [{"action": "verdict", "dets": d[1], "verdict": "unusable"}],
                 [{"action": "rename", "identity": st.identity_of(0), "label": "x"}]):
        st.preview(edit, "u")
        assert fingerprint(st) == f
    st.verify()


def test_listeners_get_one_outcome_per_answer(tmp_path):
    st, d = scene3(tmp_path)
    got = []
    st.subscribe(got.append)
    a = st.commit([belong(st, d, 0, 1), {"action": "cut", "tracklet": 2, "at": [d[2][4]]}], "u")
    assert [o.evidence_id for o in got] == [a.answer] and got[0].changes["cut"] and got[0].changes["ranges"]
    st.preview([belong(st, d, 0, 2)], "u")
    assert len(got) == 1


# ---------------------------------------------------------------------------------------------- atomicity
def _fail_once(m, obj, name, after=0):
    real = getattr(obj, name)
    calls = {"n": 0}

    def fake(*a, **k):
        calls["n"] += 1
        if calls["n"] == after + 1:
            raise RuntimeError("injected failure")
        return real(*a, **k)

    m.setattr(obj, name, fake)


@pytest.mark.parametrize("where,after", [("_recompute", 0), ("_recompute", 1), ("_split_tracklet", 0),
                                         ("_add_edge", 2), ("_set_active", 1), ("_supersede", 0),
                                         ("_follow_seen", 0), ("save", 0), ("_stage_arrays", 0),
                                         ("_publish_arrays", 0)])
def test_commit_is_atomic_under_faults(tmp_path, monkeypatch, where, after):
    st, d = scene3(tmp_path, edges=[(0, 1, 0.9), (1, 2, 0.2), (2, 3, 0.8)])
    s = st.commit([belong(st, d, 4, 0, ka=(0, 9)), belong(st, d, 2, 3, ka=(1, 8))], "u")
    edit = [{"action": "cut", "tracklet": 2, "at": [d[2][5]]}, not_belong(st, d, 0, 3),
            {"action": "verdict", "dets": d[1][:2], "verdict": "unusable"}]
    before = fingerprint(st)
    with monkeypatch.context() as m:
        _fail_once(m, state_mod.np if where == "save" else State, where, after)
        try:
            st.commit(edit, "u", accept=True)
            failed = False
        except RuntimeError:
            failed = True
    if where == "_publish_arrays":  # committed: memory and files follow the database
        assert failed
        st.verify()
        return
    assert failed, where
    assert fingerprint(st) == before
    assert not any(p.exists() for p in st._next_paths().values())
    st.verify()
    a = st.commit(edit, "u", accept=True)  # and then it works
    assert a.superseded == [s.statements[1]]  # the statement that saw both parts of tracklet 2
    st.verify()
    st.undo(a.answer, "u")
    st.verify()


# ---------------------------------------------------------------------------------------------- machine side
def test_attach_never_bridges_two_identities(tmp_path):
    st, d = make_tiny(tmp_path, [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 20, 29), (4, 20, 29)],
                      edges=[(3, 4, 0.9)])
    # group {3, 4} would be attached to identity of 0 and of 1: neither is applied
    o = st.add_machine_edges("attach", [(d[3][0], d[0][0], 0.8), (d[4][0], d[1][0], 0.8)])
    assert {s[3] for s in o.changes["skipped"]} == {"bridge"} and not same_identity(st, 0, 1)
    o = st.add_machine_edges("attach", [(d[3][0], d[0][0], 0.8), (d[4][0], d[0][5], 0.8)])
    assert same_identity(st, 0, 3, 4) and not o.changes["skipped"]
    o = st.add_machine_edges("link", [(d[1][0], d[0][0], 0.8), (d[1][1], d[2][0], 0.8)])  # not an attach
    assert same_identity(st, 0, 1, 2)
    st.verify()


def test_machine_never_overrides_a_membership_statement(tmp_path):
    st, d = scene3(tmp_path)
    st.commit([not_belong(st, d, 0, 1)], "u")
    o = st.add_machine_edges("attach", [(d[0][0], d[1][0], 0.99)])
    assert o.changes["skipped"] and not same_identity(st, 0, 1)


# ---------------------------------------------------------------------------------------------- painted split (one edit)
def test_painted_split_is_one_answer_naming_the_parts(tmp_path):
    st, d = scene3(tmp_path, edges=[(0, 1, 0.9)])
    x = st.identity_of(1)
    nxt = st.next_tracklet_id()
    h0 = state_hash(st)
    edit = [{"action": "cut", "tracklet": 0, "at": [d[0][3], d[0][6]], "seen": [d[0][3], d[0][6]]},
            # part 3 by the id next_tracklet_id predicted, part 1 by the id of the tracklet it was part of
            {"action": "not_belong", "a": {"tracklets": [0], "seen": [d[0][1]]},
             "b": {"tracklets": [nxt + 1], "seen": [d[0][8]]}},
            {"action": "verdict", "dets": d[0][3:6], "verdict": "unusable"},
            {"action": "belong", "a": {"tracklets": [0], "identity": x, "seen": [d[0][1]]},
             "b": {"tracklets": [1], "identity": x, "seen": [d[1][0]]}},
            {"action": "belong", "a": {"tracklets": [nxt + 1], "seen": [d[0][9]]}, "b": side(st, d, 3)}]
    p = st.preview(edit, "u")
    assert state_hash(st) == h0 and not p["blocked"] and len(p["actions"]) == 5
    a = st.commit(edit, "u")
    assert a.plan["effect"] == p["effect"] and len(a.statements) == 5
    p1, p2, p3 = (st.tracklet_of_det(d[0][k]) for k in (1, 4, 8))
    assert (p1, p2, p3) == (0, nxt, nxt + 1)
    assert st.identity_of(p1) == st.identity_of(1) and st.identity_of(p2) is None
    assert same_identity(st, p3, 3) and not same_identity(st, p1, p3)
    st.verify()
    h1 = state_hash(st)
    u = st.undo(a.answer, "u")
    assert state_hash(st) == h0
    st.undo(u.answer, "u")
    assert state_hash(st) == h1
    st.verify()


def test_later_action_on_a_part_that_does_not_exist_yet_is_stale_outside_the_edit(tmp_path):
    st, d = scene3(tmp_path)
    nxt = st.next_tracklet_id()
    with pytest.raises(Stale):  # without the cut first, tracklet nxt does not exist
        st.preview([{"action": "not_belong", "a": {"tracklets": [nxt], "seen": [d[0][8]]}, "b": side(st, d, 1)}],
                   "u")
    with pytest.raises(Stale):  # the seen detection is not in the part named
        st.preview([{"action": "cut", "tracklet": 0, "at": [d[0][5]]},
                    {"action": "not_belong", "a": {"tracklets": [nxt], "seen": [d[0][1]]}, "b": side(st, d, 1)}], "u")
    assert st.verify()


# ---------------------------------------------------------------------------------------------- chains with machine links
def test_machine_chain_is_reported_and_cut_by_default(tmp_path):
    st, d = scene3(tmp_path, edges=[(0, 1, 0.9)])
    s = st.commit([belong(st, d, 1, 2)], "u")
    p = st.preview([not_belong(st, d, 0, 2)], "u")
    [c] = [i for i in p["against"] if i["kind"] == "chain"]
    assert c["machine"] and c["gives_way"] == "machine" and not p["needs_choice"] and not p["blocked"]
    assert c["tracklets"] == [0, 1, 2]
    m, h, close = c["links"]
    assert (m["machine"], m["score"], m["cut"]) == ("machine:link", 0.9, True) and m["edge"] in c["cut"]
    assert (h["evidence"], h["machine"]) == (s.answer, None)
    assert (close["evidence"], close["relation"], close["new"]) == (None, "different", True)
    a = st.commit([not_belong(st, d, 0, 2)], "u")
    assert a.superseded == [] and st.evidence(s.answer)["status"] == "applied"
    assert same_identity(st, 1, 2) and not same_identity(st, 0, 1)
    st.verify()


def test_machine_chain_person_chooses_own_statement_instead(tmp_path):
    st, d = scene3(tmp_path, edges=[(0, 1, 0.9)])
    s = st.commit([belong(st, d, 1, 2)], "u")
    h0 = state_hash(st)
    p = st.preview([not_belong(st, d, 0, 2)], "u", give_way=[s.answer])
    [c] = [i for i in p["against"] if i["kind"] == "chain"]
    assert c["gives_way"] == [s.answer] and p["machine"]["cut"] == []
    a = st.commit([not_belong(st, d, 0, 2)], "u", give_way=[s.answer])
    assert a.superseded == [s.answer] and same_identity(st, 0, 1) and not same_identity(st, 1, 2)
    st.verify()
    u = st.undo(a.answer, "u")
    assert state_hash(st) == h0
    r = st.undo(u.answer, "u")
    assert r.superseded == [s.answer] and same_identity(st, 0, 1)
    st.verify()


def test_machine_chain_on_belong(tmp_path):
    st, d = scene3(tmp_path, edges=[(0, 1, 0.9)])
    n = st.commit([not_belong(st, d, 1, 2)], "u")
    p = st.preview([belong(st, d, 0, 2)], "u")
    [c] = [i for i in p["against"] if i["kind"] == "chain"]
    assert c["machine"] and [x["evidence"] for x in c["links"]][-1] == n.answer and not p["needs_choice"]
    st.commit([belong(st, d, 0, 2)], "u")  # default: the machine link 0-1 goes, the not_belong stands
    assert same_identity(st, 0, 2) and not same_identity(st, 0, 1) and st.evidence(n.answer)["status"] == "noop"
    st.verify()

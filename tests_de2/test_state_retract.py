"""de2.state.retract: each kind of statement, and what it may not undo."""
import pytest

from de2.state import NOT_OBJECT
from synthetic import make_tiny, snapshot


def partition(st):
    return {frozenset(st.tracklets_of(i["id"])) for i in st.identities()}


def test_retract_same_splits_back(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 20), (1, 0, 10), (2, 0, 5)], [(1, 2, 0.9)])
    before = partition(st)
    o = st.say_same([dets[0][0]], [dets[1][0]], "ian")
    assert len(partition(st)) == 1
    r = st.retract(o.evidence_id, "ian")
    assert r.status == "applied" and partition(st) == before
    assert st.evidence(o.evidence_id)["status"] == "retracted"
    assert all(not e["active"] for e in st.edges_of_evidence(o.evidence_id))
    ids = [i["id"] for i in st.identities()]
    assert sorted(ids) == [1, 3]  # the split-off part got a new id (2 is not reused)
    assert r.changes["split"]
    assert st.retract(o.evidence_id, "ian").status == "noop"
    u = st.retract(r.evidence_id, "ian")  # withdrawing the withdrawal: the same applies again
    assert u.changes["reapplied"] == [[o.evidence_id, "applied"]] and len(partition(st)) == 1
    assert st.evidence(o.evidence_id)["status"] == "applied" and st.evidence(r.evidence_id)["status"] == "retracted"
    st.verify()


def test_retract_different_reactivates_cut_machine_edges(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 10)], [(0, 1, 0.9), (1, 2, 0.2)])
    before = partition(st)
    d = st.say_different([dets[0][0]], [dets[2][0]], "ian")
    cut = [e for e in st._edges.values() if e.cut_by == d.evidence_id]
    assert len(cut) == 1
    r = st.retract(d.evidence_id, "ian")
    assert partition(st) == before and cut[0].active == 1 and cut[0].cut_by is None
    assert r.changes["merged"]
    st.verify()


def test_retract_different_keeps_cut_edges_another_different_forbids(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 10)], [(0, 1, 0.9), (1, 2, 0.2)])
    d = st.say_different([dets[0][0]], [dets[2][0]], "ian")
    d2 = st.say_different([dets[1][0]], [dets[2][1]], "ana")  # also different, said independently
    assert d2.status == "noop"
    st.retract(d.evidence_id, "ian")
    assert partition(st) == {frozenset({0, 1}), frozenset({2})}
    cut = [e for e in st._edges.values() if e.kind == "same" and {e.ta, e.tb} == {1, 2}][0]
    assert cut.active == 0 and cut.cut_by == d.evidence_id
    st.verify()


def test_retract_cut_rejoins(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 20), (1, 21, 40)], [(0, 1, 0.9)])
    before = snapshot(st)
    o = st.cut(dets[0][10], "ian")
    c = o.changes["cut"][0][1]
    r = st.retract(o.evidence_id, "ian")
    assert r.status == "applied" and st.evidence(r.evidence_id)["result"]["rejoined"] == [0, c]
    assert c not in st._tracklets
    assert st.dets_of(0).tolist() == dets[0]
    after = snapshot(st)
    assert after["tracklet_of"] == before["tracklet_of"] and after["tracklets"] == before["tracklets"]
    assert partition(st) == {frozenset({0, 1})}
    e = [e for e in st._edges.values() if e.kind == "same"][0]
    assert {e.ta, e.tb} == {0, 1}
    st.verify()
    # the next cut gets a new id: tracklet ids are never reused
    o2 = st.cut(dets[0][5], "ian")
    assert o2.changes["cut"][0][1] == c + 1
    st.verify()


def test_retract_cut_after_boundary_moved_only_drops_its_different(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 20), (1, 21, 40)], [(0, 1, 0.9)])
    o = st.cut(dets[0][10], "ian")
    c = o.changes["cut"][0][1]
    o2 = st.cut(dets[0][5], "ian")  # the earlier part was cut again: its end moved
    r = st.retract(o.evidence_id, "ian")
    assert st.evidence(r.evidence_id)["result"]["rejoined"] is None
    assert c in st._tracklets
    assert all(not e["active"] for e in st.edges_of_evidence(o.evidence_id))
    st.verify()


def test_retract_cut_with_direct_edge_does_not_rejoin(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 20), (1, 0, 5)], [(1, 0, 0.9)])
    o = st.cut(dets[0][10], "ian", keep_apart=False)
    c = o.changes["cut"][0][1]
    st.say_same([dets[0][12]], [dets[0][3]], "ana")  # someone joined the two parts by an edge
    r = st.retract(o.evidence_id, "ian")
    assert st.evidence(r.evidence_id)["result"]["rejoined"] is None and c in st._tracklets
    assert st.identity_of(c) == st.identity_of(0)
    st.verify()


def test_retract_reject_unflags_and_rejoins(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 30)], [(0, 1, 0.9), (1, 2, 0.9)])
    before = partition(st)
    o = st.reject(tracklet=1, reason="not_object", author="ian")
    r = st.retract(o.evidence_id, "ian")
    assert (st.flags[dets[1]] == 0).all() and st.tracklet_summary(1)["rejected"] == 0
    assert partition(st) == before
    assert r.changes["dets"] == 11 + 11
    st.verify()


def test_retract_reject_keeps_flags_of_other_rejects(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10)])
    a = st.reject(dets[0][:5], reason="not_object", author="ian")
    b = st.reject(dets[0][3:8], reason="not_object", author="ana")
    st.retract(a.evidence_id, "ian")
    assert (st.flags[dets[0][3:8]] == NOT_OBJECT).all() and (st.flags[dets[0][:3]] == 0).all()
    st.retract(b.evidence_id, "ana")
    assert (st.flags[dets[0]] == 0).all()
    st.verify()


def test_retract_reject_conflicts_with_human_different(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 10)])
    rej = st.reject(tracklet=1, reason="not_object", author="ian")
    st.say_same([dets[0][0]], [dets[1][0]], "ian")  # tracklet 1 has no identity: no merge
    st.say_same([dets[1][1]], [dets[2][1]], "ian")
    d = st.say_different([dets[0][2]], [dets[2][2]], "ana")
    before = {k: v for k, v in snapshot(st).items() if k not in ("evidence", "meta")}
    r = st.retract(rej.evidence_id, "ian")
    assert r.status == "conflict" and r.conflict["kind"] == "said_different"
    assert r.conflict["evidence"] == [d.evidence_id]
    assert st.evidence(rej.evidence_id)["status"] == "applied"
    assert {k: v for k, v in snapshot(st).items() if k not in ("evidence", "meta")} == before
    st.verify()


def test_retract_reject_cuts_machine_edge_a_different_forbids(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 10)], [(0, 1, 0.9), (1, 2, 0.8)])
    rej = st.reject(tracklet=1, reason="not_object", author="ian")
    st.say_different([dets[0][2]], [dets[2][2]], "ana")
    r = st.retract(rej.evidence_id, "ian")
    assert r.status == "applied"
    assert partition(st) == {frozenset({0, 1}), frozenset({2})}  # the stronger-id edge first, then blocked
    e12 = [e for e in st._edges.values() if e.kind == "same" and {e.ta, e.tb} == {1, 2}][0]
    assert e12.active == 0 and e12.cut_by == r.evidence_id
    st.verify()


def test_retract_permissions_and_machine_evidence(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 10)], [(0, 1, 0.9)])
    h = st.say_same([dets[1][0]], [dets[2][0]], "ian")
    with pytest.raises(PermissionError):
        st.retract(h.evidence_id, "bot", source="machine:cleanup")
    m = st.add_machine_edges("attach", [(dets[0][3], dets[2][3], 0.7)])
    assert st.retract(m.evidence_id, "bot", source="machine:cleanup").status == "applied"
    r = st.retract(1, "ian")  # the imported machine edges, by a human
    assert r.status == "applied"
    assert partition(st) == {frozenset({0}), frozenset({1, 2})}
    st.verify()


def test_retract_conflict_row(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10)])
    st.say_different([dets[0][0]], [dets[1][0]], "ian")
    c = st.say_same([dets[0][0]], [dets[1][0]], "ana")
    assert c.status == "conflict"
    before = {k: v for k, v in snapshot(st).items() if k not in ("evidence", "meta")}
    r = st.retract(c.evidence_id, "ana")
    assert r.status == "applied" and st.evidence(c.evidence_id)["status"] == "retracted"
    assert {k: v for k, v in snapshot(st).items() if k not in ("evidence", "meta")} == before
    st.verify()


def test_retract_same_reactivates_machine_different_it_overrode(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10)])
    m = st.say_different([dets[0][0]], [dets[1][0]], "bot", source="machine:apart")
    s = st.say_same([dets[0][1]], [dets[1][1]], "ian")
    e = [e for e in st._edges.values() if e.evidence == m.evidence_id][0]
    assert e.active == 0
    st.retract(s.evidence_id, "ian")
    assert e.active == 1 and st.identity_of(0) != st.identity_of(1)
    st.verify()


def test_retract_of_retract_each_kind(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 20), (1, 21, 40), (2, 0, 10)], [(0, 1, 0.9), (1, 2, 0.3)])
    start = partition(st)
    for op in (lambda: st.say_different([dets[0][0]], [dets[2][0]], "ian"),
               lambda: st.cut(dets[0][10], "ian"),
               lambda: st.reject(tracklet=2, reason="not_object", author="ian"),
               lambda: st.rename(st.identity_of(0), "Ana", "ian"),
               lambda: st.add_machine_edges("attach", [(dets[0][3], dets[2][3], 0.8)])):
        o = op()
        after = (partition(st), st.flags.tolist(), [i["label"] for i in st.identities()])
        r = st.retract(o.evidence_id, "ian")
        st.verify()
        u = st.retract(r.evidence_id, "ian")
        assert u.status == "applied" and u.changes["reapplied"][0][0] == o.evidence_id
        assert st.evidence(o.evidence_id)["status"] in ("applied", "noop")
        again = (partition(st), st.flags.tolist(), [i["label"] for i in st.identities()])
        assert len(again[0]) == len(after[0]) and again[1:] == after[1:]
        st.verify()
        st.retract(o.evidence_id, "ian")  # and back to the start for the next kind
        st.verify()
    assert len(partition(st)) == len(start)
    # the bulk import row of machine edges can be withdrawn and brought back too
    r = st.retract(1, "ian")
    u = st.retract(r.evidence_id, "ian")
    assert u.changes["reapplied"] == [[1, "applied"]]
    st.verify()


def test_retract_of_retract_that_no_longer_fits_is_a_conflict(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10)])
    s = st.say_same([dets[0][0]], [dets[1][0]], "ian")
    r = st.retract(s.evidence_id, "ian")
    d = st.say_different([dets[0][1]], [dets[1][1]], "ana")
    u = st.retract(r.evidence_id, "ian")
    assert u.status == "applied" and u.changes["reapplied"] == [[s.evidence_id, "conflict"]]
    row = st.evidence(s.evidence_id)
    assert row["status"] == "conflict" and row["result"]["conflict"]["evidence"] == [d.evidence_id]
    assert st.identity_of(0) != st.identity_of(1)
    st.verify()
    w = st.retract(d.evidence_id, "ana")  # the held same applies once the different goes
    assert w.changes["retried"] == [[s.evidence_id, "applied"]] and st.identity_of(0) == st.identity_of(1)
    st.verify()

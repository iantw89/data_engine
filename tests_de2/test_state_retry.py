"""de2.state: statements held in conflict are retried by whatever operation could have freed them."""
from synthetic import make_tiny


def partition(st):
    return {frozenset(st.tracklets_of(i["id"])) for i in st.identities()}


def test_same_tracklet_conflict_applies_after_the_cut(tmp_path):
    # tracklet 0 holds two people; tracklet 1 links to both its parts, so after a plain cut they are one identity
    st, dets = make_tiny(tmp_path, [(0, 0, 20), (1, 21, 40)], [(1, 0, 0.6), (0, 1, 0.9)])
    d = st.say_different([dets[0][2]], [dets[0][15]], "ian")
    assert d.status == "conflict" and d.conflict["kind"] == "same_tracklet"
    o = st.cut(dets[0][10], "ian", keep_apart=False)
    assert o.changes["retried"] == [[d.evidence_id, "applied"]]
    c = o.changes["cut"][0][1]
    row = st.evidence(d.evidence_id)
    assert row["status"] == "applied" and row["result"]["retries"][0]["after"] == o.evidence_id
    assert st.identity_of(0) != st.identity_of(c)  # the different's own minimum cut separated the parts
    e = [e for e in st.edges_of_evidence(d.evidence_id) if e["active"]]
    assert len(e) == 1 and {e[0]["ta"], e[0]["tb"]} == {0, c}  # anchors re-resolved to the current tracklets
    assert o.changes["split"] and st.conflicts() == []
    st.verify()


def test_held_same_applies_once_the_two_person_tracklet_is_cut(tmp_path):
    # A=0, X=1 (one person until t=20, then another), B=2
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 40), (2, 25, 40)])
    diff = st.say_different([dets[0][0]], [dets[2][0]], "ian")
    st.say_same([dets[0][1]], [dets[1][2]], "ian")  # A is X's first person
    held = st.say_same([dets[1][35]], [dets[2][1]], "ana")  # X's second person is B
    assert held.status == "conflict" and held.conflict["kind"] == "said_different"
    assert diff.evidence_id in held.conflict["evidence"]
    o = st.cut(dets[1][20], "ian")
    c = o.changes["cut"][0][1]
    assert o.changes["retried"] == [[held.evidence_id, "applied"]]
    assert st.evidence(held.evidence_id)["status"] == "applied"
    assert partition(st) == {frozenset({0, 1}), frozenset({c, 2})}
    assert st.identity_of(0) != st.identity_of(2)  # the earlier different still holds
    assert any(e["active"] for e in st.edges_of_evidence(diff.evidence_id))
    st.verify()


def test_unrelated_operation_retries_nothing(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 10), (0, 20, 30)])
    st.say_different([dets[0][0]], [dets[1][0]], "ian")
    held = st.say_same([dets[0][1]], [dets[1][1]], "ana")
    assert held.status == "conflict"
    for o in (st.say_same([dets[2][0]], [dets[3][0]], "ian"),
              st.cut(dets[2][5], "ian"),
              st.reject(tracklet=3, reason="not_object", author="ian")):
        assert o.status == "applied" and o.changes["retried"] == []
        st.verify()
    assert "retries" not in st.evidence(held.evidence_id)["result"]
    c = st.say_same([dets[0][2]], [dets[1][2]], "lab")  # a conflict outcome carries the key too
    assert c.status == "conflict" and c.changes["retried"] == []
    st.verify()


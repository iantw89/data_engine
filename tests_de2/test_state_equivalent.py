"""Equivalent statements are ONE link (docs/REDESIGN.md 12.9): two active human statements that put the same edges
between the same tracklets as the state stands now (the same `different` pairs, or `same` edges joining the same groups)
say the same thing; a chain shows them as one link carrying all of them, choosing it makes all of them give way in the
one answer (undo brings all back), and the person is asked again only for a genuinely different contradiction.
The owner's report (golden, answer 905): two byte-identical imported `different` answers made a second, identical
"These answers cannot all be true" box after the first was answered."""
import pytest

from de2.state import NeedsAccept, NeedsChoice
from synthetic import make_tiny, state_hash
from test_state_edits import belong, not_belong, same_identity, scene3, side


def chains(plan):
    return [i for i in plan["against"] if i["kind"] == "chain"]


def ids(link):
    return [x["evidence"] for x in link["equivalent"]]


def test_duplicated_different_is_one_link_and_gives_way_whole(tmp_path):
    st, d = scene3(tmp_path)
    ab = st.commit([belong(st, d, 0, 1)], "ian")
    x1 = st.commit([not_belong(st, d, 1, 2)], "ian")
    x2 = st.commit([not_belong(st, d, 1, 2)], "ian")  # the same answer again (an import made two of them)
    assert st.evidence(x2.answer)["status"] in ("applied", "noop")
    h = state_hash(st)
    p = st.preview([belong(st, d, 0, 2)], "ian")
    [chain] = chains(p)
    assert p["needs_choice"] and len(p["against"]) == 1
    assert [x["evidence"] for x in chain["links"]] == [ab.answer, None, x1.answer]
    assert ids(chain["links"][-1]) == [x1.answer, x2.answer]  # one link carrying both, who and when for each
    assert all(x["author"] == "ian" and x["ts"] for x in chain["links"][-1]["equivalent"])
    assert ids(chain["links"][0]) == [ab.answer]
    # the page may name ANY of them: the state gives the whole set way, in the one answer, asked once
    p2 = st.preview([belong(st, d, 0, 2)], "ian", give_way=[x2.answer])
    assert not p2["needs_choice"] and not p2["blocked"] and len(chains(p2)) == 1
    assert sorted(p2["superseded"]) == [x1.answer, x2.answer] and p2["gave_way"] == [[x1.answer, x2.answer]]
    assert chains(p2)[0]["gives_way"] == [x1.answer, x2.answer]
    assert state_hash(st) == h  # a preview changes nothing
    a = st.commit([belong(st, d, 0, 2)], "ian", give_way=[x2.answer])
    assert sorted(a.superseded) == [x1.answer, x2.answer] and same_identity(st, 0, 1, 2)
    for x in (x1, x2):
        row = st.evidence(x.answer)
        assert row["status"] == "superseded" and row["superseded_by"] == a.answer
    res = st.evidence(a.answer)["result"]
    assert sorted(s for s, _ in res["superseded"]) == [x1.answer, x2.answer]
    assert res["answer"]["gave_way"] == [[x1.answer, x2.answer]]
    assert a.plan["flipped"] == 0  # one set giving way is one flip, not two
    st.verify()
    up = st.undo_preview(a.answer, "ian")
    assert sorted(up["restored"]) == [x1.answer, x2.answer]
    st.undo(a.answer, "ian")
    assert all(st.evidence(x.answer)["status"] in ("applied", "noop") for x in (x1, x2))
    assert state_hash(st) == h
    st.verify()


def test_duplicated_same_on_the_path_is_one_link(tmp_path):
    st, d = scene3(tmp_path)
    s1 = st.commit([belong(st, d, 0, 1)], "ian")
    s2 = st.commit([belong(st, d, 0, 1, ka=(3,), kb=(4,))], "ana")  # other images, other author: the same statement
    assert st.evidence(s2.answer)["status"] == "noop"
    bc = st.commit([not_belong(st, d, 1, 2)], "ian")
    p = st.preview([belong(st, d, 0, 2)], "ben")
    [chain] = chains(p)
    [same] = [x for x in chain["links"] if x["relation"] == "same" and not x["new"]]
    assert ids(same) == [s1.answer, s2.answer] and [x["author"] for x in same["equivalent"]] == ["ian", "ana"]
    a = st.commit([belong(st, d, 0, 2)], "ben", give_way=[s1.answer])
    assert sorted(a.superseded) == [s1.answer, s2.answer] and same_identity(st, 0, 2)
    assert not same_identity(st, 0, 1) and st.evidence(bc.answer)["status"] in ("applied", "noop")
    # another person's statements: each is listed for review
    assert {o["evidence"] for o in st.overrides(other_only=True)} == {s1.answer, s2.answer}
    st.verify()
    st.undo(a.answer, "ben")
    assert same_identity(st, 0, 1) and not same_identity(st, 0, 2)
    st.verify()


def test_a_star_with_another_centre_is_equivalent(tmp_path):
    st, d = scene3(tmp_path)
    s1 = st.commit([{"action": "belong", "a": side(st, d, 0), "b": {"tracklets": [1, 2], "identity": None,
                                                                     "seen": [d[1][0], d[2][0]]}}], "u")
    s2 = st.commit([{"action": "belong", "a": side(st, d, 2), "b": {"tracklets": [0, 1], "identity": None,
                                                                     "seen": [d[0][0], d[1][0]]}}], "u")
    p = st.preview([not_belong(st, d, 0, 1)], "u")
    [item] = [i for i in p["against"] if i["kind"] == "statement"]
    assert item["evidence"] == s1.answer and [x["evidence"] for x in item["equivalent"]] == [s1.answer, s2.answer]


def test_two_genuinely_different_contradictions_are_two_items_in_order(tmp_path):
    st, d = scene3(tmp_path)
    st.commit([belong(st, d, 0, 1)], "ian")
    x1 = st.commit([not_belong(st, d, 1, 2)], "ian")
    st.commit([belong(st, d, 0, 3)], "ian")
    x3 = st.commit([not_belong(st, d, 3, 2)], "ian")
    p = st.preview([belong(st, d, 0, 2)], "ian")
    assert len(chains(p)) == 1 and p["needs_choice"]
    first = chains(p)[0]
    picked = [x["evidence"] for x in first["links"] if x["relation"] == "different" and not x["new"]][0]
    p2 = st.preview([belong(st, d, 0, 2)], "ian", give_way=[picked])
    c1, c2 = chains(p2)
    assert p2["needs_choice"] and c1["gives_way"] == [picked] and c2["gives_way"] == []
    assert set(c1["tracklets"]) != set(c2["tracklets"])  # visibly another contradiction: other tracklets
    other = x3.answer if picked == x1.answer else x1.answer
    with pytest.raises(NeedsChoice):
        st.commit([belong(st, d, 0, 2)], "ian", give_way=[picked])
    a = st.commit([belong(st, d, 0, 2)], "ian", give_way=[picked, other])
    assert sorted(a.superseded) == sorted([x1.answer, x3.answer]) and a.plan["gave_way"] == [[picked], [other]]
    st.verify()


def test_a_statement_that_says_more_is_not_equivalent(tmp_path):
    """not_belong({1}, {2}) and not_belong({1, 4}, {2}): giving the wider one way would also drop "4 is not 2", which the
    person did not judge - so they are two links, and the second contradiction is asked separately."""
    st, d = scene3(tmp_path)
    st.commit([belong(st, d, 0, 1)], "ian")
    x1 = st.commit([not_belong(st, d, 1, 2)], "ian")
    wide = st.commit([{"action": "not_belong", "a": {"tracklets": [1, 4], "identity": None,
                                                      "seen": [d[1][0], d[4][0]]}, "b": side(st, d, 2)}], "ian")
    p = st.preview([belong(st, d, 0, 2)], "ian")
    [chain] = chains(p)
    assert ids(chain["links"][-1]) in ([x1.answer], [wide.answer])
    p2 = st.preview([belong(st, d, 0, 2)], "ian", give_way=[x1.answer, wide.answer])
    assert not p2["needs_choice"] and sorted(p2["superseded"]) == [x1.answer, wide.answer]


def test_single_statement_obstacle_with_a_duplicate(tmp_path):
    st, d = scene3(tmp_path)
    s1 = st.commit([belong(st, d, 0, 1)], "ian")
    s2 = st.commit([belong(st, d, 0, 1)], "ian")
    p = st.preview([not_belong(st, d, 0, 1)], "ian")
    [item] = p["against"]
    assert item["kind"] == "statement" and [x["evidence"] for x in item["equivalent"]] == [s1.answer, s2.answer]
    assert p["needs_accept"]
    with pytest.raises(NeedsAccept):
        st.commit([not_belong(st, d, 0, 1)], "ian")
    a = st.commit([not_belong(st, d, 0, 1)], "ian", accept=[s2.answer])  # any member accepts the whole set
    assert sorted(a.superseded) == [s1.answer, s2.answer] and not same_identity(st, 0, 1)
    assert a.plan["flipped"] == 0
    # back again: the set counts as ONE earlier flip
    assert st.preview([belong(st, d, 0, 1)], "ian")["flipped"] == 2
    st.undo(a.answer, "ian")
    assert same_identity(st, 0, 1)
    # the prompt's cause may name either one
    p = st.preview([not_belong(st, d, 0, 1)], "ian", context={"cause": s2.answer})
    assert not p["needs_accept"]
    a = st.commit([not_belong(st, d, 0, 1)], "ian", context={"cause": s2.answer})
    assert sorted(a.superseded) == [s1.answer, s2.answer]
    st.verify()


def test_two_one_person_statements_over_a_cut_point_are_one_obstacle(tmp_path):
    st, d = scene3(tmp_path)
    o1 = st.commit([{"action": "one_object", "tracklet": 3, "seen": [d[3][1], d[3][8]]}], "ian")
    o2 = st.commit([{"action": "one_object", "tracklet": 3, "seen": [d[3][0], d[3][9]]}], "ana")
    p = st.preview([{"action": "cut", "tracklet": 3, "at": [d[3][5]]}], "ben")
    [item] = [i for i in p["against"] if i["kind"] == "statement"]
    assert [x["evidence"] for x in item["equivalent"]] == [o1.answer, o2.answer]
    a = st.commit([{"action": "cut", "tracklet": 3, "at": [d[3][5]]}], "ben", accept=[o1.answer])
    assert sorted(a.superseded) == [o1.answer, o2.answer]
    st.undo(a.answer, "ben")
    assert all(st.evidence(o.answer)["status"] == "applied" for o in (o1, o2))
    st.verify()


def test_machine_chain_with_a_duplicated_statement(tmp_path):
    st, d = make_tiny(tmp_path, [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9)], edges=[(0, 1, 0.9)])
    s1 = st.commit([belong(st, d, 1, 2)], "ian")
    s2 = st.commit([belong(st, d, 1, 2)], "ian")
    p = st.preview([not_belong(st, d, 0, 2)], "ian")
    [chain] = chains(p)
    assert chain["machine"] and chain["gives_way"] == "machine"
    [human] = [x for x in chain["links"] if x.get("machine") is None and not x["new"]]
    assert ids(human) == [s1.answer, s2.answer]
    a = st.commit([not_belong(st, d, 0, 2)], "ian", give_way=[s2.answer])
    assert sorted(a.superseded) == [s1.answer, s2.answer] and len(chains(a.plan)) == 1
    assert same_identity(st, 0, 1) and not same_identity(st, 0, 2) and not same_identity(st, 1, 2)
    st.verify()
    st.undo(a.answer, "ian")
    assert same_identity(st, 0, 1, 2)
    st.verify()

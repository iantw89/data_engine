"""The chain view's evidence (docs/REDESIGN.md 12.2): every link of a chain a preview returns carries what it was based
on - a person's statement with the detections that person SAW per side, the edit's own link with what is on the screen
now, a machine link with its rule, its strength in words, the rule's anchor pair and the grouping's measurements - or an
explicit reason, in words, why nothing can be shown. Throwaway accounts in a temporary data root."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from de2 import edits
from de2.grouping.rules import SIMULTANEOUS
from de2.state import State
from accounts import accounts, login
from synthetic import make_tiny
from test_web_edit import (CATALOG, PASSWORD, SPANS, apart, call, chain_ends_resolve, client, known, not_this,
                           same_as)


@pytest.fixture(autouse=True)
def _inline_follow_ups(monkeypatch):
    monkeypatch.setattr(edits.FollowUps, "background", False)


@pytest.fixture()
def rec(tmp_path: Path):
    data = tmp_path / "data"
    data.mkdir()
    with accounts(data) as book:
        book.add_user("boss", PASSWORD, "admin")
        book.add_user("ben", PASSWORD, "labeler")
        book.assign("tiny", "ben", by="boss")
    st, d = make_tiny(data, SPANS, edges=[(1, 2, 0.9)], name="tiny")
    return data, st, d


def every_link_explained(st, chain) -> None:
    """THE property: each link either shows evidence the page can draw or says why it cannot, in words."""
    for link in chain["links"]:
        b = link["basis"]
        assert b["kind"] in ("statement", "new", "machine"), b
        if b["available"]:
            dets = [x["det"] for s in b.get("sides", []) for x in s["seen"]] + [x["det"] for x in b.get("pair", [])]
            assert dets and all(0 <= x < st.n_det for x in dets), b
            assert b["reason"] is None
        else:
            assert b["reason"] and known(b["reason"]), b
        if b["kind"] == "machine":
            assert b["strength"] in ("strong", "fair", "weak") and b["rule"], b
            for x in b["also"]:
                assert x["rule"] and "cut" in x
        if b.get("measured"):
            assert known(b["measured"]["code"]), b["measured"]


def test_a_people_chain_shows_what_each_person_saw(rec):
    data, st, d = rec
    c = client(data)
    ab = call(c, "edit/commit", same_as(st, d, 0, 4, kx=2, ky=3, prompt="compare:1,2;3,4"))
    bc = call(c, "edit/commit", apart(st, d, 4, 3))
    cd = call(c, "edit/commit", same_as(st, d, 3, 5))
    p = call(c, "edit/preview", same_as(st, d, 0, 5, kx=6))
    [chain] = chain_ends_resolve(st, p)
    every_link_explained(st, chain)
    by_ev = {x["evidence"]: x for x in chain["links"]}
    first = by_ev[ab["answer"]]["basis"]
    assert first["origin"] == "compare" and first["author"] == "boss@example.com" and first["ts"]
    assert first["relation"] == "same" and first["said"]["code"] == "edit.said.belong"
    assert [[x["det"] for x in s["seen"]] for s in first["sides"]] == [[d[0][2]], [d[4][3]]]
    assert all(x["here"] for s in first["sides"] for x in s["seen"])  # both seen images lie in the link's two tracklets
    assert all(x["camera"] and x["t"] >= 0 for s in first["sides"] for x in s["seen"])
    assert by_ev[bc["answer"]]["basis"]["relation"] == "different" and by_ev[cd["answer"]]["basis"]["origin"] == "tool"
    new = by_ev[None]["basis"]
    assert new["kind"] == "new" and [[x["det"] for x in s["seen"]] for s in new["sides"]] == [[d[0][6]], [d[5][0]]]
    assert all(by_ev[e]["other_author"] is False for e in (ab["answer"], bc["answer"]))
    # another person's preview of the same chain: the links are someone else's
    ben = client(data, "ben")
    p2 = call(ben, "edit/preview", same_as(st, d, 0, 5, kx=6))
    [chain2] = chain_ends_resolve(st, p2)
    assert all(x["other_author"] for x in chain2["links"] if x["evidence"] is not None)


def test_an_imported_answer_says_so(rec):
    data, st, d = rec
    c = client(data)
    with st.lock:
        st.commit([{"action": "belong", "a": {"tracklets": [0], "identity": st.identity_of(0), "seen": [d[0][1]]},
                    "b": {"tracklets": [4], "identity": st.identity_of(4), "seen": [d[4][1]]}}], "ian",
                  source="import:human", context={"task_type": "cluster", "old_round": 12})
    call(c, "edit/commit", apart(st, d, 4, 3))
    call(c, "edit/commit", same_as(st, d, 3, 5))
    p = call(c, "edit/preview", same_as(st, d, 0, 5))
    [chain] = chain_ends_resolve(st, p)
    every_link_explained(st, chain)
    [imp] = [x["basis"] for x in chain["links"] if x["basis"].get("origin") == "import"]
    assert imp["author"] == "ian" and imp["task"] == "cluster" and imp["available"]


def test_retired_and_replaced_seen_detections_are_said_in_words(rec):
    data, st, d = rec
    c = client(data)
    ab = call(c, "edit/commit", same_as(st, d, 0, 4, kx=2, ky=3))
    bc = call(c, "edit/commit", apart(st, d, 4, 3, kx=5, ky=5))
    call(c, "edit/commit", same_as(st, d, 3, 5))
    st.change_detections(retire=[d[0][2], d[4][3]])  # both images ab saw are retired
    st.change_detections(update={"ids": [d[4][5]], "gen": [1]})  # one image bc saw is a new observation now
    p = call(c, "edit/preview", same_as(st, d, 0, 5, kx=7))
    [chain] = chain_ends_resolve(st, p)
    every_link_explained(st, chain)
    by_ev = {x["evidence"]: x["basis"] for x in chain["links"]}
    a = by_ev[ab["answer"]]
    assert not a["available"] and a["reason"] == "tools.chain.seen_missing" and a["missing"] == {"retired": 2}
    b = by_ev[bc["answer"]]
    assert b["available"] and b["missing"] == {"replaced": 1}
    assert [x["det"] for s in b["sides"] for x in s["seen"]] == [d[3][5]]


def test_after_a_cut_the_evidence_follows_the_parts(rec):
    """A chain through a part the answer itself cuts off: the link's seen images are marked as lying in that part."""
    data, st, d = rec
    c = client(data)
    call(c, "edit/commit", same_as(st, d, 0, 3))
    call(c, "edit/commit", same_as(st, d, 3, 5, ky=8))
    body = {"requests": [
        {"level": "tracklet", "action": "split", "targets": [5], "at": [d[5][5]], "seen": {"5": [d[5][8]]}},
        not_this(st, d, 5, 0, kt=8)]}
    p = call(c, "edit/preview", body)
    [chain] = chain_ends_resolve(st, p)
    every_link_explained(st, chain)
    [part] = [k for k, x in enumerate(chain["tracklets"]) if x.get("cut_from") is not None]
    strip = chain["tracklets"][part]["strip"]
    assert strip["tracklet"] == 5 and strip["part"] and strip["n"] == 10  # the whole tracklet as it is now
    assert strip["identity"] == st.identity_of(5)  # whose page holds it ("Split this tracklet instead" opens it there)
    link = [x for x in chain["links"] if part in (x["from"], x["to"]) and x["evidence"] is not None][0]
    seen = [x for s in link["basis"]["sides"] for x in s["seen"]]
    assert {x["det"]: x["here"] for x in seen}[d[5][8]] is True
    # and once committed with the cut and that link giving way, a later chain still resolves
    call(c, "edit/commit", {**body, "give_way": [link["evidence"]]})
    st.verify()


@pytest.mark.parametrize("rule", sorted(SIMULTANEOUS))
def test_machine_links_show_their_rule_pair_and_measurements(tmp_path: Path, monkeypatch, rule):
    """Tracklets 0..3 on four cameras; 0 and 1 linked by `rule` (measured by the grouping) and by a second rule whose
    measurements were not kept."""
    data = tmp_path / "data"
    data.mkdir()
    with accounts(data) as book:
        book.add_user("boss", PASSWORD, "admin")
    create = State.create

    def with_second_rule(ws, det, tl, x, medges, **kw):
        return create(ws, det, tl, x, list(medges) + [("recover", m[1], m[2], 0.4) for m in medges], **kw)

    monkeypatch.setattr(State, "create", with_second_rule)
    spans = [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9)] if SIMULTANEOUS[rule] else \
        [(0, 0, 9), (1, 12, 20), (2, 12, 20), (3, 0, 9)]
    st, d = make_tiny(data, spans, edges=[(0, 1, 0.9)], name="tiny", rule=rule)
    monkeypatch.setattr(State, "create", create)
    measures = {"autofit": {"common": 40, "seconds": 4.0}, "geometry": {"n": 40, "n2": 36, "n1": 30, "cell": 1},
                "colocated": {"median_m": 0.21, "p80_m": 0.3, "instants": 33},
                "handoff": {"distance_m": 0.42, "gap_s": 0.3}, "attach": {"n_match": 12, "n_compared": 14},
                "continuation": {"distance_m": 0.8, "gap_s": 1.2, "how": "same spot, nobody else there"}}[rule]
    out = Path(st.ws.root) / "grouping"
    out.mkdir(parents=True, exist_ok=True)
    (out / "links.json").write_text(json.dumps([{"rule": rule, "a": d[0][-1], "b": d[1][0], "score": 0.9, "round": 0,
                                                  "measures": measures, "why": "..."}]), encoding="utf-8")
    c = client(data)
    call(c, "edit/commit", same_as(st, d, 1, 2))
    p = call(c, "edit/preview", not_this(st, d, 2, 0))
    [chain] = chain_ends_resolve(st, p)
    every_link_explained(st, chain)
    [m] = [x["basis"] for x in chain["links"] if x["machine"]]
    assert m["kind"] == "machine" and m["available"] and m["strength"] == "strong"
    assert m["simultaneous"] is SIMULTANEOUS[rule] and {x["det"] for x in m["pair"]} == {d[0][-1], d[1][0]}
    assert [x["t"] for x in m["pair"]] == sorted(x["t"] for x in m["pair"])  # earlier first (last seen, first seen)
    assert m["measured"]["code"] == f"tools.chain.measured.{rule}" and known(m["measured"]["code"])
    if rule == "continuation":
        assert m["measured"]["values"]["how"] == "spot"
    if not SIMULTANEOUS[rule]:
        assert m["gap_s"] == pytest.approx((spans[1][1] - spans[0][2]) / 10.0)
    [also] = m["also"]
    assert also["rule"] == "recover" and also["measured"] is None and also["strength"] == "weak" and also["cut"]
    assert "score" not in json.dumps(chain)


def test_every_reason_and_rule_has_words():
    for key in ("tools.chain.no_statement", "tools.chain.seen_missing", "tools.chain.seen_none",
                "tools.chain.new_screen", "tools.chain.edge_gone", "tools.chain.pair_missing"):
        assert known(key), key
    for rule in list(SIMULTANEOUS) + ["import_assoc", "import_link", "recover", "machine"]:
        assert known(f"tools.chain.rule.{rule}"), rule
    for rule in SIMULTANEOUS:
        assert known(f"tools.chain.measured.{rule}"), rule
    for key, v in CATALOG.items():
        if key.startswith("tools.chain."):
            assert v.get("en") and v.get("es"), key


def test_equivalent_answers_are_one_link_and_give_way_together(rec):
    """The owner's report (golden, answer 905): two byte-identical imported "not the same" answers made a second,
    identical conflict box. Equivalent statements (12.9) are ONE link: each author and time listed, the other one's
    evidence in the basis, any id accepted in give_way, all of them superseded, counted as one earlier answer."""
    data, st, d = rec
    c = client(data)
    ab = call(c, "edit/commit", same_as(st, d, 0, 4))
    dup = []
    for _ in range(2):
        with st.lock:
            a = st.commit([{"action": "not_belong", "a": {"tracklets": [4], "identity": st.identity_of(4),
                                                           "seen": [d[4][1]]},
                            "b": {"tracklets": [3], "identity": st.identity_of(3), "seen": [d[3][1]]}}], "ian",
                          source="import:human", context={"task_type": "cluster"})
        dup.append(a.answer)
    call(c, "edit/commit", same_as(st, d, 3, 5))
    p = call(c, "edit/preview", same_as(st, d, 0, 5))
    [chain] = chain_ends_resolve(st, p)
    every_link_explained(st, chain)
    [link] = [x for x in chain["links"] if x["evidence"] in dup]
    assert link["evidence"] == dup[0] and [x["evidence"] for x in link["equivalent"]] == dup
    assert [x["author"] for x in link["equivalent"]] == ["ian", "ian"] and all(x["ts"] for x in link["equivalent"])
    assert link["other_author"] and all(x["other_author"] for x in link["equivalent"])
    [other] = link["basis"]["others"]
    assert other["origin"] == "import" and other["author"] == "ian" and other["available"]
    assert sum(1 for x in chain["links"] if x["evidence"] == ab["answer"]) == 1
    p2 = call(c, "edit/preview", same_as(st, d, 0, 5, give_way=[dup[1]]))  # the page may send any of them
    assert not p2["needs_choice"] and len([i for i in p2["against"] if i["kind"] == "chain"]) == 1
    out = call(c, "edit/commit", same_as(st, d, 0, 5, give_way=[dup[1]]))
    assert sorted(x["evidence"] for x in out["superseded"]) == dup and out["gave_way"] == [dup]
    assert {"code": "edit.note.replaced_repeated", "values": {"count": 1, "statements": 2}} in out["notes"]
    assert all(known(n["code"]) for n in out["notes"])
    r = c.get(f"/api/r/tiny/edit/undo-preview?answers={out['answer']}")
    [pv] = r.json()["previews"]
    assert pv["possible"] and pv["restored"] == 1 and pv["sentence"]["values"]["restored"] == 1
    # said with the plural mechanism: "1 earlier answer", never "1 earlier answers"
    assert pv["sentence"]["values"]["count"] == 1 and "edit.undo_would.one" in CATALOG
    assert "answers" not in CATALOG["edit.undo_would.one"]["en"] and "answers" in CATALOG["edit.undo_would.other"]["en"]
    u = call(c, "edit/undo", {"answer": out["answer"]})
    assert u["result"]["values"]["restored"] == 1 and u["result"]["values"]["count"] == 1 and len(u["restored"]) == 2
    assert all(st.evidence(x)["status"] in ("applied", "noop") for x in dup)

"""The edit tools' routes (de2/web/api_edit.py) over HTTP: the catalogue from every context, the four rows of the 12.2
table, multi-select answers and undo, stale pages, unusable verdicts, prompts, role scoping and what a labeler sees.
Accounts are throwaway ones in a temporary data root."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from de2 import edits, publish, questions
from de2.questions import Engine
from de2.state import UNUSABLE, State
from de2.web.app import STATIC, create_app
from accounts import accounts, login
from synthetic import make_scene, make_tiny, state_hash
from test_questions import fake_links
from de2.workspace import Workspace

PASSWORD = "correct horse battery"
POST = {"X-Requested-With": "de2"}
CATALOG = json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))
SPANS = [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9), (0, 20, 29), (1, 20, 29)]


def known(code: str) -> bool:
    return code in CATALOG or f"{code}.other" in CATALOG


@pytest.fixture(autouse=True)
def _inline_follow_ups(monkeypatch):
    monkeypatch.setattr(edits.FollowUps, "background", False)


@pytest.fixture()
def rec(tmp_path: Path):
    data = tmp_path / "data"
    data.mkdir()
    with accounts(data) as book:
        book.add_user("boss", PASSWORD, "admin")
        book.add_user("ana", PASSWORD, "labeler", language="es")
        book.add_user("ben", PASSWORD, "labeler")
        book.assign("tiny", "ana", by="boss")
    st, d = make_tiny(data, SPANS, edges=[(1, 2, 0.9)], name="tiny")
    make_tiny(data, SPANS, name="other")
    return data, st, d


def client(data: Path, who: str = "boss") -> TestClient:
    c = TestClient(create_app(data), follow_redirects=False)
    r = login(c, who)
    assert r.status_code == 200, r.text
    return c


def call(c, route, body, status=200, ds="tiny"):
    r = c.post(f"/api/r/{ds}/{route}", json=body, headers=POST)
    assert r.status_code == status, (route, r.status_code, r.text)
    out = r.json()
    if status != 200:
        assert set(out) == {"code", "values"} and known(out["code"]), out
    return out


def side(st, d, t, k=0):
    return {"level": "identity", "targets": [st.identity_of(t)], "seen": [d[t][k]]}


def same_as(st, d, x, y, kx=0, ky=0, **top):
    return {"level": "identity", "action": "same_as", "targets": [st.identity_of(x)], "seen": [d[x][kx]],
            "other": {"identity": st.identity_of(y), "seen": [d[y][ky]]}, **top}


def apart(st, d, x, y, kx=0, ky=0, **top):
    return {"level": "identity", "action": "apart", "targets": [st.identity_of(x)], "seen": [d[x][kx]],
            "other": {"identity": st.identity_of(y), "seen": [d[y][ky]]}, **top}


def not_this(st, d, t, other, kt=0, ko=0, **top):
    """Tracklet t is not the person it is in (with tracklet `other`, seen at its ko-th detection)."""
    return {"level": "tracklet", "action": "not_this", "targets": [t], "seen": {str(t): [d[t][kt]]},
            "identity": st.identity_of(t), "rest": [d[other][ko]], "card": [d[other][ko]], **top}


def no_internals(payload) -> None:
    text = json.dumps(payload)
    assert '"score"' not in text and '"details"' not in text and '"p":' not in text, text[:400]
    assert not re.search(r"[A-Za-z]:\\\\|/home/|/Users/|\.npz|\.sqlite", text), text[:400]


# --------------------------------------------------------------------------- catalogue
def test_catalogue_is_the_same_from_every_context(rec):
    data, st, d = rec
    boss, ana = client(data), client(data, "ana")
    a = boss.get("/api/r/tiny/edit/catalogue").json()
    b = ana.get("/api/r/tiny/edit/catalogue").json()
    c = boss.get("/api/r/other/edit/catalogue").json()
    assert a == b == c == json.loads(json.dumps(edits.catalogue()))
    for lv in a["levels"]:
        assert all(known(x["label"]) for x in a["actions"][lv])


# --------------------------------------------------------------------------- the 12.2 table
def test_nothing_against_applies_and_preview_changes_nothing(rec):
    data, st, d = rec
    c = client(data)
    h = state_hash(st)
    p = call(c, "edit/preview", same_as(st, d, 0, 1))
    assert state_hash(st) == h and p["against"] == [] and p["effect"]["dets"] == 10 and p["effect"]["merged"] == 1
    assert p["sentence"]["code"] == "edit.effect.same_as" and known(p["sentence"]["code"])
    out = call(c, "edit/commit", same_as(st, d, 0, 1))
    assert out["answer"] and out["result"]["code"] == "edit.result.same_as" and st.identity_of(0) == st.identity_of(1)


def test_the_state_version_moves_with_every_commit_and_undo_and_never_with_a_preview(rec):
    """GET epoch: what a page watches to notice a change made elsewhere (kit.js, the change bus). A labeler of the
    recording reads it; it moves with every commit and undo and never with a preview - a page that re-read after its
    own preview would ask again for ever."""
    data, st, d = rec
    ana, ben = client(data, "ana"), client(data, "ben")
    version = lambda: ana.get("/api/r/tiny/epoch").json()["version"]  # noqa: E731
    v0 = version()
    call(ana, "edit/preview", same_as(st, d, 0, 1))
    assert version() == v0
    out = call(ana, "edit/commit", same_as(st, d, 0, 1))
    v1 = version()
    assert v1 != v0
    call(ana, "edit/undo", {"answer": out["answer"]})
    assert version() not in (v0, v1)
    assert ben.get("/api/r/tiny/epoch").status_code == 404  # not assigned to ben: as every route of the recording


def test_direct_override_needs_accept_then_supersedes_and_undo_restores(rec):
    data, st, d = rec
    c = client(data)
    first = call(c, "edit/commit", same_as(st, d, 0, 4))
    h = state_hash(st)
    body = not_this(st, d, 0, 4)
    p = call(c, "edit/preview", body)
    [item] = [i for i in p["against"] if i["kind"] == "statement"]
    assert item["evidence"] == first["answer"] and item["author"] == "boss@example.com" and item["ts"]
    assert item["said"]["code"] == "edit.said.belong" and {x["det"] for x in item["seen"]} == {d[0][0], d[4][0]}
    assert p["needs_accept"] and p["accept"] == [first["answer"]] and not item["differing_views"]
    refused = call(c, "edit/commit", body, 409)
    assert refused["code"] == "edit.needs_accept" and refused["values"]["preview"]["against"][0]["evidence"] == \
        first["answer"]
    assert state_hash(st) == h
    out = call(c, "edit/commit", {**body, "accept": p["accept"]})
    assert [s["evidence"] for s in out["superseded"]] == [first["answer"]]
    assert st.evidence(first["answer"])["status"] == "superseded" and st.identity_of(0) != st.identity_of(4)
    u = call(c, "edit/undo", {"answer": out["answer"]})
    assert [r["evidence"] for r in u["restored"]] == [first["answer"]] and state_hash(st) == h
    assert st.evidence(first["answer"])["status"] == "applied"
    st.verify()


def test_differing_views_offers_the_split(rec):
    data, st, d = rec
    c = client(data)
    first = call(c, "edit/commit", same_as(st, d, 0, 4, kx=1))  # saw tracklet 0 at its 2nd detection
    p = call(c, "edit/preview", not_this(st, d, 0, 4, kt=8))  # now sees it at its 9th
    [item] = [i for i in p["against"] if i["kind"] == "statement"]
    assert item["differing_views"] and item["offer_split"]["tracklet"] == 0
    assert item["offer_split"]["between"] == [d[0][8], d[0][1]] and item["offer_split"]["camera"] == "cam0"
    # the split first, then the new statement: both hold, nothing superseded (one answer)
    out = call(c, "edit/commit", {"requests": [
        {"level": "tracklet", "action": "split", "targets": [0], "at": [d[0][5]], "seen": {"0": [d[0][1], d[0][8]]}},
        not_this(st, d, 0, 4, kt=8)]})
    assert out["superseded"] == [] and st.evidence(first["answer"])["status"] == "applied"
    assert st.identity_of(0) == st.identity_of(4) != st.identity_of(st.tracklet_of_det(d[0][8]))
    st.verify()


def test_chain_needs_give_way(rec):
    data, st, d = rec
    c = client(data)
    ab = call(c, "edit/commit", same_as(st, d, 0, 4))
    bc = call(c, "edit/commit", apart(st, d, 4, 3))
    cd = call(c, "edit/commit", same_as(st, d, 3, 5))
    h = state_hash(st)
    body = same_as(st, d, 0, 5)
    p = call(c, "edit/preview", body)
    [chain] = [i for i in p["against"] if i["kind"] == "chain"]
    assert p["needs_choice"] and p["blocked"]
    ids = [x["evidence"] for x in chain["links"]]
    assert set(ids) == {ab["answer"], bc["answer"], cd["answer"], None}
    assert all(len(t["dets"]) >= 1 and t["camera"] for t in chain["tracklets"])
    assert [x["may_give_way"] for x in chain["links"]] == [x["evidence"] is not None for x in chain["links"]]
    assert chain["links"][-1]["relation"] == "different" and all(x["from"] == k for k, x in enumerate(chain["links"]))
    assert call(c, "edit/commit", {**body, "accept": True}, 409)["code"] == "edit.needs_choice"
    assert state_hash(st) == h
    chain_ends_resolve(st, p)
    out = call(c, "edit/commit", {**body, "give_way": [bc["answer"]]})
    assert [s["evidence"] for s in out["superseded"]] == [bc["answer"]]
    assert st.identity_of(0) == st.identity_of(3) == st.identity_of(5)
    st.verify()
    # a withdrawn statement (bc, superseded just now) is never a link of a later chain: only statements in force
    p = call(c, "edit/preview", not_this(st, d, 4, 3))
    [chain] = chain_ends_resolve(st, p)
    ids = [x["evidence"] for x in chain["links"] if x["evidence"] is not None]
    assert bc["answer"] not in ids and ids and all(st.evidence(i)["status"] == "applied" for i in ids)


# ------------------------------------------------------------------- the chain panel: every link has two ends to show
def chain_ends_resolve(st, p) -> list:
    """Every chain the preview returns is a cycle the page can draw with both ends of every link visible: link k joins
    tracklets[k] and tracklets[(k+1) % n] (the last one back to the first), and every tracklet is something the page
    can show - its camera, time and images - as it is inside the answer: a tracklet that exists now, or a part the
    answer itself cuts off (cut_from: its images are in that tracklet now)."""
    chains = [i for i in p["against"] if i["kind"] == "chain"]
    for ch in chains:
        n = len(ch["tracklets"])
        assert n >= 2 and len(ch["links"]) == n
        assert [(x["from"], x["to"]) for x in ch["links"]] == [(k, (k + 1) % n) for k in range(n)]
        assert ch["links"][-1]["to"] == 0 and ch["links"][-1]["relation"] == "different"
        for tl in ch["tracklets"]:
            assert tl["camera"] and tl["t0"] is not None and tl["dets"], tl
            assert all(0 <= x["det"] < st.n_det and x["camera"] == tl["camera"] for x in tl["dets"]), tl
            now = {st.tracklet_of_det(x["det"]) for x in tl["dets"]}
            if tl.get("cut_from") is None:
                assert st.has_tracklet(tl["tracklet"]) and now == {tl["tracklet"]}, tl
            else:
                assert not st.has_tracklet(tl["tracklet"]) and now == {tl["cut_from"]}, tl
        for x in ch["links"]:
            if x["machine"]:
                assert x["rule"] and all(y["rule"] for y in x["also"])
            else:
                assert x["also"] == [] and (x["new"] or x["evidence"] is not None)
    return chains


def test_chain_through_a_part_the_answer_cuts_off(rec):
    """One answer: split tracklet 5 and say its later part (seen by an earlier 'same' with 3) is not this person, seen
    with 0 (0 = 3 by another answer). The chain runs through that later part, which exists only inside the answer: the
    preview is rolled back before the page's description is made, so it came back with no camera, time or image."""
    data, st, d = rec
    c = client(data)
    call(c, "edit/commit", same_as(st, d, 0, 3))
    call(c, "edit/commit", same_as(st, d, 3, 5, ky=8))
    body = {"requests": [
        {"level": "tracklet", "action": "split", "targets": [5], "at": [d[5][5]], "seen": {"5": [d[5][8]]}},
        not_this(st, d, 5, 0, kt=8)]}
    p = call(c, "edit/preview", body)
    [chain] = chain_ends_resolve(st, p)
    cut = [x for x in chain["tracklets"] if x.get("cut_from") is not None]
    assert len(cut) == 1 and cut[0]["cut_from"] == 5 and cut[0]["t0"] == 25
    assert {x["det"] for x in cut[0]["dets"]} <= set(d[5][5:])
    refused = call(c, "edit/commit", body, 409)  # the refused commit carries the same, fresh preview
    chain_ends_resolve(st, refused["values"]["preview"])


@pytest.fixture()
def two_rules(tmp_path: Path, monkeypatch):
    """Tracklets 0..3 at one time on four cameras; 0 and 1 linked by TWO machine rules (link and geometry)."""
    data = tmp_path / "data"
    data.mkdir()
    with accounts(data) as book:
        book.add_user("boss", PASSWORD, "admin")
    create = State.create

    def with_second_rule(ws, det, tl, x, medges, **kw):
        return create(ws, det, tl, x, list(medges) + [("geometry", m[1], m[2], 0.7) for m in medges], **kw)

    monkeypatch.setattr(State, "create", with_second_rule)
    st, d = make_tiny(data, [(0, 0, 9), (1, 0, 9), (2, 0, 9), (3, 0, 9)], edges=[(0, 1, 0.9)], name="tiny")
    monkeypatch.setattr(State, "create", create)
    return data, st, d


def test_machine_chain_says_the_other_rules_between_one_pair(two_rules):
    data, st, d = two_rules
    c = client(data)
    call(c, "edit/commit", same_as(st, d, 1, 2))
    p = call(c, "edit/preview", not_this(st, d, 2, 0))
    [chain] = chain_ends_resolve(st, p)
    assert chain["machine"]
    [m] = [x for x in chain["links"] if x["machine"]]
    assert {m["rule"]} | {y["rule"] for y in m["also"]} == {"link", "geometry"} and len(m["also"]) == 1
    assert m["cut"] and all(y["cut"] for y in m["also"])  # both give way: the person sees two links go, not one
    assert p["machine"]["cut"] == 2 and "score" not in json.dumps(chain)


def test_geometry_needs_accept(rec):
    data, st, d = rec
    c = client(data)
    State.checks.append(lambda s, ta, tb: {"kind": "seen_apart", "detail": {
        "t": 3, "instants": 7, "distance_m": 1.4, "example": {"a": [d[0][3]], "b": [d[1][3]]}}}
        if 1 in ta + tb else None)
    p = call(c, "edit/preview", same_as(st, d, 0, 1))
    [g] = p["against"]
    assert g["kind"] == "geometry" and g["sentence"] == {"code": "edit.geometry.seen_apart",
                                                         "values": {"instants": 7, "distance_m": 1.4}}
    assert g["t"] == 3 and [x["det"] for x in g["dets"]] == [d[0][3], d[1][3]] and p["accept"] == ["geometry"]
    assert call(c, "edit/commit", same_as(st, d, 0, 1), 409)["code"] == "edit.needs_accept"
    call(c, "edit/commit", {**same_as(st, d, 0, 1), "accept": ["geometry"]})
    assert st.identity_of(0) == st.identity_of(1)


# --------------------------------------------------------------------------- multi-select, stale, verdicts
def test_multi_select_not_this_is_one_answer_with_one_undo(rec):
    data, st, d = rec
    c = client(data, "ana")
    call(c, "edit/commit", same_as(st, d, 0, 1))
    call(c, "edit/commit", same_as(st, d, 1, 3))
    x = st.identity_of(0)
    h = state_hash(st)
    body = {"level": "tracklet", "action": "not_this", "targets": [0, 2], "seen": {"0": [d[0][2]], "2": [d[2][2]]},
            "identity": x, "rest": [d[1][2], d[3][2]], "card": [d[1][2], d[3][2]]}
    p = call(c, "edit/preview", body)
    assert p["needs_accept"] and {i["kind"] for i in p["against"]} == {"statement"}  # the two earlier answers
    out = call(c, "edit/commit", {**body, "accept": p["accept"]})
    rows = [r for r in st.log(limit=20) if r["answer"] == out["answer"]]
    assert len(rows) == 1 and rows[0]["kind"] == "member"
    assert st.identity_of(1) == st.identity_of(3) and st.identity_of(0) not in (None, st.identity_of(1))
    no_internals(out)
    call(c, "edit/undo", {"answer": out["answer"]})
    assert state_hash(st) == h
    st.verify()


def test_a_stale_page_is_refused(rec):
    data, st, d = rec
    c = client(data)
    x = st.identity_of(1)
    page = {"level": "tracklet", "action": "not_this", "targets": [2], "seen": {"2": [d[2][8]]}, "identity": x,
            "rest": [d[1][0]], "card": [d[1][0]]}
    call(c, "edit/commit", {"level": "tracklet", "action": "split", "targets": [2], "at": [d[2][5]]})
    r = call(c, "edit/preview", page, 409)
    assert r["code"] == "edit.stale"
    assert call(c, "edit/commit", page, 409)["code"] == "edit.stale"
    assert call(c, "edit/commit", {"level": "tracklet", "action": "bogus", "targets": [1]}, 422)["code"] == \
        "edit.unknown_action"
    assert call(c, "edit/commit", {"level": "identity", "action": "same_as", "targets": [x]}, 422)["code"] == \
        "edit.needs_other"


def test_unusable_verdict_applies_at_once_and_leaves_publication(rec):
    data, st, d = rec
    c = client(data, "ana")
    out = call(c, "edit/commit", {"level": "detection", "action": "unusable", "targets": d[1]})
    assert out["answer"] and out["result"] == {"code": "edit.result.verdict.unusable", "values": {"count": 10}}
    assert all(st.flags[x] == UNUSABLE for x in d[1]) and st.identity_of(1) is None
    kept, _atom, _ident = publish._row_tables(st, np.arange(d[1][0], d[1][0] + 10))
    assert not kept.any()
    call(c, "edit/undo", {"answer": out["answer"]})
    assert not st.flags[d[1]].any() and st.identity_of(1) == st.identity_of(2)


# --------------------------------------------------------------------------- reads
def test_reads_of_the_folded_layer(rec):
    data, st, d = rec
    c = client(data, "ana")
    a = call(c, "edit/commit", same_as(st, d, 0, 1))
    x = st.identity_of(1)
    v = c.get(f"/api/r/tiny/edit/person/{x}?per=3").json()
    assert v["person"]["id"] == x and v["tracks"][0]["cameras"]
    assert all(len(t["samples"]) == 3 and {"det", "camera", "t"} <= set(t["samples"][0])
               for cam in v["tracks"][0]["cameras"] for t in cam["tracklets"])
    about = c.get("/api/r/tiny/edit/about?tracklets=0").json()["statements"]
    assert [s["evidence"] for s in about] == [a["answer"]] and about[0]["mine"]
    assert c.get(f"/api/r/tiny/edit/about?identity={x}").json()["statements"][0]["evidence"] == a["answer"]
    r = c.get("/api/r/tiny/edit/reasons?tracklet=1").json()
    assert r["machine"] and r["people"]["code"] == "edit.reason.people"
    f = c.get(f"/api/r/tiny/edit/follow-up?answer={a['answer']}").json()
    assert {k: f[k] for k in ("answer", "pending", "groups")} == {"answer": a["answer"], "pending": False, "groups": []}
    assert f["same_time"]["pending"] is False  # the same-time pass after the answer (docs/REDESIGN.md 14) is part of it
    assert c.get("/api/r/tiny/edit/follow-up?answer=999999").json()["code"] == "edit.unknown_answer"
    se = c.get(f"/api/r/tiny/edit/someone-else?det={d[2][3]}").json()
    assert se["tracklet"] == 2 and se["split_first"] is False
    items = c.get("/api/r/tiny/edit/split-suggest?tracklets=1,2").json()["items"]
    assert {i["tracklet"] for i in items} == {1, 2}
    for payload in (v, about, r, se, items):
        no_internals(payload)
    assert c.get("/api/r/tiny/edit/person/999").status_code == 404


# --------------------------------------------------------------------------- roles
def test_role_scoping(rec):
    data, st, d = rec
    boss, ana, ben = client(data), client(data, "ana"), client(data, "ben")
    out = call(ana, "edit/commit", same_as(st, d, 0, 1))
    assert ana.get("/api/r/other/edit/catalogue").status_code == 404  # not her recording
    assert ben.get("/api/r/tiny/edit/catalogue").status_code == 404
    r = ana.get("/api/r/tiny/edit/overrides")
    assert r.status_code == 403 and r.json()["code"] == "auth.admin_only"
    assert boss.get("/api/r/tiny/edit/overrides").json()["overrides"] == []
    with accounts(data) as book:  # give the recording to ben: he may not undo ana's answer, the admin may
        book.assign("tiny", "ben", by="boss")
    assert call(ben, "edit/undo", {"answer": out["answer"]}, 403)["code"] == "edit.not_yours"
    call(boss, "edit/undo", {"answer": out["answer"]})
    p = call(ana, "edit/preview", same_as(st, d, 0, 1), 404)
    assert p["code"] == "recording.unknown"
    for route in ("edit/preview", "edit/commit", "edit/undo", "prompt/skip", "prompt/unsure"):
        r = ben.post(f"/api/r/tiny/{route}", json={}, headers=POST)
        assert r.status_code != 403, route  # reachable by a labeler (the body is what is wrong)
    assert ben.post("/api/r/tiny/edit/commit", json={}).status_code == 403  # no X-Requested-With


def test_override_of_another_person_is_listed_for_review(rec):
    data, st, d = rec
    ana, boss = client(data, "ana"), client(data)
    first = call(ana, "edit/commit", same_as(st, d, 0, 4))
    p = call(boss, "edit/preview", not_this(st, d, 0, 4))
    assert {"kind": "other_author", "evidence": first["answer"], "author": "ana@example.com"} in p["against"]
    assert [i for i in p["against"] if i["kind"] == "statement"][0]["other_author"]
    out = call(boss, "edit/commit", {**not_this(st, d, 0, 4), "accept": True})
    [o] = boss.get("/api/r/tiny/edit/overrides?other_only=true").json()["overrides"]
    assert (o["evidence"], o["by"], o["author"], o["by_author"]) == (first["answer"], out["answer"], "ana@example.com", "boss@example.com")


# --------------------------------------------------------------------------- prompts
@pytest.fixture()
def prompts(tmp_path: Path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    with accounts(data) as book:
        book.add_user("boss", PASSWORD, "admin")
        book.add_user("ana", PASSWORD, "labeler")
        book.assign("syn", "ana", by="boss")
    scene = make_scene(seed=3, n_people=5)
    st = State.create(Workspace("syn", data / "syn"), scene.det, scene.tracklet_of, scene.tracklets, (),
                      source={"synthetic": True})
    monkeypatch.setattr(questions, "_links", fake_links(scene.truth))
    monkeypatch.setattr(questions, "_attach", lambda st, tl: [])
    monkeypatch.setattr(Engine, "background", False)
    Engine.of(st).warm()
    return data, st, scene.truth


def test_prompts_over_http(prompts):
    data, st, truth = prompts
    ana, boss = client(data, "ana"), client(data)
    r = ana.get("/api/r/syn/prompt/next").json()
    assert r["ready"] and r["prompt"]["kind"] == "compare" and "details" not in r["prompt"]
    p = r["prompt"]
    assert known(p["sentence"]["code"]) and p["tool"] == "identity"
    assert {"det", "camera", "t"} == set(p["targets"]["seen"][0]) and p["targets"]["candidates"][0]["seen"]
    no_internals(r["prompt"])
    assert "details" in boss.get("/api/r/syn/prompt/next").json()["prompt"]
    s = call(ana, "prompt/unsure", {"prompt": p["id"], "candidates": [1]}, ds="syn")
    assert s["asked"] and s["ready"]
    s2 = call(ana, "prompt/skip", {"prompt": p["id"]}, ds="syn")
    assert s2["prompt"] is None or s2["prompt"]["id"] != p["id"]
    assert call(ana, "prompt/skip", {"prompt": "conflict:3"}, 422, ds="syn")["code"] == "edit.bad_request"


def test_getting_ready_does_not_block(prompts, monkeypatch):
    data, st, truth = prompts
    import threading
    gate = threading.Event()
    st.derived.drop("questions.engine")
    monkeypatch.setattr(questions, "_warm_geometry", lambda s: gate.wait(10))
    monkeypatch.setattr(Engine, "background", True)
    try:
        r = client(data, "ana").get("/api/r/syn/prompt/next").json()
        assert r["ready"] is False and r["prompt"] is None and r["status"]["stage"] in ("waiting", "geometry")
    finally:
        gate.set()


def test_each_prompt_kind_answered_over_http_with_undo(prompts):
    """The Work page's answers: a compare answered as one batch (same / not the same / not sure), a person prompt, a
    change prompt by id (prompt/show), skip, not sure, and undo - all through edit/* with the prompt's id."""
    data, st, truth = prompts
    ana = client(data, "ana")
    p = ana.get("/api/r/syn/prompt/next").json()["prompt"]
    assert p["kind"] == "compare" and p["sentence"]["values"]["count"] == len(p["targets"]["candidates"])
    ref = p["targets"]
    reqs = []
    for k, c in enumerate(ref["candidates"]):
        same = truth.person_of_det[c["seen"][0]["det"]] == truth.person_of_det[ref["seen"][0]["det"]]
        action = "not_sure" if k == 2 else ("same_as" if same else "apart")
        reqs.append({"level": "identity", "action": action, "targets": [c["identity"]], "seen": [d["det"] for d in c["seen"]],
                     "other": {"identity": ref["identity"], "seen": [d["det"] for d in ref["seen"]]}})
    out = call(ana, "edit/commit", {"requests": reqs, "prompt": p["id"], "accept": True}, ds="syn")
    assert out["answer"] and out["asked"] and out["prompt"] == p["id"]
    nxt = ana.get("/api/r/syn/prompt/next").json()["prompt"]
    assert nxt is None or nxt["id"] != p["id"]
    shown = ana.get(f"/api/r/syn/prompt/show?id={p['id']}")
    assert shown.status_code in (200, 409)                                     # answered: maybe stale now
    call(ana, "edit/undo", {"answer": out["answer"]}, ds="syn")
    # a change prompt by id: a long tracklet, cut at its middle
    t = max((x for x in st._tracklets), key=lambda x: len(st.dets_of(x)))
    d = st.dets_of(t)
    pid = f"change:{int(d[0])},{int(d[-1])},{int(d[len(d) // 2])}"
    ch = ana.get(f"/api/r/syn/prompt/show?id={pid}").json()["prompt"]
    assert ch["kind"] == "change" and ch["focus"]["at"]["det"] == int(d[len(d) // 2])
    out = call(ana, "edit/commit", {"level": "tracklet", "action": "split", "targets": [t], "prompt": pid,
                                    "seen": {str(t): [int(d[0]), int(d[len(d) // 2])]}, "at": [int(d[len(d) // 2])],
                                    "identity": st.identity_of(t), "rest": [],
                                    "parts": [{"paint": "A", "seen": [int(d[0])]}, {"paint": "B", "seen": [int(d[len(d) // 2])]}],
                                    "paints": {"A": {"kind": "stays"}, "B": {"kind": "unknown"}}, "accept": True}, ds="syn")
    assert out["answer"] and st.tracklet_of[d[0]] != st.tracklet_of[d[-1]]
    call(ana, "edit/undo", {"answer": out["answer"]}, ds="syn")
    assert call(ana, "prompt/skip", {"prompt": pid}, ds="syn")["asked"]
    assert ana.get("/api/r/syn/prompt/show?id=nonsense").status_code == 422
    st.verify()


def test_every_action_a_page_sends_is_in_the_catalogue():
    """Every (level, action) the pages' code sends to edit/* - Person, People, Work and the tools - is a catalogue
    action with exactly one server implementation."""
    import re as _re
    found = set()
    for path in (STATIC / "tools").glob("*.js"):
        found |= set(_re.findall(r"level: '(\w+)', action: '(\w+)'", path.read_text(encoding="utf-8")))
    for name in ("person", "people", "work"):
        found |= set(_re.findall(r"level: '(\w+)', action: '?(\w+)'?", (STATIC / "pages" / f"{name}.js").read_text(encoding="utf-8")))
    found = {(lv, a) for lv, a in found if a not in ("action", "verdict")}
    assert len(found) >= 8
    assert found <= set(edits.HANDLERS), sorted(found - set(edits.HANDLERS))
    assert set(edits.HANDLERS) == set(edits.STATE_ACTIONS)


# --------------------------------------------------------------------------- "Someone else" (someone.js) and a compare
def test_a_compare_card_shows_what_the_person_is_now_after_a_move_inside_it(rec):
    """Rule 2 (docs/REDESIGN.md 12.7): nothing about an image flagged "someone else" outlives its edit. A card's
    odd tracklet moved away inside a compare prompt: the prompt, asked again (prompt/status), shows the candidate as
    it is now - never the moved images - and a later "same" sees only what the card shows; there is no flagged list."""
    data, st, d = rec
    c = client(data)
    cand, ref = st.identity_of(1), st.identity_of(0)
    assert st.identity_of(2) == cand                                            # tracklet 2 is the odd one in the card
    pid = f"compare:{d[0][0]},{d[0][5]};{d[1][0]},{d[1][5]},{d[2][4]}"
    call(c, "edit/commit", {**not_this(st, d, 2, 1), "accept": True, "prompt": pid})
    got = c.get(f"/api/r/tiny/prompt/status?id={pid}&people={ref},{cand}").json()
    assert not got["settled"] and got["prompt"]["id"] == pid
    [card] = got["prompt"]["targets"]["candidates"]
    assert card["identity"] == cand and {int(st.tracklet_of[x["det"]]) for x in card["seen"]} == {1}
    body = {"level": "identity", "action": "same_as", "targets": [cand], "seen": [x["det"] for x in card["seen"]],
            "other": {"identity": ref, "seen": [d[0][0]]}, "flagged": [d[2][0]]}
    p = call(c, "edit/preview", body)
    assert "flagged" not in p and not any("flagged" in n["code"] for n in p["notes"])
    out = call(c, "edit/commit", {**body, "accept": True, "prompt": pid})
    seen = {x for s in out["statements"] for x in edits.seen_of(st.evidence(s))}
    assert d[2][0] not in seen
    assert c.get(f"/api/r/tiny/prompt/status?id={pid}&people={ref},{cand}").json()["settled"]
    st.verify()


def test_a_compare_prompt_is_formed_again_after_a_move_inside_it(rec):
    """The owner's case: a candidate card whose thumbnails include another person's tracklet. After that tracklet is
    moved away (prompt/show?again=1): the SAME reference and candidate, the thumbnails picked again from what the
    candidate contains now - never the moved images; the plain read of the old id is stale."""
    data, st, d = rec
    c = client(data, "ana")
    cand, ref = st.identity_of(1), st.identity_of(0)                         # tracklets 1 + 2 (2: someone else)
    pid = f"compare:{d[0][0]},{d[0][5]};{d[1][0]},{d[1][5]},{d[2][4]}"
    p = c.get(f"/api/r/tiny/prompt/show?id={pid}").json()["prompt"]
    assert [x["identity"] for x in p["targets"]["candidates"]] == [cand]
    call(c, "edit/commit", {**not_this(st, d, 2, 1), "accept": True})
    assert c.get(f"/api/r/tiny/prompt/show?id={pid}").status_code == 409    # its images no longer agree
    q = c.get(f"/api/r/tiny/prompt/show?id={pid}&again=1").json()["prompt"]
    assert q["kind"] == "compare" and q["targets"]["identity"] == ref
    [new] = q["targets"]["candidates"]
    assert new["identity"] == cand and new["seen"] and new["was"] == 1
    assert {int(st.tracklet_of[x["det"]]) for x in new["seen"]} == {1}        # tracklet 2's images are gone
    # the page names the people it showed: a card stays that person while the identity exists
    q2 = c.get(f"/api/r/tiny/prompt/show?id={pid}&again=1&people={ref},{cand}").json()["prompt"]
    assert [x["identity"] for x in q2["targets"]["candidates"]] == [cand] and q2["targets"]["identity"] == ref
    # a candidate that became the reference is dropped; with none left the prompt is stale
    call(c, "edit/commit", {**same_as(st, d, 1, 0), "accept": True})
    assert c.get(f"/api/r/tiny/prompt/show?id={pid}&again=1").status_code == 409
    st.verify()


def test_someone_else_route_and_the_untracked_case(rec):
    """GET edit/someone-else resolves any image to its tracklet and person (the one mechanism the pages use); an
    untracked image is said plainly (edit.no_tracklet), never a silent nothing."""
    data, st, d = rec
    c = client(data, "ana")
    info = c.get(f"/api/r/tiny/edit/someone-else?det={d[2][3]}").json()
    assert (info["tracklet"], info["identity"]) == (2, st.identity_of(2))
    r = c.get(f"/api/r/tiny/edit/someone-else?det={st.n_det + 5}")
    assert r.status_code in (404, 422) and known(r.json()["code"])


def test_one_someone_else_mechanism_for_every_page():
    """No page keeps its own "Someone else" handler or a dead-end toast: the tools' someone.js resolves the image and
    finds, unfolds or opens the tracklet tool; every page that shows images declares its hosts."""
    js = {p.name: p.read_text(encoding="utf-8") for p in list((STATIC / "pages").glob("*.js")) + list((STATIC / "tools").glob("*.js"))}
    assert not any("setSomeoneElse" in s for s in js.values())
    assert "tools.not_here" not in CATALOG and not any("tools.not_here" in s for s in js.values())
    assert "someoneElse" in js["someone.js"] and "import('./someone.js')" in js["detection.js"]
    for name in ("work.js", "person.js", "people.js"):
        assert re.search(r"\bhost\(", js[name]), name
    # a fragment card (Unassigned, the gap panel) is NO host since 12.10: it embeds no person viewer; "someone else" on
    # one of its images opens that person's viewer in a dialog (someone.js inDialog)
    assert not re.search(r"\bhost\(", js["identity.js"]) and "viewerWithBar" not in js["identity.js"]
    assert "imageCell" in js["log.js"]
    for key in ("tools.se.title_of", "tools.se.untracked", "tools.se.no_person"):
        assert key in CATALOG, key
    # rule 2: nothing about a flagged image outlives its edit (no page-wide flagged list, no flag listeners)
    assert not any("W.flagged" in s or "onFlag" in s or "noteFlag" in s for s in js.values())
    assert "tools.work.flagged_inside" not in CATALOG


def test_leave_guards_hold_nothing_off_the_page():
    """Rule 2: a pending edit lives only while its holder is on the page. Every leave guard asks only while its element
    is connected (a session or bar removed without being closed - a dialog closed, a host redrawn - must not ask
    "leave and lose it?" forever), and the "someone else" dialog asks before closing over an unsaved edit and drops it."""
    js = {p.name: p.read_text(encoding="utf-8") for p in list((STATIC / "pages").glob("*.js")) + list((STATIC / "tools").glob("*.js"))}
    calls = [(n, m) for n, s in js.items() if n != "kit.js" for m in re.finditer(r"guardLeave\((.*?)\);\s*$", s, re.M | re.S)]
    assert len(calls) >= 3, calls
    for name, m in calls:
        assert ".isConnected" in m.group(1), (name, m.group(0))
    dialog = js["someone.js"].split("async function inDialog")[1].split("\n}\n")[0]
    assert "dirty:" in dialog and "bar.discard()" in dialog and "bar.unsaved()" in dialog


def test_one_key_map_and_one_split_session():
    """Rule 4: one module owns keydown (keys.js); the tools register layers, no page or tool listens for keys itself
    (an element's own menu, text field or slider excepted - the keys the key map leaves to it, keyroute's 'native'). Rule 3: one split session implementation (session.js), opened through the edit
    bar from every entry path; no split view in a dialog."""
    js = {p.name: p.read_text(encoding="utf-8") for p in list((STATIC / "pages").glob("*.js")) + list((STATIC / "tools").glob("*.js"))}
    listeners = {n for n, s in js.items() if re.search(r"addEventListener\('keydown'", s)}
    assert listeners <= {"keys.js", "detection.js", "identity.js", "editbar.js", "people.js", "sight.js"}, listeners  # menu / text field / slider
    for name in listeners - {"keys.js"}:
        assert "document.addEventListener('keydown'" not in js[name], name  # only on their own menu, text field or slider
    assert "document.addEventListener('keydown'" in js["keys.js"]
    assert "keydown" not in js["work.js"] + js["person.js"]
    assert "keydown" not in (STATIC / "crop.js").read_text(encoding="utf-8")
    assert not (STATIC / "tools" / "split.js").exists() and "export function openSession" in js["session.js"]
    assert sum("openSession(" in s for s in js.values()) >= 3
    assert "openSession" not in js["someone.js"].split("async function inDialog")[1]


def _static_js() -> dict:
    return {p.name: p.read_text(encoding="utf-8") for p in list((STATIC / "pages").glob("*.js")) + list((STATIC / "tools").glob("*.js"))}


def test_every_act_that_replaces_the_prompt_asks_about_an_unsaved_edit_first():
    """Rule 2 on Work: an act of the person that replaces the prompt shown (Skip, Not sure / Still not sure, Next
    question, the prompt an undo brings back) goes through ONE gate (work.js `replacing`): while a viewer's edit bar holds
    an unsaved edit (a touched split session, a "not this person" with a destination chosen) that bar asks the one
    unsaved-edit question (bar.ask: Keep it / Discard it) with the act as its continuation, and nothing is posted before
    Discard. Before, Skip and the clicked Not sure posted and reloaded at once, silently dropping a started split."""
    js = _static_js()
    work = js["work.js"]
    # the server calls that set a prompt aside, each in one function, reached only through the gate
    for route, fn in (("/prompt/skip", "postSkip"), ("/prompt/unsure", "postUnsure")):
        assert work.count(f"post('{route}'") == 1, route
        body = work.split(f"async function {fn}(")[1].split("\n  }\n")[0]
        assert f"post('{route}'" in body, fn
        uses = [m.start() for m in re.finditer(rf"\b{fn}\b", work)]
        assert len(uses) == 2, (fn, uses)  # its definition and its one use: the gate's continuation
        assert re.search(rf"replacing\([^)]*{fn}\)", work), fn
    assert re.search(r"const nextQuestion = \(\) => replacing\(", work)
    # every button and key of those acts calls the gated names, never load() / the posts directly
    assert "onclick: () => skip()" in work and "onclick: () => notSure()" in work and "onclick: () => nextQuestion()" in work
    assert "run: () => { nextQuestion(); return true; }" in work and "run: () => { skip(); return true; }" in work
    assert "run: () => { notSure(); return true; }" in work
    # a settle seen while an unsaved edit is held never moves on under it (the settled line's Next question asks)
    assert "|| Boolean(heldBy())" in work.split("function settled(")[1].split("\n  }\n")[0]
    # the undo that brings another prompt back asks too
    assert "replacing('tools.bar.act_back', back)" in work
    # the edit bar: ask() poses the one question; the act runs only from Discard, after the pending edit is dropped
    bar = js["editbar.js"]
    ask = bar.split("bar.ask = (act) => {")[1].split("\n  };\n")[0]
    assert "dirty(bar.pending)" in ask and "action: 'act'" in ask and ".run(" not in ask
    discard = bar.split("function discard() {")[1].split("\n  }\n")[0]
    assert discard.index("drop(q.p)") < discard.index("q.next.run()")
    assert "q.next.run" not in bar.split("function keep()")[1].split("\n")[0]
    for key in ("tools.bar.act_skip", "tools.bar.act_unsure", "tools.bar.act_still_unsure", "tools.bar.act_next", "tools.bar.act_back"):
        assert key in CATALOG and key in work, key


def test_the_recording_in_view_is_the_routers_and_z_undoes_only_where_recent_answers_is():
    """One entry point for the recording a page is about: the router sets kit's ctx.recording from the address for
    every page (null when none, and on the Guide, which reads nothing of one); no page sets it, so no page keeps the
    recording of the page before it. Z (and Ctrl+Z, routed as Z: test_keys_route.py) undoes only while the Recent
    answers panel is on the page; elsewhere it says where answers are undone. Before, Help / Users / Recordings / Admin
    kept the last recording and Z undid its newest answer unseen; on the Guide Ctrl+Z asked /api/r/null/edit/undo."""
    js = _static_js()
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert re.search(r"setContext\(\{ recording: entry\.reads === false \? null : recording", app)
    assert "setContext({ recording: null" in app.split("page.not_found")[0].rsplit("for (const entry", 1)[1]
    assert "import './tools/answers.js';" in app  # the key map (and Z's why) on every page from the first one
    for name, text in js.items():
        assert not re.search(r"setContext\(\{[^}]*\brecording\s*:", text), name
        assert not re.search(r"ctx\.recording\s*=[^=]", text), name
    # one Z binding, the Recent answers panel's; no page's own Z layer
    z = [n for n, s in js.items() if re.search(r"keys: \['Z'\]", s)]
    assert z == ["answers.js"], z
    ans = js["answers.js"]
    binding = ans.split("global({ keys: ['Z']")[1].split("} });")[0]
    assert "panelShown()" in binding and "why:" in binding and "tools.recent.undo_where" in binding
    assert "P.el.isConnected" in ans.split("const panelShown")[1].split("\n")[0]
    # Ctrl+Z has no path of its own
    assert "ctrlKey" not in js["keys.js"] and "routed(e)" in js["keys.js"]
    assert "guide.no_undo" not in CATALOG and "tools.recent.undo_where" in CATALOG
    assert "layer(" not in js["guide.js"] and "setContext" not in js["guide.js"]


def test_compare_card_marks_are_an_unsaved_edit_held_for_the_one_gate():
    """A compare prompt's card marks (Same / Not the same / Not sure, before Done) live only on the page, while Not sure
    and Skip set the WHOLE prompt aside on the server (prompt_unsure / prompt_skip without candidates). So the marks are
    an unsaved edit like an edit bar's: the compare view is a holder of the same gate (`replacing`) - unsaved() says
    what would be lost, ask() poses the one unsaved-edit question (Keep it / Discard it, by click and by key) and the act
    runs only from Discard, after the marks are dropped; leaving the page asks through kit's guardLeave; a commit that
    went through clears them (saved, not held). Without marks nothing changes. Before, Skip and Not sure posted at once
    and the marks were lost silently, and the bar said they acted "on the N unmarked cards" counting every card."""
    js = _static_js()
    work = js["work.js"]
    # one gate, its holders: the view (when it keeps answers of its own) and every viewer's edit bar
    gate = work.split("// ---------------------------------------------------------------- ONE gate")[1].split("// ---------------------------------------------------------------- shared parts")[0]
    assert "W.view.unsaved ? [W.view]" in gate and "V.bar" in gate
    assert "const heldBy = () => holders().find((x) => x.unsaved())" in gate
    assert "H.ask({ text: t(text), run: () => replacing(text, act) })" in gate
    compare = work.split("async function comparePrompt(")[1].split("\n  }\n")[0]
    # unsaved(): the marks, except while Done's commit saves them
    unsaved = compare.split("view.unsaved = ")[1].split("\n")[0]
    assert "marked()" in unsaved and "!st.busy" in unsaved and "tools.work.marks_held" in unsaved
    # ask(): the one question, nothing run; its keys in the question scope (before the prompt's Enter = Done)
    ask = compare.split("view.ask = (act) => {")[1].split("\n    };\n")[0]
    assert "if (!view.unsaved()) return false;" in ask and ".run(" not in ask
    assert "tools.bar.unsaved" in ask and "tools.bar.instead" in ask and "tools.bar.keep" in ask and "tools.bar.discard" in ask
    assert "scope: 'question'" in ask and "keys: ['D']" in ask and "keys: ['Enter', 'Escape']" in ask
    # the question lives IN the sticky answer bar (as an edit bar's in its sticky dock), never in the flow under it, and
    # while it is open the bar shows only it (its own buttons and their Enter / 4 / N hints would read as answers)
    assert "asking(body.querySelector('.answer-bar'))" in ask and "scrollIntoView" not in ask and ".before(" not in ask
    assert "if (st.question) asking(answerBar);" in compare
    asking = compare.split("function asking(bar) {")[1].split("\n")[0]
    assert "bar.prepend(st.qbox)" in asking and "classList.add('asking')" in asking
    assert "classList.remove('asking')" in compare.split("function closeQuestion() {")[1].split("\n    }\n")[0]
    css = (STATIC / "tools" / "tools.css").read_text(encoding="utf-8")
    assert re.search(r"\.answer-bar \{[^}]*position: sticky; bottom: 0;", css)
    assert ".answer-bar.asking > :not(.bar-question) { display: none; }" in css
    # Discard: the marks dropped before the act runs (through the gate again); Keep runs nothing
    discard = compare.split("async function discardMarks() {")[1].split("\n    }\n")[0]
    assert discard.index("st.answers = new Map()") < discard.index("q.run()")
    assert ".run(" not in compare.split("function keepMarks()")[1].split("\n")[0]
    # leaving the page asks about the marks (the app's one leave guard)
    assert "guardLeave(" in compare and "view.unsaved()" in compare.split("guardLeave(")[1].split("});")[0]
    # a commit that went through: the marks are saved, cleared; a refused or failed one keeps them
    done = compare.split("async function doCompare() {")[1].split("\n    }\n")[0]
    assert done.index("reply.error") < done.index("st.answers = new Map()")
    assert "reply.error) { st.pvCall = (st.pvCall || 0) + 1; st.pv = { error: reply.error }; paint(); return; }" in done
    # the bar's sentence: with marks, Not sure and Skip are said to be about the whole question, the marks asked first
    about = work.split("function drawAbout() {")[1].split("\n  }\n")[0]
    assert "W.view.marked()" in about and "tools.work.about.compare_marked" in about
    for key in ("tools.work.marks_held", "tools.work.about.compare_marked"):
        for form in ("one", "other"):
            entry = CATALOG[f"{key}.{form}"]
            assert entry["en"] and entry["es"], (key, form)


def test_the_split_session_pre_chooses_no_label():
    """Only what a person asserted is a human statement, and no assumption about which part keeps the person: every
    label of the split session starts unanswered; the one place a label gets a choice is choose(), called only from the
    person's clicks (the chooser's pick, the suggestion's button); the server's suggestion (stays included) is shown
    with its why, never applied; with a cut, Enter is refused until every part's person is said; a single whole part
    with no cut sends nothing about who it is. Before, part A was pre-chosen "stays this person" and a new part
    "unknown", both tagged suggested, and a server "stays" for another part was ignored: confirming recorded a human
    "same" for detections the person never judged."""
    s = (STATIC / "tools" / "session.js").read_text(encoding="utf-8")
    code = re.sub(r"(?m)^\s*//.*$", "", s)
    assert "suggested" not in code
    choices = re.findall(r"choice:\s*([^,}\s]+)", code)
    assert set(choices) <= {"null", "c"}, choices  # labels pushed unanswered; `c` only inside choose() and the suggestion
    assert code.count("S.labels[li] = { choice: c }") == 1 and not re.search(r"S\.labels\[[^\]]+\]\s*=(?!=)", code.replace("S.labels[li] = { choice: c }", ""))
    calls = [code[max(0, m.start() - 300):m.start()] for m in re.finditer(r"(?<!\.)\bchoose\(", code) if not code[m.start() - 9:m.start()].endswith("function ")]
    assert calls and all("onclick" in c or "onPick" in c for c in calls), calls
    assert "suggestionFor(" in code and "s.kind === 'stays'" in code  # the server's stays is shown, as any suggestion
    unans = code.split("const unanswered = () =>")[1].split("\n")[0]
    assert "personCuts().length > 0" in unans and "!S.labels[sg.label].choice" in unans
    req = code.split("async function requests()")[1].split("\n  }\n")[0]
    assert "only && only.kind !== 'stays'" in req
    draw = code.split("async function drawPreview()")[1].split("const got = await preview")[0]
    assert "if (unanswered())" in draw and "unanswered() ? null : await requests()" in draw  # no request built unanswered
    for key in ("tools.sp.not_said", "tools.sp.take", "tools.sp.take_title"):
        assert key in CATALOG, key


def test_every_split_host_starts_unanswered_and_enter_says_why():
    """Every way into a split behaves the same: the split session (every host opens it through openSession) and the
    whole-track split both start with who-it-is unanswered; while it is, no preview is asked, the confirm button is off
    and says why (previewButtons chooseFirst), and Enter says the same instead of confirming. Whatever changes makes the
    preview Enter would confirm stale at once (a cut just added leaves a part unanswered). A suggestion clicked while
    that label's chooser is open closes the chooser."""
    tools = STATIC / "tools"
    s = re.sub(r"(?m)^\s*//.*$", "", (tools / "session.js").read_text(encoding="utf-8"))
    sched = s.split("function schedulePreview() {")[1].split("\n  }\n")[0]
    assert "S.ready = false" in sched and "S.commitNow = null" in sched and "unanswered()" in sched
    assert "chooseFirst: S.why" in s
    choose = s.split("function choose(li, c) {")[1].split("\n  }\n")[0]
    assert "closeChooser(S)" in choose and "S.choosing = null" in choose
    ts = re.sub(r"(?m)^\s*//.*$", "", (tools / "tracksplit.js").read_text(encoding="utf-8"))
    assert "choice: null" in ts and "kind: 'unknown' }, choosing" not in ts
    draw = ts.split("async function drawPreview() {")[1].split("const body = request();")[0]
    assert "if (!st.choice)" in draw and "chooseFirst: root.why" in draw and "preview(" not in draw
    # Enter: the one rule (preview.js enterOf: the clear take-out, never a warning's override, only when ready)
    assert "enterOf(v, onCommit)" in ts and "root.commitNow = enter.run" in ts
    tsched = ts.split("function schedulePreview() {")[1].split("\n  }\n")[0]
    assert "root.commitNow = null" in tsched
    bar = (tools / "editbar.js").read_text(encoding="utf-8")
    enter = bar.split("{ keys: ['Enter'], label: 'help.keys.enter'")[1].split("\n    { keys:")[0]
    assert "action !== 'split')" in enter and "split_track' ? bar.pending.view" in enter
    assert re.search(r"(?m)^\s+at: \(\) =>", enter)  # (not inside a comment)
    for key in ("tools.ts.who_first", "tools.sp.not_said", "keys.why.unanswered"):
        assert CATALOG[key]["en"] and CATALOG[key]["es"], key

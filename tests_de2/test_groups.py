"""Suggested groups of unassigned people (de2.groups, docs/REDESIGN.md 12.11): the chain rule as a pure function, the
chains at an epoch (exact after edits and undos, never computed inside an edit attempt, kept in the registry), the
suggestion's decision (signals agree / disagree, bands), and the whole flow over HTTP - the group accepted through the
existing edit path as ONE answer with ONE undo, "Not <person>" recorded as identity apart and never suggested again,
the refresh of a stale entry - with nothing internal reaching a labeler."""
from __future__ import annotations

import json
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient

from de2 import config, edits, groups
from de2.derived import AttemptAccess, Registry
from de2.web.app import STATIC, create_app
from de2.web.auth import Book
from synthetic import make_tiny

PASSWORD = "correct horse battery"
POST = {"X-Requested-With": "de2"}
CATALOG = json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))
# X = tracklets 0, 1, 2 (three cameras, t 0..29, machine links) and 5 (camera 0, t 36..50, linked to 2);
# 3 and 4: two small unassigned people in camera 0 between X's two stretches (t 30..32, 33..35), on the SAME
# single-camera tracker id as X's tracklets 0 and 5 -> one group whose tracker neighbour is X on both sides;
# 6: a small one in camera 1 (t 60..64) alone; 7: someone small in camera 3 (t 0..9)
SPANS = [(0, 0, 29), (1, 0, 29), (2, 0, 29), (0, 30, 32), (0, 33, 35), (0, 36, 50), (1, 60, 64), (3, 0, 9)]
EDGES = [(0, 1, 0.9), (1, 2, 0.9), (2, 5, 0.9)]
TRACKER = {0: 7, 3: 7, 4: 7, 5: 7, 6: 9, 7: 11, 1: 1, 2: 2}


@pytest.fixture(autouse=True)
def _setup(monkeypatch):
    monkeypatch.setattr(edits.FollowUps, "background", False)
    monkeypatch.setattr(config, "PEOPLE_MIN_CLEAR", 40)
    monkeypatch.setattr(groups.Worker, "background", False)


def _tracker_of(dets):
    def load(st):
        keys = np.full(st.n_det, -1, np.int64)
        cam = st.det["cam"]
        for k, ds in enumerate(dets):
            if k in TRACKER:
                keys[ds] = (np.int64(cam[ds[0]]) << 32) | TRACKER[k]
        return keys
    return load


@pytest.fixture()
def rec(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    with Book(data) as book:
        book.add_user("boss", PASSWORD, "admin")
        book.add_user("ana", PASSWORD, "labeler", language="es")
        book.assign("tiny", "ana", by="boss")
    st, d = make_tiny(data, SPANS, edges=EDGES, name="tiny")
    monkeypatch.setattr(groups, "_load_tracker", _tracker_of(d))
    return data, st, d


def client(data, who="ana"):
    c = TestClient(create_app(data), follow_redirects=False)
    assert c.post("/api/login", json={"name": who, "password": PASSWORD}, headers=POST).status_code == 200
    return c


# --------------------------------------------------------------------------- the rule itself
def _core(runs, small, person, forbid=frozenset(), chain_gap=2.0):
    """runs: [(key, label, t0, t1)] in order; one detection per instant."""
    keys, label, t = [], [], []
    for k, lab, a, b in runs:
        for x in range(a, b + 1):
            keys.append(k)
            label.append(lab)
            t.append(x)
    keys, label, t = (np.asarray(x, np.int64) for x in (keys, label, t))
    order = np.lexsort((t, keys))
    return groups.core(keys, order, label, small, person, t, forbid=forbid, chain_gap=chain_gap)


def test_chains_link_consecutive_unassigned_people_of_one_tracker_id():
    # person 1, then a, b (small) consecutive, then person 1 again; c far later; d on another id
    g, neigh, dissolved, _, _c = _core([(5, 1, 0, 9), (5, 100, 10, 12), (5, 101, 13, 15), (5, 1, 16, 20),
                                    (5, 102, 60, 62), (6, 103, 13, 15)], small=[100, 101, 102, 103], person=[1])
    assert g == [[100, 101]] and dissolved == 0
    assert {s for s, *_ in neigh[100]} == {"before"} and {s for s, *_ in neigh[101]} == {"after"}
    assert 102 not in neigh and 103 not in neigh  # 102: 40 instants after the person (beyond the neighbour gap)
    # a person's run between two unassigned people breaks the chain (they are each that person's neighbours instead)
    g, neigh, _d, _, _c = _core([(5, 100, 0, 2), (5, 1, 3, 9), (5, 101, 10, 12)], small=[100, 101], person=[1])
    assert g == [] and neigh[100][0][:2] == ("after", 1) and neigh[101][0][:2] == ("before", 1)
    # more than GROUPS_CHAIN_GAP_S apart: not one group
    g, *_ = _core([(5, 100, 0, 2), (5, 101, 30, 32)], small=[100, 101], person=[])
    assert g == []
    # a person said two of them are not the same: no link between them; a chain that would hold such a pair dissolves
    g, *_ = _core([(5, 100, 0, 2), (5, 101, 3, 5)], small=[100, 101], person=[], forbid={frozenset((100, 101))})
    assert g == []
    g, _n, dissolved, _, _c = _core([(5, 100, 0, 2), (5, 101, 3, 5), (5, 102, 6, 8)], small=[100, 101, 102], person=[],
                                forbid={frozenset((100, 102))})
    assert g == [] and dissolved == 1


def test_decide_names_a_person_only_when_the_signals_agree():
    both = {"neighbour": {"person": 4, "kind": "both", "dets": {}}, "attach": None, "looks": None}
    d = groups.decide(both)
    assert d["person"] == 4 and d["signature"] == "both" and d["band"] == config.GROUPS_BANDS["both"]
    d = groups.decide({**both, "attach": {"identity": 7, "n_match": 3, "n_compared": 3}})
    assert d["person"] is None and d["disagree"] and {r["code"] for r in d["reasons"]} >= {"groups.says.neighbour", "groups.says.3d"}
    d = groups.decide({"neighbour": None, "attach": None, "looks": None, "attach_alike": [1, 4]})
    assert d["person"] is None and not d["disagree"] and d["reasons"][0]["code"] == "groups.why.3d_alike"
    # 3D that fits two people alike names nobody (people in a line along a camera's axis)
    ranked, best = groups._decisive([{"identity": 1, "n_match": 10, "n_compared": 10}, {"identity": 4, "n_match": 9, "n_compared": 9}])
    assert best is None
    ranked, best = groups._decisive([{"identity": 1, "n_match": 4, "n_compared": 4}, {"identity": 4, "n_match": 2, "n_compared": 3}])
    assert best["identity"] == 1


# --------------------------------------------------------------------------- the State side
def test_chains_follow_the_state_exactly_and_live_in_the_registry(rec):
    data, st, d = rec
    x = st.identity_of(0)
    a, b = st.identity_of(3), st.identity_of(4)
    ch = groups.chains(st)
    assert ch.tracked and ch.groups == [[a, b]]
    assert groups.chains(st) is ch  # kept at the epoch (registry epoch cache)
    assert "groups.chains" in st.derived.caches()
    nb = groups.signals(st, ch, [a, b])["neighbour"]
    assert nb["person"] == x and nb["kind"] == "both"
    # a's tracklet joins X: the group is gone, b alone keeps X as its neighbour before (exact at the new epoch)
    ans = st.commit([{"action": "belong", "a": {"tracklets": [3], "seen": [d[3][0]]},
                      "b": {"tracklets": [0], "identity": x, "seen": [d[0][0]]}}], "ana", accept=True)
    ch2 = groups.chains(st)
    assert ch2 is not ch and ch2.groups == []
    fresh = groups._compute(st)
    assert (fresh.groups, fresh.neigh) == (ch2.groups, ch2.neigh)
    assert groups.signals(st, ch2, [b])["neighbour"]["person"] == x
    # undo: the group is back as it was (same members, same key)
    st.undo(ans.answer, "ana")
    ch3 = groups.chains(st)
    assert ch3.groups == [[st.identity_of(3), st.identity_of(4)]]
    assert groups.entry_key(ch3, ch3.groups[0]) == groups.entry_key(ch, ch.groups[0])


def test_never_computed_inside_an_edit_attempt(rec, monkeypatch):
    data, st, d = rec
    monkeypatch.setattr(Registry, "strict", True)
    seen = []

    def check(state, ta, tb):
        if state is st:
            try:
                groups.chains(st)
            except (AttemptAccess, RuntimeError) as e:
                seen.append(type(e).__name__)
        return None

    st.checks.insert(0, check)
    try:
        st.preview([{"action": "belong", "a": {"tracklets": [3], "seen": [d[3][0]]},
                     "b": {"tracklets": [6], "seen": [d[6][0]]}}], "ana")
    finally:
        st.checks.remove(check)
    assert seen  # refused inside the attempt
    groups.chains(st)  # and fine outside it


def test_a_recording_without_tracker_ids_shows_boxes_alone(rec, monkeypatch):
    data, st, d = rec
    monkeypatch.setattr(groups, "_load_tracker", lambda s: None)
    st.derived.content_cache("groups.tracker", 2).clear()
    got = groups.unassigned(st, sort="suggested")
    assert got["tracked"] is False and got["groups"] == 0 and all(e["kind"] == "single" for e in got["entries"])


def test_the_differential_world_compares_real_groups(tmp_path, monkeypatch):
    """The cache-discipline world (cache_world.compare checks groups.chains against a reload) is not vacuous: it has
    unassigned people, groups and tracker neighbours."""
    monkeypatch.setattr(config, "PEOPLE_MIN_CLEAR", 50)
    from cache_world import compare, make_world
    w = make_world(tmp_path, monkeypatch)
    ch = groups.chains(w.state)
    assert ch.small and (ch.groups or ch.neigh), (len(ch.small), ch.groups, ch.neigh)
    assert not [p for p in compare(w, engine=False) if p[0].startswith("groups")]


# --------------------------------------------------------------------------- over HTTP: the whole flow
def _get(c, route):
    r = c.get(f"/api/r/tiny/{route}")
    assert r.status_code == 200, r.text
    return r.json()


def _post(c, route, body, status=200):
    r = c.post(f"/api/r/tiny/{route}", json=body, headers=POST)
    assert r.status_code == status, r.text
    return r.json()


def test_group_accept_reject_and_refresh_over_http(rec):
    data, st, d = rec
    c = client(data)
    x = st.identity_of(0)
    a, b = st.identity_of(3), st.identity_of(4)
    got = _get(c, "edit/unassigned?sort=suggested")
    text = json.dumps(got)
    assert '"details"' not in text and '"score"' not in text and not re.search(r"[A-Za-z]:\\\\|\.npz|\.sqlite", text)
    first = got["entries"][0]  # suggested first: the group whose tracker neighbour is X on both sides
    assert first["kind"] == "group" and sorted(first["members"]) == sorted([a, b])
    s = first["suggestion"]
    assert s["person"]["identity"] == x and s["band"] and s["reasons"][0]["code"] == "groups.why.both"
    assert {c_["why"] for c_ in s["person"]["compare"]} == {"before", "after"}
    assert [m["identity"] for m in first["strip"]] == [a, b]
    for r in s["reasons"]:
        assert r["code"] in CATALOG or f"{r['code']}.other" in CATALOG
    assert {f["identity"]: f["entry"] for f in got["people"]}[a] == first["key"]
    # accept = the page's "These belong to..." request: one identity same_as PER member (each box its own judgement),
    # all in one answer (one undo)
    other = {"identity": x, "tracklets": None, "seen": [c_["det"] for c_ in s["person"]["compare"]]}

    def per(action, seen):  # {member identity: [det]} -> the page's request
        return {"requests": [{"level": "identity", "action": action, "targets": [m], "seen": v, "other": other}
                             for m, v in seen.items()]}

    body = per("same_as", {m["identity"]: [m["det"]] for m in first["strip"]})
    pv = _post(c, "edit/preview", {**body, "accept": False})
    assert pv["effect"]["dets"] == len(d[3]) + len(d[4])
    reply = _post(c, "edit/commit", {**body, "accept": pv["accept"] or False})
    assert st.identity_of(3) == st.identity_of(4) == st.identity_of(0) and len(reply["statements"]) == 2
    _post(c, "edit/undo", {"answer": reply["answer"]})
    m3, m4 = st.identity_of(3), st.identity_of(4)
    reply = _post(c, "edit/commit", {**per("same_as", {m3: [d[3][0]], m4: [d[4][0]]}), "accept": False})
    after = _get(c, "edit/unassigned?sort=suggested")
    assert first["key"] not in [e["key"] for e in after["entries"]]
    # the page's refresh of the gone entry says so
    assert _get(c, f"edit/unassigned-refresh?keys={first['key']}")["entries"][first["key"]] == {"gone": True}
    # undo brings the group back as it was
    _post(c, "edit/undo", {"answer": reply["answer"]})
    back = _get(c, "edit/unassigned?sort=suggested")["entries"][0]
    assert back["key"] == first["key"] and sorted(back["members"]) == sorted([st.identity_of(3), st.identity_of(4)])
    # "Not X": one identity apart (not_belong) per member, one answer; X is never suggested for them again
    body = per("apart", {st.identity_of(3): [d[3][0]], st.identity_of(4): [d[4][0]]})
    reply = _post(c, "edit/commit", {**body, "accept": False})
    assert reply["answer"] and len(reply["statements"]) == 2
    now = _get(c, "edit/unassigned?sort=suggested")
    e = [e for e in now["entries"] if e["key"] == first["key"]][0]
    assert e["suggestion"]["person"] is None and x in e["suggestion"]["said_not"]
    st.verify()


def test_not_sure_sinks_an_entry_for_that_person_only(rec):
    """"Not sure" on a suggestion is the existing not-sure answer (identity not_sure with the suggested person: a
    same.pair row, nothing stated): the entry goes below the others for THIS person and stays for everyone else."""
    data, st, d = rec
    c = client(data, "ana")
    first = _get(c, "edit/unassigned?sort=suggested")["entries"][0]
    s = first["suggestion"]
    other = {"identity": s["person"]["identity"], "tracklets": None, "seen": [x["det"] for x in s["person"]["compare"]]}
    reply = _post(c, "edit/commit", {"requests": [{"level": "identity", "action": "not_sure", "targets": [m["identity"]],
                                                   "seen": [m["det"]], "other": other} for m in first["strip"]]})
    assert reply["answer"] is None and reply["asked"]
    mine = _get(c, "edit/unassigned?sort=suggested")
    assert mine["entries"][-1]["key"] == first["key"] and mine["entries"][-1]["rank"] >= 10
    assert mine["order_key"][2] >= 1
    boss = _get(client(data, "boss"), "edit/unassigned?sort=suggested")
    assert boss["entries"][0]["key"] == first["key"]


def test_a_suggestion_is_settled_only_inside_one_epoch(rec, monkeypatch):
    """The flaw class of docs/REDESIGN.md 5a (a flag read after the computation): a commit landing while the page's
    suggestions are computed makes every one of them pending - never reported settled from mixed epochs."""
    data, st, d = rec
    real = groups.suggest
    hit = []

    def then_commit(state, ch, members, wait=False, admin=False):
        out = real(state, ch, members, wait=wait, admin=admin)
        if not hit:
            hit.append(1)
            state.commit([{"action": "one_object", "tracklet": 6, "seen": [d[6][0], d[6][-1]]}], "ana")
        return out

    monkeypatch.setattr(groups, "suggest", then_commit)
    got = groups.unassigned(st, sort="suggested")
    assert hit and got["settled"] is False and all(e["suggestion"]["pending"] for e in got["entries"])
    monkeypatch.setattr(groups, "suggest", real)
    again = groups.unassigned(st, sort="suggested")
    assert again["epoch"] == st.epoch()


def test_crowded_junctions_are_said_and_cap_the_band(rec, monkeypatch):
    """Another person overlapping a junction of the chain (or the junction to the neighbour that names the person): the
    suggestion says so in words and is never strong."""
    data, st, d = rec
    monkeypatch.setattr(groups, "crowded", lambda s, dets: np.ones(len(dets), bool))
    st.derived.epoch_cache("groups.chains", 2).clear()
    ch = groups.chains(st)
    g = ch.groups[0]
    assert ch.crowded_links
    sig = groups.signals(st, ch, g, wait=True)
    assert sig["crowded"]
    dd = groups.decide({**sig, "looks": {"person": sig["neighbour"]["person"], "sim": 0.9, "vectors": 9}})
    assert dd["band"] != "strong" and any(r["code"] == "groups.why.crowded" for r in dd["reasons"])


def test_a_labeler_may_read_the_entries_and_the_refresh(rec):
    data, st, d = rec
    c = client(data, "ana")
    got = _get(c, "edit/unassigned?sort=suggested&limit=1")
    assert got["n_entries"] >= 2 and len(got["entries"]) == 1
    key = got["entries"][0]["key"]
    ref = _get(c, f"edit/unassigned-refresh?keys={key},s999999")
    assert ref["entries"]["s999999"] == {"gone": True} and "suggestion" in ref["entries"][key]
    other = TestClient(create_app(data), follow_redirects=False)
    assert other.get("/api/r/tiny/edit/unassigned-refresh?keys=x").status_code in (401, 303)


# --------------------------------------------------------------------------- the page (static, the existing style)
def test_the_page_uses_the_one_edit_path_and_the_one_key_map():
    js = {p.name: p.read_text(encoding="utf-8") for p in list((STATIC / "pages").glob("*.js")) + list((STATIC / "tools").glob("*.js"))}
    people, grp = js["people.js"], js["groups.js"]
    # no new edit route: the group's actions are the bar's pending edits (preview -> commit, one answer)
    assert "fetch(" not in grp and "post(" not in grp and "'/edit/commit'" not in people
    assert "action: 'apart'" in people and "action: 'same_as'" in people
    # one statement per chosen box, one answer: never a statement over several people (12.11), and the page's bound
    # on one answer is the server's
    assert "targets: sel.map" not in people and "targets: [f.identity]" in people
    assert f"const MAX_ANSWER = {edits.MAX_REQUESTS};" in people and "groups.too_many" in people
    # a crowded group keeps its skeletons drawn even with K off: they say which body in a crop is meant
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert "grp-crowded" in grp and ".poses-off .grp-crowded svg.skel { display: block; }" in css
    # keys through keys.js layers only: Y / X / N on the page scope, keep / discard on the question scope
    assert "addEventListener('keydown'" not in grp
    assert re.search(r"scope: 'page'.*?keys: \['Y'\]", people, re.S) and "keys: ['Shift+N']" in people
    assert re.search(r"scope: 'question'.*?keys: \['D'\]", people, re.S)
    # Y / X / N are taken by no image key (F P M B U O V , .) and not by the lists' bar (1 2 Enter Esc)
    image_keys = {"F", "P", "M", "B", "U", "O", "V", ",", "."}
    assert not image_keys & {"Y", "X", "N"}
    # every string the new parts read is in the catalogue, in every language
    keys = set(re.findall(r"t\('((?:groups|tools\.frag\.sort)\.[a-z0-9_.]+)'", grp + people))
    for k in keys:
        entry = CATALOG.get(k) or CATALOG.get(f"{k}.other")
        assert entry and entry.get("en") and entry.get("es"), k
    for k in [k for k in CATALOG if k.startswith("groups.")]:
        assert not re.search(r"(piece|pieza)", json.dumps(CATALOG[k], ensure_ascii=False), re.I), k

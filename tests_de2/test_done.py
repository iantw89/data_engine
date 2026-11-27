"""de2.done: the four checks per identity, the recording's numbers, invalidation, and the web route."""
from __future__ import annotations

import pytest

from de2 import config, done
from de2.state import State
from synthetic import make_tiny
from test_geometry3d import build_scene, ident

# tracklet k = (camera, t0, t1); edges (k1, k2, score) join k1's last detection to k2's first
WHOLE = [(0, 0, 999), (1, 0, 999)]                 # 0+1: seen the whole recording
PART = [(0, 100, 400)]                             # 2: seen part of it
GAPPY = [(2, 0, 200), (2, 600, 999)]               # 3+4: one identity with a 40 s gap
SPANS = WHOLE + PART + GAPPY
EDGES = [(0, 1, 1.0), (3, 4, 1.0)]


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    monkeypatch.setattr(done, "_candidates", lambda st, identity: [])
    st, dets = make_tiny(tmp_path, SPANS, EDGES)
    return st, dets


def _id(st, dets, k):
    return st.identity_of(int(st.tracklet_of[dets[k][0]]))


def test_whole_part_and_gap(tiny):
    st, dets = tiny
    a, b, c = _id(st, dets, 0), _id(st, dets, 2), _id(st, dets, 3)
    whole = done.of_identity(st, a)
    assert whole["status"] == "done" and whole["done"] and whole["estimate"] == 1.0
    assert whole["checks"]["whole"]["ok"] and whole["ranges"] == [{"from_s": 0.0, "to_s": 100.0, "seconds": 100.0,
                                                                     "state": "settled", "why": []}]
    part = done.of_identity(st, b)
    assert part["status"] == "settled_in_span" and not part["done"]  # never "done" for its whole range
    assert not part["checks"]["whole"]["ok"] and part["checks"]["whole"]["estimate"] == pytest.approx(0.301)
    gap = done.of_identity(st, c)
    assert gap["status"] == "open" and not gap["checks"]["covered"]["ok"]
    g = gap["checks"]["covered"]["gaps"]
    assert len(g) == 1 and g[0]["from_s"] == 20.1 and g[0]["seconds"] == 39.9
    assert [r["state"] for r in gap["ranges"]] == ["settled", "gap", "settled"]


def test_candidates_and_conflicts_keep_it_from_complete(tiny, monkeypatch):
    st, dets = tiny
    a, b = _id(st, dets, 0), _id(st, dets, 2)
    n = st.identity_summary(a)["n_clear"]
    monkeypatch.setattr(done, "_candidates", lambda s, i: [{"identity": b, "p": 0.5, "n_clear": 100, "kind": "identity"},
                                                          {"identity": 77, "p": 0.01, "n_clear": 100}] if i == a else [])
    e = done.of_identity(st, a)
    c = e["checks"]["complete"]
    assert not c["ok"] and c["undecided"] == 1 and c["likeliest"][0]["identity"] == b
    assert c["estimate"] == pytest.approx(n / (n + 50), abs=1e-4) and e["status"] == "open"
    # a "not sure" answer leaves the candidate undecided, marked
    st.asked_set("same.pair", {"a": [dets[0][0]], "b": [dets[2][0]]}, "unsure", "ana")
    assert done.of_identity(st, a)["checks"]["complete"]["likeliest"][0]["left_unsure"]
    # a statement in conflict about who it is
    monkeypatch.setattr(done, "_candidates", lambda s, i: [])
    st.say_different([dets[0][5]], [dets[2][5]], author="ana")
    out = st.say_same([dets[0][6]], [dets[2][6]], author="ben")
    assert out.status == "conflict"
    for i in (a, b):
        q = done.of_identity(st, i)["checks"]["complete"]["questions"]
        assert q and q[0]["evidence"] == out.evidence_id and q[0]["kind"] == "said_different"


def test_a_cut_asked_for_keeps_it_from_pure(tiny):
    st, dets = tiny
    a = _id(st, dets, 0)
    st.asked_set("cut.request", {"dets": [dets[1][500]]}, "open", "ana")
    e = done.of_identity(st, a)
    assert not e["checks"]["pure"]["ok"] and e["checks"]["pure"]["questions"][0]["shape"] == "cut"
    assert e["checks"]["pure"]["estimate"] == pytest.approx(0.5)  # one of its two tracklets is in doubt
    assert any(r["state"] == "open" and "cut_asked" in r["why"] for r in e["ranges"])


def test_assess_counts_the_recording(tiny):
    st, dets = tiny
    a = done.assess(st, min_clear=50)
    s = a["summary"]
    assert (s["assessed"], s["done"], s["settled_in_span"], s["open"]) == (3, 1, 1, 1)
    assert s["done_share"] == pytest.approx(2000 / (2000 + 301 + 601), abs=1e-4)
    assert s["by_check"]["whole"] == pytest.approx((2000 + 601) / 2902, abs=1e-4)
    lanes = done.lanes(st, 50)["lanes"]
    assert lanes[_id(st, dets, 3)]["open"]["gaps"] == 1 and lanes[_id(st, dets, 0)]["status"] == "done"
    small = done.assess(st, min_clear=1000)["summary"]
    assert small["assessed"] == 1 and small["small"]["identities"] == 2


def test_two_poses_inside_is_a_suspicion_and_follows_the_state(tmp_path):
    sc = build_scene(tmp_path, extra=[("dup", 0, 1, 0, 59, 400.0)])
    st = sc.state
    p1 = ident(sc, "p1c0")
    st.add_machine_edges("x", [(sc.dets["dup"][0], sc.dets["p1c0"][0], 1.0)], checks=False)
    assert ident(sc, "dup") == p1
    e = done.of_identity(st, p1)
    s = e["checks"]["pure"]["suspicions"]
    assert not e["checks"]["pure"]["ok"] and s[0]["kind"] == "two_poses_inside" and s[0]["camera"] == "cam0"
    st.reject(tracklet=sc.tracklets["dup"], reason="not_object", author="ana")
    assert done.of_identity(st, p1)["checks"]["pure"]["suspicions"] == []  # the cache followed the operation
    sc.geometry.close()


def test_done_route(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    from fastapi.testclient import TestClient

    from de2.web.app import create_app
    from de2.web.auth import Book
    from synthetic import make_workspace
    data = Path(tmp_path) / "data"
    data.mkdir()
    with Book(data) as book:
        book.add_user("boss", "correct horse battery", "admin")
    make_workspace(data, name="syn")
    monkeypatch.setattr(done, "_candidates", lambda st, identity: [])
    c = TestClient(create_app(data), follow_redirects=False)
    assert c.post("/api/login", json={"name": "boss", "password": "correct horse battery"},
                  headers={"X-Requested-With": "de2"}).status_code == 200
    r = c.get("/api/r/syn/done")
    assert r.status_code == 200 and "summary" in r.json() and "lanes" in r.json()
    some = next(iter(r.json()["lanes"]))
    one = c.get(f"/api/r/syn/done?identity={some}").json()["identity"]
    assert one["identity"] == int(some) and set(one["checks"]) == set(done.CHECKS)
    assert c.get("/api/r/syn/done?identity=999999").json()["code"] == "person.unknown"
    json.dumps(one)  # plain data


def test_cached_candidates_follow_a_different(tiny, monkeypatch):
    st, dets = tiny
    a, b = _id(st, dets, 0), _id(st, dets, 2)

    def cands(s, i):  # like the questions' engine: a human "different" removes the candidate
        if i != a or any(e["source"] == "human" for e in s.edges_between(a, b, "different")):
            return []
        return [{"identity": b, "p": 0.6, "n_clear": 100, "kind": "identity"}]
    monkeypatch.setattr(done, "_candidates", cands)
    assert done.of_identity(st, a)["checks"]["complete"]["undecided"] == 1
    assert done.of_identity(st, a)["checks"]["complete"]["undecided"] == 1  # cached
    st.say_different([dets[0][3]], [dets[2][3]], author="ana")  # changes no identity
    assert done.of_identity(st, a)["checks"]["complete"]["undecided"] == 0
    lanes = done.lanes(st, 50)["lanes"]
    assert "ranges" not in done.assess(st, 50, ranges=False)["identities"][a] and lanes[a]["status"] == "done"

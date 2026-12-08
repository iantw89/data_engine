"""de2.done: what is left per identity (never a verdict that it is done), the recording's counts, invalidation, and
the web route."""
from __future__ import annotations

import pytest

from de2 import config, done, questions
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


VERDICT_WORDS = ("done", "status", "settled", "finished", "estimate", "whole")


def _keys(x, out=None):
    """Every dict key anywhere in a payload."""
    out = set() if out is None else out
    if isinstance(x, dict):
        for k, v in x.items():
            out.add(str(k))
            _keys(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _keys(v, out)
    return out


def _no_verdict(payload):
    """The machine lists what is left; it never says a person is done (owner, 2026-12-08): no key of any payload names
    a verdict."""
    bad = {k for k in _keys(payload) if any(w in k.lower() for w in VERDICT_WORDS)}
    assert not bad, bad


def test_what_is_left_lists_facts_never_a_verdict(tiny):
    st, dets = tiny
    a, b, c = _id(st, dets, 0), _id(st, dets, 2), _id(st, dets, 3)
    whole = done.of_identity(st, a)
    assert not whole["open"] and whole["seen"] == {"first_s": 0.0, "last_s": 100.0, "recording_s": 100.0}
    part = done.of_identity(st, b)
    assert not part["open"] and part["seen"]["first_s"] == 10.0 and part["seen"]["last_s"] == 40.1  # a measurement
    gap = done.of_identity(st, c)
    assert gap["open"] and not gap["checks"]["covered"]["ok"] and gap["checks"]["covered"]["gap_s"] == config.DONE_GAP_S
    g = gap["checks"]["covered"]["gaps"]
    assert len(g) == 1 and g[0]["from_s"] == 20.1 and g[0]["seconds"] == 39.9
    for e in (whole, part, gap):
        _no_verdict(e)
        assert set(e["checks"]) == set(done.CHECKS)


def test_candidates_are_listed(tiny, monkeypatch):
    st, dets = tiny
    a, b = _id(st, dets, 0), _id(st, dets, 2)
    monkeypatch.setattr(done, "_candidates", lambda s, i: [{"identity": b, "p": 0.5, "n_clear": 100, "kind": "identity"},
                                                          {"identity": 77, "p": 0.01, "n_clear": 100}] if i == a else [])
    e = done.of_identity(st, a)
    c = e["checks"]["complete"]
    assert not c["ok"] and c["undecided"] == 1 and c["likeliest"][0]["identity"] == b and e["open"]
    # a "not sure" answer leaves the candidate undecided, marked
    questions.record_unsure(st, "ana", None, {"level": "identity", "targets": [b], "seen": [dets[2][0]],
                                              "other": {"identity": a, "seen": [dets[0][0]]}})
    assert done.of_identity(st, a)["checks"]["complete"]["likeliest"][0]["left_unsure"]


def test_a_cut_asked_for_is_listed_inside(tiny):
    st, dets = tiny
    a = _id(st, dets, 0)
    st.asked_set("cut.request", {"dets": [dets[1][500]]}, "open", "ana")
    e = done.of_identity(st, a)
    assert not e["checks"]["pure"]["ok"] and e["checks"]["pure"]["questions"][0]["shape"] == "cut" and e["open"]


def test_assess_counts_the_recording(tiny):
    st, dets = tiny
    a = done.assess(st, min_clear=50)
    s = a["summary"]
    assert (s["assessed"], s["open"]) == (3, 1)
    _no_verdict(s)
    lanes = done.lanes(st, 50)
    assert lanes["lanes"][_id(st, dets, 3)]["open"]["gaps"] == 1
    assert lanes["lanes"][_id(st, dets, 0)] == {"open": {"undecided": 0, "who": 0, "inside": 0, "gaps": 0}}
    _no_verdict(lanes)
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
    from accounts import accounts, login
    from synthetic import make_workspace
    data = Path(tmp_path) / "data"
    data.mkdir()
    with accounts(data) as book:
        book.add_user("boss", "correct horse battery", "admin")
    make_workspace(data, name="syn")
    monkeypatch.setattr(done, "_candidates", lambda st, identity: [])
    c = TestClient(create_app(data), follow_redirects=False)
    assert login(c, "boss").status_code == 200
    r = c.get("/api/r/syn/done")
    assert r.status_code == 200 and "summary" in r.json() and "lanes" in r.json()
    some = next(iter(r.json()["lanes"]))
    one = c.get(f"/api/r/syn/done?identity={some}").json()["identity"]
    assert one["identity"] == int(some) and set(one["checks"]) == set(done.CHECKS)
    _no_verdict({k: v for k, v in one.items() if k != "pending"})
    _no_verdict(r.json())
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
    assert not done.lanes(st, 50)["lanes"][a]["open"]["undecided"]

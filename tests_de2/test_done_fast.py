"""de2.done for a page (``of_identity(wait=False)``, the Person page's "What is left for this person"): it answers at
once, never runs the questions' warm-up or refill itself, follows an edit at once, and a settled answer is exactly the
blocking one (the ``de2 done`` command and the publish checks).

The defect this guards (2026-11-29): on a natively grouped recording of 25,059 tracklets / 12,063 identities the block
was still computing after 60 s - the route ranked the attach of every lone tracklet and built the proposers' index
inside the request (204 s measured), holding the State's lock."""
from __future__ import annotations

import time

import numpy as np
import pytest

from de2 import config, done, questions
from de2.questions import Engine
from de2.state import State
from de2.workspace import Workspace
from test_geometry3d import build_scene, ident


def _same(a: dict, b: dict) -> bool:
    a = {k: v for k, v in a.items() if k != "pending"}
    return a == b


# --------------------------------------------------------------------------- real proposers, small scene
def test_settled_page_answer_is_the_blocking_one_and_follows_an_edit(tmp_path, monkeypatch):
    monkeypatch.setattr(Engine, "background", False)  # the refill after an edit runs inline
    sc = build_scene(tmp_path)  # p0c3: a lone tracklet whose attach is p0; p2 continues p0 after a gap (a link)
    st = sc.state
    p0, p1, lone = ident(sc, "p0c0"), ident(sc, "p1c0"), ident(sc, "p0c3")
    Engine.of(st).warm()
    for i in (p0, p1, lone, ident(sc, "p2c0")):
        page = done.of_identity(st, i, wait=False)
        assert page["pending"] is False and _same(page, done.of_identity(st, i))
    before = done.of_identity(st, p0, wait=False)
    assert any(c.get("tracklet") == sc.tracklets["p0c3"] for c in before["checks"]["complete"]["likeliest"])
    # an edit that changes p0's membership: what is left for p0 changes at once
    st.say_same([sc.dets["p0c3"][0]], [sc.dets["p0c0"][0]], "ana")
    assert ident(sc, "p0c3") == p0
    after = done.of_identity(st, p0, wait=False)
    assert after["n_clear"] == st.identity_summary(p0)["n_clear"] > before["n_clear"]
    assert not any(c.get("tracklet") == sc.tracklets["p0c3"] for c in after["checks"]["complete"]["likeliest"])
    assert after["pending"] is False and _same(after, done.of_identity(st, p0))
    sc.geometry.close()


def test_never_ranks_during_the_warm_up(tmp_path, monkeypatch):
    sc = build_scene(tmp_path)
    st = sc.state
    monkeypatch.setattr(Engine, "start", lambda self: self)  # the warm-up has not got anywhere yet
    calls = []
    monkeypatch.setattr(questions, "_attach", lambda s, tl: calls.append(tl) or [])
    monkeypatch.setattr(questions, "_links", lambda s, i: calls.append(i) or [])
    e = done.of_identity(st, ident(sc, "p0c0"), wait=False)
    assert e["pending"] is True and calls == []
    assert e["checks"]["covered"]["ok"] in (True, False) and e["n_clear"] > 0  # the rest is there at once
    sc.geometry.close()


# --------------------------------------------------------------------------- a recording of realistic size
N_TL, N_ID, N_EDGE, N_CAM, PER_TL = 25_000, 12_000, 65_000, 12, 24
SLOW_S = 0.0005  # per proposer call while "slow": the old route made one per lone tracklet (> 5 s here)
PAGE_LIMIT_S = 0.300


def _realistic(tmp_path):
    """25,000 tracklets in 12,000 identities (one of 1,200 tracklets, one of 600, the rest small; about 10,000 alone),
    65,000 machine edges, 600,000 detections."""
    rng = np.random.default_rng(3)
    ident_of = np.r_[np.arange(N_ID), np.zeros(1199, np.int64), np.ones(599, np.int64),
                     rng.integers(2, 1500, N_TL - N_ID - 1798)]
    rng.shuffle(ident_of)
    n = N_TL * PER_TL
    cam = rng.integers(0, N_CAM, N_TL)
    t0 = rng.integers(0, 36_000 - PER_TL, N_TL)
    tl = np.repeat(np.arange(N_TL), PER_TL)
    t = t0[tl] + np.tile(np.arange(PER_TL), N_TL)
    frame = t * 3 + cam[tl]
    key = cam[tl].astype(np.int64) << 32 | frame
    o = np.argsort(key, kind="stable")
    first = np.r_[0, np.flatnonzero(np.diff(key[o])) + 1]
    idx = np.empty(n, np.int64)
    idx[o] = np.arange(n) - np.repeat(first, np.diff(np.r_[first, n]))
    det = {"cameras": [f"c{i}" for i in range(N_CAM)], "cam": cam[tl], "frame": frame, "idx": idx, "t": t,
           "clear": np.ones(n, bool)}
    by = np.argsort(ident_of, kind="stable")
    same = ident_of[by][1:] == ident_of[by][:-1]
    x, y = list(by[:-1][same]), list(by[1:][same])
    multi = [list(by[ident_of[by] == i]) for i in np.unique(ident_of[by][1:][same])]
    sizes = np.array([len(m) for m in multi], float)
    while len(x) < N_EDGE:  # more edges inside identities, by size
        m = multi[int(rng.choice(len(multi), p=sizes / sizes.sum()))]
        a, b = rng.choice(len(m), 2, replace=False)
        x.append(m[a]), y.append(m[b])
    edges = [("link", int(u) * PER_TL + PER_TL - 1, int(v) * PER_TL, 0.8) for u, v in zip(x, y)]
    st = State.create(Workspace("big", tmp_path / "big"), det, tl, None, edges, source={"synthetic": "realistic"})
    return st


def test_page_answers_in_time_on_a_recording_of_realistic_size(tmp_path, monkeypatch):
    st = _realistic(tmp_path)
    rows = st.identities(0)
    by_size = sorted(rows, key=lambda r: -r["n_tracklets"])
    big, mid = by_size[0]["id"], next(r["id"] for r in by_size if 20 <= r["n_tracklets"] <= 60)
    single = next(r["id"] for r in rows if r["n_tracklets"] == 1)
    assert by_size[0]["n_tracklets"] >= 1000
    slow = {"on": True}

    def attach(s, tl):  # a candidate for some lone tracklets: the largest identity
        if slow["on"]:
            time.sleep(SLOW_S)
        return [{"identity": big, "score": 0.9, "n_match": 5, "n_compared": 5, "n_overlap": 0}] if tl % 7 == 0 else []

    def links(s, i):
        if slow["on"]:
            time.sleep(SLOW_S)
        return [{"identity": (i + 1) % N_ID, "p": 0.4, "n_clear": PER_TL, "why": {}}]
    monkeypatch.setattr(questions, "_attach", attach)
    monkeypatch.setattr(questions, "_links", links)

    def timed(i):
        t = time.perf_counter()
        e = done.of_identity(st, i, wait=False)
        return e, time.perf_counter() - t

    # 1. the server has just started: nothing ranked yet (the warm-up would take minutes on felix)
    monkeypatch.setattr(Engine, "start", lambda self: self)
    for i in (big, mid, single):
        e, dt = timed(i)
        assert e["pending"] is True and dt < PAGE_LIMIT_S, (i, dt)
    monkeypatch.undo()
    monkeypatch.setattr(questions, "_attach", attach)
    monkeypatch.setattr(questions, "_links", links)
    # 2. warm: cold (first read of each person) and warm reads, settled and exactly the blocking answer
    slow["on"] = False
    Engine.of(st).warm()
    for rep in ("cold", "warm"):
        for i in (big, mid, single):
            e, dt = timed(i)
            assert e["pending"] is False and dt < PAGE_LIMIT_S, (rep, i, dt)
    for i in (big, mid, single):
        assert _same(done.of_identity(st, i, wait=False), done.of_identity(st, i))
    # 3. an edit that splits the largest identity: answered at once with its new membership, candidates pending
    #    while the refill ranks again in the background (slow), then settled and equal to the blocking answer
    slow["on"] = True
    m = st.tracklets_of(big)
    out = st.say_different([int(st.dets_of(m[0])[0])], [int(st.dets_of(m[-1])[0])], "ana")
    assert out.status == "applied" and len(st.tracklets_of(big)) < len(m)
    e, dt = timed(big)
    assert dt < PAGE_LIMIT_S, dt
    assert e["n_clear"] == st.identity_summary(big)["n_clear"]
    slow["on"] = False
    eng = Engine.of(st)
    deadline = time.time() + 120
    while e["pending"] and time.time() < deadline:
        if eng._refill_thread is not None:
            eng._refill_thread.join(timeout=5)
        e = done.of_identity(st, big, wait=False)
    assert e["pending"] is False and _same(e, done.of_identity(st, big))

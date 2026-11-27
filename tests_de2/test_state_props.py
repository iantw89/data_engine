"""de2.state: random operation sequences against verify(), replay determinism, crash safety, threads."""
import os
import threading

import numpy as np
import pytest

from de2 import state as state_mod
from de2.state import State
from synthetic import make_workspace, snapshot


def random_ops(st, truth, rng, n):
    """Yield (name, kwargs) for n random operations valid against the current state of `st`."""
    for _ in range(n):
        tls = sorted(st._tracklets)
        kind = rng.choice(["same", "same", "different", "different", "cut", "reject", "retract", "machine",
                           "retry"])
        if kind == "retry":
            held = st.conflicts()
            if held:
                yield "retry", {"evidence_id": held[int(rng.integers(0, len(held)))]["id"], "author": "u",
                                "force": bool(rng.random() < 0.5)}
            continue

        def det_of(t):
            d = st.dets_of(int(t))
            return int(d[rng.integers(0, len(d))])

        if kind in ("same", "different"):
            k = int(rng.integers(1, 4))
            pick = rng.choice(tls, size=2 * k, replace=False)
            a, b = [det_of(t) for t in pick[:k]], [det_of(t) for t in pick[k:]]
            if kind == "same":
                yield "say_same", {"a": a, "b": b, "author": "u", "force": bool(rng.random() < 0.2)}
            else:
                yield "say_different", {"a": a, "b": b, "author": "u", "odd": rng.choice([None, "a", "b"])}
        elif kind == "cut":
            yield "cut", {"at": det_of(rng.choice(tls)), "author": "u", "keep_apart": bool(rng.random() < 0.7)}
        elif kind == "reject":
            if rng.random() < 0.5:
                yield "reject", {"tracklet": int(rng.choice(tls)), "reason": "not_object", "author": "u"}
            else:
                t = int(rng.choice(tls))
                d = st.dets_of(t)
                yield "reject", {"dets": d[: max(1, len(d) // 3)].tolist(), "author": "u",
                                 "reason": str(rng.choice(["mixed", "bad_pose", "not_object"]))}
        elif kind == "retract":
            last = st.log(limit=1)[0]["id"]
            target = int(rng.integers(1, last + 1))
            yield "retract", {"evidence_id": target, "author": "u"}
        else:
            pick = rng.choice(tls, size=4, replace=False)
            yield "add_machine_edges", {"rule": "attach", "edges": [(det_of(pick[0]), det_of(pick[1]), 0.6),
                                                                     (det_of(pick[2]), det_of(pick[3]), None)]}


def parity_check(state, ta, tb):
    """A deterministic geometric check: 'seen apart' when the smallest tracklets have different parity mod 7."""
    return {"kind": "seen_apart"} if (min(ta) + min(tb)) % 7 == 0 else None


@pytest.mark.parametrize("seed", range(6))
def test_random_sequences_verify(tmp_path, seed):
    ws, st, truth = make_workspace(tmp_path, seed=seed, n_people=7)
    if seed % 2:
        State.checks[:] = [parity_check]
    rng = np.random.default_rng(100 + seed)
    statuses = {}
    for name, kw in random_ops(st, truth, rng, 60):
        o = getattr(st, name)(**kw)
        statuses[o.status] = statuses.get(o.status, 0) + 1
        st.verify()
    assert statuses.get("applied", 0) > 10
    st.close()
    st2 = State.open(ws)
    st2.verify()
    assert st2.rebuild() == 0


def test_replay_reproduces_state(tmp_path):
    ws, st, truth = make_workspace(tmp_path, seed=4, name="first")
    State.checks[:] = [parity_check]
    rng = np.random.default_rng(7)
    calls = []
    for name, kw in random_ops(st, truth, rng, 50):
        kw = dict(kw, ts=f"2026-11-01T00:00:{len(calls):02d}+00:00")
        getattr(st, name)(**kw)
        calls.append((name, kw))
    ws2, st2, _ = make_workspace(tmp_path, seed=4, name="second")
    for name, kw in calls:
        getattr(st2, name)(**kw)
    a, b = snapshot(st), snapshot(st2)
    assert a == b
    assert [r["ts"] for r in st.log(1000)][:-1] == [r["ts"] for r in st2.log(1000)][:-1]
    st2.verify()


def _fail_once(monkeypatch, obj, name, when=lambda *a, **k: True):
    real = getattr(obj, name)
    state = {"done": False}

    def fake(*a, **k):
        if not state["done"] and when(*a, **k):
            state["done"] = True
            raise RuntimeError("injected failure")
        return real(*a, **k)

    monkeypatch.setattr(obj, name, fake)


def _crash_ops(st, truth):
    a, b = truth.wrong_edges[0]
    t, at = next(iter(truth.switches.items()))
    return [("say_different", dict(a=[a], b=[b], author="u")),
            ("say_same", dict(a=[a], b=[truth.wrong_edges[1][1]], author="u")),
            ("cut", dict(at=at, author="u")),
            ("reject", dict(tracklet=st.tracklet_of_det(b), reason="not_object", author="u")),
            ("retract", dict(evidence_id=2, author="u"))]


@pytest.mark.parametrize("where", ["recompute", "set_meta", "stage_arrays", "commit"])
def test_exception_inside_an_operation_leaves_the_state(tmp_path, monkeypatch, where):
    ws, st, truth = make_workspace(tmp_path, seed=2)
    for name, kw in _crash_ops(st, truth):
        before = snapshot(st)
        parts = {i["id"]: st.tracklets_of(i["id"]) for i in st.identities()}
        with monkeypatch.context() as m:
            if where == "recompute":
                _fail_once(m, State, "_recompute")
            elif where == "set_meta":
                _fail_once(m, State, "_set_meta")
            elif where == "stage_arrays":
                _fail_once(m, state_mod.np, "save")
            else:
                _fail_once(m, State, "_stage_arrays")
            try:
                getattr(st, name)(**kw)
                failed = False
            except RuntimeError:
                failed = True
        if failed:
            assert snapshot(st) == before
            assert {i["id"]: st.tracklets_of(i["id"]) for i in st.identities()} == parts
            assert not any(p.exists() for p in st._next_paths().values())
            st.verify()
            getattr(st, name)(**kw)  # and the same operation then works
        st.verify()


def test_crash_after_commit_rolls_forward(tmp_path, monkeypatch):
    ws, st, truth = make_workspace(tmp_path, seed=2, name="a")
    ws2, ref, _ = make_workspace(tmp_path, seed=2, name="b")
    t, at = next(iter(truth.switches.items()))
    ref.cut(at, "u", ts="2026-11-01T00:00:00+00:00")
    with monkeypatch.context() as m:
        _fail_once(m, os, "replace", when=lambda src, dst: str(src).endswith(".next"))
        with pytest.raises(RuntimeError):
            st.cut(at, "u", ts="2026-11-01T00:00:00+00:00")
    assert snapshot(st) == snapshot(ref)  # committed: memory and files follow the database
    st.verify()
    # a crash between the commit and the renames: the next open finishes the renames
    tl_now = np.load(ws.tracklet_of_npy)
    st.close()
    nxt = ws.tracklet_of_npy.with_name("tracklet_of.npy.next")
    os.replace(ws.tracklet_of_npy, nxt)
    np.save(ws.tracklet_of_npy, np.zeros_like(tl_now))
    gen = int((ws.arrays / "arrays.gen").read_text())
    (ws.arrays / "arrays.gen").write_text(str(gen - 1))
    st = State.open(ws)
    assert np.array_equal(np.load(ws.tracklet_of_npy), tl_now) and not nxt.exists()
    st.verify()


def test_uncommitted_next_files_are_dropped_at_open(tmp_path):
    ws, st, truth = make_workspace(tmp_path, seed=1)
    st.close()
    nxt = ws.flags_npy.with_name("flags.npy.next")
    with open(nxt, "wb") as f:  # an attempt that never committed
        np.save(f, np.full(10, 1, np.uint8))
    st = State.open(ws)
    assert not nxt.exists()
    st.verify()


def test_threads(tmp_path):
    ws, st, truth = make_workspace(tmp_path, seed=5, n_people=8)
    errors = []

    def worker(k):
        rng = np.random.default_rng(k)
        try:
            for _ in range(8):
                tls = sorted(st._tracklets)
                x, y = rng.choice(tls, 2, replace=False)
                with st._lock:  # pick dets consistently with the state the operation will see
                    a, b = int(st.dets_of(int(x))[0]), int(st.dets_of(int(y))[0])
                (st.say_same if rng.random() < 0.5 else st.say_different)([a], [b], f"u{k}")
                st.identities()
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors
    assert len(st.log(1000)) == 1 + 32
    st.verify()

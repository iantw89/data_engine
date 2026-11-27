"""de2.propose on the synthetic 3D scene of test_geometry3d (and, when present, a real import)."""
from __future__ import annotations

import time

import numpy as np
import pytest

from de2 import propose
from de2.state import State
from de2.workspace import Workspace
from test_geometry3d import REAL, build_scene, ident


@pytest.fixture
def sc(tmp_path):
    s = build_scene(tmp_path)
    yield s
    s.geometry.close()


def test_attach_finds_the_projected_pose(sc):
    st = sc.state
    c = propose.attach(st, sc.tracklets["p0c3"])
    assert c and c[0]["identity"] == ident(sc, "p0c0")
    assert c[0]["n_compared"] == 30 and c[0]["score"] == 1.0 and c[0]["n_overlap"] == 0
    assert all(x["identity"] != ident(sc, "p1c0") or x["n_match"] == 0 for x in c)
    assert propose.decisive(c)
    # a tracklet inside an identity: compared with the rest of it
    c = propose.attach(st, sc.tracklets["p1c2"])
    assert c[0]["identity"] == ident(sc, "p1c0") and c[0]["score"] == 1.0


def test_attach_excludes_human_different_and_occupied_camera(tmp_path):
    s = build_scene(tmp_path, extra=[("q", 0, 1, 0, 29, 500.0)])
    st = s.state
    st.say_different([s.dets["p0c3"][0]], [s.dets["p0c0"][0]], author="t")
    assert all(x["identity"] != ident(s, "p0c0") for x in propose.attach(st, s.tracklets["p0c3"]))
    # q is in camera 0, where p1 already has its own detection far away at every instant: excluded
    assert all(x["identity"] != ident(s, "p1c0") for x in propose.attach(st, s.tracklets["q"]))
    s.geometry.close()


def test_auto_attach_commits_decisive_only(sc):
    st = sc.state
    target = ident(sc, "p0c0")
    r = propose.auto_attach(st, [sc.tracklets["p0c3"], sc.tracklets["p2c0"]])
    assert [a["tracklet"] for a in r["attached"]] == [sc.tracklets["p0c3"]]
    assert st.identity_of(sc.tracklets["p0c3"]) == target
    assert r["outcome"].status == "applied"
    assert st.evidence(r["outcome"].evidence_id)["source"] == "machine:attach"
    # p2c0 is in a multi-camera identity whose other members it already matches: nothing better to join
    assert r["open"] and r["open"][0]["tracklet"] == sc.tracklets["p2c0"]
    st.verify()
    # retractable like any machine evidence
    st.retract(r["outcome"].evidence_id, author="t")
    assert st.identity_of(sc.tracklets["p0c3"]) != target


def test_unattached_lists_lone_tracklets_with_candidates(sc):
    u = propose.unattached(sc.state, min_clear=10)
    assert [x["tracklet"] for x in u] == [sc.tracklets["p0c3"]]
    assert u[0]["candidates"][0]["identity"] == ident(sc, "p0c0")


def test_links_ranks_the_continuation(sc):
    st = sc.state
    a, b, c = ident(sc, "p0c0"), ident(sc, "p2c0"), ident(sc, "p1c0")
    r = propose.links(st, a)
    assert r[0]["identity"] == b
    assert r[0]["why"]["same_time"] is False and r[0]["why"]["gap_s"] == pytest.approx(0.3)
    assert r[0]["p"] > 0.5
    assert all(x["identity"] != c for x in r)  # p1 is seen apart from p0 at the same time
    back = propose.links(st, b)
    assert back[0]["identity"] == a
    # a human "different" removes the candidate; the cached index follows the operation
    st.say_different([sc.dets["p0c0"][-1]], [sc.dets["p2c0"][0]], author="t")
    assert all(x["identity"] != b for x in propose.links(st, a))


def test_links_unreachable_is_excluded(tmp_path):
    # 'far' (p1 tracked a second time) starts 0.1 s after p0 ends, 2.9 m away: nobody moves that fast
    s = build_scene(tmp_path, extra=[("far0", 0, 1, 30, 40, 0), ("far1", 1, 1, 30, 40, 0)])
    st = s.state
    st.say_same([s.dets["far0"][0]], [s.dets["far1"][0]], author="t")
    far = ident(s, "far0")
    assert far != ident(s, "p1c0")
    assert all(x["identity"] != far for x in propose.links(st, ident(s, "p0c0")))
    s.geometry.close()


def test_appearance_vectors_from_old_caches_drive_links(tmp_path):
    import json

    from de2 import appearance

    s = build_scene(tmp_path)
    st = s.state
    old = tmp_path / "old"
    src = json.loads(st.ws.source_json.read_text())
    st.ws.source_json.write_text(json.dumps({**src, "old_workspace": str(old)}))
    rng = np.random.default_rng(0)
    looks = {p: rng.normal(size=16) for p in range(3)}
    looks[2] = looks[0] + 0.05 * rng.normal(size=16)  # p2 looks like p0
    offset = np.searchsorted(st.det["cam"], np.arange(4))
    for c in range(4):
        dets = [d for nm, ds in s.dets.items() for d in ds[::5] if st.det["cam"][d] == c]
        person = [s.person_of_tracklet[st.tracklet_of[d]] for d in dets]
        (old / "evidence" / "appearance_links_recording").mkdir(parents=True, exist_ok=True)
        np.savez(old / "evidence" / "appearance_links_recording" / f"cam{c}.npz",
                 rows=np.array(dets) - offset[c], embedding=np.array([looks[p] for p in person], np.float16))
    counts = appearance.build(st.ws, st.cameras, st.det["cam"])
    assert counts["recording"] > 0 and counts["generic"] == 0
    det, vec = appearance.load(st)["recording"]
    assert np.allclose(np.linalg.norm(np.asarray(vec, np.float32), axis=1), 1, atol=1e-2)
    r = propose.links(st, ident(s, "p0c0"))
    assert r[0]["identity"] == ident(s, "p2c0") and r[0]["why"]["appearance"] > 0.9
    s.geometry.close()


def test_no_deadlock_between_operations_and_proposers(tmp_path):
    """Writers go through State (its lock, then the geometric check and the listeners); readers go through the
    Geometry and the proposers (their locks, then State reads). Must finish; a deadlock fails instead of hanging."""
    import threading

    s = build_scene(tmp_path, extra=[("q", 0, 1, 0, 29, 500.0), ("d", 0, 0, 5, 20, 1.0)])
    st, g = s.state, s.geometry
    names = list(s.dets)
    stop = threading.Event()
    errors: list = []

    def guard(fn):
        def run(seed):
            rng = np.random.default_rng(seed)
            while not stop.is_set():
                try:
                    fn(rng)
                except Exception as error:  # noqa: BLE001 - reported below
                    errors.append(repr(error))
                    return
        return run

    def det(rng):
        return int(rng.choice(s.dets[names[rng.integers(len(names))]]))

    def write(rng):
        op = rng.integers(3)
        if op == 0:
            st.say_same([det(rng)], [det(rng)], author="stress", source="machine:stress")
        elif op == 1:
            a, b = det(rng), det(rng)
            if st.tracklet_of_det(a) != st.tracklet_of_det(b):
                st.say_different([a], [b], author="stress", source="machine:stress")
        else:
            rows = [e for e in st.log(limit=20) if e["source"] == "machine:stress" and e["status"] == "applied"]
            if rows:
                st.retract(rows[0]["id"], author="stress", source="machine:stress")

    def read(rng):
        ids = [r["id"] for r in st.identities()]
        i = int(rng.choice(ids))
        op = rng.integers(5)
        if op == 0:
            g.positions(i)
        elif op == 1:
            j = int(rng.choice(ids))
            if i != j:
                g.seen_apart(st.tracklets_of(i), st.tracklets_of(j))
        elif op == 2:
            propose.links(st, i)
        elif op == 3:
            propose.attach(st, s.tracklets[names[rng.integers(len(names))]])
        else:
            propose.warm(st)

    threads = [threading.Thread(target=guard(write), args=(k,), daemon=True) for k in range(2)] + \
        [threading.Thread(target=guard(read), args=(10 + k,), daemon=True) for k in range(4)]
    for t in threads:
        t.start()
    time.sleep(3.0)
    stop.set()
    for t in threads:
        t.join(timeout=20)
    assert not any(t.is_alive() for t in threads), "deadlock: threads still running"
    assert not errors, errors[:5]
    st.verify()
    s.geometry.close()


@pytest.mark.skipif(not (REAL / "state.sqlite3").is_file(), reason="no imported real workspace")
def test_real_workspace_links_and_attach_are_fast():
    st = State.open(Workspace(REAL.name, REAL))
    big = st.identities()[0]["id"]
    propose.links(st, big)  # builds the index
    t = time.perf_counter()
    propose.links(st, big)
    assert time.perf_counter() - t < 0.3
    lone = propose.unattached(st, limit=3)
    assert isinstance(lone, list)

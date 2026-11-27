"""de2.state: creation, reads and every operation with every conflict kind."""
import numpy as np
import pytest

from de2.state import BAD_POSE, MIXED, NOT_OBJECT, RETIRED, State
from de2.graph import UnionFind
from de2.workspace import Workspace
from synthetic import make_scene, make_tiny, snapshot


def partition(st):
    """Identities as a set of frozensets of tracklets."""
    return {frozenset(st.tracklets_of(i["id"])) for i in st.identities()}


def without_evidence(snap):
    return {k: v for k, v in snap.items() if k not in ("evidence", "meta")}


# ---------------------------------------------------------------- create / open / reads
def test_create_identities_are_components_of_machine_edges(scene):
    ws, st, truth = scene
    st.verify()
    uf = UnionFind()
    for t in st._tracklets:
        uf.add(t)
    for rule, a, b, s in truth.scene.machine_edges:
        uf.union(st.tracklet_of_det(a), st.tracklet_of_det(b))
    groups = {}
    for t in st._tracklets:
        groups.setdefault(uf.find(t), set()).add(t)
    assert partition(st) == {frozenset(g) for g in groups.values()}
    ids = [i["id"] for i in st.identities()]
    assert sorted(ids) == list(range(1, len(ids) + 1))
    ns = [i["n"] for i in st.identities()]
    assert ns == sorted(ns, reverse=True)
    assert st.identity_summary(1)["n"] == max(ns)
    assert len(st.log()) == 1 and st.log()[0]["source"] == "machine:link"
    assert ws.source_json.exists() and ws.det_npz.exists()


def test_create_refuses_existing_and_bad_flags(scene, tmp_path):
    ws, st, truth = scene
    s = truth.scene
    with pytest.raises(FileExistsError):
        State.create(ws, s.det, s.tracklet_of)
    flags = np.zeros(len(s.tracklet_of), np.uint8)
    flags[0] = NOT_OBJECT
    with pytest.raises(ValueError):
        State.create(Workspace("b", tmp_path / "b"), s.det, s.tracklet_of, flags=flags)
    flags[0] = RETIRED
    st2 = State.create(Workspace("c", tmp_path / "c"), s.det, s.tracklet_of, flags=flags)
    t = st2.tracklet_of_det(0)
    if t >= 0:
        assert st2.tracklet_summary(t)["n_ok"] == st2.tracklet_summary(t)["n"] - 1
    st2.verify()


def test_reopen_gives_same_state(scene):
    ws, st, truth = scene
    a, b = truth.wrong_edges[0]
    st.say_different([a], [b], "ian")
    before = snapshot(st)
    parts = partition(st)
    st.close()
    st2 = State.open(ws)
    assert st2 is not st
    assert snapshot(st2) == before and partition(st2) == parts
    assert State.open(ws) is st2
    st2.verify()


def test_reads(scene):
    ws, st, truth = scene
    rng = np.random.default_rng(0)
    for d in rng.integers(0, st.n_det, 50).tolist():
        assert st.det_of_key(st.key_of_det(d)) == d
    assert st.det_of_key("nocam/1/2") is None and st.det_of_key("cam0/99999/0") is None
    for t in list(st._tracklets)[:10]:
        d = st.dets_of(t)
        assert (np.diff(st.det["frame"][d]) > 0).all()
        assert (st.tracklet_of[d] == t).all()
        i = st.identity_of(t)
        assert t in st.tracklets_of(i)
    with pytest.raises(ValueError):
        st.dets_of(0)[0] = 1  # read-only
    i = st.identities()[0]["id"]
    inside = st.edges_between(i, i, "same")
    assert inside and all(e["kind"] == "same" and e["active"] for e in inside)
    assert st.identities(min_clear=10 ** 9) == []


def test_tracks_of(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 12, 20), (0, 40, 50), (1, 0, 5)],
                         [(0, 1, 0.9), (1, 2, 0.9), (3, 0, 0.9)])
    i = st.identity_of(0)
    tracks = st.tracks_of(i)
    assert [(tr["k"], tr["t0"], tr["t1"], tr["tracklets"]) for tr in tracks] == [
        (1, 0, 20, [0, 1, 3]), (2, 40, 50, [2])]


# ---------------------------------------------------------------- say_same
def test_say_same_merges_larger_keeps_id_and_noop(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 30), (1, 0, 10), (2, 0, 5)])
    i0, i1 = st.identity_of(0), st.identity_of(1)
    o = st.say_same([dets[1][0]], [dets[0][3]], "ian")
    assert o.status == "applied" and o.conflict is None
    assert o.changes["merged"] == [[i0, i1]] and o.changes["dets"] == 11
    assert st.identity_of(1) == i0 and i1 not in [x["id"] for x in st.identities()]
    assert o.changes["ranges"] == [[i0, 0, 10], [i1, 0, 10]]
    edges = st.edges_of_evidence(o.evidence_id)
    assert len(edges) == 1 and edges[0]["source"] == "human" and {edges[0]["ta"], edges[0]["tb"]} == {0, 1}
    o2 = st.say_same([dets[0][5]], [dets[1][2]], "ian")
    assert o2.status == "noop" and len(st.edges_of_evidence(o2.evidence_id)) == 1
    with pytest.raises(ValueError):
        st.say_same([dets[0][1]], [], "ian")
    # star over three identities at once
    o4 = st.say_same([dets[2][0]], [dets[0][0], dets[1][0]], "ian")
    assert o4.status == "applied" and st.identity_of(2) == i0
    assert len(st.edges_of_evidence(o4.evidence_id)) == 2
    st.verify()


def test_say_same_through_machine_edge_cuts_it(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 10)], [(1, 2, 0.9)])
    d = st.say_different([dets[0][0]], [dets[2][0]], "ian")
    assert d.status == "noop"
    o = st.say_same([dets[0][1]], [dets[1][1]], "lab")
    assert o.status == "applied" and partition(st) == {frozenset({0, 1}), frozenset({2})}
    e = [e for e in st._edges.values() if e.source == "machine:link"][0]
    assert e.active == 0 and e.cut_by == o.evidence_id
    st.verify()


def test_say_same_conflict_said_different_on_human_path_not_forced(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 10)])
    s12 = st.say_same([dets[1][0]], [dets[2][0]], "ana")
    d = st.say_different([dets[0][0]], [dets[2][0]], "ian")
    before = without_evidence(snapshot(st))
    o = st.say_same([dets[0][1]], [dets[1][1]], "lab", force=True)
    assert o.status == "conflict" and o.conflict["kind"] == "said_different"
    assert o.conflict["evidence"] == sorted([d.evidence_id, s12.evidence_id])
    assert without_evidence(snapshot(st)) == before
    assert st.evidence(o.evidence_id)["status"] == "conflict" and st.conflicts()[0]["id"] == o.evidence_id
    st.verify()


@pytest.mark.parametrize("human_pair,cut_pair,expect", [
    ((2, 3), (1, 2), {frozenset({0, 1}), frozenset({2, 3})}),
    ((1, 2), (2, 3), {frozenset({0, 1, 2}), frozenset({3})})])
def test_say_same_mixed_human_machine_path(tmp_path, human_pair, cut_pair, expect):
    # human different 0-3; a human same and a machine edge join 1..3: the machine edge is cut, whichever side
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 10), (0, 20, 30)], [cut_pair + (0.5,)])
    x, y = human_pair
    st.say_same([dets[x][0]], [dets[y][0]], "ana")
    st.say_different([dets[0][0]], [dets[3][0]], "ian")
    o = st.say_same([dets[0][1]], [dets[1][1]], "lab")
    assert o.status == "applied" and partition(st) == expect
    e = [e for e in st._edges.values() if e.source == "machine:link"][0]
    assert {e.ta, e.tb} == set(cut_pair) and e.cut_by == o.evidence_id
    st.verify()


def test_say_same_net_effect_merges_and_splits(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 3), (1, 0, 10), (2, 0, 10), (0, 20, 30)], [(1, 2, 0.9), (2, 3, 0.3)])
    x, i0 = st.identity_of(1), st.identity_of(0)
    st.say_different([dets[0][0]], [dets[3][0]], "ian")
    o = st.say_same([dets[0][1]], [dets[1][1]], "lab")
    assert partition(st) == {frozenset({0, 1, 2}), frozenset({3})}
    assert st.identity_of(0) == x
    assert o.changes["merged"] == [[x, i0]] and o.changes["split"] == [[x, st.identity_of(3)]]
    st.verify()


def test_retract_of_different_applies_held_same(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10)])
    d = st.say_different([dets[0][0]], [dets[1][0]], "ian")
    s = st.say_same([dets[0][1]], [dets[1][1]], "ana", ts="2026-11-02T00:00:00+00:00")
    assert s.status == "conflict"
    n_rows = len(st.log(100))
    r = st.retract(d.evidence_id, "ian")
    assert r.changes["retried"] == [[s.evidence_id, "applied"]] and r.changes["merged"]
    row = st.evidence(s.evidence_id)
    assert row["status"] == "applied" and row["ts"] == "2026-11-02T00:00:00+00:00" and row["author"] == "ana"
    assert row["result"]["retries"][0]["after_retract"] == r.evidence_id and "conflict" not in row["result"]
    assert len(st.log(100)) == n_rows + 1 and st.conflicts() == []
    assert st.identity_of(0) == st.identity_of(1)
    st.verify()


def test_retry_with_force_on_seen_apart(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10)])
    State.checks[:] = [lambda s, a, b: {"kind": "seen_apart", "detail": {"m": 2.0}}]
    o = st.say_same([dets[0][0]], [dets[1][0]], "ian")
    assert o.status == "conflict"
    n_rows = len(st.log(100))
    r = st.retry(o.evidence_id, "ian")
    assert r.evidence_id == o.evidence_id and r.status == "conflict" and r.conflict["kind"] == "seen_apart"
    st.verify()
    r = st.retry(o.evidence_id, "ian", force=True)
    assert r.status == "applied" and st.identity_of(0) == st.identity_of(1)
    row = st.evidence(o.evidence_id)
    assert row["status"] == "applied" and [x["status"] for x in row["result"]["retries"]] == ["conflict", "applied"]
    assert row["result"]["retries"][1]["force"] is True
    assert all(e["evidence"] == o.evidence_id for e in st.edges_of_evidence(o.evidence_id))
    assert len(st.log(100)) == n_rows
    with pytest.raises(ValueError):
        st.retry(o.evidence_id, "ian")
    st.verify()


def test_create_rejects_unknown_tracklet_metadata(tmp_path):
    s = make_scene(seed=1)
    with pytest.raises(ValueError, match="absent"):
        State.create(Workspace("x", tmp_path / "x"), s.det, s.tracklet_of, {10 ** 6: {"origin": "import:x"}})


def test_human_same_overrides_machine_different(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10)])
    m = st.say_different([dets[0][0]], [dets[1][0]], "bot", source="machine:apart")
    machine_blocked = st.add_machine_edges("link", [(dets[0][1], dets[1][1], 0.9)])
    assert machine_blocked.changes["skipped"][0][3] == "said_different"
    o = st.say_same([dets[0][2]], [dets[1][2]], "ian")
    assert o.status == "applied" and st.identity_of(0) == st.identity_of(1)
    e = st.edges_of_evidence(m.evidence_id)[0]
    assert e["active"] == 0 and e["cut_by"] == o.evidence_id
    st.verify()


def test_checks_registry_and_force(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 10)], [(0, 1, 0.9)])
    calls = []

    def apart(state, ta, tb):
        calls.append((list(ta), list(tb)))
        return {"kind": "seen_apart", "detail": {"instants": 7}}

    State.register_check(apart)
    assert apart in State.checks
    o = st.say_same([dets[0][0]], [dets[1][0]], "ian")  # already one identity: no check
    assert o.status == "noop" and calls == []
    o = st.say_same([dets[0][0]], [dets[2][0]], "ian")
    assert o.status == "conflict" and o.conflict == {"kind": "seen_apart", "evidence": [], "detail": {"instants": 7}}
    assert calls == [([0, 1], [2])]
    assert st.identity_of(2) != st.identity_of(0)
    o = st.say_same([dets[0][0]], [dets[2][0]], "ian", force=True)
    assert o.status == "applied" and st.identity_of(2) == st.identity_of(0)
    assert st.evidence(o.evidence_id)["payload"]["force"] is True
    # machine edges never force
    st2, dets2 = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10)], name="t2")
    State.checks[:] = [lambda s, a, b: {"kind": "two_poses"}]
    r = st2.add_machine_edges("attach", [(dets2[0][0], dets2[1][0], 0.95)])
    assert r.status == "noop" and r.changes["skipped"] == [[dets2[0][0], dets2[1][0], 0.95, "two_poses"]]
    o = st2.say_same([dets2[0][0]], [dets2[1][0]], "ian")
    assert o.conflict["kind"] == "two_poses"
    st.verify()
    st2.verify()


def test_force_never_overrides_said_different_with_checks(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10)])
    State.checks[:] = [lambda s, a, b: {"kind": "seen_apart"}]
    d = st.say_different([dets[0][0]], [dets[1][0]], "ian")
    o = st.say_same([dets[0][0]], [dets[1][0]], "ian", force=True)
    assert o.conflict["kind"] == "said_different" and o.conflict["evidence"] == [d.evidence_id]


# ---------------------------------------------------------------- say_different
def test_say_different_between_identities_and_pair_cap(tmp_path):
    spans = [(c % 3, 0, 4) for c in range(20)]
    st, dets = make_tiny(tmp_path, spans)
    o = st.say_different([dets[k][0] for k in range(10)], [dets[k][0] for k in range(10, 20)], "ian")
    assert o.status == "noop" and len(st.edges_of_evidence(o.evidence_id)) == 64
    st.verify()


def test_say_different_min_cut_cuts_weakest(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 30), (0, 20, 30)],
                         [(0, 1, 0.9), (1, 2, 0.2), (2, 3, 0.9)])
    i = st.identity_of(0)
    o = st.say_different([dets[0][0]], [dets[3][0]], "ian")
    assert o.status == "applied"
    assert partition(st) == {frozenset({0, 1}), frozenset({2, 3})}
    assert st.identity_of(2) == i  # 31 + 11 detections against 11 + 11: the larger part keeps the id
    (kept, new), = o.changes["split"]
    assert kept == i and new == st.identity_of(0)
    cut = [e for e in st._edges.values() if e.cut_by == o.evidence_id]
    assert len(cut) == 1 and {cut[0].ta, cut[0].tb} == {1, 2} and cut[0].active == 0
    st.verify()


def test_say_different_parallel_edges_sum(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 10)], [(0, 1, 0.3), (1, 2, 0.5)])
    st.add_machine_edges("link", [(dets[0][2], dets[1][2], 0.3)])  # 0-1 now weighs 0.6 > 0.5
    st.say_different([dets[0][0]], [dets[2][0]], "ian")
    assert partition(st) == {frozenset({0, 1}), frozenset({2})}
    st.verify()


@pytest.mark.parametrize("odd,alone", [("a", 0), ("b", 2)])
def test_say_different_odd_breaks_ties(tmp_path, odd, alone):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 10)], [(0, 1, 0.5), (1, 2, 0.5)])
    st.say_different([dets[0][0]], [dets[2][0]], "ian", odd=odd)
    assert frozenset({alone}) in partition(st)
    st.verify()


def test_say_different_conflict_said_same(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 10)], [(1, 2, 0.4)])
    s1 = st.say_same([dets[0][0]], [dets[1][0]], "ian")
    s2 = st.say_same([dets[1][1]], [dets[2][1]], "ana")
    before = without_evidence(snapshot(st))
    o = st.say_different([dets[0][3]], [dets[2][3]], "ian")
    assert o.status == "conflict" and o.conflict["kind"] == "said_same"
    assert o.conflict["evidence"] == sorted([s1.evidence_id, s2.evidence_id])
    assert without_evidence(snapshot(st)) == before
    st.verify()


def test_say_different_same_tracklet(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10)])
    o = st.say_different([dets[0][0], dets[1][0]], [dets[0][5]], "ian")
    assert o.status == "conflict" and o.conflict["kind"] == "same_tracklet"
    assert o.conflict["detail"] == {"tracklet": 0}


# ---------------------------------------------------------------- cut
def test_cut_keep_apart(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 20), (1, 21, 60)], [(0, 1, 0.9)])
    i = st.identity_of(0)
    at = dets[0][10]
    o = st.cut(at, "ian")
    assert o.status == "applied"
    (p, c), = o.changes["cut"]
    assert p == 0 and c == 2
    assert st.dets_of(0).tolist() == dets[0][:10] and st.dets_of(2).tolist() == dets[0][10:]
    assert st.tracklet_summary(2)["origin"] == "cut:0" and st.tracklet_summary(0)["n"] == 10
    # the machine edge anchored on the later part follows it
    e = [e for e in st._edges.values() if e.kind == "same"][0]
    assert {e.ta, e.tb} == {2, 1}
    assert st.identity_of(2) == st.identity_of(1) == i  # the larger part keeps the identity
    assert o.changes["detached"] == [0] and st.tracklets_of(st.identity_of(0)) == [0]
    diff = st.edges_of_evidence(o.evidence_id)
    assert len(diff) == 1 and diff[0]["kind"] == "different" and (diff[0]["a"], diff[0]["b"]) == (dets[0][9], at)
    assert o.changes["dets"] == 10
    assert st.evidence(o.evidence_id)["result"]["boundary"] == {"parent": 0, "child": 2, "prev": dets[0][9], "at": at}
    st.verify()
    assert st.cut(dets[0][0], "ian").status == "noop"  # nothing before the first detection
    st.verify()


def test_cut_keep_apart_min_cut_through_others(tmp_path):
    # 0's early part links to 1, its later part to 2, and 1-2 are linked: the parts stay connected unless cut
    st, dets = make_tiny(tmp_path, [(0, 0, 20), (1, 0, 5), (2, 30, 40)], [(0, 2, 0.9)])
    st.add_machine_edges("link", [(dets[0][1], dets[1][0], 0.8), (dets[1][-1], dets[2][0], 0.3)])
    o = st.cut(dets[0][10], "ian")
    assert o.status == "applied"
    c = o.changes["cut"][0][1]
    assert st.identity_of(0) != st.identity_of(c)
    assert partition(st) == {frozenset({0, 1}), frozenset({c, 2})}
    st.verify()


def test_cut_without_keep_apart(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 20), (1, 0, 5)], [(1, 0, 0.9)])
    o = st.cut(dets[0][10], "ian", keep_apart=False)
    c = o.changes["cut"][0][1]
    assert st.edges_of_evidence(o.evidence_id) == []
    assert st.identity_of(0) == st.identity_of(1) != st.identity_of(c)
    assert o.changes["detached"] == [c]
    st.verify()


def test_cut_conflict_said_same(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 20), (1, 0, 20)])
    s1 = st.say_same([dets[0][2]], [dets[1][2]], "ian")
    s2 = st.say_same([dets[1][15]], [dets[0][18]], "ian")
    before = without_evidence(snapshot(st))
    o = st.cut(dets[0][10], "ian")
    assert o.status == "conflict" and o.conflict["kind"] == "said_same"
    assert o.conflict["evidence"] == sorted([s1.evidence_id, s2.evidence_id])
    assert without_evidence(snapshot(st)) == before
    o = st.cut(dets[0][10], "ian", keep_apart=False)  # the cut alone is fine
    assert o.status == "applied"
    st.verify()


# ---------------------------------------------------------------- reject
def test_reject_tracklet_not_object_leaves_identity(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 30)], [(0, 1, 0.9), (1, 2, 0.9)])
    i = st.identity_of(2)
    o = st.reject(tracklet=1, reason="not_object", author="ian")
    assert o.status == "applied"
    assert st.identity_of(1) is None and st.tracklet_summary(1)["rejected"] == 1
    assert (st.flags[dets[1]] == NOT_OBJECT).all()
    assert partition(st) == {frozenset({0}), frozenset({2})} and st.identity_of(2) == i
    assert o.changes["split"] == [[i, st.identity_of(0)]]
    assert o.changes["dets"] == 11 + 11
    assert st.reject(tracklet=1, reason="not_object", author="ian").status == "noop"
    st.verify()


def test_reject_dets_bad_pose_and_mixed(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10)], [(0, 1, 0.9)])
    i = st.identity_of(0)
    n = st.identity_summary(i)["n"]
    o = st.reject(dets[0][2:4], reason="bad_pose", author="ian")
    assert o.status == "applied" and (st.flags[dets[0][2:4]] == BAD_POSE).all()
    assert st.identity_summary(i)["n"] == n and o.changes["dets"] == 0
    assert o.changes["ranges"] == [[i, 2, 3]]
    o = st.reject(dets[0][0:2], reason="mixed", author="ian")
    assert st.identity_summary(i)["n"] == n - 2 and o.changes["dets"] == 2
    assert (st.flags[dets[0][0:2]] == MIXED).all() and st.identity_of(0) == i
    with pytest.raises(ValueError):
        st.reject(dets[0][:1], reason="blurry", author="ian")
    st.verify()


# ---------------------------------------------------------------- machine edges
def test_add_machine_edges(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 10), (0, 20, 30)])
    st.say_different([dets[0][0]], [dets[2][0]], "ian")
    o = st.add_machine_edges("attach", [(dets[0][1], dets[1][1], 0.9), (dets[1][2], dets[2][2], 0.8),
                                        (dets[3][0], dets[3][1], 0.5), (dets[2][3], dets[3][3], None)])
    assert o.status == "applied"
    assert o.changes["skipped"] == [[dets[1][2], dets[2][2], 0.8, "said_different"],
                                    [dets[3][0], dets[3][1], 0.5, "invalid"]]
    assert partition(st) == {frozenset({0, 1}), frozenset({2, 3})}
    assert all(e["source"] == "machine:attach" for e in st.edges_of_evidence(o.evidence_id))
    st.verify()


# ---------------------------------------------------------------- evidence, listeners, sources
def test_evidence_append_only_ts_log_and_listeners(scene):
    ws, st, truth = scene
    got = []
    unsubscribe = st.subscribe(got.append)
    st.subscribe(lambda o: 1 / 0)  # a failing listener breaks nothing
    rows = {}
    a, b = truth.wrong_edges[0]
    ops = [lambda: st.say_different([a], [b], "ian", ts="2026-11-20T10:00:00+00:00"),
           lambda: st.say_same([a], [b], "ian"),
           lambda: st.reject([a], reason="bad_pose", author="ian"),
           lambda: st.retract(4, "ian")]
    for op in ops:
        op()
        for r in st.log(limit=1000):
            key = r["id"]
            stable = (r["ts"], r["author"], r["source"], r["kind"], r["payload"], r["retracts"])
            if key in rows:
                assert rows[key] == stable
            rows[key] = stable
    assert st.evidence(2)["ts"] == "2026-11-20T10:00:00+00:00"
    assert st.evidence(3)["status"] == "conflict"
    assert st.evidence(4)["status"] == "retracted" and st.evidence(5)["retracts"] == 4
    assert [r["id"] for r in st.log(limit=2)] == [5, 4] and [r["id"] for r in st.log(limit=2, offset=4)] == [1]
    assert [o.evidence_id for o in got] == [2, 3, 4, 5]
    unsubscribe()
    st.say_same([a], [a], "ian")
    assert len(got) == 4
    with pytest.raises(ValueError):
        st.say_same([a], [b], "ian", source="robot")
    st.verify()


def test_scene_helper_truth():
    s = make_scene(seed=3)
    assert s.truth.switches and len(s.truth.wrong_edges) == 3
    for t, d in s.truth.switches.items():
        assert s.tracklet_of[d] == t


def test_add_machine_edges_without_geometric_checks(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10), (2, 0, 10)])
    State.checks[:] = [lambda s, a, b: {"kind": "seen_apart"}]  # refuses every merge
    o = st.add_machine_edges("link", [(dets[0][0], dets[1][0], 0.9)])
    assert o.changes["skipped"][0][3] == "seen_apart" and st.identity_of(0) != st.identity_of(1)
    st.say_different([dets[1][1]], [dets[2][1]], "ian")
    o = st.add_machine_edges("link", [(dets[0][0], dets[1][0], 0.9), (dets[0][2], dets[2][2], 0.9)], checks=False)
    assert o.status == "applied" and st.identity_of(0) == st.identity_of(1) != st.identity_of(2)
    assert o.changes["skipped"] == [[dets[0][2], dets[2][2], 0.9, "said_different"]]  # differents still block
    st.verify()


def test_rename_logged_retractable_and_merge_labels(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 30), (1, 0, 10), (2, 0, 5), (0, 40, 50)])
    i0, i1, i2, i3 = (st.identity_of(t) for t in range(4))
    o = st.rename(i1, "Felix", "ian")
    assert o.status == "applied" and o.changes["identities"] == [i1]
    assert st.identity_summary(i1)["label"] == "Felix"
    row = st.evidence(o.evidence_id)
    assert row["kind"] == "rename" and row["payload"]["anchor"] in dets[1] and row["result"]["previous"] is None
    assert st.rename(i1, "Felix", "ian").status == "noop"
    # merge: the survivor (more detections) has no label and takes the absorbed one's
    st.say_same([dets[0][0]], [dets[1][0]], "ian")
    assert st.identity_of(1) == i0 and st.identity_summary(i0)["label"] == "Felix"
    # a survivor with its own label keeps it
    st.rename(i3, "Ana", "ian")
    st.rename(i0, "Bob", "ian")
    st.say_same([dets[0][1]], [dets[3][0]], "ian")
    assert st.identity_summary(i0)["label"] == "Bob"
    r = st.rename(i2, "Eve", "ian")
    st.retract(r.evidence_id, "ian")
    assert st.identity_summary(i2)["label"] is None
    r = st.rename(i2, "Eve", "ian")
    st.rename(i2, "Eva", "ian")
    st.retract(r.evidence_id, "ian")  # renamed since: the later name stays
    assert st.identity_summary(i2)["label"] == "Eva"
    with pytest.raises(KeyError):
        st.rename(999, "x", "ian")
    st.verify()
    st.close()
    st2 = State.open(st.ws)
    assert st2.identity_summary(i0)["label"] == "Bob" and st2.identity_summary(i2)["label"] == "Eva"


def test_asked_api_and_public_lock(tmp_path):
    st, dets = make_tiny(tmp_path, [(0, 0, 10)])
    with st.lock:  # reentrant: operations inside still work
        st.say_same([dets[0][0]], [dets[0][1]], "ian")
    i = st.asked_set("object", [5, 3, 5], "unsure", "ana")
    assert st.asked_get() == [{"id": i, "shape": "object", "anchors": [3, 5], "state": "unsure", "by": "ana",
                               "ts": st.asked_get()[0]["ts"], "evidence": None}]
    assert st.asked_set("object", [3, 5], "answered", "ana", {"answer": "x"}) == i  # upsert per (shape, anchors, by)
    j = st.asked_set("object", [3, 5], "skipped", "ian")
    k = st.asked_set("same.pair", {"b": [9], "a": [1, 2]}, "unsure", "ana")
    assert st.asked_set("same.pair", {"a": [1, 2], "b": [9]}, "skipped", "ana") == k
    assert [r["id"] for r in st.asked_get(by="ana")] == [i, k]
    assert st.asked_get(shape="object", state="answered")[0]["evidence"] == {"answer": "x"}
    st.asked_update(j, state="reopened", evidence={"n": 1})
    assert st.asked_get(asked_id=j)[0]["state"] == "reopened" and st.asked_get(asked_id=j)[0]["evidence"] == {"n": 1}
    st.asked_clear(j)
    assert st.asked_get(by="ian") == []
    st.verify()

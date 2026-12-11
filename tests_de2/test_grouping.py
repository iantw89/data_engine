"""de2.grouping: the first grouping on a synthetic 3D scene (pinhole cameras, walking skeletons; test_geometry3d's
helpers), each proposer, the commit's checks and ambiguity margin, determinism, and reconcile on a grouped workspace."""
from __future__ import annotations

import json

import numpy as np
import pytest

from de2 import config, grouping
from de2.geometry3d import Geometry, RayCache
from de2.grouping import commit as gcommit
from de2.grouping import evidence, rules
from de2.grouping.inputs import Inputs
from de2.grouping.partition import combined_ids, partition
from de2.state import State
from de2.workspace import Workspace
from synthetic import state_hash
from test_geometry3d import look_at, skeleton

FPS_MULT = 3
T = 80


def make_inputs(seed=0, autofit_p1=False, extra=(), tail=False):
    """Four cameras at the corners of a room (inches). P0 walks (-60,-40) -> (58,-40) over t 0..59 (cams 0-3); P1
    stands at (50, 60), t 0..79 (cams 0-2); P2 stands at (62, -40) from t 62 (cams 0-2): P0 continued after 0.3 s.
    Raw tracklets: one per (person, camera), except that camera 2's raw tracklet of P0 SWITCHES to P1 at t 40 (P1's
    own raw tracklet there ends at t 39). Autofit: forward id = person + 1, backward id = person + 11 (P1 untracked
    unless autofit_p1). `extra`: (camera, person-like xy, t0, t1, raw id) single-camera detections of someone else.
    `tail`: camera 0's raw tracklet of P0 jumps to P1 for t 45..48 (no dropout) and Autofit FOLLOWS it (P0's ids);
    the tracker restarts on P0 as raw 150 at t 45."""
    rng = np.random.default_rng(seed)
    cams = [look_at((-150, -150, 110)), look_at((150, -150, 110)), look_at((150, 150, 110)),
            look_at((-150, 150, 110))]
    pose = {0: {t: skeleton((-60 + 2 * t, -40)) for t in range(60)},
            1: {t: skeleton((50, 60), heading=1.0) for t in range(T)},
            2: {t: skeleton((62, -40)) for t in range(62, T)}}
    spec = []  # (cam, person, t0, t1, raw)
    spec += [(c, 0, 0, 59, 100 + c) for c in ((1, 3) if tail else (0, 1, 3))]
    if tail:
        spec += [(0, 0, 0, 44, 100), (0, 1, 45, 48, 100), (0, 0, 45, 59, 150)]
    spec += [(2, 0, 0, 39, 102), (2, 1, 40, 79, 102)]  # the switch
    spec += [(0, 1, 0, 79, 200), (1, 1, 0, 79, 201), (2, 1, 0, 39, 202)]
    spec += [(c, 2, 62, 79, 300 + c) for c in (0, 1, 2)]
    rows = []
    for c, p, t0, t1, raw in spec:
        for t in range(t0, t1 + 1):
            if p == 1 and c == 2 and raw == 102 and t < 40:
                continue
            rows.append((c, t, p, raw, pose[p][t]))
    for c, xy, t0, t1, raw in extra:
        for t in range(t0, t1 + 1):
            rows.append((c, t, 9, raw, skeleton(xy)))
    rows.sort(key=lambda r: (r[0], r[1], r[3]))
    n = len(rows)
    kp = np.zeros((n, 17, 3), np.float32)
    box = np.zeros((n, 5), np.float32)
    for i, (c, t, p, raw, x3) in enumerate(rows):
        pix = cams[c].project(x3) + rng.normal(0, 0.4, (17, 2))
        kp[i, :, :2], kp[i, :, 2] = pix, 0.9
        lo, hi = pix.min(axis=0), pix.max(axis=0)
        pad = 0.05 * (hi - lo)
        box[i] = np.r_[lo - pad, hi + pad, 0.9]
    cam = np.array([r[0] for r in rows])
    t = np.array([r[1] for r in rows])
    person = np.array([r[2] for r in rows])
    raw = np.array([r[3] for r in rows], np.int64)
    frame = t * FPS_MULT
    idx = np.zeros(n, np.int64)
    seen: dict = {}
    for i, k in enumerate(zip(cam.tolist(), frame.tolist())):
        idx[i] = seen.get(k, 0)
        seen[k] = idx[i] + 1
    fwd = np.where(person <= 2, person + 1, -1).astype(np.int64)
    bwd = np.where(person <= 2, person + 11, -1).astype(np.int64)
    if not autofit_p1:
        fwd[person == 1] = -1
        bwd[person == 1] = -1
    if tail:
        followed = (raw == 100) & (person == 1)
        fwd[followed], bwd[followed] = 1, 11
    det = {"cameras": np.array([f"cam{c}" for c in range(4)]), "cam": cam, "frame": frame, "idx": idx, "t": t,
           "clear": np.ones(n, bool), "kept": np.ones(n, bool), "gen": np.zeros(n, np.int16)}
    inp = Inputs(det=det, raw=raw, forward=fwd, backward=bwd, boxes=box, kp=kp, cams=cams,
                 source={"synthetic": True}, fingerprints={"synthetic": seed})
    return inp, person


def group_tmp(tmp_path, name="g", **kw):
    inp, person = make_inputs(**kw)
    ws = Workspace(name, tmp_path / name)
    report = grouping.group(inp, ws, log=lambda *a: None)
    st = State.open(ws)
    return st, report, person, inp


def identity_people(st, person):
    out = {}
    for r in st.identities():
        d = np.concatenate([st.dets_of(t) for t in st.tracklets_of(r["id"])])
        out[r["id"]] = set(np.unique(person[d]).tolist())
    return out


# --------------------------------------------------------------------------- partition
def test_partition_cuts_where_either_pass_changes(tmp_path):
    inp, person = make_inputs()
    part = partition(inp.det, inp.raw, inp.forward, inp.backward, inp.boxes)
    tl = part["tracklet_of"]
    # the switching raw tracklet is cut at the switch: no tracklet holds two people (the switch is onto P1, whom
    # Autofit does not track: Autofit is silent there and the box jump cuts it)
    for x in np.unique(tl[tl >= 0]):
        assert len(np.unique(person[tl == x])) == 1
    # a change in ONE pass only cuts too
    b = inp.backward.copy()
    sel = np.flatnonzero((inp.raw == 100) & (inp.det["t"] >= 30))
    b[sel] = 99
    part2 = partition(inp.det, inp.raw, inp.forward, b, inp.boxes)
    assert part2["stats"]["tracklets"] == part["stats"]["tracklets"] + 1
    # a gap Autofit spans with the same id on both sides does not cut (2026-12-04); where Autofit is silent it does
    t = inp.det["t"].copy()
    keep = ~((inp.raw == 101) & (t >= 20) & (t < 35))
    det = {k: (v[keep] if k != "cameras" else v) for k, v in inp.det.items()}
    part3 = partition(det, inp.raw[keep], inp.forward[keep], inp.backward[keep], inp.boxes[keep])
    assert part3["stats"]["cuts"]["gap"] == 0 and part3["stats"]["tracklets"] == part["stats"]["tracklets"]
    f, b = inp.forward[keep].copy(), inp.backward[keep].copy()
    after = (inp.raw[keep] == 101) & (det["t"] >= 35)
    f[after], b[after] = -1, -1  # Autofit has no id after the gap: the gap decides
    part4 = partition(det, inp.raw[keep], f, b, inp.boxes[keep])
    assert part4["stats"]["cuts"]["gap"] == 1
    # a box jump with the same Autofit id on both sides does not cut
    boxes = inp.boxes.copy()
    sel = np.flatnonzero(inp.raw == 100)
    boxes[sel[len(sel) // 2:], :4] += 400  # (the second half of that raw tracklet jumps far away)
    part5 = partition(inp.det, inp.raw, inp.forward, inp.backward, boxes)
    assert part5["stats"]["cuts"]["jump"] == part["stats"]["cuts"]["jump"] == 1  # (the one: P0 -> untracked P1)
    # ... it is remembered as a possible cut point (trims)
    assert int(sel[len(sel) // 2]) in set(part5["cut_points"].tolist())
    assert combined_ids(np.array([1, 1, 2, -1]), np.array([5, 6, 6, 6])).tolist()[3] == -1


def test_trims_clear_a_followed_switch(tmp_path, monkeypatch):
    """A tracker switch Autofit follows is not cut by the partition; the tracklet's few detections of the neighbour
    (4 instants) then conflict with P0's restarted raw tracklet. Fewer than APART_MIN_INSTANTS instants do not keep the
    two apart (the commit step's clash), so P0 is one identity holding the neighbour's moment; a trim cuts that tail
    out at the remembered jump - at the grouping (conflicts inside identities), and after an answer (enforce)."""
    monkeypatch.setattr(config, "GROUP_TRIM_ROUNDS", 0)
    st0, rep0, person, inp = group_tmp(tmp_path, "no", tail=True)
    tail = np.flatnonzero((inp.raw == 100) & (person == 1))
    assert 0 < len(np.unique(inp.det["t"][tail])) < config.APART_MIN_INSTANTS
    tl0 = np.asarray(st0.tracklet_of)
    assert len(np.unique(person[tl0 == tl0[tail[0]]])) == 2  # not cut by the partition
    restarted = int(np.flatnonzero(inp.raw == 150)[0])
    p0 = int(np.flatnonzero(inp.raw == 101)[0])
    assert st0.identity_of(int(tl0[restarted])) == st0.identity_of(int(tl0[p0]))
    assert st0.identity_of(int(tl0[tail[0]])) == st0.identity_of(int(tl0[p0]))  # the neighbour's moment inside P0
    assert (tmp_path / "no" / "grouping" / "cut_points.npy").is_file()
    from de2.grouping import trim
    rep = trim.enforce(st0, None)
    assert rep["cuts"] >= 1
    tl0 = np.asarray(st0.tracklet_of)
    assert st0.identity_of(int(tl0[tail[0]])) != st0.identity_of(int(tl0[p0]))
    # at the grouping
    monkeypatch.setattr(config, "GROUP_TRIM_ROUNDS", 2)
    st1, rep1, _p, _i = group_tmp(tmp_path, "yes", tail=True)
    assert rep1["trims"][0]["cleared"] >= 1 and rep1["trims"][0]["cuts"] >= 1
    tl1 = np.asarray(st1.tracklet_of)
    assert st1.identity_of(int(tl1[restarted])) == st1.identity_of(int(tl1[p0]))
    for x in np.unique(tl1[tl1 >= 0]):
        assert len(np.unique(person[tl1 == x])) == 1


# --------------------------------------------------------------------------- proposers
def test_autofit_and_geometry_proposers(tmp_path):
    inp, person = make_inputs(autofit_p1=True)
    part = partition(inp.det, inp.raw, inp.forward, inp.backward, inp.boxes)
    tl = part["tracklet_of"].astype(np.int64)
    c = rules.autofit(inp.det, tl, inp.forward, inp.backward)
    assert len(c) and all(person[a] == person[b] for a, b in zip(c.a, c.b))
    assert (c.measures["common"] >= config.GROUP_AUTOFIT_MIN_COMMON).all()
    p = evidence.prepare(inp.det, tl, inp.kp, inp.boxes, inp.cams)
    cells, stats = evidence.pair_cells(p, inp.cams, T)
    g = rules.geometry(cells)
    assert len(g) >= 10
    assert all(person[a] == person[b] for a, b in zip(g.a, g.b))  # every supported pair is one person
    # two people's tracklets have evidence that contradicts
    pa = person[cells.anchor_a] != person[cells.anchor_b]
    assert pa.any() and (cells.n4[pa] / np.maximum(cells.n[pa], 1) <= config.CONSISTENT_CONTRADICT).any()


def _tracks(rows):
    """Tracks3D from [(identity index, t, xyz m)]."""
    rows = sorted(rows, key=lambda r: (r[0], r[1]))
    raw = np.array([r[0] for r in rows])
    ids = np.unique(raw)
    rid = np.searchsorted(ids, raw)
    t0 = np.array([min(r[1] for r in rows if r[0] == k) for k in ids.tolist()])
    t1 = np.array([max(r[1] for r in rows if r[0] == k) for k in ids.tolist()])
    return rules.Tracks3D(ids, t0, t1, rid, np.array([r[1] for r in rows]), np.array([r[2] for r in rows], float),
                          np.arange(len(rows)) + 1000)


def test_colocated_handoff_and_continuation_rules():
    # 0 and 1 at the same place at the same time; 2 continues 3 at the same spot; 4 continues 0/1 alone
    rows = [(0, t, (0.0, 0.0, 0.9)) for t in range(0, 20)] + [(1, t, (0.05, 0.0, 0.9)) for t in range(5, 20)]
    rows += [(3, t, (3.0, 3.0, 0.9)) for t in range(0, 30)] + [(2, t, (3.1, 3.0, 0.9)) for t in range(32, 60)]
    rows += [(5, t, (-3.0, 3.0, 0.9)) for t in range(0, 60)]
    c = rules.colocated(_tracks(rows))
    assert len(c) == 1 and c.measures["median_m"][0] < 0.06
    h = rules.handoff(_tracks(rows))
    assert len(h) == 1  # 3 -> 2: 0.1 m, 0.3 s
    cont = rules.continuation(_tracks(rows))
    assert len(cont) == 1 and cont.measures["distance_m"][0] < 0.2
    # a second candidate start nearby makes it ambiguous: no continuation
    rows2 = rows + [(6, t, (3.3, 3.0, 0.9)) for t in range(33, 60)]
    assert len(rules.continuation(_tracks(rows2))) == 0
    # identities whose spans overlap are never continued
    rows3 = [(0, t, (0.0, 0.0, 0.9)) for t in range(0, 20)] + [(1, t, (0.0, 0.1, 0.9)) for t in range(18, 40)]
    assert len(rules.continuation(_tracks(rows3))) == 0


def test_handoff_and_continuation_also_test_segment_ends():
    """A piece that belongs in a gap of a longer identity (the long one was joined first, so the piece lies inside its
    span) is tested where it begins and ends: identity 0 measured at t 0..29 and 61..99 at x = 0, 1 m away; piece 1 at
    t 31..59 begins where 0 was last measured. Two segments of one identity are never linked to each other."""
    rows = [(0, t, (0.0, 0.0, 0.9)) for t in list(range(0, 30)) + list(range(61, 100))]
    rows += [(1, t, (0.1, 0.0, 0.9)) for t in range(31, 60)]
    rows += [(5, t, (-3.0, 3.0, 0.9)) for t in range(0, 100)]
    tr = _tracks(rows)
    seg, ident = rules.segments(tr)
    assert len(seg.ids) == 4 and sorted(ident.tolist()) == [0, 0, 1, 2]
    h = rules.handoff(tr)
    ends = {int(a): int(b) for a, b in zip(h.a, h.b)}
    det_id = dict(zip(tr.rows_det.tolist(), tr.ids[tr.rows_id].tolist()))
    assert ends and all(det_id[a] != det_id[b] for a, b in ends.items())
    assert {(det_id[a], det_id[b]) for a, b in ends.items()} >= {(0, 1)}
    cont = rules.continuation(tr)
    assert all(det_id[int(a)] != det_id[int(b)] for a, b in zip(cont.a, cont.b))
    # identity ends only (the rule before segments): nothing - 1 lies inside 0's span
    assert len(rules._handoff(tr)) == 0


# --------------------------------------------------------------------------- end to end
def test_group_end_to_end_people_and_report(tmp_path):
    st, report, person, inp = group_tmp(tmp_path)
    people = identity_people(st, person)
    mixed = [i for i, s in people.items() if len(s - {9}) > 1 and not s <= {0, 2}]
    assert not mixed, people  # P0 and P2 may be one identity (P2 is P0 continued); never with P1
    big = sorted((len(st.tracklets_of(i)), i) for i in people)[-2:]
    assert {frozenset(people[i]) for _, i in big} == {frozenset({0, 2}), frozenset({1})}
    rep = json.loads((st.ws.root / "grouping" / "grouping.json").read_text())
    assert set(rep["rules"]) == set(grouping.RULES)
    assert rep["alignment"] and not any(b["flag"] for v in rep["alignment"].values() for b in v)
    assert rep["rules"]["geometry"]["committed"] >= 1  # P1 is untracked by Autofit: joined by geometry
    # P2 continues P0 0.3 s later, 0.1 m away: the hand-off rule takes it (continuation would otherwise)
    assert rep["rules"]["handoff"]["committed"] + rep["rules"]["continuation"]["committed"] == 1
    links = json.loads((st.ws.root / "grouping" / "links.json").read_text())
    assert all(l["why"] for l in links) and {l["rule"] for l in links} >= {"autofit", "geometry"}
    srcs = {e.source for e in st._edges.values()}
    assert srcs <= {f"machine:{r}" for r in grouping.RULES}
    assert all(0 < e.score <= 1 for e in st._edges.values())
    # every supported link is kept (not only the merging ones), once per tracklet pair per rule, inside identities
    assert sum(v["supporting"] for v in rep["rules"].values()) >= 1
    keys = [(e.source, min(e.ta, e.tb), max(e.ta, e.tb)) for e in st._edges.values() if e.active]
    assert len(keys) == len(set(keys))
    assert all(st.identity_of(e.ta) == st.identity_of(e.tb) for e in st._edges.values() if e.active)
    merging = sum(v["committed"] for v in rep["rules"].values())
    assert len(keys) == merging + sum(v["supporting"] for v in rep["rules"].values())
    st.verify()
    assert grouping.is_grouped(st)


def test_supporting_links_change_no_identity(tmp_path, monkeypatch):
    """With the supporting links left out (the old commit), the same identities come out: they add evidence only."""
    a, _, person, _ = group_tmp(tmp_path, name="full")
    orig = gcommit.Committer._linked
    monkeypatch.setattr(gcommit.Committer, "_linked", lambda self, rule: _AllPairs())
    b, _, _, _ = group_tmp(tmp_path, name="tree")
    monkeypatch.setattr(gcommit.Committer, "_linked", orig)
    part = lambda s: sorted(sorted(int(x) for t in s.tracklets_of(r["id"]) for x in s.dets_of(t)[:1])
                            for r in s.identities())
    assert part(a) == part(b)
    assert sum(e.active for e in a._edges.values()) > sum(e.active for e in b._edges.values())


def _autofit_source(st, inp, tmp_path):
    fwd_path, bwd_path = tmp_path / f"{st.ws.dataset}_fwd.npz", tmp_path / f"{st.ws.dataset}_bwd.npz"
    off = np.r_[0, np.cumsum(np.bincount(inp.det["cam"], minlength=4))]
    np.savez(fwd_path, **{f"raw_cam{c}": inp.forward[off[c]:off[c + 1]] for c in range(4)})
    np.savez(bwd_path, **{f"raw_cam{c}": inp.backward[off[c]:off[c + 1]] for c in range(4)})
    src = st.ws.source()
    src["autofit"] = {"forward": {"path": str(fwd_path)}, "backward": {"path": str(bwd_path)}}
    st.ws.source_json.write_text(json.dumps(src))


def test_reconcile_brings_a_tree_up_to_every_supported_link(tmp_path, monkeypatch):
    """A workspace grouped before supporting links were kept (a tree): reconcile lists the missing links as ONE
    summarised difference (no items, no identity change) and apply adds them; a second plan has nothing to do."""
    from de2 import reconcile

    full, _, _, _ = group_tmp(tmp_path, name="full2")
    n_full = sum(e.active for e in full._edges.values())
    orig = gcommit.Committer._linked
    monkeypatch.setattr(gcommit.Committer, "_linked", lambda self, rule: _AllPairs())
    st, _, person, inp = group_tmp(tmp_path, name="tree2")
    monkeypatch.setattr(gcommit.Committer, "_linked", orig)
    _autofit_source(st, inp, tmp_path)
    monkeypatch.setattr(reconcile, "_geometry_for_copy", lambda s, c: Geometry.install(
        c, Geometry(c, inp.cams, inp.boxes, inp.kp, cache_dir=c.ws.cache / "positions")))
    before = sorted(sorted(st.tracklets_of(r["id"])) for r in st.identities())
    n_tree = sum(e.active for e in st._edges.values())
    plan = reconcile.plan(st, workdir=tmp_path)
    assert not plan.items and not plan.effect["splits"] and not plan.effect["merges"]
    assert plan.counts["supporting_add"] == n_full - n_tree > 0 and plan.counts["supporting_remove"] == 0
    reconcile.apply(st, plan, "test")
    assert sum(e.active for e in st._edges.values()) == n_full
    assert sorted(sorted(st.tracklets_of(r["id"])) for r in st.identities()) == before
    st.verify()
    again = reconcile.plan(st, workdir=tmp_path)
    assert not again.items and again.counts["supporting_add"] == again.counts["supporting_remove"] == 0


class _AllPairs(set):
    def __contains__(self, item):  # every pair "already linked": supporting candidates are not stored
        return True


def test_group_is_deterministic(tmp_path):
    a, _, _, _ = group_tmp(tmp_path, name="a")
    b, _, _, _ = group_tmp(tmp_path, name="b")
    assert state_hash(a) == state_hash(b)


# --------------------------------------------------------------------------- the commit: checks and ambiguity
def test_inconsistent_check_refuses_two_people_seen_by_one_camera_each(tmp_path):
    inp, person = make_inputs()
    part = partition(inp.det, inp.raw, inp.forward, inp.backward, inp.boxes)
    ws = Workspace("c", tmp_path / "c")
    det = {k: inp.det[k] for k in ("cam", "frame", "idx", "t", "gen", "clear", "kept", "cameras")}
    st = State.create(ws, det, part["tracklet_of"], {k: {"origin": v} for k, v in part["origins"].items()})
    Geometry.install(st, Geometry(st, inp.cams, inp.boxes, inp.kp, ray_cache=RayCache(inp.cams, inp.kp, det["cam"])))
    tl = st.tracklet_of
    a = int(np.flatnonzero((person == 0) & (inp.det["cam"] == 0))[5])   # P0 in camera 0
    b = int(np.flatnonzero((person == 1) & (inp.det["cam"] == 1))[5])   # P1 in camera 1, same time
    out = st.add_machine_edges("geometry", [(a, b, 0.9)])
    assert out.changes["skipped"] and out.changes["skipped"][0][3] == "inconsistent"
    good = int(np.flatnonzero((person == 0) & (inp.det["cam"] == 1))[5])
    out = st.add_machine_edges("geometry", [(a, good, 0.9)])
    assert not out.changes["skipped"] and st.identity_of(int(tl[a])) == st.identity_of(int(tl[good]))


def _cells(rows):
    """Cells from [(a, b, n, n2, anchor_a, anchor_b)] (n1 = n2, n4 = n2)."""
    arr = np.array(rows, np.int64)
    n, n2 = arr[:, 2], arr[:, 3]
    return evidence.Cells(arr[:, 0], arr[:, 1], n, n2, n2, n2, (n - n2) * config.TWO_VIEW_U_CLIP + n2 * 0.5,
                          arr[:, 4], arr[:, 5], np.zeros(len(arr), np.int64), np.zeros(len(arr), np.int64))


def test_ambiguity_margin_and_elimination(tmp_path):
    from synthetic import make_tiny

    # tracklets 0 (cam0), 1 and 2 (cam1, at the same time: rivals for 0), 3 (cam2)
    spans = [(0, 0, 49), (1, 0, 49), (1, 0, 49), (2, 0, 49)]
    st, dets = make_tiny(tmp_path, spans, name="amb")
    saved = list(State.checks)
    State.checks[:] = []  # this test is about the planner; no geometry in a tiny state
    try:
        clash = {(1, 2): [50, 50]}
        d = [x[0] for x in dets]
        # comparably good rival: 0-1 (0.95) and 0-2 (0.90): ambiguous, nothing committed
        cells = _cells([(0, 1, 40, 38, d[0], d[1]), (0, 2, 40, 36, d[0], d[2])])
        cm = gcommit.Committer(st, cells, clash, 4)
        rep = cm.run(rules.geometry(cells), rivals=True, pooled_support=True)
        assert rep.committed == 0 and rep.ambiguous == 2
        # a rival clearly worse (margin): committed
        cells = _cells([(0, 1, 40, 39, d[0], d[1]), (0, 2, 40, 32, d[0], d[2])])
        cm = gcommit.Committer(st, cells, clash, 4)
        rep = cm.run(rules.geometry(cells), rivals=True, pooled_support=True)
        assert rep.committed == 1 and st.identity_of(1) == st.identity_of(0)
    finally:
        State.checks[:] = saved


def test_elimination_makes_an_ambiguous_link_decidable(tmp_path):
    from synthetic import make_tiny

    spans = [(0, 0, 49), (1, 0, 49), (1, 0, 49), (2, 0, 49)]
    st, dets = make_tiny(tmp_path, spans, name="elim")
    saved = list(State.checks)
    State.checks[:] = []
    try:
        d = [x[0] for x in dets]
        # 0-1 vs 0-2 comparable, but 3 is firmly with 2 and 3 contradicts 0: once 2-3 merge, the rival 0-2 is
        # eliminated (its group can no longer hold 0) and 0-1 is taken
        cells = _cells([(0, 1, 40, 35, d[0], d[1]), (0, 2, 40, 32, d[0], d[2]), (2, 3, 40, 40, d[2], d[3]),
                        (0, 3, 40, 0, d[0], d[3])])
        cm = gcommit.Committer(st, cells, {(1, 2): [50, 50]}, 4)
        rep = cm.run(rules.geometry(cells), rivals=True, pooled_support=True)
        assert st.identity_of(2) == st.identity_of(3)
        assert st.identity_of(0) == st.identity_of(1) and st.identity_of(0) != st.identity_of(2)
        assert rep.committed == 2
    finally:
        State.checks[:] = saved


# --------------------------------------------------------------------------- reconcile reruns the proposers
def test_reconcile_on_a_grouped_workspace_reruns_the_grouping(tmp_path, monkeypatch):
    from de2 import reconcile

    st, report, person, inp = group_tmp(tmp_path, name="r")
    # rerun needs the Autofit passes by detection id: give them through the source
    fwd_path = tmp_path / "af_forward.npz"
    bwd_path = tmp_path / "af_reverse.npz"
    lengths = np.bincount(inp.det["cam"], minlength=4)
    off = np.r_[0, np.cumsum(lengths)]
    np.savez(fwd_path, **{f"raw_cam{c}": inp.forward[off[c]:off[c + 1]] for c in range(4)})
    np.savez(bwd_path, **{f"raw_cam{c}": inp.backward[off[c]:off[c + 1]] for c in range(4)})
    src = st.ws.source()
    src["autofit"] = {"forward": {"path": str(fwd_path)}, "backward": {"path": str(bwd_path)}}
    st.ws.source_json.write_text(json.dumps(src))
    monkeypatch.setattr(reconcile, "_geometry_for_copy", lambda s, c: Geometry.install(
        c, Geometry(c, inp.cams, inp.boxes, inp.kp, cache_dir=c.ws.cache / "positions")))
    plan = reconcile.plan(st, workdir=tmp_path)
    # nothing human changed: the rules give the same grouping back (no identity splits or merges)
    assert not plan.effect["splits"] and not plan.effect["merges"], plan.effect
    # and the same full set of links, supporting ones included (nothing to add or remove)
    assert not plan.items, [(i.get("op") or i.get("kind"), i.get("rule")) for i in plan.items][:5]
    assert "grouping_s" in plan.timings


def test_alignment_check_flags_a_shifted_camera(tmp_path):
    inp, person = make_inputs(autofit_p1=True)
    # camera 1's sync instants run 4 instants late (P0 walks 2 in per instant: 8 in at the true instant)
    late = inp.det["cam"] == 1
    inp.det["t"] = np.where(late, inp.det["t"] + 4, inp.det["t"])
    inp.det["frame"] = inp.det["t"] * FPS_MULT
    part = partition(inp.det, inp.raw, inp.forward, inp.backward, inp.boxes)
    tl = part["tracklet_of"].astype(np.int64)
    p = evidence.prepare(inp.det, tl, inp.kp, inp.boxes, inp.cams)
    cells, _ = evidence.pair_cells(p, inp.cams, T + 10)
    blocks = evidence.alignment_check(p, cells, inp.cams, T + 10)
    assert any(b["best_shift"] != 0 for b in blocks.get("1", []))

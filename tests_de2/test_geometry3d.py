"""de2.geometry3d on a synthetic 3D scene (pinhole cameras, walking skeletons) and, when present, a real import."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pytest

from data_engine.geometry import Cam
from de2 import config
from de2.geometry3d import INCH, Geometry, Positions
from de2.state import State
from de2.workspace import Workspace

W, H = 1280, 960
FPS_MULT = 3


# --------------------------------------------------------------------------- synthetic 3D scene

def look_at(center, target=(0.0, 0.0, 30.0), f=900.0) -> Cam:
    """A distortion-free camera at `center` (inches) looking at `target`."""
    c, tgt = np.asarray(center, float), np.asarray(target, float)
    z = tgt - c
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    rvec = cv2.Rodrigues(R)[0].ravel()
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    return Cam("syn", K, np.zeros(5), rvec, -R @ c, np.zeros(2), 1.0, float(W))


def skeleton(xy, heading=0.0) -> np.ndarray:
    """(17, 3) COCO joints in inches of a standing person at xy."""
    f = np.array([np.cos(heading), np.sin(heading)])
    l = np.array([-np.sin(heading), np.cos(heading)])
    pts = {0: (3, 0, 64), 1: (2.5, 1.5, 65.5), 2: (2.5, -1.5, 65.5), 3: (0, 3.5, 64), 4: (0, -3.5, 64),
           5: (0, 8, 56), 6: (0, -8, 56), 7: (0, 10, 45), 8: (0, -10, 45), 9: (2, 11, 34), 10: (2, -11, 34),
           11: (0, 6, 36), 12: (0, -6, 36), 13: (0, 6, 19), 14: (0, -6, 19), 15: (0, 7, 3), 16: (0, -7, 3)}
    out = np.zeros((17, 3))
    for j, (a, b, z) in pts.items():
        out[j, :2] = np.asarray(xy, float) + a * f + b * l
        out[j, 2] = z
    return out


@dataclass
class Scene3D:
    state: State
    geometry: Geometry
    cams: list
    truth: dict                       # person -> (T, 17, 3) inches (NaN when absent)
    tracklets: dict                   # name -> tracklet id
    dets: dict = field(default_factory=dict)  # name -> det ids in time order
    person_of_tracklet: dict = field(default_factory=dict)


def build_scene(tmp_path, name="geo", seed=0, T=60, extra=(), join=True, hidden=None) -> Scene3D:
    """Four cameras at the corners of a room. People (inches):
    p0 walks from (-60, -40) to (0, -40) over t 0..29, seen by cams 0-3 (cam 3 as its own tracklet 'p0c3');
    p1 stands at (50, 60) over t 0..59, seen by cams 0-2;
    p2 stands at (2, -40) over t 32..59 (p0's continuation after a 0.3 s gap), seen by cams 0-2.
    `extra`: more single-camera tracklets (name, camera, person, t0, t1, jitter_px). With `join`, the tracklets of
    p0 (except 'p0c3'), of p1 and of p2 are joined by machine edges (three identities). `hidden`: {tracklet name:
    joints} reported with confidence 0 (occluded) in that tracklet."""
    rng = np.random.default_rng(seed)
    cams = [look_at((-150, -150, 110)), look_at((150, -150, 110)), look_at((150, 150, 110)),
            look_at((-150, 150, 110))]
    truth = {p: np.full((T, 17, 3), np.nan) for p in range(3)}
    for t in range(30):
        truth[0][t] = skeleton((-60 + 2 * t, -40))
    for t in range(T):
        truth[1][t] = skeleton((50, 60), heading=1.0)
    for t in range(32, T):
        truth[2][t] = skeleton((2, -40))
    spec = [("p0c0", 0, 0, 0, 29, 0), ("p0c1", 1, 0, 0, 29, 0), ("p0c2", 2, 0, 0, 29, 0), ("p0c3", 3, 0, 0, 29, 0),
            ("p1c0", 0, 1, 0, 59, 0), ("p1c1", 1, 1, 0, 59, 0), ("p1c2", 2, 1, 0, 59, 0),
            ("p2c0", 0, 2, 32, 59, 0), ("p2c1", 1, 2, 32, 59, 0), ("p2c2", 2, 2, 32, 59, 0)] + list(extra)
    rows = []  # (cam, t, tracklet, kp (17,3), box (5,))
    for k, (nm, c, p, t0, t1, jitter) in enumerate(spec):
        for t in range(t0, t1 + 1):
            pix = cams[c].project(truth[p][t])
            pix = pix + rng.normal(0, 0.5, pix.shape) + jitter
            kp = np.column_stack([pix, np.full(17, 0.9)])
            kp[list((hidden or {}).get(nm, ())), 2] = 0.0
            lo, hi = pix.min(axis=0), pix.max(axis=0)
            pad = 0.05 * (hi - lo)
            rows.append((c, t, k, kp, np.r_[lo - pad, hi + pad, 0.9 - 0.01 * (jitter != 0)]))
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    cam = np.array([r[0] for r in rows])
    t = np.array([r[1] for r in rows])
    tl = np.array([r[2] for r in rows])
    frame = t * FPS_MULT
    idx = np.zeros(len(rows), np.int64)
    seen: dict = {}
    for i, key in enumerate(zip(cam.tolist(), frame.tolist())):
        idx[i] = seen.get(key, 0)
        seen[key] = idx[i] + 1
    det = {"cameras": [f"cam{c}" for c in range(4)], "cam": cam, "frame": frame, "idx": idx, "t": t,
           "clear": np.ones(len(rows), bool)}
    names = [s[0] for s in spec]
    dets = {nm: np.flatnonzero(tl == k).tolist() for k, nm in enumerate(names)}
    edges = []
    if join:
        for group in (["p0c0", "p0c1", "p0c2"], ["p1c0", "p1c1", "p1c2"], ["p2c0", "p2c1", "p2c2"]):
            for a, b in zip(group, group[1:]):
                edges.append(("link", dets[a][0], dets[b][0], 0.9))
    st = State.create(Workspace(name, tmp_path / name), det, tl, None, edges, source={"synthetic": True})
    kp = np.stack([r[3] for r in rows]).astype(np.float32)
    box = np.stack([r[4] for r in rows]).astype(np.float32)
    g = Geometry.install(st, Geometry(st, cams, box, kp, cache_dir=st.ws.cache / "positions"))
    return Scene3D(st, g, cams, truth, {nm: k for k, nm in enumerate(names)}, dets,
                   {k: s[2] for k, s in enumerate(spec)})


def ident(sc: Scene3D, name: str) -> int:
    return sc.state.identity_of(sc.tracklets[name])


@pytest.fixture
def sc(tmp_path):
    s = build_scene(tmp_path)
    yield s
    s.geometry.close()


# --------------------------------------------------------------------------- tests

def test_positions_match_truth(sc):
    p = sc.geometry.positions(ident(sc, "p0c0"))
    assert isinstance(p, Positions)
    assert p.t.tolist() == list(range(30))
    assert p.measured.all()
    err = np.linalg.norm(p.root - np.nanmean(sc.truth[0][p.t][:, [11, 12]], axis=1) * INCH, axis=1)
    assert err.max() < 0.02  # metres
    assert (p.n_views == 3).all()  # p0c3 is a separate identity
    assert np.isfinite(p.joints).all()
    w = sc.geometry.positions(ident(sc, "p0c0"), 10, 19)
    assert w.t.tolist() == list(range(10, 20))
    # a single-camera identity is never measured
    alone = sc.geometry.positions(ident(sc, "p0c3"))
    assert len(alone) == 30 and not alone.measured.any()


def test_bad_pose_gives_no_rays(sc):
    st, g = sc.state, sc.geometry
    i = ident(sc, "p0c0")
    assert g.positions(i).n_views[5] == 3
    # two of the three views at t=5 report a bad pose: no longer measured there; elsewhere unchanged
    st.reject(dets=[sc.dets["p0c0"][5], sc.dets["p0c1"][5]], reason="bad_pose", author="t")
    p = g.positions(i)
    assert not p.measured[5] and p.measured[[4, 6]].all()
    assert p.dets[5, 0] == sc.dets["p0c0"][5]  # the detection keeps its slot


def test_non_overlapping_merge_triangulates_nothing(sc):
    st, g = sc.state, sc.geometry
    a, b = ident(sc, "p0c0"), ident(sc, "p2c0")
    pa, pb = g.positions(a), g.positions(b)
    before = g.stats["triangulated"]
    o = st.say_same([sc.dets["p0c0"][-1]], [sc.dets["p2c0"][0]], author="t")
    assert o.status == "applied"
    kept = st.identity_of(sc.tracklets["p0c0"])
    p = g.positions(kept)
    assert g.stats["triangulated"] == before
    assert p.t.tolist() == pa.t.tolist() + pb.t.tolist()
    np.testing.assert_array_equal(p.root, np.concatenate([pa.root, pb.root]))


def test_cache_follows_operations_exactly(sc, tmp_path):
    st, g = sc.state, sc.geometry
    i = ident(sc, "p0c0")
    g.positions(i)
    st.say_same([sc.dets["p0c0"][0]], [sc.dets["p0c3"][0]], author="t")  # adds the fourth view over t 0..29
    st.cut(sc.dets["p0c1"][15], author="t")  # p0c1 from t 15 on leaves the identity
    st.reject(dets=[sc.dets["p0c2"][3]], reason="bad_pose", author="t")
    for x in {st.identity_of(sc.tracklets[n]) for n in ("p0c0", "p0c1")}:
        cached = g.positions(x)
        fresh = Geometry(st, sc.cams, g.boxes, g.kp)._compute(st.tracklets_of(x))
        np.testing.assert_array_equal(cached.t, fresh.t)
        np.testing.assert_array_equal(cached.dets, fresh.dets)
        np.testing.assert_allclose(cached.joints, fresh.joints, equal_nan=True)
    p = g.positions(ident(sc, "p0c0"))
    assert p.n_views[3] == 3 and (np.delete(p.n_views[:15], 3) == 4).all() and (p.n_views[15:] == 3).all()


def test_check_after_merges_triangulates_nothing(sc):
    st, g = sc.state, sc.geometry
    p1 = ident(sc, "p1c0")
    for name in ("p0c0", "p0c3", "p1c0"):
        g.positions(ident(sc, name))
    before = g.stats["triangulated"]
    st.add_machine_edges("x", [(sc.dets["p0c0"][0], sc.dets["p0c3"][0], 0.9)])  # simultaneous: a 4-view union
    merged = ident(sc, "p0c0")
    c = g.seen_apart(st.tracklets_of(merged), st.tracklets_of(p1))
    assert c and c["kind"] == "seen_apart"
    assert g.stats["triangulated"] == before and g.stats["triangulated_torso"] > 0  # the torso of the union only
    torso = g._compute_torso(st.tracklets_of(merged), None, None)  # torso-only rows (no full row memoised yet)
    assert g.stats["triangulated"] == before
    full = g.positions(merged)  # the union itself on first real use
    assert (full.n_views == 4).all() and g.stats["triangulated"] > before
    np.testing.assert_array_equal(torso.root, full.root)  # the same roots, exactly


def test_memo_on_disk(sc):
    g = sc.geometry
    g.warm()
    again = Geometry(sc.state, sc.cams, g.boxes, g.kp, cache_dir=sc.state.ws.cache / "positions")
    assert again.stats["memo_loaded"] > 0
    again.warm()
    assert again.stats["triangulated"] == 0
    again.close()


def test_seen_apart_and_registered_check(sc):
    st, g = sc.state, sc.geometry
    p0, p1 = st.tracklets_of(ident(sc, "p0c0")), st.tracklets_of(ident(sc, "p1c0"))
    c = g.seen_apart(p0, p1)
    assert c and c["kind"] == "seen_apart" and c["detail"]["instants"] == 30 and c["detail"]["distance_m"] > 1.0
    assert g.seen_apart(p0[:1], p0[1:]) is None  # halves of one person
    assert g.seen_apart(p0, st.tracklets_of(ident(sc, "p2c0"))) is None  # never at the same time
    # the State runs the checks before merging: here one camera also shows a tracklet of each at the same instants,
    # so the same-time rule's per-tracklet check answers first (it names the tracklets: docs/REDESIGN.md 14.5)
    o = st.say_same([sc.dets["p0c0"][0]], [sc.dets["p1c0"][0]], author="t")
    assert o.status == "conflict" and o.conflict["kind"] == "two_poses" and o.conflict["detail"]["across"]
    o = st.add_machine_edges("x", [(sc.dets["p0c0"][0], sc.dets["p1c0"][0], 0.5)])
    assert o.changes["skipped"][0][3] == "two_poses"
    o = st.say_same([sc.dets["p0c0"][0]], [sc.dets["p1c0"][0]], author="t", force=True)
    assert o.status == "applied"
    st.verify()


def test_two_poses_in_one_view_and_double_detection(tmp_path):
    # one camera: q (p1 seen again by cam 0, shifted 500 px: another object) and d (a double detection of p0)
    extra = [("q", 0, 1, 0, 29, 500.0), ("d", 0, 0, 5, 20, 1.0)]
    s = build_scene(tmp_path, extra=extra)
    st, g = s.state, s.geometry
    p0 = st.tracklets_of(ident(s, "p0c0"))
    c = g.seen_apart([s.tracklets["q"]], [s.tracklets["p1c1"]])
    assert c is None  # different cameras, no 3D for q: unknown
    c = g.seen_apart([s.tracklets["q"]], st.tracklets_of(ident(s, "p1c0")))
    assert c and c["kind"] == "two_poses" and c["detail"]["camera"] == "cam0"
    assert g.seen_apart([s.tracklets["d"]], p0) is None  # a double detection is no evidence of two objects
    s.geometry.close()


def test_hips_occluded_on_one_side_is_not_apart(tmp_path):
    """Golden's Person-3 shape: one group sees the hips, the other only the shoulders. The old root (hip centre vs
    shoulder centre) put them 0.51 m apart; the same joints on both sides are together."""
    from de2.geometry3d import root_of
    extra = [("y2", 2, 1, 0, 59, 0), ("y3", 3, 1, 0, 59, 0)]
    s = build_scene(tmp_path, extra=extra, hidden={"y2": [11, 12], "y3": [11, 12]})
    st, g = s.state, s.geometry
    x, y = st.tracklets_of(ident(s, "p1c0")), [s.tracklets["y2"], s.tracklets["y3"]]
    px, py = g.group_positions(x), g.group_positions(y)
    old = np.median(np.linalg.norm(root_of(px.joints) - root_of(py.joints), axis=1))
    assert old > config.APART_M  # what the root comparison measured
    m = g.measure(x, y)
    assert m["verdict"] == "together" and m["parts"]["three_d"]["verdict"] == "together"
    assert m["parts"]["three_d"]["detail"]["distance_m"] < 0.05
    assert g.seen_apart(x, y) is None
    from de2 import geometry3d
    assert geometry3d.check(st, x, y) is None
    s.geometry.close()


def _two_view_scene(tmp_path, extra):
    """p1 standing (0..139); a3: p1 seen by camera 3 alone; groups of single-camera tracklets never triangulated."""
    return build_scene(tmp_path, T=140, extra=[("a3", 3, 1, 0, 139, 0)] + list(extra), join=False)


def test_one_disagreeing_camera_pair_does_not_fire(tmp_path):
    # b0 (camera 0, t 0..69) agrees with a3; b2 (camera 2, t 70..139, shifted 80 px: a miscalibrated pair) does not
    s = _two_view_scene(tmp_path, [("b0", 0, 1, 0, 69, 0), ("b2", 2, 1, 70, 139, 80.0)])
    st, g = s.state, s.geometry
    a, b0, b1 = [s.tracklets["a3"]], [s.tracklets["b0"]], [s.tracklets["b2"]]
    alone = g.measure(a, b1)  # the disagreeing pair alone measures two people
    assert alone["verdict"] == "apart" and alone["kind"] == "inconsistent"
    assert alone["detail"]["seconds"] >= config.APART_MIN_SECONDS
    assert g.measure(a, b0)["parts"]["two_view"]["verdict"] == "consistent" and g.measure(a, b0)["verdict"] is None
    m = g.measure(a, b0 + b1)  # one pair agrees, one disagrees: not two people
    pairs = m["parts"]["two_view"]["pairs"]
    assert sorted(p["verdict"] for p in pairs.values()) == ["apart", "consistent"]
    assert m["verdict"] is None and g.seen_apart(a, b0 + b1) is None
    s.geometry.close()


def test_few_seconds_do_not_fire(tmp_path):
    # the same disagreement over 3 seconds only (30 instants): too few independent samples to conclude
    s = _two_view_scene(tmp_path, [("b2", 2, 1, 70, 99, 80.0)])
    m = s.geometry.measure([s.tracklets["a3"]], [s.tracklets["b2"]])
    pair = next(iter(m["parts"]["two_view"]["pairs"].values()))
    assert pair["seconds"] == 3 and pair["median_u"] > config.APART_TWO_VIEW_U and pair["verdict"] is None
    assert m["verdict"] is None
    s.geometry.close()


def test_parts_cannot_disagree_in_the_result(tmp_path):
    """Whatever the groups, a result of two people never coexists with a part that measures them together."""
    extra = [("y2", 2, 1, 0, 59, 0), ("y3", 3, 1, 0, 59, 0), ("q", 0, 1, 0, 29, 500.0), ("b1", 1, 1, 0, 59, 80.0)]
    s = build_scene(tmp_path, extra=extra, hidden={"y2": [11, 12], "y3": [11, 12]})
    st, g = s.state, s.geometry
    names = list(s.tracklets)
    groups = [[s.tracklets[n]] for n in names] + [st.tracklets_of(ident(s, n)) for n in ("p0c0", "p1c0", "p2c0")] \
        + [[s.tracklets["y2"], s.tracklets["y3"]]]
    seen = set()
    import warnings
    warnings.simplefilter("error", RuntimeWarning)  # pytest restores the filters after the test
    for i, ga in enumerate(groups):
        for gb in groups[i + 1:]:
            if set(ga) & set(gb):
                continue
            m = g.measure(ga, gb)
            parts = {k: p.get("verdict") for k, p in m["parts"].items()}
            seen.add(m["verdict"])
            if parts.get("three_d") == "together":  # one body, measured in 3D: nothing else concludes
                assert m["verdict"] == "together" and g.seen_apart(ga, gb) is None
            if m["verdict"] == "apart":
                assert parts.get("three_d") != "together"
                part = {"seen_apart": "three_d", "two_poses": "view", "inconsistent": "two_view"}[m["kind"]]
                assert parts[part] == "apart"
            if parts.get("two_view") == "consistent":  # camera pairs that disagree conclude nothing themselves
                assert m["kind"] != "inconsistent"
    assert {"apart", "together"} <= seen
    s.geometry.close()


def test_projection_far_outside_the_field_of_view_is_nan_without_overflow():
    """A barrel-distorted camera (golden's v12 coefficients) maps points far outside its field of view to coordinates
    beyond 1e160; the redistortion check must call them not projectable (NaN) without an overflow warning, and leave
    points in view as they were."""
    import warnings
    cam = look_at((-150, -150, 110))
    cam = Cam("barrel", cam.K, np.array([-0.4, 0.15, 0.0, 0.0, -0.03]), cam.rvec, cam.tvec, np.zeros(2), 1.0, float(W))
    rng = np.random.default_rng(0)
    d = rng.normal(size=(20000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    pts = cam.center + 120.0 * d
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        px = cam.project(pts)
        rays = cam.rays(np.array([[640.0, 480.0], [1e6, 1e6]]))
    front = cam.depth(pts) > 1e-6
    off_axis = np.degrees(np.arccos(np.clip((pts - cam.center) @ cam.R[2] / 120.0, -1, 1)))
    assert np.isnan(px[~front]).all() and np.isnan(px[front & (off_axis > 80)]).all()
    near = front & (off_axis < 20)
    assert np.isfinite(px[near]).all()
    plain = cam.project(pts[near], verify=False)
    np.testing.assert_allclose(px[near], plain)
    assert np.isfinite(rays[0]).all() and np.isnan(rays[1]).all()


def test_three_d_masks_every_coordinate(sc):
    """A joint that is not finite in every coordinate is not measured: the 3D part compares the others, no warning."""
    import warnings
    from de2 import geometry3d
    g, st = sc.geometry, sc.state
    p1 = st.tracklets_of(ident(sc, "p1c0"))
    pa = g._compute_torso(p1[:2], None, None)
    pb = g._compute_torso(p1, None, None)
    bad = Positions(pa.t, pa.root.copy(), pa.joints.copy(), pa.n_views, pa.dets)
    bad.joints[:, 5, 1] = np.inf  # left shoulder: x finite, y infinite
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        part, used = geometry3d._three_d(g, bad, pb)
    assert part["n"] == len(pa.t)
    assert part["verdict"] == "together" and part["detail"]["distance_m"] < 0.05  # hips + right shoulder


def test_positions_never_hold_absurd_joints(sc):
    """Wherever positions are assembled from the memo, a joint that is not finite in every coordinate or lies more
    than POSITION_MAX_OUTSIDE_M outside the room is not measured (a memo row holding one - a torn shard, a seed - can
    reach no position, no check, no export)."""
    g = sc.geometry
    j = np.zeros((3, 17, 3), np.float32)
    j[0, 5] = [0.0, np.inf, 1.0]
    j[1, 6] = [1e30, 0.0, 1.0]
    j[2, 7] = [0.0, 0.0, config.POSITION_MAX_OUTSIDE_M + 50]
    out = g._sane(j)
    assert np.isnan(out[0, 5]).all() and np.isnan(out[1, 6]).all() and np.isnan(out[2, 7]).all()
    assert np.isfinite(out[0, 6]).all() and np.isfinite(out[1, 5]).all()
    assert g._sane(np.zeros((2, 17, 3), np.float32)) is not None
    # through the memo: an absurd row there gives an unmeasured joint in the positions
    i = ident(sc, "p1c0")
    p = g.positions(i)
    _, d, tt, bad, _ = g._read(sc.state.tracklets_of(i))
    t, table, key = g._table(d, tt, bad)
    k = g.memo.lookup(key[:1])[0]
    g.memo.xyz[k, 11] = [np.nan, 1e30, 0.0]
    fresh = g._full(t, table, key)
    assert np.isnan(fresh.joints[0, 11]).all() and np.isfinite(fresh.joints[0, 12]).all()
    np.testing.assert_array_equal(fresh.joints[1:], p.joints[1:])


def test_measurement_version_makes_kept_plans_stale(sc, monkeypatch):
    """docs/REDESIGN.md 5a: plans that hold the check's refusals (reconcile, recalibration, the same-time admin plan)
    are kept under reconcile.fingerprint, which names the measurement's version: another version is stale."""
    from de2 import geometry3d, reconcile
    before = reconcile.fingerprint(sc.state)
    assert reconcile.fingerprint(sc.state) == before
    monkeypatch.setattr(geometry3d, "MEASURE_VERSION", geometry3d.MEASURE_VERSION + 1)
    assert reconcile.fingerprint(sc.state) != before


def test_where_and_reach(sc):
    g = sc.geometry
    a, b, c = ident(sc, "p0c0"), ident(sc, "p2c0"), ident(sc, "p1c0")
    t, xyz = g.where(a, 100)
    assert t == 29 and abs(xyz[0] - (-60 + 58) * INCH) < 0.02
    r = g.reach(a, b)
    assert r["order"] == "a_then_b" and r["gap_s"] == pytest.approx(0.3) and r["reachable"]
    assert r["distance_m"] == pytest.approx(6 * INCH, abs=0.02)  # medians of the last / first 3 measured
    assert g.reach(b, a)["order"] == "b_then_a"
    assert g.reach(a, c)["order"] == "overlap"
    assert g.reach(a, ident(sc, "p0c3"))["reachable"] is None


def test_check_without_geometry_is_silent(tmp_path):
    from synthetic import make_tiny
    from de2 import geometry3d

    st, dets = make_tiny(tmp_path, [(0, 0, 10), (1, 0, 10)])
    assert geometry3d.check(st, [0], [1]) is None  # no calibration in source.json: no geometric evidence


# --------------------------------------------------------------------------- real workspace (skipped when absent)

# A real imported workspace ONLY when named explicitly (a scratch import: these tests write its cache/ folder; never
# point it at the owner's workspaces under C:\data_engine_data\_next).
REAL = Path(os.environ.get("DE2_REAL_WORKSPACE", r"Z:\no-real-workspace-given"))


@pytest.mark.skipif(not (REAL / "state.sqlite3").is_file(), reason="no imported real workspace")
def test_real_workspace_seen_apart_is_fast():
    st = State.open(Workspace(REAL.name, REAL))
    g = Geometry.of(st)
    ids = [r["id"] for r in st.identities(min_clear=200)][:6]
    for i in ids:
        g.positions(i)
    times = []
    for a in ids:
        for b in ids:
            if a < b:
                t = time.perf_counter()
                g.seen_apart(st.tracklets_of(a), st.tracklets_of(b))
                times.append(time.perf_counter() - t)
    assert np.median(times) < 0.1


def test_ray_cache_on_disk_is_exact_and_follows_content_keys(tmp_path):
    from de2.geometry3d import RayCache

    class Cam:
        calls = 0

        def rays(self, pts):
            Cam.calls += len(pts)
            v = np.concatenate([pts, np.ones(pts.shape[:-1] + (1,))], axis=-1)
            return v / np.linalg.norm(v, axis=-1, keepdims=True)

    rng = np.random.default_rng(0)
    kp = rng.uniform(0, 100, (50, 17, 3))
    cam_of = np.array([0, 1] * 25)
    keys = np.arange(50, dtype=np.int64) | (1 << 30)
    cams = [Cam(), Cam()]

    def make(stamp=b"cams-A"):
        return RayCache(cams, kp, cam_of, directory=tmp_path, content_key=lambda d: keys[np.asarray(d)],
                        cam_of=lambda n: cam_of[:n], stamp=stamp)

    def want(d):
        return cams[cam_of[d]].rays(kp[d:d + 1, :, :2])[0].astype(np.float32)

    some = np.arange(0, 50, 3)
    a = make()
    a.load()
    assert np.array_equal(a.get(some), np.stack([want(d) for d in some]))
    a.flush()
    assert list(tmp_path.glob("rays_*.npz"))
    # a new process: the stored rays are taken, nothing computed for them
    b = make()
    assert b.load() == len(some)
    expect = np.stack([want(d) for d in some])
    Cam.calls = 0
    assert np.array_equal(b.get(some), expect) and Cam.calls == 0
    # the many-at-once path (the grouping's evidence) checks the same way
    b.ensure(some)
    assert np.array_equal(b.rays_of(some), expect) and Cam.calls == 0
    # other cameras: the shards are not taken
    assert make(stamp=b"cams-B").load() == 0
    # a detection whose content changed (another generation) is computed again from its current keypoints, on
    # both read paths
    keys[3] += 1 << 22
    kp[3] += 5.0
    w3 = want(3)
    Cam.calls = 0
    assert np.array_equal(b.get(np.array([3, 6]))[0], w3) and Cam.calls == 1
    keys[6] += 1 << 22
    kp[6] += 5.0
    b.ensure(np.array([6, 9]))
    assert Cam.calls == 2
    assert np.array_equal(b.rays_of(np.array([6]))[0], want(6))
    # a new process does not take the stored rays of 3 and 6: their keys are not the detections' any more
    c = make()
    c.load()
    assert not c.done[3] and not c.done[6] and c.done[9]
    # a detection now of another camera is not taken either
    cam_of[9] = 0
    d = make()
    d.load()
    assert not d.done[9]
    cam_of[9] = 1
    # closed (a calibration change): nothing more is written
    for p in tmp_path.glob("rays_*.npz"):
        p.unlink()
    e = make()
    e.load()
    e.get(np.arange(50))
    e.close()
    assert not list(tmp_path.glob("rays_*.npz")) or e.closed
    n = len(list(tmp_path.glob("rays_*.npz")))
    kp[1] += 1.0
    keys[1] += 1 << 22
    e.get(np.array([1]))
    e.flush()
    assert len(list(tmp_path.glob("rays_*.npz"))) == n
    # a torn or old-layout shard is removed, not read
    (tmp_path / "rays_old.npz").write_bytes(b"not a shard")
    make().load()
    assert not (tmp_path / "rays_old.npz").exists()

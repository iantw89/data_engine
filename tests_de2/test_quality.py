"""de2.quality: the Person page's 3D row (docs/REDESIGN.md 12.5.3).

The principles: the row is computed from exactly what the export triangulates (one gathering, one triangulator: the
cameras it counts are the positions' n_views); a camera whose whole tracklet does not match the other cameras NEEDS
ACTION and is named, a brief mismatch of a tracklet that otherwise matches is "not used here" and is never listed; the
kinds follow their definitions; and every copy (the memo rows on disk, the per-person result kept by content, the
reply's key) is exact after an answer, an undo, a rolled-back attempt, a verdict letter, a detection change, a
calibration change and a restart, recomputing only the instants whose members changed."""
from __future__ import annotations

import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from de2 import config, quality, sight
from de2.geometry3d import Geometry
from de2.web.app import create_app
from accounts import accounts, login
from synthetic import make_tiny
from test_geometry3d import H, W, build_scene, look_at


@pytest.fixture(autouse=True)
def frames(monkeypatch):
    monkeypatch.setattr(sight, "_sizes", lambda st: [(W, H)] * len(st.cameras))


# p1 (cams 0-2) also holds, in cam 3, p0's body over t 0..29 ('wrong': another person, the whole tracklet) and its own
# body over t 30..59 except a 2-instant stretch 40..41 drawn 60 px off ('blip': a brief mismatch of a short tracklet)
EXTRA = [("wrong", 3, 0, 0, 29, 0), ("p1c3a", 3, 1, 30, 39, 0), ("blip", 3, 1, 40, 41, 60), ("p1c3b", 3, 1, 42, 59, 0)]


@pytest.fixture
def sc(tmp_path):
    s = build_scene(tmp_path, extra=EXTRA)
    st, d = s.state, s.dets
    s.joined = {name: st.say_same([d["p1c0"][0]], [d[name][0]], author="t") for name in ("wrong", "p1c3a", "blip", "p1c3b")}
    yield s
    s.geometry.close()


def ident(sc, name):
    return sc.state.identity_of(sc.tracklets[name])


def ready(st, i, timeout=30.0):
    """quality.person until it is ready (the background computes it)."""
    end = time.monotonic() + timeout
    r = quality.person(st, i)
    while r.get("state") == "computing" and time.monotonic() < end:
        time.sleep(0.05)
        r = quality.person(st, i)
    assert r.get("state") == "ready", r
    return r


def per_instant(runs, n=60):
    out = np.zeros(n, np.int64)
    for a, b, k, *_ in runs:
        out[a:b + 1] = k
    return out


def fresh(st, g, i):
    """The person's 3D row from nothing kept: triangulated again and classified again."""
    ck, t, table, key, tl = g.person_rows(i)
    used, conf, loo = g._quality_rows(key, table)
    return quality.classify(tl, key >= 0, used, conf, loo)


def test_the_row_counts_the_cameras_the_export_triangulates_with(sc):
    """One gathering, one triangulator: per instant, the cameras the quality rows say were used are the positions'
    n_views (what the export publishes), for every person."""
    g = sc.geometry
    for r in sc.state.identities():
        _, t, table, key, _ = g.person_rows(r["id"])
        used, _, _ = g.quality_rows(table, key)
        p = g.positions(r["id"])
        np.testing.assert_array_equal(p.t, t)
        np.testing.assert_array_equal((used > 0).sum(axis=1), p.n_views)


def test_a_whole_wrong_tracklet_needs_action_and_a_brief_mismatch_does_not(sc):
    st = sc.state
    i = ident(sc, "p1c0")
    r = ready(st, i)
    cam3 = per_instant(next(c for c in r["cameras"] if c["camera"] == "cam3")["runs"])
    assert (cam3[:30] == quality.CAM_MISMATCH).all()  # the wrong tracklet, named
    assert {tuple(x[2:]) for x in next(c for c in r["cameras"] if c["camera"] == "cam3")["runs"]} == {
        (quality.CAM_MISMATCH, sc.tracklets["wrong"]), (quality.CAM_QUIET, sc.tracklets["blip"])}
    assert (cam3[40:42] == quality.CAM_QUIET).all() and (cam3[30:40] == 0).all() and (cam3[42:] == 0).all()
    kinds = per_instant(r["kinds"])
    assert (kinds[:30] == quality.MISMATCH).all()
    assert (kinds[30:] == quality.AGREE).all()  # a camera not used here changes nothing on the 3D row
    listed = [s for s in r["stretches"] if s["kind"] == "mismatch"]
    assert listed == [{"kind": "mismatch", "camera": "cam3", "c": 3, "tracklet": sc.tracklets["wrong"], "t0": 0,
                       "t1": 29}]
    for c in ("cam0", "cam1", "cam2"):
        assert next(x for x in r["cameras"] if x["camera"] == c)["runs"] == []


def test_kinds_follow_their_definitions(tmp_path):
    """One camera only; two cameras where a third has the place in view (sight MISSED); the cameras don't meet (two
    cameras, two places); the cameras agree."""
    s = build_scene(tmp_path, extra=[("p1c3", 3, 1, 0, 59, 0), ("p0x", 0, 1, 0, 29, 0)])
    try:
        st, d = s.state, s.dets
        alone = ready(st, ident(s, "p0c3"))  # one camera
        assert (per_instant(alone["kinds"], 30) == quality.ONE).all()
        assert {x["kind"] for x in alone["stretches"]} == {"one"}
        # p1 seen by cams 0-2 and in view of cam 3 (which saw p1's floor): take cam 2 out at t 10..19 -> 2 cameras
        st.reject(dets=d["p1c2"][10:20], reason="unusable", author="t")
        two = ready(st, ident(s, "p1c0"))
        k = per_instant(two["kinds"])
        assert (k[10:20] == quality.TWO).all() and (k[:10] == quality.AGREE).all()
        assert any(x["kind"] == "two" and x["t0"] == 10 and x["t1"] == 19 for x in two["stretches"])
        # p0c3 (cam 3, p0's place) joined to a person seen only by cam 0 at p1's place: two cameras, no 3D
        st.say_same([d["p0c3"][0]], [d["p0x"][0]], author="t", force=True)
        meet = ready(st, ident(s, "p0c3"))
        assert (per_instant(meet["kinds"], 30) == quality.NOMEET).all()
    finally:
        s.geometry.close()


def test_exact_after_answers_undos_attempts_verdicts_and_detection_changes(sc):
    st, g, d = sc.state, sc.geometry, sc.dets
    i = ident(sc, "p1c0")
    first = ready(st, i)
    assert quality.person(st, i, have=first["key"]) == {"identity": i, "key": first["key"], "same": True}
    n0 = g.stats["quality_rows"]
    # an undo of the answer that joined the wrong tracklet -> cam 3 leaves t 0..29; only those instants are new rows
    st.retract(sc.joined["wrong"].evidence_id, author="t")
    after = ready(st, ident(sc, "p1c0"))
    assert after["key"] != first["key"] and not [x for x in after["stretches"] if x["kind"] == "mismatch"]
    assert g.stats["quality_rows"] - n0 == 30
    # the same answer again: the first reply again, from the memo (nothing computed)
    st.say_same([d["p1c0"][0]], [d["wrong"][0]], author="t")
    n1 = g.stats["quality_rows"]
    back = ready(st, ident(sc, "p1c0"))
    assert back["key"] == first["key"] and back["kinds"] == first["kinds"] and g.stats["quality_rows"] == n1
    # a verdict letter: bad pose on cam 1 at t 5 -> that instant only
    st.reject(dets=[d["p1c1"][5]], reason="bad_pose", author="t")
    ready(st, ident(sc, "p1c0"))
    assert g.stats["quality_rows"] == n1 + 1
    # a split of the wrong tracklet changes no member but the tracklets: a new result (keyed by them), no new rows
    st.cut(d["wrong"][15], author="t")
    split = ready(st, ident(sc, "p1c0"))
    assert g.stats["quality_rows"] == n1 + 1 and split["key"] != back["key"]
    assert {x["tracklet"] for x in split["stretches"] if x["kind"] == "mismatch"} >= {sc.tracklets["wrong"]}
    # every kept value equals one computed from nothing
    for r in st.identities():
        res = quality.compute(st, g, g.person_rows(r["id"]))
        action, quiet, suspects = fresh(st, g, r["id"])
        assert (res.action == action).all() and (res.quiet == quiet).all() and res.suspects == suspects
    # a detection change: cam 3's detections leave the post-filter (new content keys where it matters)
    cam3 = np.flatnonzero(np.asarray(st.det["cam"]) == 3)
    st.change_detections(update={"ids": cam3, "kept": np.zeros(len(cam3), bool)})
    res = quality.compute(st, g, g.person_rows(ident(sc, "p1c0")))
    action, quiet, suspects = fresh(st, g, ident(sc, "p1c0"))
    assert (res.action == action).all() and res.suspects == suspects


class _Stop(Exception):
    pass


def test_rows_are_memoised_a_block_at_a_time_so_a_stopped_computation_loses_at_most_one(sc, monkeypatch):
    monkeypatch.setattr(config, "QUALITY_MEMO_BLOCK", 16)
    st, g = sc.state, sc.geometry
    ck, t, table, key, tl = g.person_rows(ident(sc, "p1c0"))
    assert g.quality_known(key) == 0 and len(key) == 60
    seen = []

    def stop(done):
        seen.append(done)
        if done >= 16:
            raise _Stop()
    with pytest.raises(_Stop):
        g.quality_rows(table, key, stop)
    assert g.quality_known(key) == 16  # the finished block is kept
    n0 = g.stats["quality_rows"]
    used, conf, loo = g.quality_rows(table, key)
    assert g.stats["quality_rows"] - n0 == 44  # only the rest is computed
    u2, c2, l2 = g._quality_rows(key, table)
    assert (used == u2).all() and (conf == c2).all() and np.array_equal(loo, l2, equal_nan=True)


def test_a_newer_version_of_a_person_stops_the_older_computation_and_reuses_its_rows(sc, monkeypatch):
    """felix 12-22, Person 56: a join and its re-checks started eight computations of nearly the same ~32,000 rows side
    by side, each to the end. Now the person as it is computes once; the older version stops at its next block."""
    monkeypatch.setattr(config, "QUALITY_MEMO_BLOCK", 8)
    st, g, d = sc.state, sc.geometry, sc.dets
    real = Geometry._quality_rows
    gate = __import__("threading").Event()

    def slow(self, key, table, progress=None):
        gate.wait(10)  # the older computation is held inside its first block until the person has changed
        return real(self, key, table, progress)
    monkeypatch.setattr(Geometry, "_quality_rows", slow)
    i = ident(sc, "p1c0")
    old = g.person_rows(i)
    assert quality.prepare(st, i)["total"] == 60
    st.retract(sc.joined["wrong"].evidence_id, author="t")  # the person changes: cam 3 leaves t 0..29
    i = ident(sc, "p1c0")
    quality.prepare(st, i)
    gate.set()
    r = ready(st, i)
    assert r["state"] == "ready"
    end = time.monotonic() + 10
    while quality._warming(st) and time.monotonic() < end:
        time.sleep(0.05)
    assert not quality._warming(st)  # nothing left running
    assert quality._cache(st).get((old[0], quality._thresholds(), quality.VERSION)) is None  # the older one stopped
    assert g.stats["quality_rows"] <= 60 + 8  # every row computed once, at most one block twice


def test_a_computation_stops_when_its_person_changes_even_if_nobody_asks_again(sc, monkeypatch):
    """A join can leave the person under the other piece's number: nothing asks for the old version again, and it
    must still stop rather than run to the end."""
    monkeypatch.setattr(config, "QUALITY_MEMO_BLOCK", 8)
    st, g = sc.state, sc.geometry
    real = Geometry._quality_rows
    gate = __import__("threading").Event()

    def slow(self, key, table, progress=None):
        gate.wait(10)
        return real(self, key, table, progress)
    monkeypatch.setattr(Geometry, "_quality_rows", slow)
    i = ident(sc, "p1c0")
    old = g.person_rows(i)
    quality.prepare(st, i)
    st.retract(sc.joined["wrong"].evidence_id, author="t")
    gate.set()
    end = time.monotonic() + 10
    while quality._warming(st) and time.monotonic() < end:
        time.sleep(0.05)
    assert not quality._warming(st)
    assert quality._cache(st).get((old[0], quality._thresholds(), quality.VERSION)) is None
    assert g.stats.get("quality_rows", 0) <= 8  # stopped after its first block


def test_a_rolled_back_attempt_leaves_the_row_as_it_was(sc):
    """A preview (an attempt rolled back) of moving the wrong tracklet out reads the row inside it (the checks do) and
    leaves nothing behind: the committed person's reply is the same."""
    from de2 import edits
    st, d = sc.state, sc.dets
    i = ident(sc, "p1c0")
    first = ready(st, i)
    t = sc.tracklets["wrong"]
    edits.preview(st, {"level": "tracklet", "action": "not_this", "targets": [t], "seen": {str(t): [d["wrong"][0]]},
                       "identity": i, "card": [d["p1c0"][0]]}, "u")
    assert quality.person(st, i, have=first["key"])["same"] is True


def test_calibration_change_and_restart(sc):
    st, g = sc.state, sc.geometry
    i = ident(sc, "p1c0")
    first = ready(st, i)
    g.flush()
    # a restart: a new Geometry on the same memo folder finds every row on disk and computes nothing
    again = Geometry(st, sc.cams, g.boxes, g.kp, cache_dir=st.ws.cache / "positions")
    Geometry.install(st, again)
    try:
        st.derived._caches.pop("quality.person", None)  # results are memory only: a restart starts without them
        r = ready(st, i)
        assert again.stats.get("quality_rows", 0) == 0 and again.stats["quality_loaded"] > 0
        assert r["kinds"] == first["kinds"] and r["stretches"] == first["stretches"]
        # another calibration: another key, never the old result
        moved = list(sc.cams)
        moved[0] = look_at((-160, -150, 110))
        g2 = Geometry.install(st, Geometry(st, moved, again.boxes, again.kp))
        try:
            assert ready(st, i)["key"] != first["key"]
        finally:
            g2.close()
    finally:
        again.close()


def test_the_memo_folder_drops_other_versions_and_other_calibrations(tmp_path):
    from de2 import geometry3d
    s = build_scene(tmp_path)
    try:
        folder = s.state.ws.cache / "positions"
        folder.mkdir(parents=True, exist_ok=True)
        stale = folder / "quality0_old.npz"
        np.savez(stale, rows=np.zeros((0, 4), np.int64))
        geometry3d.memo_folder(type("W", (), {"cache": s.state.ws.cache})(), {"calibration": None})
        assert not stale.exists()
    finally:
        s.geometry.close()


def test_what_might_be_missing_offers_a_view_another_person_holds_and_taking_it_is_previewed(tmp_path, monkeypatch):
    """A too-few-views stretch: the view that is missing is a tracklet ANOTHER (sizeable) person holds. The gap panel's
    `held` list offers it - measured at this person's place by the one geometric check - and nothing measured
    elsewhere; taking it is the edit bar's `belongs`, whose preview says what it opposes, and after the commit the
    person's 3D row has the camera back."""
    from de2 import edits, looks
    monkeypatch.setattr(config, "PEOPLE_MIN_CLEAR", 20)
    s = build_scene(tmp_path, extra=[("p1c3", 3, 1, 0, 59, 0)])
    try:
        st, d = s.state, s.dets
        p1, p2 = ident(s, "p1c0"), ident(s, "p2c0")
        # p1's own cam-3 view held by p2 (a wrong join a person forced)
        st.say_same([d["p2c0"][0]], [d["p1c3"][0]], author="t", force=True)
        assert st.identity_of(s.tracklets["p1c3"]) == ident(s, "p2c0")
        got = looks.gap_candidates(st, p1, 0, 59, held=True)
        held = got["held"]
        assert [x["tracklet"] for x in held] == [s.tracklets["p1c3"]]  # p0's cam-3 view (elsewhere) is not offered
        assert held[0]["identity"] == st.identity_of(s.tracklets["p1c3"]) and held[0]["camera"] == "cam3"
        assert "held" not in looks.gap_candidates(st, p1, 0, 59)  # a gap (no track) asks for fragments only
        # "take it from <holder>": not the holder as the card shows them, and this person (the edit bar's belongs)
        h0 = held[0]
        assert h0["card"] and not set(h0["card"]) & set(d["p1c3"])
        body = {"level": "tracklet", "action": "belongs", "targets": [h0["tracklet"]],
                "seen": {str(h0["tracklet"]): h0["images"]}, "identity": h0["identity"], "card": h0["card"],
                "rest": h0["card"], "other": {"identity": p1, "tracklets": None, "seen": [d["p1c0"][0]]}}
        pv = edits.preview(st, body, "u")
        # it opposes the forced join: the preview names that earlier answer, nothing is assumed
        assert any(a["kind"] == "statement" for a in pv["against"]), pv["against"]
        edits.commit(st, {**body, "accept": pv["accept"]}, "u")
        assert st.identity_of(s.tracklets["p1c3"]) == st.identity_of(s.tracklets["p1c0"])
        assert st.identity_of(s.tracklets["p2c0"]) == p2
        row = ready(st, st.identity_of(s.tracklets["p1c0"]))
        assert (per_instant(row["kinds"]) == quality.AGREE).all()
    finally:
        s.geometry.close()


# --------------------------------------------------------------------------- the route
def test_the_route_computes_in_the_background_and_404s_a_gone_person(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    with accounts(data) as book:
        book.add_user("ana", "correct horse battery", "labeler", language="es")
        book.assign("tiny", "ana", by="ana")
    st, d = make_tiny(data, [(0, 0, 29), (1, 0, 29)], edges=[(0, 1, 0.9)], name="tiny")
    c = TestClient(create_app(data), follow_redirects=False)
    assert login(c, "ana").status_code == 200
    r = c.get(f"/api/r/tiny/edit/quality?identity={st.identity_of(0)}")
    assert r.status_code == 200, r.text
    assert r.json()["state"] == "unavailable"  # no geometry in the tiny recording
    assert c.get("/api/r/tiny/edit/quality?identity=999").status_code == 404

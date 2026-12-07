"""de2.sight: what each camera can see and when it sees a person (the Person page's camera rows and floor view,
docs/REDESIGN.md 12.5.1). The rules: seen beats everything; not seen and measured outside a camera's frame or beyond the
far range its own floor points stop at is "outside its view"; measured inside it is "in view, not seen"; unmeasured is
unknown, never assumed. The model's wall is where the camera's own floor points stop. Every reply is exact after an
answer, an undo, a detection change and a calibration change (nothing is kept that those do not reach)."""
from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from de2 import config, sight
from de2.geometry3d import INCH, Geometry
from de2.web.app import create_app
from accounts import accounts, login
from synthetic import make_tiny
from test_geometry3d import H, W, build_scene, look_at, skeleton


@pytest.fixture(autouse=True)
def frames(monkeypatch):
    # the synthetic workspace has no dataset to read frame sizes from: every camera is W x H, as test_geometry3d draws
    monkeypatch.setattr(sight, "_sizes", lambda st: [(W, H)] * len(st.cameras))


@pytest.fixture
def sc(tmp_path):
    # cam 3 also sees p1 on its own (a tracklet joined to nobody): cam 3's floor points cover p1's place
    s = build_scene(tmp_path, extra=[("p1c3", 3, 1, 0, 59, 0)])
    yield s
    s.geometry.close()


def ident(sc, name):
    return sc.state.identity_of(sc.tracklets[name])


def codes_of(reply, camera):
    """{code: instants} of one camera's runs."""
    out: dict = {}
    for a, b, k in next(c for c in reply["cameras"] if c["camera"] == camera)["runs"]:
        out[k] = out.get(k, 0) + b - a + 1
    return out


def test_rows_follow_the_definitions(sc):
    p1 = sight.person(sc.state, ident(sc, "p1c0"))
    assert p1["available"] and p1["t0"] == 0 and p1["t1"] == 59
    for c in ("cam0", "cam1", "cam2"):
        assert codes_of(p1, c) == {sight.SEEN: 60}
    assert codes_of(p1, "cam3") == {sight.MISSED: 60}  # in cam 3's view (it sees that floor), not this person's
    # p0 (cams 0-2) is measured where cam 3 saw only p1's floor: no floor point of cam 3 at that bearing -> outside
    p0 = sight.person(sc.state, ident(sc, "p0c0"))
    assert codes_of(p0, "cam3") == {sight.OUT: 30}
    # a single-camera person has no 3D position: the other cameras are unknown, never assumed
    alone = sight.person(sc.state, ident(sc, "p0c3"))
    assert codes_of(alone, "cam3") == {sight.SEEN: 30}
    assert codes_of(alone, "cam0") == {sight.UNKNOWN: 30}


def test_codes_rule_on_a_hand_made_model():
    """Seen beats all; beyond the far range or outside the frame is out; inside both is missed; unmeasured or an
    uncalibrated camera is unknown."""
    cam = look_at((0.0, 0.0, 110.0), target=(200.0, 0.0, 30.0))  # at the origin, looking along +x
    n_bins = int(round(360 / config.SIGHT_BIN_DEG))
    far = np.zeros((2, n_bins))
    far[0, :] = 4.0  # sees 4 m in every direction
    m = sight.Model("k", [cam, None], ["a", "b"], [(W, H), (W, H)], np.zeros((2, 2)), np.zeros(2), far,
                    np.zeros((0, 0), np.int32), np.zeros(2), 0.2)
    root = np.array([[3.0, 0.0, 0.9],   # ahead, within range -> missed
                     [8.0, 0.0, 0.9],   # ahead, beyond the wall -> out
                     [-3.0, 0.0, 0.9],  # behind the camera -> out
                     [3.0, 0.0, 0.9],   # seen
                     [np.nan, np.nan, np.nan]])  # unmeasured -> unknown
    seen = np.zeros((5, 2), bool)
    seen[3, 0] = True
    out = sight.codes(m, seen, root)
    assert out[:, 0].tolist() == [sight.MISSED, sight.OUT, sight.OUT, sight.SEEN, sight.UNKNOWN]
    assert (out[:, 1] == sight.UNKNOWN).all()  # no calibration: nothing can be said


def test_the_wall_is_where_the_cameras_own_floor_points_stop():
    """People all over a floor ahead of a camera; behind a wall 3 m away between bearings 6 and 24 degrees the camera
    sees nobody. The floor points under the ankles land where the people stand, and the far range stops at the wall
    behind it and reaches the far side elsewhere; where the camera saw no floor it is 0 (nothing in view)."""
    cam = look_at((0.0, 0.0, 110.0), target=(300.0, 0.0, 0.0), f=500.0)
    rng = np.random.default_rng(0)
    xy = np.column_stack([rng.uniform(0.5, 8.0, 40000), rng.uniform(-4.0, 4.0, 40000)])  # metres
    bearing = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
    xy = xy[~((bearing > 6) & (bearing < 24) & (np.hypot(*xy.T) > 3.0))]
    kp = np.stack([np.column_stack([cam.project(skeleton((x / INCH, y / INCH))), np.full(17, 0.9)]) for x, y in xy[:300]])
    p = sight.floor_points(cam, kp, None)
    # the ankles are 3 in above the floor: their ray from a camera 110 in up meets the floor 110/107 as far out
    assert len(p) == 300 and np.abs(p - xy[:300] * 110 / 107).max() < 0.01
    far = sight.far_range(xy, np.zeros(2))
    deg = np.arange(len(far)) * config.SIGHT_BIN_DEG
    assert ((far[(deg >= 6) & (deg < 24)] > 2.8) & (far[(deg >= 6) & (deg < 24)] <= 3.0)).all()
    assert (far[(deg >= 30) & (deg < 60)] > 4.5).all() and (far[(deg >= 334) | (deg < 4)] > 7.5).all()
    assert (far[(deg >= 90) & (deg < 270)] == 0).all()  # behind the camera: no floor seen


def test_replies_are_exact_after_answers_undos_and_detection_and_calibration_changes(sc):
    st = sc.state
    p0 = ident(sc, "p0c0")
    first = sight.person(st, p0)
    assert sight.person(st, p0, have=first["key"]) == {"identity": p0, "key": first["key"], "same": True}
    # an answer: p0c3 is p0 -> cam 3 now sees p0 over t 0..29
    o = st.say_same([sc.dets["p0c0"][0]], [sc.dets["p0c3"][0]], author="t")
    after = sight.person(st, st.identity_of(sc.tracklets["p0c0"]), have=first["key"])
    assert not after.get("same") and codes_of(after, "cam3") == {sight.SEEN: 30}
    # undo: exactly the first reply again
    st.retract(o.evidence_id, author="t")
    back = sight.person(st, st.identity_of(sc.tracklets["p0c0"]))
    assert back["key"] == first["key"] and back["cameras"] == first["cameras"]
    # a detection change (cam 3's detections leave the post-filter): a new model, cam 3 sees no floor any more
    computed = sight.Sight.of(st).stats["computed"]
    cam3 = np.flatnonzero(np.asarray(st.det["cam"]) == 3)
    st.change_detections(update={"ids": cam3, "kept": np.zeros(len(cam3), bool)})
    p1 = sight.person(st, ident(sc, "p1c0"))
    assert sight.Sight.of(st).stats["computed"] == computed + 1
    assert codes_of(p1, "cam3") == {sight.OUT: 60}
    assert next(c for c in p1["cameras"] if c["camera"] == "cam3")["region"] == []
    # a calibration change (another geometry): another model, never the old one
    moved = list(sc.cams)
    moved[0] = look_at((-160, -150, 110))
    g2 = Geometry.install(st, Geometry(st, moved, sc.geometry.boxes, sc.geometry.kp))
    try:
        again = sight.person(st, ident(sc, "p1c0"))
        assert sight.Sight.of(st).stats["computed"] == computed + 2
        assert again["key"] != p1["key"]
    finally:
        g2.close()


def test_the_floor_view_is_drawn_from_the_model(sc):
    r = sight.person(sc.state, ident(sc, "p1c0"))
    f = r["floor"]
    assert f["w"] > 0 and f["h"] > 0 and f["cell"] == config.SIGHT_FLOOR_CELL_M
    cams = {c["camera"]: c for c in r["cameras"]}
    assert all(c["calibrated"] and c["axis"] is not None for c in cams.values())
    assert abs(cams["cam0"]["x"] - (-150 * INCH)) < 1e-2 and len(cams["cam0"]["region"]) > 3
    inst = r["instants"]
    assert inst["spans"] == [[0, 59]] and inst["mask_bytes"] == 1
    import base64
    mask = np.frombuffer(base64.b64decode(inst["mask"]), np.uint8)
    x = np.frombuffer(base64.b64decode(inst["x"]), np.int16)
    assert (mask == 0b0111).all()  # cams 0-2
    assert abs(np.median(x) / 100 - 50 * INCH) < 0.05


# --------------------------------------------------------------------------- the route
def test_the_route_answers_a_labeler_says_when_there_is_no_geometry_and_404s_a_gone_person(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    with accounts(data) as book:
        book.add_user("ana", "correct horse battery", "labeler", language="es")
        book.assign("tiny", "ana", by="ana")
    st, d = make_tiny(data, [(0, 0, 29), (1, 0, 29)], edges=[(0, 1, 0.9)], name="tiny")
    c = TestClient(create_app(data), follow_redirects=False)
    assert login(c, "ana").status_code == 200
    r = c.get(f"/api/r/tiny/edit/sight?identity={st.identity_of(0)}")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["available"] is False and body["reason"] == "sight.no_geometry"
    catalog = json.loads((create_app.__globals__["STATIC"] / "i18n.json").read_text(encoding="utf-8"))
    assert body["reason"] in catalog
    assert c.get("/api/r/tiny/edit/sight?identity=999").status_code == 404

"""de2.recalibrate: a new calibration for an imported recording, planned on a copy and applied exactly as shown
(docs/REDESIGN.md 16). The synthetic 3D scene of test_geometry3d, with its cameras written as calibration files that
source.json names (the Geometry is built from source.json through geometry3d.cameras_of / memo_folder, the detection
arrays given)."""
from __future__ import annotations

import faulthandler
import json
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from de2 import config, geometry3d, publish, reconcile, recalibrate, sametime
from de2.geometry3d import Geometry
from de2.recalibrate import RecalError
from de2.state import EditError, State
from test_geometry3d import H, W, build_scene, ident

pytestmark = pytest.mark.timeout(120) if "pytest_timeout" in sys.modules else []


def cal_file(path, cams, shift=None):
    """The cameras as a calibration file of the engines' schema (ids '0'..; `shift`: {camera: (dx, dy, dz) inches}
    moves that camera's centre, keeping where it looks)."""
    out = {"canvas": "autofit 1280x1280 letterbox", "convention": "X_cam = R(rvec) X_world + tvec",
           "output_resolution": [1280, 960], "padding": [0.0, 0.0], "scale": 1.0, "world_units": "inches",
           "cameras": {}}
    for c, cam in enumerate(cams):
        R = cv2.Rodrigues(np.asarray(cam.rvec, float))[0]
        centre = -R.T @ np.asarray(cam.tvec, float)
        if shift and c in shift:
            centre = centre + np.asarray(shift[c], float)
        out["cameras"][str(c)] = {"K": np.asarray(cam.K).tolist(), "D": [0.0] * 14,
                                  "rvec": np.asarray(cam.rvec).ravel().tolist(), "tvec": (-R @ centre).tolist()}
    path.write_text(json.dumps(out))
    return path


@pytest.fixture
def rec(tmp_path, monkeypatch):
    """(scene, calibration A = the true cameras, B = camera 1 moved 25 in, the recalibrate function)."""
    sc = build_scene(tmp_path)
    st = sc.state
    box, kp = np.asarray(sc.geometry.boxes[np.arange(st.n_det)]), np.asarray(sc.geometry.kp[np.arange(st.n_det)])
    sc.geometry.close()
    a = cal_file(tmp_path / "cal_a.json", sc.cams)
    b = cal_file(tmp_path / "cal_b.json", sc.cams, shift={1: (25.0, 0.0, 0.0)})
    (tmp_path / "dataset.json").write_text("{}")
    src = st.ws.source()
    src.update(calibration=recalibrate.describe(a), dataset_json={"path": str(tmp_path / "dataset.json")})
    st.ws.source_json.write_text(json.dumps(src))
    cameras = {f"cam{c}": SimpleNamespace(frame_count=999, width=W, height=H, calibration_id=str(c)) for c in range(4)}
    monkeypatch.setattr("data_engine.dataset.Dataset", SimpleNamespace(load=lambda path: SimpleNamespace(cameras=cameras)))

    def build(state):
        s = state.ws.source()
        return Geometry(state, geometry3d.cameras_of(state, s), box, kp, cache_dir=geometry3d.memo_folder(state.ws, s),
                        seed=geometry3d.seed_path(state.ws, s), calibration=s["calibration"])
    monkeypatch.setattr(Geometry, "_from_source", classmethod(lambda cls, state: build(state)))
    Geometry.of(st)
    sc.box, sc.kp, sc.a, sc.b = box, kp, a, b
    yield sc
    g = st.derived.peek("geometry")
    if g is not None:
        g.close()


def human_rows(st):
    return [(r["id"], r["kind"], r["status"], json.dumps(r["payload"], sort_keys=True))
            for r in st.log(limit=10_000) if r["source"] in ("human", "import:human")]


def positions_all(st, g):
    out = {}
    for r in st.identities():
        p = g.positions(r["id"])
        out[r["id"]] = (p.t.copy(), np.nan_to_num(p.root, nan=-9).copy())
    return out


def fresh_positions(st, path):
    """Positions computed now from nothing (no memo, no registry value) with the cameras of `path`."""
    src = dict(st.ws.source(), calibration=recalibrate.describe(path))
    g = Geometry(st, geometry3d.cameras_of(st, src), st.derived.peek("geometry").boxes,
                 st.derived.peek("geometry").kp)
    return {r["id"]: (g._compute(st.tracklets_of(r["id"])).t,
                      np.nan_to_num(g._compute(st.tracklets_of(r["id"])).root, nan=-9)) for r in st.identities()}


def same_positions(x, y):
    assert set(x) == set(y)
    for i in x:
        assert np.array_equal(x[i][0], y[i][0]), i
        assert np.allclose(x[i][1], y[i][1], atol=1e-4), i


def warm(st):
    """Fill every cache a page fills: positions, the checks, the same-time status, the proposers."""
    from de2 import propose
    g = Geometry.of(st)
    positions_all(st, g)
    ids = [r["id"] for r in st.identities()]
    for x in ids:
        for y in ids:
            if x < y:
                geometry3d.check(st, st.tracklets_of(x), st.tracklets_of(y))
        sametime.status(st, x)
    for r in st.identities():
        if r["n_tracklets"] == 1:
            propose.attach_cached(st, st.tracklets_of(r["id"])[0])
    for x in ids:
        propose.links_cached(st, x)


# --------------------------------------------------------------------------- plan, then apply exactly
def test_plan_changes_nothing_and_apply_does_exactly_the_plan(rec, tmp_path):
    st = rec.state
    st.say_same([rec.dets["p0c0"][3]], [rec.dets["p0c3"][3]], "ana")  # a human answer to keep
    before = (recalibrate.digest(st), st.ws.source(), len(st.log(limit=10_000)), human_rows(st))
    shown = recalibrate.plan(st, rec.b, "boss", workdir=tmp_path)
    assert (recalibrate.digest(st), st.ws.source(), len(st.log(limit=10_000)), human_rows(st)) == before
    assert not list(tmp_path.glob("de2-recal-*"))  # the copy is removed
    assert shown["old"]["sha256"] == recalibrate.describe(rec.a)["sha256"]
    assert shown["new"]["sha256"] == recalibrate.describe(rec.b)["sha256"]
    assert set(shown["measures"]["before"]["reprojection"]) == set(st.cameras)
    out = recalibrate.apply(st, shown["fingerprint"], "boss", backup_root=tmp_path / "_backups")
    assert out["exact"], (out["digest"], out["planned_digest"])
    src = st.ws.source()
    assert src["calibration"]["sha256"] == shown["new"]["sha256"]
    assert src["calibration_imported"]["sha256"] == shown["old"]["sha256"]
    row = st.evidence(out["switch"]["evidence"])
    assert row["source"] == "machine:calibration" and row["kind"] == "detections"
    ctx = row["payload"]["context"]["recalibration"]
    assert ctx["old"]["sha256"] == shown["old"]["sha256"] and ctx["new"]["sha256"] == shown["new"]["sha256"]
    # human evidence: every row as it was (append-only, nothing superseded by the machine)
    assert human_rows(st) == before[3]
    backup = next((tmp_path / "_backups").glob("*.before_recalibration-*"))
    assert (backup / "ws" / "state.sqlite3").is_file()
    assert json.loads((backup / "ws" / "source.json").read_text())["calibration"]["sha256"] == shown["old"]["sha256"]
    st.verify()
    with pytest.raises(recalibrate.NoPlan):  # the plan is used up
        recalibrate.apply(st, shown["fingerprint"], "boss", backup_root=tmp_path / "_backups")


def test_apply_refuses_a_moved_state_or_file(rec, tmp_path):
    st = rec.state
    shown = recalibrate.plan(st, rec.b, "boss", workdir=tmp_path)
    st.say_same([rec.dets["p0c0"][3]], [rec.dets["p0c3"][3]], "ana")
    with pytest.raises(recalibrate.Stale):
        recalibrate.apply(st, shown["fingerprint"], "boss", backup_root=tmp_path / "_backups")
    assert st.ws.source()["calibration"]["sha256"] == recalibrate.describe(rec.a)["sha256"]
    shown = recalibrate.plan(st, rec.b, "boss", workdir=tmp_path)
    rec.b.write_text(rec.b.read_text().replace("1280, 960", "1280,  960"))  # same meaning, other bytes
    with pytest.raises(RecalError) as err:
        recalibrate.apply(st, shown["fingerprint"], "boss", backup_root=tmp_path / "_backups")
    assert err.value.code == "recalibration.file_changed"
    assert st.ws.source()["calibration"]["sha256"] == recalibrate.describe(rec.a)["sha256"]
    assert reconcile.is_locked(st) is None


def test_validation(rec, tmp_path):
    st = rec.state
    with pytest.raises(RecalError) as err:
        recalibrate.validate(st, rec.a)
    assert err.value.code == "recalibration.same_file"
    other = json.loads(rec.b.read_text())
    other["padding"] = [0.0, 160.0]
    (tmp_path / "frame.json").write_text(json.dumps(other))
    with pytest.raises(RecalError) as err:
        recalibrate.validate(st, tmp_path / "frame.json")
    assert err.value.code == "recalibration.other_frame"
    other = json.loads(rec.b.read_text())
    del other["cameras"]["2"]
    (tmp_path / "missing.json").write_text(json.dumps(other))
    with pytest.raises(RecalError) as err:
        recalibrate.validate(st, tmp_path / "missing.json")
    assert err.value.code == "recalibration.missing_cameras" and "cam2" in err.value.values["cameras"]
    with pytest.raises(RecalError) as err:
        recalibrate.validate(st, tmp_path / "nothing.json")
    assert err.value.code == "recalibration.no_file"


# --------------------------------------------------------------------------- caches (docs 5a, 16)
def test_no_geometry_dependent_value_survives_a_calibration_change(rec, tmp_path):
    """Discipline: after a warm-up of every cache, a recalibration leaves no value of the old cameras reachable: every
    cached read equals a fresh computation with the new cameras, every registry cache not listed in KEEP_CACHES is
    empty, the memo on disk holds no old row, the old round no longer seeds it."""
    st = rec.state
    warm(st)
    names_before = set(st.derived.caches())
    assert {"geometry.positions", "geometry.identity_key"} <= names_before
    g_old = Geometry.of(st)
    shown = recalibrate.plan(st, rec.b, "boss", workdir=tmp_path)
    out = recalibrate.apply(st, shown["fingerprint"], "boss", backup_root=tmp_path / "_backups")
    # the registry: listed caches only kept, everything else emptied when the switch was made
    reset = out["reset"]
    for name in reset["kept"]:
        assert any(name == k or (k.endswith(".*") and name.startswith(k[:-1]))
                   for k in list(recalibrate.KEEP_CACHES) + list(recalibrate.KEEP_OBJECTS)), name
    assert "geometry" in reset["dropped"] and "geometry.positions" in reset["cleared"]
    g = Geometry.of(st)
    assert g is not g_old and g.calibration["sha256"] == shown["new"]["sha256"] and g_old.kp is None
    same_positions(positions_all(st, g), fresh_positions(st, rec.b))
    # and the old values are not what it gives (the change moved positions)
    olds = fresh_positions(st, rec.a)
    news = positions_all(st, g)
    assert any(not np.allclose(olds[i][1], news[i][1], atol=1e-3) for i in news if len(news[i][0]))
    # a reload of the State gives the same
    root = st.ws
    st.close()
    st2 = State.open(root)
    same_positions(positions_all(st2, Geometry.of(st2)), news)
    # the memo on disk: its fingerprint names the new calibration
    meta = json.loads((root.cache / "positions" / "memo.json").read_text())
    assert meta["calibration"]["sha256"] == shown["new"]["sha256"]
    assert geometry3d.seed_path(root, root.source()) is None or \
        root.source()["calibration_imported"]["sha256"] == root.source()["calibration"]["sha256"]


def test_keep_lists_name_caches_that_exist():
    """KEEP_CACHES / KEEP_OBJECTS do not rot: each name is one the code makes (a literal in src/de2)."""
    from pathlib import Path
    src = "\n".join(p.read_text(encoding="utf-8") for p in (Path(__file__).parents[1] / "src" / "de2").rglob("*.py"))
    for name in list(recalibrate.KEEP_CACHES) + list(recalibrate.KEEP_OBJECTS):
        stem = name[:-2] + "." if name.endswith(".*") else name
        assert f'"{stem}' in src, name
        assert (recalibrate.KEEP_CACHES.get(name) or recalibrate.KEEP_OBJECTS.get(name)).strip()


def test_a_closed_geometry_writes_nothing_to_the_memo(rec):
    st = rec.state
    g = Geometry.of(st)
    folder = st.ws.cache / "positions"
    st.derived.drop("geometry")
    shards = sorted(folder.glob("memo_*.npz"))
    g._closed = True  # a thread still holding it after a switch
    g.kp, g.boxes = rec.kp, rec.box
    g._full(*g._table(*g._read(st.tracklets_of(ident(rec, "p1c0")))[1:4]))
    g.flush()
    assert sorted(folder.glob("memo_*.npz")) == shards


# --------------------------------------------------------------------------- human answers stand
def test_human_answers_stand_and_machine_links_give_way(rec, tmp_path):
    st = rec.state
    p1 = [rec.dets[n][5] for n in ("p1c0", "p1c1")]
    st.say_same([p1[0]], [p1[1]], "ana")  # a person says p1 on cameras 0 and 1 are one
    far = cal_file(tmp_path / "cal_far.json", rec.cams, shift={1: (0.0, 120.0, 0.0), 2: (-90.0, 0.0, 60.0)})
    shown = recalibrate.plan(st, far, "boss", workdir=tmp_path)
    out = recalibrate.apply(st, shown["fingerprint"], "boss", backup_root=tmp_path / "_backups")
    assert out["exact"]
    t0, t1 = st.tracklet_of_det(p1[0]), st.tracklet_of_det(p1[1])
    assert st.identity_of(t0) == st.identity_of(t1)  # the person's answer holds them together
    humans = [e for e in st.edges_of_tracklet(t0) if e["source"] == "human"]
    assert humans and all(e["active"] for e in humans)
    assert shown["links"]["removed"] >= 1 or shown["links"]["same_time_withdrawn"] >= 1 or \
        shown["identities"]["splits"], shown["links"]
    st.verify()


def test_the_switch_cannot_be_retracted_alone_and_undo_is_a_recalibration_back(rec, tmp_path):
    st = rec.state
    groups = {r["id"]: sorted(st.tracklets_of(r["id"])) for r in st.identities()}

    def by_group(g):  # the positions of the starting groups of tracklets (the rules may regroup on the way back)
        out = {}
        for i, tls in groups.items():
            p = g.group_positions(tls)
            out[i] = (p.t.copy(), np.nan_to_num(p.root, nan=-9).copy())
        return out
    start = by_group(Geometry.of(st))
    shown = recalibrate.plan(st, rec.b, "boss", workdir=tmp_path)
    out = recalibrate.apply(st, shown["fingerprint"], "boss", backup_root=tmp_path / "_backups")
    with pytest.raises(EditError) as err:
        st.retract(out["switch"]["evidence"], "boss")
    assert err.value.code == "recalibration.use_panel"
    back = recalibrate.plan(st, rec.a, "boss", workdir=tmp_path)
    assert back["new"]["sha256"] == out["old"]["sha256"]
    recalibrate.apply(st, back["fingerprint"], "boss", backup_root=tmp_path / "_backups")
    assert st.ws.source()["calibration"]["sha256"] == out["old"]["sha256"]
    # the import's calibration is in use again: positions as at the start
    same_positions(by_group(Geometry.of(st)), start)


# --------------------------------------------------------------------------- the lock, background passes, deadlines
def test_locked_while_applied_and_no_deadlock_with_background_passes(rec, tmp_path, monkeypatch):
    """While apply runs, changing requests are refused (the marker) even in the steps that run without State.lock;
    background threads that take State.lock (the same-time pass of a follow-up, page reads) never deadlock with it."""
    st = rec.state
    shown = recalibrate.plan(st, rec.b, "boss", workdir=tmp_path)
    seen = []
    real = sametime.enforce

    def spy(state, identities=None, author=sametime.AUTHOR):
        seen.append(reconcile.is_locked(state))
        return real(state, identities, author=author)
    monkeypatch.setattr(sametime, "enforce", spy)
    stop = threading.Event()
    errors = []

    def background():
        while not stop.is_set():
            try:
                real(st, None, author=sametime.AUTHOR)  # the follow-up's pass: takes State.lock inside
                with st.lock:
                    st.identities()
                g = st.derived.peek("geometry")
                if g is not None and g.kp is not None:
                    for r in st.identities()[:3]:
                        g.positions(r["id"])
            except Exception as exc:  # noqa: BLE001 - a closed geometry read during the switch is fine
                if type(exc).__name__ not in ("TypeError", "KeyError"):
                    errors.append(exc)
            time.sleep(0.001)
    workers = [threading.Thread(target=background, daemon=True) for _ in range(2)]
    for w in workers:
        w.start()
    result = {}
    t = threading.Thread(target=lambda: result.update(out=recalibrate.apply(
        st, shown["fingerprint"], "boss", backup_root=tmp_path / "_backups")), daemon=True)
    faulthandler.dump_traceback_later(90, exit=False)
    try:
        t.start()
        t.join(90)
        assert not t.is_alive(), "apply did not finish within 90 s (stacks dumped)"
    finally:
        faulthandler.cancel_dump_traceback_later()
        stop.set()
        for w in workers:
            w.join(10)
    assert not errors, errors
    assert seen and all(m and m["what"] == "recalibrate" for m in seen)
    assert reconcile.is_locked(st) is None
    assert result["out"]["switch"]["status"] == "applied"
    st.verify()


# --------------------------------------------------------------------------- publish reads one calibration
def test_publish_describes_the_calibration_the_geometry_used(rec, tmp_path):
    st = rec.state
    g = Geometry.of(st)
    inputs = {"src": st.ws.source(), "calibration_path": rec.a}
    publish._check_calibration(inputs, g)  # source.json, the file and the geometry agree
    with pytest.raises(ValueError, match="publish.calibration_mismatch"):
        publish._check_calibration({"src": st.ws.source(), "calibration_path": rec.b}, g)
    shown = recalibrate.plan(st, rec.b, "boss", workdir=tmp_path)
    recalibrate.apply(st, shown["fingerprint"], "boss", backup_root=tmp_path / "_backups")
    with pytest.raises(ValueError, match="publish.calibration_mismatch"):
        publish._check_calibration({"src": st.ws.source(), "calibration_path": rec.b}, g)  # the old geometry
    publish._check_calibration({"src": st.ws.source(), "calibration_path": rec.b}, Geometry.of(st))


def test_publish_inputs_take_the_calibration_from_source_json(tmp_path, monkeypatch):
    from test_publish import fake_old_workspace
    sc = build_scene(tmp_path)
    try:
        old = fake_old_workspace(tmp_path, sc, monkeypatch)
        (old / "calibration").mkdir()
        (old / "calibration" / "calibration.json").write_text("{}")
        mine = tmp_path / "mine.json"
        mine.write_text("{}")
        src = sc.state.ws.source()
        src["calibration"] = recalibrate.describe(mine)
        sc.state.ws.source_json.write_text(json.dumps(src))
        assert publish._inputs(sc.state)["calibration_path"] == mine.resolve()
    finally:
        sc.geometry.close()


# --------------------------------------------------------------------------- the Admin routes
def test_admin_routes_plan_then_apply(rec, tmp_path, monkeypatch):
    """The panel works by data_management VERSION (no path): the recording's version, the dataset's active one
    (differs), the versions to switch to; plan -> apply as before."""
    from fastapi.testclient import TestClient

    from de2 import config, dm_adapter

    from de2.web.app import create_app
    from de2.web.auth import Book
    password = "correct horse battery"
    with Book(tmp_path) as book:
        book.add_user("boss", password, "admin")
        book.add_user("ana", password, "labeler")
    post = {"X-Requested-With": "de2"}
    ds = rec.state.ws.dataset
    store = dm_adapter.FakeStore(tmp_path / "dm")
    monkeypatch.setattr(config, "PUBLISH_STORE_KIND", "fake")
    monkeypatch.setattr(config, "PUBLISH_STORE_ROOT", tmp_path / "dm")
    dsid = dm_adapter.dataset_id(ds)
    store.register_calibration(dsid, rec.a, "A", {"by": "test"})
    store.register_calibration(dsid, rec.b, "B", {"by": "test"})
    store.activate_calibration(dsid, "B", "test", "a newer fit")
    with TestClient(create_app(tmp_path), follow_redirects=False) as c:
        assert c.post("/api/login", json={"name": "ana", "password": password}, headers=post).status_code == 200
        assert c.get(f"/api/r/{ds}/admin/recalibration").status_code == 403
        c.post("/api/logout", headers=post)
        assert c.post("/api/login", json={"name": "boss", "password": password}, headers=post).status_code == 200
        got = c.get(f"/api/r/{ds}/admin/recalibration").json()
        assert got["current"]["calibration"]["sha256"] == recalibrate.describe(rec.a)["sha256"] and got["job"] is None
        dm = got["data_management"]
        assert dm["active"]["version"] == "B" and dm["active_differs"] is True
        assert {v["version"]: v["in_use"] for v in dm["versions"]} == {"A": True, "B": False}
        r = c.post(f"/api/r/{ds}/admin/recalibration/plan", json={"version": "nope"}, headers=post)
        assert r.status_code == 409 and r.json()["code"] == "dm.unknown_version"
        r = c.post(f"/api/r/{ds}/admin/recalibration/plan", json={"version": "A"}, headers=post)
        assert r.status_code == 409 and r.json()["code"] == "recalibration.same_file"
        r = c.post(f"/api/r/{ds}/admin/recalibration/plan", json={"path": str(rec.b)}, headers=post)
        assert r.status_code == 422  # no file path is taken

        def wait():
            for _ in range(600):
                job = c.get(f"/api/r/{ds}/admin/recalibration").json()["job"]
                if job["status"] != "running":
                    return job
                time.sleep(0.1)
            raise AssertionError("job did not finish")
        r = c.post(f"/api/r/{ds}/admin/recalibration/plan", json={"version": "B"}, headers=post)
        assert r.status_code == 200, r.text
        job = wait()
        assert job["status"] == "done" and job["kind"] == "plan", job
        fp = job["result"]["fingerprint"]
        r = c.post(f"/api/r/{ds}/admin/recalibration/apply", json={"fingerprint": "0" * 40}, headers=post)
        assert r.status_code == 404 and r.json()["code"] == "recalibration.no_plan"
        r = c.post(f"/api/r/{ds}/admin/recalibration/apply", json={"fingerprint": fp}, headers=post)
        assert r.status_code == 200, r.text
        job = wait()
        assert job["status"] == "done" and job["result"]["exact"], job
        got = c.get(f"/api/r/{ds}/admin/recalibration").json()
        assert got["current"]["calibration"]["sha256"] == recalibrate.describe(rec.b)["sha256"]
        assert got["current"]["calibration"]["version"] == "B" and got["data_management"]["active_differs"] is False
        assert got["current"]["last"]["old"]["sha256"] == recalibrate.describe(rec.a)["sha256"]
        assert got["locked"] is None


# --------------------------------------------------------------------------- the plan in two parts (cause)
def test_the_plan_separates_what_any_rerun_does_from_what_the_calibration_causes(rec, tmp_path):
    st = rec.state
    # debt: a machine link between two people that stand apart - any re-run of the rules takes it away, whatever file
    st.add_machine_edges("link", [(rec.dets["p1c0"][40], rec.dets["p2c0"][5], 0.9)], checks=False)
    far = cal_file(tmp_path / "cal_far.json", rec.cams, shift={1: (0.0, 120.0, 0.0), 2: (-90.0, 0.0, 60.0)})
    shown = recalibrate.plan(st, far, "boss", workdir=tmp_path)
    c = shown["cause"]
    t_debt = sorted([st.tracklet_of_det(rec.dets["p1c0"][40]), st.tracklet_of_det(rec.dets["p2c0"][5])])
    ind_people = c["independent"]["people"]
    # the whole plan's link items are exactly the independent ones plus the new ones
    plan_links = {(i["op"], i["rule"], min(i["ta"], i["tb"]), max(i["ta"], i["tb"])) for i in shown["links"]["items"]}
    link_kinds = lambda part: sum(n for k, n in part["by_kind"].items() if k.startswith(("remove:", "add:")))
    assert link_kinds(c["independent"]) + link_kinds(c["calibration"]["new"]) == len(plan_links)
    # the debt link is taken away by the old-file re-run: in the plan too (independent) or not with these cameras
    # (avoided by the calibration) - never unaccounted for
    debt_people = {str(st.identity_of(t)) for t in t_debt}
    assert debt_people & (set(ind_people) | set(c["calibration"]["avoided"]["people"]))
    # the far cameras make the machine links of p1 / p2 contradict each other: caused by the calibration
    assert c["calibration"]["new"]["count"] + c["calibration"]["avoided"]["count"] >= 1, c
    assert set(ind_people) | set(c["calibration"]["new"]["people"]) >= {str(i) for it in shown["links"]["items"]
                                                                          for i in it["identities"]}
    # apply still does the whole plan
    out = recalibrate.apply(st, shown["fingerprint"], "boss", backup_root=tmp_path / "_backups")
    assert out["exact"]


def test_a_file_that_changes_nothing_has_an_empty_calibration_part(rec, tmp_path):
    st = rec.state
    st.add_machine_edges("link", [(rec.dets["p1c0"][40], rec.dets["p2c0"][5], 0.9)], checks=False)
    same = cal_file(tmp_path / "cal_same.json", rec.cams, shift={1: (0.001, 0.0, 0.0)})  # another file, same cameras
    shown = recalibrate.plan(st, same, "boss", workdir=tmp_path)
    assert shown["cause"]["calibration"]["new"]["count"] == 0
    assert shown["cause"]["calibration"]["avoided"]["count"] == 0
    assert shown["cause"]["independent"]["count"] >= 1


def test_published_calibration_names_the_version_and_for_a_content_match_the_file_hash(tmp_path):
    """Labels name the calibration they were made with: the data_management version id + sha256; a recording whose
    file is the version plus the old engine's note keeps its own file's sha256 beside it. No sidecar file is read."""
    cal = tmp_path / "v12_static_S9all.json"
    cal.write_text(json.dumps({"cameras": {}}))
    desc = {**recalibrate.describe(cal), "version": "v12_static_S9all", "dataset": "geo"}
    got = publish.calibration_identity({"calibration": desc})
    assert got["version"] == got["label"] == got["standard_calibration"] == "v12_static_S9all"
    assert got["sha256"] == got["file_sha256"] == desc["sha256"] and got["match"] == "sha256"
    (tmp_path / "v12_static_S9all.provenance.json").write_text(json.dumps({"label": "x", "sha256": desc["sha256"]}))
    assert publish.calibration_identity({"calibration": desc})["label"] == "v12_static_S9all"  # sidecars: not read
    content = dict(desc, match="content", file_sha256="f" * 64)
    got = publish.calibration_identity({"calibration": content})
    assert got["match"] == "content" and got["file_sha256"] == "f" * 64 and got["sha256"] == desc["sha256"]
    assert publish.calibration_version({"calibration": content}, []) == "v12_static_S9all"
    # a de2 candidate: registered at publication as <base>.<dataset>.<sha12>
    cand = {"version": None, "candidate": True, "base_version": "v12_static_S9all", "dataset": "geo",
            "sha256": "a" * 64, "path": str(cal)}
    assert publish.calibration_version({"calibration": cand}, []) == "v12_static_S9all.geo." + "a" * 12
    # an older descriptor (a file, no version): the store's version with the same bytes, else none
    old = tmp_path / "calibration.json"
    old.write_text(json.dumps({"cameras": {}, "data_engine": {"source": r"C:\cal\v5_tracks_ransac.json"}}))
    legacy = recalibrate.describe(old)
    assert publish.calibration_identity({"calibration": legacy})["standard_calibration"] == "v5_tracks_ransac"
    assert publish.calibration_version({"calibration": legacy}, []) is None
    assert publish.calibration_version({"calibration": legacy}, [{"version": "v5", "sha256": legacy["sha256"]}]) == "v5"

"""de2.publish: the gate, the refusal beyond drafts, and a whole draft built from the synthetic 3D scene with a fake
old workspace (detection shards, sync table, alignment) in a temporary directory. The store validation runs in
data_management's interpreter and is exercised on real data only (not here)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from de2 import config, done, publish
from de2.geometry3d import INCH
from synthetic import make_tiny
from test_geometry3d import H, W, build_scene, ident

T = 60


def fake_old_workspace(tmp_path, sc, monkeypatch):
    """The files source.json points at, for the synthetic scene (frame = 3 t in every camera)."""
    st = sc.state
    old = tmp_path / "old"
    store = old / "detections" / "raw"
    cams = st.cameras
    F = 3 * T
    cam_of = st.det["cam"]
    for c, name in enumerate(cams):
        lo, hi = np.searchsorted(cam_of, [c, c + 1])
        frames = st.det["frame"][lo:hi]
        counts = np.bincount(frames, minlength=F)
        (store / name).mkdir(parents=True)
        np.savez(store / name / "000000.npz", frames=np.arange(F), counts=counts,
                 boxes=np.asarray(sc.geometry.boxes[lo:hi]), keypoints=np.asarray(sc.geometry.kp[lo:hi]))
    (old / "alignment").mkdir(parents=True)
    np.savez(old / "alignment" / "sync_table.npz", cameras=np.array(cams),
             native=np.repeat((np.arange(T) * 3)[:, None], len(cams), axis=1), aligned_time=np.arange(T) / 10.0)
    (old / "alignment" / "alignment.json").write_text(json.dumps(
        {"schema_version": 2, "clock": "frame_index", "nominal_fps": 10.0, "offsets": {c: 0 for c in cams}, "cameras": cams, "provenance": "syn.align",
         "checkpoints": []}))
    (old / "alignment" / "provenance.json").write_text(json.dumps(
        {"name": "syn.align", "kind": "machine", "description": "synthetic", "reproduction": {"code": {}, "steps": ["synthetic"], "config": {"synthetic": True}}}))
    (old / "dataset.json").write_text("{}")
    st.ws.source_json.write_text(json.dumps({
        "old_workspace": str(old), "sync_table": {"path": str(old / "alignment" / "sync_table.npz")},
        "dataset_json": {"path": str(old / "dataset.json")}, "detection_store": {"path": str(store)}}))
    cameras = {c: SimpleNamespace(frame_count=F, width=W, height=H, calibration_id=None) for c in cams}
    monkeypatch.setattr("data_engine.dataset.Dataset", SimpleNamespace(load=lambda path: SimpleNamespace(cameras=cameras)))
    return old


@pytest.fixture(autouse=True)
def everyone(monkeypatch):
    """These tests are about the formats with every identity exported (the scope of test_export_scope.py is off)."""
    monkeypatch.setattr(config, "PUBLISH_ONLY_OF_INTEREST", False)


@pytest.fixture
def sc(tmp_path):
    s = build_scene(tmp_path)
    yield s
    s.geometry.close()


def test_publishing_goes_through_the_confirmation_only(tmp_path):
    st, _ = make_tiny(tmp_path, [(0, 0, 10)])
    with pytest.raises(publish.Refused) as err:
        publish.publish(st)
    assert err.value.code == "publish.needs_confirmation"


def test_the_gate_lists_what_blocks(tmp_path, monkeypatch):
    monkeypatch.setattr(done, "_candidates", lambda st, identity: [])
    st, dets = make_tiny(tmp_path, [(0, 0, 999), (1, 100, 300), (2, 0, 999)])
    # two people seen the whole time (done) and one seen part of it (settled within its time): nothing blocks
    assert publish.can_publish(st) == []
    # (a contradiction never stays open: the edit path settles it in the preview, so it blocks nothing here)


def test_a_whole_draft_from_the_synthetic_scene(sc, tmp_path, monkeypatch):
    st = sc.state
    fake_old_workspace(tmp_path, sc, monkeypatch)
    gone, bad = sc.dets["p1c0"][7], sc.dets["p1c1"][9]
    st.reject(dets=[gone], reason="not_object", author="ana")
    st.reject(dets=[bad], reason="bad_pose", author="ana")
    s = publish.build_draft(st, out=tmp_path / "draft", check=False, geometry=sc.geometry)
    out = tmp_path / "draft"
    for p in ("frame_alignment/alignment.json", "three_d_tracks/tracks.json", "summary.json", "draft.json",
              "two_d_tracklets/cameras/cam0.json"):
        assert (out / p).is_file(), p
    tracks = {t["track_id"]: t for t in json.loads((out / "three_d_tracks" / "tracks.json").read_text())["tracks"]}
    # PUBLISH_REQUIRE_3D: only identities with 3D positions are 3D tracks; p0c3 (camera 3 alone) keeps its identity
    # in 2D and is a row of the identities set, without a track
    with_3d = {r["id"] for r in st.identities() if sc.geometry.positions(r["id"]).measured.any()}
    assert set(tracks) == with_3d and ident(sc, "p0c3") not in tracks
    rows = {r["identity_id"]: r for r in json.loads((out / "identities" / "identities.json").read_text())["identities"]}
    assert set(rows) == {r["id"] for r in st.identities()}
    lone = rows[ident(sc, "p0c3")]
    assert lone["track_id"] is None and {m["camera"] for m in lone["members"]} == {"cam3"}
    assert all(rows[i]["track_id"] == i for i in with_3d)
    assert s["identities"]["identities"] == len(rows) and s["identities"]["with_3d_track"] == len(with_3d)
    # the 2D file of camera 3 names the lone identity's tracklets: they are the identity's members
    cam3 = json.loads((out / "two_d_tracklets" / "cameras" / "cam3.json").read_text())
    assert {m["tracklet_id"] for m in lone["members"]} <= {d["tracklet_id"] for f in cam3["frames"]
                                                           for d in f["detections"]}
    assert {t["class"] for t in tracks.values()} == {config.DEFAULT_CLS}
    p1 = tracks[ident(sc, "p1c0")]
    assert sorted(m["camera"] for m in p1["members"]) == ["cam0", "cam1", "cam2"]
    assert len(p1["positions"]) == T
    truth = sc.truth[1][:, [11, 12]].mean(axis=1)
    got = {p["aligned_index"]: p["xyz"] for p in p1["positions"]}
    shift = s["shift"]
    err = [np.linalg.norm(np.array(got[t + shift]) - truth[t]) for t in range(T)]
    assert max(err) < 2.0  # inches
    # the not_object detection is not published; the bad_pose one is, with its identity
    cam0 = json.loads((out / "two_d_tracklets" / "cameras" / "cam0.json").read_text())
    ids = [d["source_id"] for f in cam0["frames"] for d in f["detections"]]
    assert st.key_of_det(gone) not in ids and len(ids) == int((st.det["cam"] == 0).sum()) - 1
    cam1 = json.loads((out / "two_d_tracklets" / "cameras" / "cam1.json").read_text())
    assert st.key_of_det(bad) in {d["source_id"] for f in cam1["frames"] for d in f["detections"]}
    assert s["alignment"]["published_payload"]["max_abs_diff"] == 0
    assert s["alignment"]["positions"]["max_abs_diff"] == 0
    # a draft equals itself
    cmp = publish.compare(out, out)
    assert cmp["tracks"]["paired"] == len(tracks) and cmp["positions"]["within_tolerance"] == cmp["positions"]["compared"]
    assert publish.drafts(st) == []  # drafts listed are those under the workspace only


def test_classes_follow_the_identity():
    payload = {"frames": [{"frame": 0, "detections": [{"tracklet_id": 0, "class": "person", "source_id": "c/0/0"},
                                                      {"tracklet_id": 1, "class": "person", "source_id": "c/0/1"}]}]}
    dense = np.array([0, 1])
    publish._set_classes(payload, dense, np.array([5, -1]), {5: "bicycle"}, None)
    assert [d["class"] for d in payload["frames"][0]["detections"]] == ["bicycle", config.DEFAULT_CLS]


def test_positions_are_inches(sc):
    t = publish._positions(sc.state, sc.geometry)
    p = sc.geometry.positions(ident(sc, "p1c0"))
    sel = t["identity"] == ident(sc, "p1c0")
    assert np.allclose(t["root"][sel], p.root[p.measured] / INCH)


def test_publish_routes(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from de2.web.app import create_app
    from de2.web.auth import Book
    from synthetic import make_workspace
    data = tmp_path / "data"
    data.mkdir()
    with Book(data) as book:
        book.add_user("boss", "correct horse battery", "admin")
        book.add_user("ana", "correct horse battery", "labeler")
        book.assign("syn", "ana", by="boss")
    make_workspace(data, name="syn")
    monkeypatch.setattr(done, "_candidates", lambda st, identity: [])
    head = {"X-Requested-With": "de2"}

    def client(who):
        c = TestClient(create_app(data), follow_redirects=False)
        assert c.post("/api/login", json={"name": who, "password": "correct horse battery"}, headers=head).status_code == 200
        return c
    boss, ana = client("boss"), client("ana")
    r = boss.get("/api/r/syn/publish").json()
    assert {"blocked_by", "drafts", "building", "publishing"} <= set(r) and r["drafts"] == []
    assert all(set(b) == {"code", "values"} for b in r["blocked_by"])
    r = boss.post("/api/r/syn/publish/confirm", json={"tag": "de2_syn_v1", "typed": "de2_syn_v1"}, headers=head)
    assert r.status_code == 409 and r.json()["code"] == "publish.real_store"  # the tests never open the real store
    r = boss.get("/api/r/syn/publish/identities").json()
    assert r["total"] + r["tail"]["identities"] > 0 and len(r["rows"]) == min(r["total"], r["limit"])
    for path in ("/api/r/syn/publish", "/api/r/syn/publish/identities", "/api/r/syn/publish/identities/tail",
                 "/api/r/syn/publish/preconditions?tag=de2_syn_v1", "/api/r/syn/publish/compare?tag=de2_syn_v1"):
        assert ana.get(path).status_code == 403, path
    for path in ("/api/r/syn/publish/draft", "/api/r/syn/publish/confirm", "/api/r/syn/publish/interest"):
        assert ana.post(path, json={}, headers=head).status_code == 403, path


def test_one_track_per_identity_when_3d_is_not_required(sc, tmp_path, monkeypatch):
    fake_old_workspace(tmp_path, sc, monkeypatch)
    monkeypatch.setattr(config, "PUBLISH_REQUIRE_3D", False)
    s = publish.build_draft(sc.state, out=tmp_path / "all", check=False, geometry=sc.geometry)
    tracks = json.loads((tmp_path / "all" / "three_d_tracks" / "tracks.json").read_text())["tracks"]
    assert {t["track_id"] for t in tracks} == {r["id"] for r in sc.state.identities()}
    assert s["identities"]["with_3d_track"] == len(tracks)


def test_the_draft_job_reports_progress_and_can_be_cancelled(tmp_path):
    import subprocess
    import sys
    st, _ = make_tiny(tmp_path, [(0, 0, 10)])
    assert publish.job_status(st.ws)["running"] is False
    key = str(st.ws.root.resolve())
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    publish._JOBS[key] = proc
    publish._write_progress(publish._job_dir(st.ws) / "job.progress.json", {"stage": "validate", "seconds": 3.0})
    try:
        assert publish.job_status(st.ws) | {"updated": None} == {"running": True, "stage": "validate", "seconds": 3.0,
                                                                 "updated": None}
        with pytest.raises(publish.Refused):
            publish.start_job(st.ws)
        assert publish.cancel_job(st.ws) is True
        assert proc.poll() is not None
        assert publish.job_status(st.ws)["stage"] == "cancelled"
    finally:
        publish._JOBS.pop(key, None)
        if proc.poll() is None:
            proc.kill()


def _dm_python():
    from pathlib import Path
    try:
        p = publish._interpreter()
    except Exception:
        return None
    return p if Path(p).is_file() else None


@pytest.mark.skipif(_dm_python() is None, reason="data_management's interpreter is not on this machine")
def test_the_check_validates_in_a_scratch_store_and_finds_errors(sc, tmp_path, monkeypatch):
    """data_management's own validator, per camera side by side, then the 3D tracks against all of them."""
    import shutil
    fake_old_workspace(tmp_path, sc, monkeypatch)
    publish.build_draft(sc.state, out=tmp_path / "d", check=False, geometry=sc.geometry)
    good = publish.check_draft(tmp_path / "d")
    assert good["ok"], good["errors"]
    assert set(good["seconds"]) >= {"setup", "two_d:cam0", "three_d", "total"}
    bad = tmp_path / "bad"
    shutil.copytree(tmp_path / "d", bad)
    cam = json.loads((bad / "two_d_tracklets" / "cameras" / "cam1.json").read_text())
    cam["frames"][0]["detections"][0]["keypoints"] = cam["frames"][0]["detections"][0]["keypoints"][:5]
    (bad / "two_d_tracklets" / "cameras" / "cam1.json").write_text(json.dumps(cam))
    r = publish.check_draft(bad)
    assert not r["ok"] and r["errors"][0].startswith("two_d:cam1")

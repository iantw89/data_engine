"""de2.recover on the synthetic 3D scene of test_geometry3d: plan (CPU), acceptance of synthetic reads (CPU), new
detections in the de2-owned store, the machine statement and its undo, crash repair, the queue lines, and the
worker's chunking with a fake pose worker (no GPU, no TensorRT/onnxruntime)."""
from __future__ import annotations

import json
import sys
import textwrap

import numpy as np
import pytest

from de2 import config, recover
from de2.state import State
from test_geometry3d import W, H, build_scene, ident

T = 60


def _kw(sc):
    return {"geometry": sc.geometry, "sizes": [(float(W), float(H))] * 4,
            "native": np.repeat((np.arange(T) * 3)[:, None], 4, axis=1)}


@pytest.fixture
def sc(tmp_path):
    s = build_scene(tmp_path)
    yield s
    s.geometry.close()


def _reads(sc, jobs: dict, shift_in=None):
    """What a perfect pose model would read: the true pose of the job's person projected, confident joints."""
    J = len(jobs["camera"])
    kp = np.full((J, 17, 3), np.nan, np.float32)
    box = np.full((J, 4), np.nan, np.float32)
    person = {ident(sc, "p0c0"): 0, ident(sc, "p1c0"): 1, ident(sc, "p2c0"): 2}
    for j in range(J):
        p = person[int(jobs["identity"][j])]
        pose = sc.truth[p][int(jobs["t"][j])].copy()
        if shift_in is not None:
            pose[:, :2] += shift_in
        pix = sc.cams[int(jobs["camera"][j])].project(pose)
        kp[j, :, :2], kp[j, :, 2] = pix, 0.9
        lo, hi = np.nanmin(pix, axis=0), np.nanmax(pix, axis=0)
        box[j] = np.r_[lo, hi]
    return kp, box


def _plan(sc, tmp_path, scope=None):
    jobs = recover.plan_recover(sc.state, scope, **_kw(sc))
    path = recover.save_jobs(sc.state, jobs, tmp_path / "jobs.npz")
    return jobs, recover.load_jobs(path)


def test_plan_finds_the_camera_that_should_see(sc, tmp_path):
    p1 = ident(sc, "p1c0")
    jobs, arrays = _plan(sc, tmp_path, p1)
    assert jobs.counts["missing_view"] == T and jobs.counts["unmeasured"] == 0
    assert {j["camera"] for j in jobs} == {3} and {j["identity"] for j in jobs} == {p1}
    assert sorted(j["t"] for j in jobs) == list(range(T))
    j = jobs[10]
    pix = sc.cams[3].project(sc.truth[1][j["t"]])
    assert (pix[:, 0] >= j["box"][0]).all() and (pix[:, 0] <= j["box"][2]).all()
    assert arrays["box"].shape == (T, 4) and arrays["meta"]["counts"]["jobs"] == T


def test_plan_skips_a_lone_detection_already_there(sc, tmp_path):
    # p0 is seen by camera 3 as its own tracklet p0c3: an attach question, not a crop to read
    jobs, _ = _plan(sc, tmp_path, ident(sc, "p0c0"))
    assert jobs.counts["already_a_detection"] >= 25
    assert len([j for j in jobs if j["camera"] == 3]) + jobs.counts["already_a_detection"] == 30


def test_plan_unmeasured_instant_uses_a_hint(sc, tmp_path):
    st = sc.state
    p1 = ident(sc, "p1c0")
    st.reject(dets=[sc.dets["p1c1"][20], sc.dets["p1c2"][20]], reason="not_object", author="t")
    jobs, _ = _plan(sc, tmp_path, p1)
    at20 = [j for j in jobs if j["t"] == 20]
    assert {j["camera"] for j in at20} == {1, 2, 3} and {j["why"] for j in at20} == {"unmeasured"}
    assert all(j["hint_kind"] == 0 and j["hint_frames"] == 1 for j in at20)


def test_accept_and_apply_make_first_class_detections(sc, tmp_path):
    st = sc.state
    p1 = ident(sc, "p1c0")
    n0 = st.n_det
    _, jobs = _plan(sc, tmp_path, p1)
    kp, box = _reads(sc, jobs)
    res = recover.accept_reads(st, jobs, kp, box, geometry=sc.geometry)
    assert res["reasons"] == {"accepted": T}
    assert set(res["tier"].tolist()) == {"A"} and (res["camera"] == 3).all()
    out = recover.apply_recovered(st, res, author="machine")
    assert out["status"] == "applied" and len(out["dets"]) == T
    assert st.n_det == n0 + T and out["dets"][0] == n0
    new = np.array(out["dets"])
    assert (st.det["idx"][new] >= config.RECOVER_IDX_BASE).all()
    assert {st.identity_of(int(st.tracklet_of[d])) for d in new} == {p1}
    ev = st.evidence(out["evidence"])
    assert ev["source"] == "machine:recover" and ev["kind"] == "same"
    # one tracklet for the run of consecutive instants
    assert len(out["tracklets"]) == 1 and st.tracklet_summary(out["tracklets"][0])["origin"].startswith("recover:")
    # the two-store read path: by key
    store = recover.RecoveredStore(st.ws)
    d = int(new[5])
    b, k = store.detection(int(st.det["cam"][d]), int(st.det["frame"][d]), int(st.det["idx"][d]))
    assert np.allclose(k[:, :2], kp[res["job"][5], :, :2])
    assert store.shared_count() == n0 and store.info()["detections"] == T
    # the geometry now has 4 views of p1
    p = sc.geometry.positions(p1)
    assert (p.dets[:, 3] >= n0).all() and (p.n_views == 4).all()
    st.verify()
    # the same results again: nothing new
    assert recover.apply_recovered(st, res, author="machine")["status"] == "already_applied"
    # undo = retract the machine statement: the detections stay, alone
    st.retract(out["evidence"], author="someone")
    assert st.identity_of(out["tracklets"][0]) != p1
    st.verify()
    # a fresh open reads the extended table
    ws = st.ws
    st.close()
    st2 = State.open(ws)
    assert st2.n_det == n0 + T and st2.key_of_det(d).endswith(f"/{config.RECOVER_IDX_BASE}")
    st2.verify()


def test_acceptance_refuses_a_displaced_pose(sc, tmp_path):
    _, jobs = _plan(sc, tmp_path, ident(sc, "p1c0"))
    kp, box = _reads(sc, jobs, shift_in=np.array([60.0, 0.0]))  # 1.5 m away from where p1 is
    res = recover.accept_reads(sc.state, jobs, kp, box, geometry=sc.geometry)
    # the identity's own three views still triangulate; the shifted camera-3 read never becomes a detection
    assert len(res["t"]) == 0


def test_apply_skips_what_no_longer_fits(sc, tmp_path):
    st = sc.state
    p1 = ident(sc, "p1c0")
    _, jobs = _plan(sc, tmp_path, p1)
    res = recover.accept_reads(st, jobs, *_reads(sc, jobs), geometry=sc.geometry)
    res = {k: (v[:3] if isinstance(v, np.ndarray) else v) for k, v in res.items()}
    res["identity"] = np.array([p1, p1, 999999])
    out = recover.apply_recovered(st, res, author="machine")
    assert len(out["dets"]) == 2 and out["skipped"]["identity_gone"] == 1
    st.verify()


def test_repair_rolls_back_an_interrupted_apply(sc):
    st = sc.state
    ws = st.ws
    n0 = st.n_det
    st.close()
    # an apply interrupted before the State's commit: its batch file and pending note, and half-staged arrays
    (ws.root / recover.STORE_DIR).mkdir(exist_ok=True)
    (ws.root / recover.STORE_DIR / "batch_x.npz").write_bytes(b"x")
    (ws.root / recover.STORE_DIR / "pending.json").write_text(json.dumps(
        {"batch": "x", "n0": n0, "record": {"batch": "x", "file": "batch_x.npz"}}))
    with open(ws.tracklet_of_npy.with_name("tracklet_of.npy.next"), "wb") as f:
        np.save(f, np.zeros(n0 + 3, np.int32))
    assert recover.repair(ws) == "rolled_back"
    assert not (ws.root / recover.STORE_DIR / "batch_x.npz").exists()
    st2 = State.open(ws)  # the State drops what it never committed
    assert st2.n_det == n0 and not ws.tracklet_of_npy.with_name("tracklet_of.npy.next").exists()
    st2.verify()


def test_gpuq_command_is_preemptible_and_resumable(sc, tmp_path):
    _, _ = _plan(sc, tmp_path, ident(sc, "p1c0"))
    q = recover.gpuq_command("syn", tmp_path / "jobs.npz")
    assert "gpuq.py\" submit" in q["submit"] and "--preemptible --resumable" in q["submit"]
    assert "--executors ian-4090" in q["submit"] and f"--mem {config.RECOVER_GPU_MEM_GB}" in q["submit"]
    assert "run <JOB_ID> --wait --detach" in q["run"] and "recover-run syn" in q["run"]
    assert "de2-gpu.cmd\" recover-run syn" in q["run"] and "python.exe" not in q["run"]  # the GPU container
    assert q["crops"] == T


def test_run_jobs_refuses_outside_the_queue(sc, tmp_path, monkeypatch):
    _plan(sc, tmp_path, ident(sc, "p1c0"))
    monkeypatch.delenv("GPUQ_JOB_ID", raising=False)
    with pytest.raises(RuntimeError, match="recover.not_in_queue"):
        recover.run_jobs(tmp_path / "jobs.npz", tmp_path / "out")


FAKE_WORKER = textwrap.dedent("""
    import json, sys
    import numpy as np
    print("READY model loaded in 0.0 s; decoding cpu", flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        with np.load(req["requests"]) as z:
            n = len(z["camera"])
            box = z["box"]
        kp = np.zeros((n, 17, 3), np.float32)
        kp[:, :, 0] = box[:, :1]
        np.savez(req["out"], keypoints=kp, keypoints_first=kp, box=box)
        print("RESULT ok 0.01", flush=True)
""")


def test_run_jobs_chunks_resume_with_done_markers(sc, tmp_path, monkeypatch):
    """The worker loop on the CPU with a fake pose worker: every chunk ends with a done-marker; a rerun reads only
    the chunks without one."""
    from data_engine import pose_model
    _, jobs = _plan(sc, tmp_path, ident(sc, "p1c0"))
    meta = jobs["meta"]
    meta["pose_model"] = {"path": str(tmp_path / "model.onnx"), "sha256": "abc"}
    arrays = {k: v for k, v in np.load(tmp_path / "jobs.npz").items()}
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez(tmp_path / "jobs.npz", **arrays)
    fake = tmp_path / "fake_worker.py"
    fake.write_text(FAKE_WORKER)
    monkeypatch.setattr(recover, "worker_command", lambda jobs, interpreter=None: [sys.executable, str(fake)])
    monkeypatch.setattr(pose_model, "identity", lambda path: ("abc", 1))
    monkeypatch.setattr(config, "RECOVER_CHUNK", 25)
    monkeypatch.setenv("GPUQ_JOB_ID", "test-job")
    out = tmp_path / "reads"
    first = recover.run_jobs(tmp_path / "jobs.npz", out, log=lambda *_: None)
    assert first["chunks"] == 3 and first["read"] == 3
    (out / "chunk_00001.done").unlink()
    again = recover.run_jobs(tmp_path / "jobs.npz", out, log=lambda *_: None)
    assert again["to_read"] == 1 and again["read"] == 1
    kp, box, missing = recover.collect_reads(recover.load_jobs(tmp_path / "jobs.npz"), out)
    assert missing == 0 and np.allclose(box, jobs["box"])

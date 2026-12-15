"""de2.embed (dense appearance vectors) and how de2.appearance / propose.links use them. CPU only: a small encoded
clip, a synthetic workspace and a fake model (a deterministic function of the crop); the real models only in the
last test, on a handful of real golden crops, when the recording and the weights are on this machine."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from de2 import config, embed
from de2.state import BAD_POSE, State
from de2.workspace import Workspace

av = pytest.importorskip("av")
torch = pytest.importorskip("torch")

W, H, FRAMES = 160, 120, 30


# --------------------------------------------------------------------------- a synthetic workspace with video
def encode_clip(path: Path, frames: int = FRAMES, seed: int = 3) -> np.ndarray:
    try:
        container = av.open(str(path), "w")
        stream = container.add_stream("libx264", rate=10)
    except Exception as exc:  # noqa: BLE001 - no encoder in this build
        pytest.skip(f"no H.264 encoder: {exc}")
    stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
    stream.options = {"g": "10", "bf": "0", "preset": "ultrafast"}
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (H, W, 3), np.uint8)
    for index in range(frames):
        image = np.roll(base, 3 * index, axis=1).copy()
        image[:8, :8] = index * 3
        for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    with av.open(str(path)) as c:
        video = c.streams.video[0]
        pts = sorted(p.pts for p in c.demux(video) if p.pts is not None)
        return (np.array(pts) - pts[0]) * float(video.time_base)


def make_ws(tmp_path: Path, n_cams: int = 2):
    """Two cameras, 30 frames; per frame three detections: 0 and 1 clear in tracklets 0/1 (camera-wise), 1 overlaps 0
    (its crop blanks 0's body), 2 unclear in no tracklet. Some flagged / unclear rows are left out of the plan."""
    from data_engine.dataset import Camera, Dataset, Part
    from data_engine.video import index_cache_path

    old = tmp_path / "old"
    (old / "frame_index").mkdir(parents=True)
    dataset = Dataset("unit_20250101000000_20250101010000", "unit", "20250101000000", "20250101010000")
    store = old / "detections" / "raw"
    rng = np.random.default_rng(0)
    det = {k: [] for k in ("cam", "frame", "idx", "t", "clear", "kept")}
    tracklet_of = []
    for c in range(n_cams):
        name = f"cam{c}"
        clip = old / f"{name}.mp4"
        times = encode_clip(clip, seed=3 + c)
        np.save(index_cache_path(str(clip), old / "frame_index"), times)
        dataset.cameras[name] = Camera(camera_id=name, calibration_id=None, width=W, height=H, fps=10.0,
                                       parts=[Part(str(clip), 0, FRAMES)])
        boxes, kps = [], []
        for f in range(FRAMES):
            for i, (x0, y0) in enumerate(((10 + f, 10), (40 + f, 14), (100, 60))):
                bh = 90 if i < 2 else 30
                box = [x0, y0, x0 + 40, y0 + bh, 0.9]
                kp = np.zeros((17, 3), np.float32)
                kp[:, 0] = x0 + 20 + rng.normal(0, 6, 17)
                kp[:, 1] = y0 + np.linspace(5, bh - 5, 17)
                kp[:, 2] = 0.9
                boxes.append(box)
                kps.append(kp)
                det["cam"].append(c)
                det["frame"].append(f)
                det["idx"].append(i)
                det["t"].append(f)
                det["clear"].append(i < 2)
                det["kept"].append(True)
                tracklet_of.append(2 * c + i if i < 2 else -1)
        (store / name).mkdir(parents=True)
        np.savez(store / name / "000000.npz", frames=np.arange(FRAMES), counts=np.full(FRAMES, 3),
                 boxes=np.array(boxes, np.float32), keypoints=np.array(kps, np.float32))
    dataset.save(old / "dataset.json")
    det = {k: np.array(v) for k, v in det.items()}
    det["cameras"] = [f"cam{c}" for c in range(n_cams)]
    src = {"old_workspace": str(old), "dataset_json": {"path": str(old / "dataset.json")},
           "detection_store": {"path": str(store)}}
    st = State.create(Workspace("unit", tmp_path / "unit"), det, np.array(tracklet_of), None, (), source=src)
    return st.ws, st


class Fake:
    """A deterministic 'model': per channel means over image rows (identifies the crop), padded to 2048."""

    def __init__(self, fail_after: int | None = None, salt: float = 0.0):
        self.calls, self.crops, self.fail_after, self.salt = 0, 0, fail_after, salt

    def __call__(self, x):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise KeyboardInterrupt("simulated kill")
        self.crops += len(x)
        z = x.float().mean(dim=3).flatten(1)  # (B, 3 * 384)
        out = torch.zeros((len(x), embed.DIM))
        out[:, :z.shape[1]] = z + self.salt
        out[:, -1] = 1.0
        return out


def nets(**kw):
    return {"recording": Fake(**kw), "generic": Fake(salt=1.0, **kw)}


def quiet(_m):
    pass


# --------------------------------------------------------------------------- plan
def test_plan_takes_clear_unflagged_tracklet_rows_in_camera_frame_order_and_cuts_at_frames(tmp_path):
    ws, st = make_ws(tmp_path)
    st.reject(dets=[int(st.det_of_key("cam0/5/0"))], reason="bad_pose", author="t")
    p = embed.plan(ws, chunk_crops=7)
    det = p["det"]
    assert len(det) == 2 * 2 * FRAMES - 1  # two clear rows per frame and camera, one flagged
    assert int(st.det_of_key("cam0/5/0")) not in det.tolist()
    assert (st.det["clear"][det]).all() and (st.tracklet_of[det] >= 0).all()
    order = np.lexsort((det, p["frame"], p["cam"]))
    assert np.array_equal(order, np.arange(len(det)))
    for r in p["chunk_start"][1:-1].tolist():  # never inside a frame, never across cameras
        assert (p["cam"][r], p["frame"][r]) != (p["cam"][r - 1], p["frame"][r - 1])
    for (r0, r1) in embed.chunk_ranges(p):
        assert len(np.unique(p["cam"][r0:r1])) == 1 and r1 - r0 <= 8
    d = embed.describe(ws, p)
    assert d["rows"] == len(det) and d["per_camera"]["cam1"]["frames"] == FRAMES
    assert d["chunks"] == len(p["chunk_start"]) - 1


# --------------------------------------------------------------------------- the pass (CPU, fake model)
def expected_generic(ws, st, d: int) -> np.ndarray:
    """The fake generic model's unit vector for det d, computed the slow way (one frame, generic_crop)."""
    from data_engine.video import ExactDecoder, frame_times, index_cache_path

    name = st.cameras[int(st.det["cam"][d])]
    clip = str(Path(ws.source()["old_workspace"]) / f"{name}.mp4")
    times = np.load(index_cache_path(clip, Path(ws.source()["old_workspace"]) / "frame_index"))
    dec = ExactDecoder(clip, times)
    image = dec.read(int(st.det["frame"][d]))
    dec.close()
    from de2.detstore import DetStore
    box = DetStore.of(ws).boxes([d])[0]
    crop = embed.generic_crop(image, box)
    x = torch.from_numpy(crop.astype(np.float32)[..., ::-1].copy()).permute(2, 0, 1)[None]
    z = Fake(salt=1.0)(x)
    return torch.nn.functional.normalize(z, dim=1)[0].numpy().astype(np.float16)


def test_the_pass_embeds_every_planned_row_aligned_by_det_and_loads_lazily(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "EMBED_CHUNK_CROPS", 16)
    ws, st = make_ws(tmp_path)
    s = embed.run(ws, out=tmp_path / "dense", device="cpu", nets=nets(), batch=8, processes=2, log=quiet)
    assert s["crops"] == s["rows"] == 4 * FRAMES
    m = embed.read_manifest(tmp_path / "dense")
    assert m["complete"] == {"recording": True, "generic": True}
    assert m["counts"]["generic"]["vectors"] == 4 * FRAMES
    assert m["reduced"]["generic"]["dim"] == config.EMBED_RANK_DIM
    assert not (tmp_path / "dense" / "_context").exists()  # inputs of the cutting processes go at the end
    assert not list((tmp_path / "dense").rglob("*.tmp*"))
    full = embed.load_dense(ws, out=tmp_path / "dense", reduced=False)
    det, vec = full["generic"]
    assert len(det) == 4 * FRAMES and vec.shape == (4 * FRAMES, embed.DIM)
    assert np.allclose(np.linalg.norm(np.asarray(vec, np.float32), axis=1), 1, atol=2e-3)
    for d in (int(st.det_of_key("cam0/0/0")), int(st.det_of_key("cam1/17/1"))):  # alignment by det id
        row = int(np.flatnonzero(det == d)[0])
        assert np.abs(vec[row].astype(np.float32) - expected_generic(ws, st, d).astype(np.float32)).max() < 2e-3
    # the recording model saw the blanked crop: det 1 overlaps det 0 (its other person), so its input differs
    rec = embed.load_dense(ws, out=tmp_path / "dense", reduced=False)["recording"]
    assert np.array_equal(rec[0], det)
    # ranking copy: 256-d, dot products close to the full ones
    red = embed.load_dense(ws, out=tmp_path / "dense")["generic"][1]
    assert red.shape == (4 * FRAMES, config.EMBED_RANK_DIM)
    a, b = np.asarray(vec, np.float32), np.asarray(red, np.float32)
    assert np.abs(a[:20] @ a[:20].T - b[:20] @ b[:20].T).max() < 1e-2
    # a det whose observation changed since (another generation) loses its vector
    cols = embed.read_table(ws)[0]
    cols["gen"] = cols["gen"].copy()
    cols["gen"][det[0]] = 1
    assert len(embed.load_dense(ws, cols=cols, out=tmp_path / "dense")["generic"][0]) == 4 * FRAMES - 1
    # rerun: nothing left to do
    again = embed.run(ws, out=tmp_path / "dense", device="cpu", nets=nets(), batch=8, processes=2, log=quiet)
    assert again["chunks_todo"] == 0 and again["crops"] == 0


def test_a_pass_the_detections_changed_under_is_void_and_set_aside(tmp_path, monkeypatch):
    """Re-detection gives matched detections new observations: their vectors no longer apply, the pass's share of
    current vectors drops, and a set-aside pass is planned afresh on the detections as they are (felix 12-22)."""
    monkeypatch.setattr(config, "EMBED_CHUNK_CROPS", 16)
    ws, st = make_ws(tmp_path)
    out = tmp_path / "dense"
    assert embed.current_share(ws, out) is None  # no pass yet
    embed.run(ws, out=out, device="cpu", nets=nets(), batch=8, processes=2, log=quiet)
    assert embed.current_share(ws, out) == 1.0
    real = embed.read_table

    def redetected(ws_):
        cols, tl, fl = real(ws_)
        return {**cols, "gen": np.ones_like(cols["gen"])}, tl, fl
    monkeypatch.setattr(embed, "read_table", redetected)
    assert embed.current_share(ws, out) == 0.0
    gone = embed.set_aside(ws, out, log=quiet)
    assert gone is not None and gone.is_dir() and not out.exists()
    monkeypatch.setattr(embed, "read_table", real)  # (the fake generation has no store to cut from)
    again = embed.run(ws, out=out, device="cpu", nets=nets(), batch=8, processes=2, log=quiet)
    assert again["crops"] == 4 * FRAMES and embed.current_share(ws, out) == 1.0


def test_the_appearance_status_says_what_is_there_and_a_requested_rerun_replaces_a_void_pass(tmp_path, monkeypatch):
    """embed.status judges the recording's pass whatever made it (missing / prelabel only / current / stale); a
    request writes the queue lines of `de2 embed`; the job sets a void pass aside itself and the request goes when
    the new pass is complete (felix 12-22, 12-23 17:30: void for days after their re-detection, unnoticed)."""
    import json
    import os
    monkeypatch.setattr(config, "EMBED_CHUNK_CROPS", 16)
    ws, _ = make_ws(tmp_path)
    s = embed.status(ws)
    assert s["state"] == "missing" and not s["prelabel_only"] and s["requested"] is None
    (Path(ws.root) / "pipeline").mkdir(exist_ok=True)
    (Path(ws.root) / "pipeline" / "options.json").write_text(json.dumps({"no_reid": True}), encoding="utf-8")
    assert embed.status(ws)["prelabel_only"]  # made for prelabels on purpose: said so, not a warning
    assert embed.status(ws, compute=False)["prelabel_only"]  # from its cache
    embed.run(ws, device="cpu", nets=nets(), batch=8, processes=2, log=quiet)
    s = embed.status(ws)
    assert s["state"] == "current" and s["share"] == 1.0 and not s["prelabel_only"] and s["made"]
    real = embed.read_table

    def redetected(ws_):
        cols, tl, fl = real(ws_)
        return {**cols, "gen": np.ones_like(cols["gen"])}, tl, fl
    monkeypatch.setattr(embed, "read_table", redetected)
    det = Path(ws.det_npz)
    os.utime(det, ns=(det.stat().st_atime_ns, det.stat().st_mtime_ns + 10**9))  # the replace rewrites det.npz
    assert embed.status(ws, compute=False) is None  # the cache no longer applies
    s = embed.status(ws)
    assert s["state"] == "stale" and s["share"] == 0.0 and embed.plan_share(ws) == 0.0
    lines = embed.request(ws, "replace abc", "machine:redetect")
    assert f"de2-gpu.cmd\\\" embed {ws.dataset} --data-root" in lines["submit"] and "--preemptible --resumable" in lines["submit"]
    assert embed.status(ws)["requested"]["why"] == "replace abc"
    monkeypatch.setattr(embed, "read_table", real)  # (the fake generation has no store to cut from)
    calls = []
    monkeypatch.setattr(embed, "plan_share", lambda ws_, out=None: calls.append(1) or (0.0 if len(calls) == 1 else 1.0))
    embed.run(ws, device="cpu", nets=nets(), batch=8, processes=2, log=quiet)  # (same crops here: from the media store)
    assert list(Path(embed.default_out(ws)).parent.glob("dense.stale-*"))
    assert not embed.request_path(ws).exists()
    monkeypatch.undo()
    s = embed.status(ws)
    assert s["state"] == "current" and s["requested"] is None


def test_a_killed_run_continues_without_trusting_half_written_chunks_or_redoing_done_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "EMBED_CHUNK_CROPS", 10)
    monkeypatch.setattr(config, "EMBED_INFLIGHT_CHUNKS", 1)
    ws, _ = make_ws(tmp_path)
    out = tmp_path / "dense"
    with pytest.raises(KeyboardInterrupt):
        embed.run(ws, out=out, device="cpu", nets=nets(fail_after=5), batch=5, processes=2, log=quiet)  # 1 warm-up
    p = embed.load_plan(out)
    done0, _ = embed.done_mask(out, p, "generic")
    assert 0 < done0.sum() < len(done0)
    before = np.load(out / "generic.vec.npy").copy()
    # what a kill in the middle of writing could leave: garbage rows of an unfinished chunk, a temporary marker
    k = int(np.flatnonzero(~done0)[0])
    r0, r1 = embed.chunk_ranges(p)[k]
    v = np.load(out / "generic.vec.npy", mmap_mode="r+")
    v[r0:r1] = 7.0
    v.flush()
    del v
    np.save(out / "done" / f"generic.{k:05d}.tmp.npy", np.ones(r1 - r0, bool))
    assert "generic" not in embed.load_dense(ws, out=out)  # not complete: the sparse vectors stay in use
    assert embed.load_dense(ws, out=out, reduced=False, complete_only=False)["generic"][0].tolist() == \
        p["det"][np.flatnonzero(embed.done_mask(out, p, "generic")[1])].tolist()  # readers see done chunks only
    rest = nets()
    s = embed.run(ws, out=out, device="cpu", nets=rest, batch=5, processes=2, log=quiet)
    todo_rows = sum(r1 - r0 for kk, (r0, r1) in enumerate(embed.chunk_ranges(p)) if not done0[kk])
    assert s["crops"] == todo_rows == s["rows_todo"]  # only the chunks without a marker
    after = np.load(out / "generic.vec.npy")
    for kk, (a, b) in enumerate(embed.chunk_ranges(p)):
        if done0[kk]:
            assert np.array_equal(after[a:b], before[a:b])  # done chunks untouched
    assert (after[r0:r1] != 7.0).all(axis=1).all()
    clean = tmp_path / "clean"
    embed.run(ws, out=clean, device="cpu", nets=nets(), batch=5, processes=2, log=quiet)
    assert np.abs(np.load(clean / "generic.vec.npy").astype(np.float32) - after.astype(np.float32)).max() < 2e-3
    assert embed.read_manifest(out)["complete"]["generic"]


def test_the_manifest_is_replaced_atomically(tmp_path, monkeypatch):
    path = tmp_path / "manifest.json"
    embed._write_json(path, {"a": 1})

    def broken(src, dst):
        raise OSError("killed before the rename")

    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(OSError):
        embed._write_json(path, {"a": 2})
    assert json.loads(path.read_text()) == {"a": 1}  # the old one stays whole


def test_limit_is_a_trial_that_writes_only_its_report(tmp_path):
    ws, st = make_ws(tmp_path)
    out = tmp_path / "dense"
    s = embed.run(ws, out=out, limit=3, device="cpu", nets=nets(), batch=4, processes=2, log=quiet)
    assert s["trial"] and s["crops"] == 2 * 2 * 3 and s["frames"] == 2 * 3
    assert s["extrapolated_minutes"] >= 0
    assert s["batch_shapes"] == [[4, 3, 384, 128]]  # one shape: every batch padded (the warm-up included)
    assert set(s["gpu_seconds"]) == {"prepare", "recording", "generic", "to_cpu"}
    assert s["cudnn_benchmark"] is False and s["channels_last"] is False and s["gpu_cap_gb"] == config.EMBED_MAX_GPU_GB
    assert sorted(p.name for p in out.iterdir()) == ["trial.json"]
    assert json.loads((out / "trial.json").read_text())["limit_frames_per_camera"] == 3


def test_the_gpu_is_used_only_under_the_queue_and_gpu_decoding_says_why_not(tmp_path, monkeypatch):
    ws, _ = make_ws(tmp_path, n_cams=1)
    monkeypatch.delenv("GPUQ_JOB_ID", raising=False)
    with pytest.raises(RuntimeError, match="not_in_queue"):
        embed.run(ws, out=tmp_path / "d", device="cuda", log=quiet)
    with pytest.raises(RuntimeError, match="no_gpu_decoding"):
        embed.run(ws, out=tmp_path / "d", device="cpu", decode="gpu", log=quiet)


def test_context_gives_the_old_frame_context_its_people(tmp_path):
    """The arrays the cutting processes read: dense._camera_context over them names the detection's own box and
    keypoints and, as the other people, the kept detections of its frame that touch its box (a bad pose draws
    nothing)."""
    from data_engine.reid_finetune.dense import _camera_context

    ws, st = make_ws(tmp_path)
    st.reject(dets=[int(st.det_of_key("cam1/4/0"))], reason="bad_pose", author="t")
    p = embed.plan(ws)
    local = embed.prepare_context(ws, p, tmp_path / "ctx")
    ctx = _camera_context(tmp_path / "ctx", "cam1")
    from de2.detstore import DetStore
    d = int(st.det_of_key("cam1/4/1"))
    row = int(local[np.flatnonzero(p["det"] == d)[0]])
    me, others = ctx.people(0, row)
    box, kp = DetStore.of(ws).detection(d)
    assert np.allclose(me.box, box[:4]) and np.allclose(me.points, kp)
    assert others == []  # its only touching neighbour (idx 0) has a bad pose
    d0 = int(st.det_of_key("cam1/4/0"))
    me0, _ = ctx.people(0, int(local[np.flatnonzero(p["det"] == d0)[0]])) if d0 in p["det"] else (None, None)
    assert me0 is None  # flagged: not planned
    d5 = int(st.det_of_key("cam1/5/1"))
    _, others5 = ctx.people(0, int(local[np.flatnonzero(p["det"] == d5)[0]]))
    assert len(others5) == 1 and np.allclose(others5[0].box, DetStore.of(ws).boxes([int(st.det_of_key("cam1/5/0"))])[0, :4])


def test_generic_crop_is_the_old_prepare():
    from data_engine.appearance import prepare

    rng = np.random.default_rng(1)
    image = rng.integers(0, 255, (300, 400, 3), np.uint8)
    for box in ([10.3, 20.7, 60.2, 180.9], [-5, -3, 30, 50], [350.5, 100, 420, 340], [1, 1, 3, 4]):
        old, new = prepare(image, box), embed.generic_crop(image, box)
        if old is None:
            assert new is None
            continue
        assert np.array_equal(old, new.astype(np.float32)[..., ::-1].transpose(2, 0, 1))


def test_batch_inputs_are_the_old_per_crop_inputs():
    """The batch path's model inputs (uint8 on the device, blanking, channels-last) equal regions.model_input and
    appearance.prepare's float arrays crop by crop."""
    from data_engine.reid_finetune.regions import model_input

    rng = np.random.default_rng(2)
    b = embed._Batcher({"recording": None, "generic": None}, "cpu", 4, False, channels_last=True)
    rec = rng.integers(0, 255, (3, 384, 128, 3), np.uint8)
    mask = rng.integers(0, 255, (3, 384, 128), np.uint8)
    gen = rng.integers(0, 255, (3, 384, 128, 3), np.uint8)
    b.rec_v[:3], b.mask_v[:3], b.gen_v[:3] = rec, mask, gen
    x = b.inputs(3)
    assert x["recording"].shape == (4, 3, 384, 128)  # padded to the batch
    assert x["recording"].is_contiguous(memory_format=torch.channels_last)
    for i in range(3):
        assert np.allclose(x["recording"][i].numpy(), model_input(rec[i], mask[i]), atol=1e-4)
        assert np.array_equal(x["generic"][i].numpy(), gen[i].astype(np.float32)[..., ::-1].transpose(2, 0, 1))


# --------------------------------------------------------------------------- appearance + links with dense vectors
def write_dense(ws, st, dets, vectors: dict, out: Path | None = None) -> Path:
    """A finished dense output for these dets (as the pass writes it), without running it."""
    from de2.detstore import content_key

    out = Path(out or embed.default_out(ws))
    cols = embed.read_table(ws)[0]
    dets = np.asarray(dets, np.int64)
    dets = dets[np.lexsort((dets, cols["frame"][dets], cols["cam"][dets]))]
    p = {"det": dets, "key": content_key(cols, dets), "cam": cols["cam"][dets].astype(np.int64),
         "frame": cols["frame"][dets].astype(np.int64), "chunk_start": np.array([0, len(dets)]),
         "cameras": cols["cameras"], "n_det": len(cols["cam"]), "recovered_skipped": 0}
    embed.save_plan(out, p)
    (out / "done").mkdir(exist_ok=True)
    models = {}
    for m, fn in vectors.items():
        v = np.array([fn(int(d)) for d in dets], np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        full = np.zeros((len(dets), embed.DIM), np.float16)
        full[:, :v.shape[1]] = v
        np.save(out / f"{m}.vec.npy", full)
        np.save(out / "done" / f"{m}.00000.npy", np.ones(len(dets), bool))
        models[m] = {"name": m, "weights_sha256": "test"}
    embed._write_json(out / "manifest.json", {"models": models, "complete": {m: True for m in models}})
    return out


def test_appearance_prefers_dense_vectors_and_links_rank_with_them(tmp_path):
    from de2 import appearance, propose
    from test_geometry3d import build_scene, ident

    s = build_scene(tmp_path)
    st = s.state
    rng = np.random.default_rng(0)
    looks = {p: rng.normal(size=16) for p in range(3)}
    looks[2] = looks[0] + 0.05 * rng.normal(size=16)  # p2 looks like p0 (its continuation)
    person = lambda d: s.person_of_tracklet[int(st.tracklet_of[d])]  # noqa: E731
    dets = np.flatnonzero(st.tracklet_of >= 0)
    write_dense(st.ws, st, dets, {"recording": lambda d: looks[person(d)] + 0.01 * rng.normal(size=16),
                                  "generic": lambda d: looks[person(d)]})
    loaded = appearance.load(st)
    assert set(loaded) == {"recording", "generic"}
    det, vec = loaded["recording"]
    assert len(det) == len(dets) and isinstance(vec, embed.RowView)
    r = propose.links(st, ident(s, "p0c0"))
    assert r[0]["identity"] == ident(s, "p2c0") and r[0]["why"]["appearance"] > 0.9
    # the index follows an operation: after a human join the pooled vector is the mean of all members' vectors
    st.say_same([s.dets["p0c0"][0]], [s.dets["p0c3"][0]], author="t")
    propose.links(st, ident(s, "p0c0"))
    idx = propose._index(st, s.geometry)
    i = ident(s, "p0c0")
    rows = idx.app["generic"][i]
    expect = np.asarray(idx.vectors["generic"][1][rows], np.float32).sum(axis=0)
    assert np.allclose(idx._pooled_vec["generic"][i], expect / np.linalg.norm(expect), atol=1e-5)
    assert len(rows) == sum(len(s.dets[n]) for n in ("p0c0", "p0c1", "p0c2", "p0c3"))
    s.geometry.close()


def test_without_dense_vectors_the_sparse_cache_is_used(tmp_path):
    from de2 import appearance
    from test_geometry3d import build_scene

    s = build_scene(tmp_path)
    st = s.state
    write_dense(st.ws, st, np.flatnonzero(st.tracklet_of >= 0)[:10], {"generic": lambda d: np.ones(4)})
    d = Path(st.ws.cache) / "appearance"
    np.save(d / "recording.det.npy", np.array([0, 1, 2]))
    np.save(d / "recording.vec.npy", np.eye(3, 8, dtype=np.float16))
    (d / "sources.json").write_text("{}")
    out = appearance.load(st)
    assert len(out["generic"][0]) == 10  # dense
    assert out["recording"][0].tolist() == [0, 1, 2]  # sparse fallback for the model the pass did not embed
    s.geometry.close()


def test_fit_links_refits_on_human_pairs_between_base_groups(tmp_path):
    from de2 import propose
    from test_geometry3d import build_scene

    s = build_scene(tmp_path)
    st = s.state
    rng = np.random.default_rng(0)
    looks = {p: rng.normal(size=16) for p in range(3)}
    person = lambda d: s.person_of_tracklet[int(st.tracklet_of[d])]  # noqa: E731
    write_dense(st.ws, st, np.flatnonzero(st.tracklet_of >= 0), {"generic": lambda d: looks[person(d)]})
    st.say_same([s.dets["p0c0"][-1]], [s.dets["p2c0"][0]], author="t")
    st.say_different([s.dets["p0c3"][0]], [s.dets["p1c0"][0]], author="t")
    groups = propose.base_groups(st)
    assert len(groups) == 4  # the human join is taken back: p0, p0c3, p1, p2
    group_of = {tl: k for k, tls in groups.items() for tl in tls}
    pairs = propose.human_pairs(st, group_of)
    assert sorted(x[2] for x in pairs) == [0, 1]
    r = propose.fit_links([st], log=quiet)
    assert r["pairs"]["total"] == 2 and set(r["model"]["coef"]) == set(propose.FEATURES)
    s.geometry.close()


# --------------------------------------------------------------------------- the real models (CPU, a few crops)
GOLDEN = Path(r"C:\data_engine_data\golden_20250505071549_20250505080000@refix")


@pytest.mark.skipif(not (GOLDEN / "reid_finetune" / "model.pt").is_file(), reason="no golden recording here")
def test_batch_vectors_equal_the_old_per_crop_functions_on_real_golden_crops():
    """Real crops of golden (read-only), both real models on the CPU: the old per-crop path (``regions.crop_and_mask``
    + ``model_input``, ``appearance.prepare``; one crop per call, contiguous) against this pass's batch path
    (``_Batcher``: uint8 crops, blanking on the device, channels-last, one batch)."""
    from data_engine.appearance import build_model, prepare
    from data_engine.config import load_site
    from data_engine.dataset import Dataset
    from data_engine.reid_finetune.regions import Person, crop_and_mask, model_input
    from data_engine.store import load_camera
    from data_engine.video import ExactDecoder, frame_times

    site = load_site()
    repo, weights = Path(site.repo("fast_reid")), Path(site.model("reid_fastreid"))
    if not weights.is_file():
        pytest.skip("no fast-reid weights")
    dataset = Dataset.load(GOLDEN / "dataset.json")
    name = sorted(dataset.cameras)[0]
    cam = dataset.cameras[name]
    store = load_camera(GOLDEN / "detections" / "raw", name, cam.frame_count)
    with np.load(GOLDEN / "tracklets" / f"{name}.npz") as z:
        kept = z["kept"].astype(bool)
    crops = []  # (rec crop, mask, generic crop, old rec input, old generic input)
    for frame in (1200, 3000):
        path, local = cam.locate(frame)
        dec = ExactDecoder(path, frame_times(path, GOLDEN / "frame_index"))
        image = dec.read(local)
        dec.close()
        rows = np.arange(store.start[frame], store.start[frame + 1])
        rows = rows[kept[rows]]
        people = [Person(store.keypoints[r], store.boxes[r, :4]) for r in rows]
        for j in range(min(3, len(rows))):
            found = crop_and_mask(image, people[j], [x for k, x in enumerate(people) if k != j])
            gen = embed.generic_crop(image, store.boxes[rows[j], :4])
            if found is None or gen is None:
                continue
            crops.append((found[0], found[1], gen, model_input(*found), prepare(image, store.boxes[rows[j], :4])))
    assert len(crops) >= 3
    old_net = {"generic": build_model(repo, weights, "cpu")}
    rec = build_model(repo, weights, "cpu")
    rec.load_state_dict(torch.load(GOLDEN / "reid_finetune" / "model.pt", map_location="cpu", weights_only=True),
                        strict=False)
    old_net["recording"] = rec.eval()
    ws = type("W", (), {"source": lambda self: {"old_workspace": str(GOLDEN)}, "cache": Path("Z:/no-de2-model")})()
    new_net = {m: embed.load_model(ws, m, "cpu") for m in ("recording", "generic")}
    b = embed._Batcher(new_net, "cpu", 8, False)
    got = {}

    def sink(slots, vectors):
        got.update({m: v[:len(crops)] for m, v in vectors.items()})

    b.add((np.stack([c[0] for c in crops]), np.stack([c[1] for c in crops]), np.stack([c[2] for c in crops])),
          len(crops), np.arange(len(crops)), sink)
    b.flush(sink)
    with torch.inference_mode():
        for m, k in (("recording", 3), ("generic", 4)):
            old = np.stack([torch.nn.functional.normalize(old_net[m](torch.from_numpy(c[k][None])).float(), dim=1)[0]
                            .numpy().astype(np.float16) for c in crops]).astype(np.float32)
            new = got[m].astype(np.float32)
            print(f"{m}: {len(crops)} crops, largest difference {np.abs(old - new).max():.2e}, "
                  f"lowest cosine {np.sum(old * new, axis=1).min():.6f}")
            assert np.abs(old - new).max() < 2e-3, m
            assert (np.sum(old * new, axis=1) > 0.9999).all(), m


# --------------------------------------------------------------------------- damaged video, failures that must exit
def corrupt_packet(path, packet: int) -> None:
    """Overwrite one (non-key) packet's payload: PyAV then raises InvalidDataError from that frame to the next key
    frame, as felix_20251222153033's camera 6 did on 2026-11-28."""
    with av.open(str(path)) as c:
        pk = [(p.pos, p.size) for p in c.demux(c.streams.video[0]) if p.size]
    pos, size = pk[packet]
    raw = bytearray(Path(path).read_bytes())
    raw[pos + 4:pos + size] = bytes([0xFF]) * (size - 4)
    Path(path).write_bytes(bytes(raw))


def test_a_damaged_packet_costs_only_its_frame(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "EMBED_CHUNK_CROPS", 16)
    ws, st = make_ws(tmp_path)
    corrupt_packet(Path(ws.source()["old_workspace"]) / "cam0.mp4", 12)  # frame 12; key frames every 10
    out = tmp_path / "dense"
    s = embed.run(ws, out=out, device="cpu", nets=nets(), batch=8, processes=2, log=quiet)
    assert s["frames_opencv"] >= 1  # frames 13-19: PyAV gives up until the next key frame, OpenCV reads them
    m = embed.read_manifest(out)
    assert m["complete"]["generic"] and m["counts"]["generic"]["no_vector"] == {"undecodable frame": 2}
    det, _ = embed.load_dense(ws, out=out)["generic"]
    lost = {int(st.det_of_key("cam0/12/0")), int(st.det_of_key("cam0/12/1"))}
    assert not lost & set(det.tolist())  # no vector: appearance unknown, never a zero vector
    assert int(st.det_of_key("cam0/13/0")) in det.tolist() and len(det) == 4 * FRAMES - 2
    p = embed.load_plan(out)
    k = [i for i, (r0, r1) in enumerate(embed.chunk_ranges(p)) if any(x in p["det"][r0:r1] for x in lost)][0]
    why = np.load(out / "done" / f"generic.{k:05d}.why.npy")
    assert (why == embed.WHY_UNDECODABLE).sum() == 2


def test_read_frame_falls_back_from_pyav_to_opencv(tmp_path):
    from data_engine.video import ExactDecoder

    clip = tmp_path / "c.mp4"
    times = encode_clip(clip)
    corrupt_packet(clip, 12)
    dec = ExactDecoder(str(clip), times)
    image, dec, how = embed.read_frame(dec, 12, times)
    assert image is None and how == "undecodable"
    image, dec, how = embed.read_frame(dec, 14, times)
    assert image is not None and how == "opencv"
    image, dec, how = embed.read_frame(dec, 21, times)
    assert image is not None and how in ("ok", "reseek")
    dec.close()


def test_a_failure_exits_at_once_even_with_a_stuck_thread(tmp_path):
    """The CLI's guard: an error inside it ends the process with code 1 even when a thread would block the
    interpreter's shutdown (the 2026-11-28 hang: a queue feeder thread waiting on a pipe nobody read)."""
    import subprocess
    import sys
    import time

    script = tmp_path / "s.py"
    script.write_text(
        "import threading, time\n"
        "from de2.cli import _exit_on_failure\n"
        "threading.Thread(target=lambda: time.sleep(3600)).start()  # non-daemon: shutdown would wait for it\n"
        "with _exit_on_failure():\n"
        "    raise RuntimeError('embed.cutting_failed: test')\n", encoding="utf-8")
    t = time.time()
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120,
                       env={**os.environ, "PYTHONPATH": str(Path(embed.__file__).parents[1]), "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 1 and "embed.cutting_failed" in r.stderr and time.time() - t < 60

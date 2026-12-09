"""The media store (de2.media): what is computed from immutable media is stored once per data root and referenced by
every recording on that media - never copied, never recomputed, never overwritten (docs/REDESIGN.md 2.3). CPU only:
the tiny clips and fake models of test_embed / test_reid_train."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from de2 import config, embed, media, reid_train
from de2.pipeline import gpu, stages
from de2.pipeline.core import Pipeline
from de2.state import BAD_POSE, State
from de2.workspace import Workspace
from test_embed import FRAMES, Fake, make_ws, nets, quiet

torch = pytest.importorskip("torch")
BASE = {"base": "tiny", "base_weights_sha256": "0" * 64}


def second(ws, name: str):
    """Another recording in the same data root on the same detection store and videos (its own state)."""
    with np.load(ws.det_npz, allow_pickle=False) as z:
        det = {k: np.asarray(z[k]) for k in z.files if k != "cameras"}
        det["cameras"] = [str(c) for c in z["cameras"]]
    st = State.create(Workspace(name, Path(ws.root).parent / name), det, np.load(ws.tracklet_of_npy), None, (),
                      source=json.loads(ws.source_json.read_text(encoding="utf-8")))
    return st.ws, st


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree(root: Path, times: bool = True) -> dict:
    return {p.relative_to(root).as_posix(): (sha(p), p.stat().st_mtime_ns if times else 0)
            for p in sorted(root.rglob("*")) if p.is_file()}


def run_embed(ws, **kw):
    n = nets(**kw)
    return embed.run(ws, device="cpu", nets=n, batch=8, processes=2, log=quiet), n


# --------------------------------------------------------------------------- write once
def test_an_entry_is_written_once_and_never_replaced(tmp_path):
    final = tmp_path / "_media" / "kind" / "key"
    assert media.put_dir(final, lambda t: (t / "a.npy").write_bytes(b"first"))
    assert not media.put_dir(final, lambda t: (t / "a.npy").write_bytes(b"second"))  # the second writer loses
    assert (final / "a.npy").read_bytes() == b"first"
    assert not os.access(final / "a.npy", os.W_OK)  # read-only: a write in place fails loudly
    with pytest.raises(PermissionError):
        np.lib.format.open_memmap(final / "a.npy", mode="w+", dtype=np.float16, shape=(1, 1))
    f = tmp_path / "_media" / "kind" / "one.npz"
    assert media.put_file(f, lambda t: t.write_bytes(b"x")) and not media.put_file(f, lambda t: t.write_bytes(b"y"))
    assert f.read_bytes() == b"x"
    # a rename that fails for another reason than "already there" hands the files back before the temp copy goes
    saved = []
    real = os.rename
    try:
        os.rename = lambda a, b: (_ for _ in ()).throw(PermissionError("held by a scanner"))
        media.time.sleep = lambda s: None
        with pytest.raises(PermissionError):
            media.put_dir(tmp_path / "_media" / "kind" / "stuck", lambda t: (t / "only.npy").write_bytes(b"only copy"),
                          rescue=lambda t: saved.append((t / "only.npy").read_bytes()))
    finally:
        os.rename = real
        import time as _time
        media.time.sleep = _time.sleep
    assert saved == [b"only copy"]
    # a writer that dies leaves no entry and no temp file
    with pytest.raises(RuntimeError):
        media.put_dir(tmp_path / "_media" / "kind" / "dead", lambda t: (_ for _ in ()).throw(RuntimeError("killed")))
    assert sorted(p.name for p in (tmp_path / "_media" / "kind").iterdir()) == ["key", "one.npz"]


def test_keys_name_the_media_not_the_recording(tmp_path):
    a, _ = make_ws(tmp_path)
    b, stb = second(a, "unit@b")
    ka, kb = media.Keys(a), media.Keys(b)
    dets = np.arange(12)
    assert ka.base == kb.base and ka.context() == kb.context() and ka.videos() == kb.videos()
    assert np.array_equal(ka.gdk(dets), kb.gdk(dets)) and ka.rows(dets) == kb.rows(dets)
    assert (Path(a.cache) / "media" / "store_ids.json").is_file()
    # a bad-pose flag changes the other people a crop blanks: another context, the same detections
    flags = np.load(b.flags_npy)
    flags[0] |= BAD_POSE
    assert media.Keys(b, kb.cols, flags).context() != ka.context()
    # a detection replaced by another generation has another key
    cols = {**kb.cols, "gen": kb.cols["gen"].copy()}
    cols["gen"][3] = 1
    assert media.gdk(cols, [3])[0] != ka.gdk([3])[0]
    # a store with other bytes is another store
    shard = next(Path(json.loads(b.source_json.read_text())["detection_store"]["path"]).rglob("*.npz"))
    with np.load(shard) as z:
        data = {k: z[k] for k in z.files}
    data["boxes"] = data["boxes"] + 1
    np.savez(shard, **data)
    assert media.store_ids(b)[0] != ka.base


# --------------------------------------------------------------------------- vectors
def test_a_second_recording_on_the_same_media_references_the_vectors_and_embeds_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "EMBED_CHUNK_CROPS", 16)
    a, _ = make_ws(tmp_path)
    first, _n = run_embed(a)
    assert first["crops"] == first["rows"] == 4 * FRAMES
    out_a = embed.default_out(a)
    ma = embed.read_manifest(out_a)
    store = media.root(a)
    assert store == tmp_path / "_media"
    # stored once, in the store; the recording holds a reference and its own plan and markers, no vector file
    assert not list(out_a.glob("*.vec.npy")) and not list(out_a.glob("*.r*.npy"))
    assert set(ma["media"]) == {"recording", "generic"} and "reused_from" not in ma["media"]["generic"]
    entry = store / ma["media"]["generic"]["entry"]
    assert sorted(p.name for p in entry.iterdir()) == ["done.json", "key.npy", "ok.npy", "r256.basis.npy", "r256.npy",
                                                       "vec.npy", "why.npy"]
    assert not list(store.rglob("tmp-*"))
    before = tree(store)
    va = embed.load_dense(a, reduced=False)
    # the second recording: nothing embedded, the same files read
    b, _ = second(a, "unit@b")
    again, n = run_embed(b)
    assert again["rows_todo"] == 0 and again["crops"] == 0 and n["recording"].calls == 0 and n["generic"].calls == 0
    mb = embed.read_manifest(embed.default_out(b))
    assert mb["media"]["generic"]["entry"] == ma["media"]["generic"]["entry"]
    assert mb["media"]["generic"]["reused_from"]["made_by"] == "unit" and mb["complete"]["generic"]
    assert not list(embed.default_out(b).glob("*.npy"))
    vb = embed.load_dense(b, reduced=False)
    for m in ("recording", "generic"):
        assert np.array_equal(va[m][0], vb[m][0]) and np.array_equal(np.asarray(va[m][1]), np.asarray(vb[m][1]))
        assert vb[m][1].base.filename == va[m][1].base.filename  # one file, two readers
    assert embed.load_dense(b)["generic"][1].shape == (4 * FRAMES, config.EMBED_RANK_DIM)
    assert tree(store) == before  # nothing in the store was rewritten
    assert media.references(b)["vectors"] == media.references(a)["vectors"]


def test_a_recording_whose_plan_differs_makes_its_own_entry_and_leaves_the_other_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "EMBED_CHUNK_CROPS", 16)
    a, _ = make_ws(tmp_path)
    run_embed(a)
    before = tree(media.root(a))
    b, stb = second(a, "unit@b")
    flags = np.load(b.flags_npy)
    flags[int(stb.det_of_key("cam0/5/0"))] |= BAD_POSE  # a person's answer in b: one row less, another context
    np.save(b.flags_npy, flags)
    s, n = run_embed(b)
    assert s["crops"] == s["rows_todo"] == 4 * FRAMES - 1 and n["generic"].calls > 0
    ma, mb = embed.read_manifest(embed.default_out(a)), embed.read_manifest(embed.default_out(b))
    assert mb["media"]["generic"]["entry"] != ma["media"]["generic"]["entry"]
    after = tree(media.root(a))
    assert {k: after[k] for k in before} == before and len(after) > len(before)


def test_vectors_of_another_model_are_unreferenced_and_the_entry_is_never_touched(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "EMBED_CHUNK_CROPS", 16)
    a, _ = make_ws(tmp_path)
    run_embed(a)
    b, _ = second(a, "unit@b")
    run_embed(b)
    before = tree(media.root(a))
    out = embed.default_out(b)
    m = embed.read_manifest(out)
    m["models"]["recording"]["weights_sha256"] = "an older model"  # as if b's vectors were another model's
    embed._write_json(out / "manifest.json", m)
    seen = []
    s, n = run_embed(b, )
    # the reference is dropped (embed.invalidate), nothing in the store is deleted or written; the store holds this
    # plan's vectors of the model b has NOW, so they are referenced again and nothing is embedded
    assert s["rows_todo"] == 0 and n["recording"].calls == 0 and tree(media.root(a)) == before
    assert embed.read_manifest(out)["models"]["recording"]["weights_sha256"] == "test"
    assert embed.read_manifest(out)["media"]["recording"]["entry"] == m["media"]["recording"]["entry"]
    embed.invalidate(out, "generic")
    assert "generic" not in embed.read_manifest(out)["media"] and "generic" not in embed.load_dense(b)
    assert tree(media.root(a)) == before and "generic" in embed.load_dense(a)


def test_two_recordings_building_at_once_end_with_one_entry(tmp_path, monkeypatch):
    """Both embed the same media before either has published: the first to finish makes the entry, the other finds
    it there, drops its own files and references it. Nothing is overwritten."""
    monkeypatch.setattr(config, "EMBED_CHUNK_CROPS", 16)
    a, _ = make_ws(tmp_path)
    b, _ = second(a, "unit@b")
    publish = embed.publish_vectors
    monkeypatch.setattr(embed, "publish_vectors", lambda *x, **k: None)  # a is finished but has not published yet
    run_embed(a)
    out_a = embed.default_out(a)
    assert (out_a / "generic.vec.npy").is_file() and not (media.root(a) / "vectors").exists()
    monkeypatch.setattr(embed, "publish_vectors", publish)
    s, _n = run_embed(b)  # b sees no entry: embeds everything, publishes first
    assert s["crops"] == 4 * FRAMES and "reused_from" not in embed.read_manifest(embed.default_out(b))["media"]["generic"]
    before = tree(media.root(a))
    s, n = run_embed(a)   # a's finish: the entry is there
    assert s["rows_todo"] == 0 and tree(media.root(a)) == before and not list(media.root(a).rglob("tmp-*"))
    ma = embed.read_manifest(out_a)
    assert ma["media"]["generic"]["reused_from"]["made_by"] == "unit@b" and not list(out_a.glob("*.npy"))
    for m in ("recording", "generic"):
        assert np.array_equal(np.asarray(embed.load_dense(a)[m][1]), np.asarray(embed.load_dense(b)[m][1]))


def test_an_interrupted_pass_publishes_nothing_until_it_is_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "EMBED_CHUNK_CROPS", 10)
    monkeypatch.setattr(config, "EMBED_INFLIGHT_CHUNKS", 1)
    a, _ = make_ws(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        run_embed(a, fail_after=3)
    out = embed.default_out(a)
    assert not (media.root(a) / "vectors").exists()  # readers of the store never see a half-made entry
    assert (out / "generic.vec.npy").is_file() and embed.read_manifest(out)["media_key"]["generic"]
    # a second recording asking meanwhile finds nothing to reference
    b, _ = second(a, "unit@b")
    monkeypatch.setattr(embed, "model_identity", lambda ws, m: {"name": m, "weights_sha256": "test"})
    assert embed.reuse(b, log=quiet) == {"recording": None, "generic": None}
    s, _n = run_embed(a)
    assert 0 < s["rows_todo"] < 4 * FRAMES  # only the chunks without a marker
    assert embed.read_manifest(out)["media"]["generic"]["entry"] and not list(out.glob("*.vec.npy"))
    assert all(embed.reuse(b, log=quiet).values())
    # a pass whose inputs changed between its two runs is not published: its chunks saw different other people
    c, stc = second(a, "unit@c")
    flags = np.load(c.flags_npy)
    flags[2] |= BAD_POSE  # dets 2 and 5 are in no tracklet: the plan stays the same, the other people do not
    np.save(c.flags_npy, flags)
    with pytest.raises(KeyboardInterrupt):
        run_embed(c, fail_after=3)
    flags[5] |= BAD_POSE
    np.save(c.flags_npy, flags)
    before = tree(media.root(a))
    run_embed(c)
    mc = embed.read_manifest(embed.default_out(c))
    assert mc["complete"]["recording"] and "recording" not in (mc.get("media") or {})
    assert (embed.default_out(c) / "recording.vec.npy").is_file() and tree(media.root(a)) == before
    assert "recording" in embed.load_dense(c)


def test_a_recording_made_before_the_store_is_left_exactly_as_it_is(tmp_path, monkeypatch):
    """Its own files, its own markers, no reference: it loads and reruns unchanged, and nothing is created for it."""
    monkeypatch.setattr(config, "EMBED_CHUNK_CROPS", 16)
    a, _ = make_ws(tmp_path)
    out = embed.default_out(a)
    monkeypatch.setattr(embed, "share", lambda ws, o, p, models, ids, log: embed.read_manifest(o) or {})  # as before
    run_embed(a)
    monkeypatch.undo()
    monkeypatch.setattr(config, "EMBED_CHUNK_CROPS", 16)
    assert (out / "generic.vec.npy").is_file() and "media" not in embed.read_manifest(out)
    before = tree(a.root, times=False)
    s, n = run_embed(a)
    assert s["chunks_todo"] == 0 and n["generic"].calls == 0
    assert tree(a.root, times=False) == before and not media.root(a).exists()
    assert Path(embed.load_dense(a, reduced=False)["generic"][1].base.filename) == out / "generic.vec.npy"


# --------------------------------------------------------------------------- the model, the sample, the crops
def a_sample(ws, n_classes=4):
    """A hand-made sample over the clear detections of camera 0 (classes of consecutive frames)."""
    cols, tracklet_of, _ = embed.read_table(ws)
    det = np.flatnonzero((cols["cam"] == 0) & cols["clear"].astype(bool))[:6 * n_classes]
    label = np.repeat(np.arange(n_classes), 6)[:len(det)]
    s = {"det": det, "cam": cols["cam"][det].astype(np.int64), "frame": cols["frame"][det].astype(np.int64),
         "t": cols["t"][det].astype(np.int64), "label": label, "different": ~np.eye(n_classes, dtype=bool),
         "holdout": np.zeros(n_classes, bool), "classes": [[i] for i in range(n_classes)], "part_different": [],
         "class_part": np.arange(n_classes), "cascade": [], "veto": {}, "fingerprint": "unit", "seed": 0,
         "counts": {"classes_usable": n_classes, "crops": int(len(det))}}
    reid_train.reid_dir(ws).mkdir(parents=True, exist_ok=True)
    reid_train.save_sample(reid_train.reid_dir(ws) / "sample.npz", s)
    return s


class Refuses(torch.nn.Module):
    def forward(self, x):
        raise AssertionError("a model in the store must not be trained again")


@pytest.fixture
def small(monkeypatch):
    for k, v in {"REID_MIN_CLASSES": 2, "REID_MIN_CROPS": 1, "REID_EPOCH_STEPS": 3, "REID_CROP_CHUNK": 8,
                 "EMBED_PROCESSES": 2, "EMBED_CHUNK_CROPS": 16,
                 "REID_RECIPE_OVERRIDES": {**config.REID_RECIPE_OVERRIDES, "steps": 6}}.items():
        monkeypatch.setattr(config, k, v)
    monkeypatch.setattr(reid_train, "base_identity", lambda: BASE)
    monkeypatch.setattr(embed, "model_identity", lambda ws, m: {"name": m, "weights_sha256": "test"})


def train(ws, net=None, **kw):
    from test_reid_train import Tiny
    return reid_train.run(ws, None, device="cpu", net=net or Tiny(), base=BASE, log=quiet, **kw)


def test_the_model_is_trained_once_per_sample_and_referenced_by_the_next_recording(tmp_path, small):
    a, _ = make_ws(tmp_path)
    a_sample(a)
    r = train(a)
    assert r["train"]["steps_run"] == 6 and not r.get("reused_from")
    da = reid_train.reid_dir(a)
    ja = json.loads((da / "model.json").read_text())
    entry = media.root(a) / ja["media"]
    assert sorted(p.name for p in entry.iterdir()) == ["done.json", "model.json", "model.pt"]
    assert sha(entry / "model.pt") == ja["weights_sha256"] and reid_train.model_file(a) == entry / "model.pt"
    assert not (da / "model.pt").exists() and not (da / "train").exists()  # moved, not copied; checkpoints deleted
    assert not (da / "crops").exists() and (media.root(a) / r["media"]["crops"]).is_dir()  # crops cut into the store
    assert (media.root(a) / r["media"]["sample"]).is_file()
    before = tree(media.root(a))
    # the next recording: the same sample in media keys -> nothing cut, nothing trained
    b, _ = second(a, "unit@b")
    a_sample(b)
    rb = train(b, net=Refuses())
    assert rb["reused_from"]["made_by"] == "unit" and rb["media"] == r["media"] and "crops" not in rb
    assert reid_train.model_file(b) == entry / "model.pt" and tree(media.root(a)) == before
    assert not list(reid_train.reid_dir(b).glob("*.pt"))
    # a recording whose sample differs (a person's answers changed it) trains its own model
    c, _ = second(a, "unit@c")
    a_sample(c, n_classes=3)
    rc = train(c)
    assert not rc.get("reused_from") and rc["media"]["model"] != r["media"]["model"]
    assert rc["crops"]["held"] == rc["crops"]["crops"] and rc["crops"]["cut"] == 0  # its crops were already there
    after = tree(media.root(a))
    assert {k: after[k] for k in before} == before


def test_training_interrupted_leaves_nothing_in_the_store_and_resumes_from_its_own_checkpoints(tmp_path, small, monkeypatch):
    a, _ = make_ws(tmp_path)
    a_sample(a)
    real = reid_train.train
    monkeypatch.setattr(reid_train, "train", lambda *x, **k: real(*x, **{**k, "stop_after_epochs": 1}))
    r = train(a)
    assert r["train"]["stopped_at"] == 3 and not (media.root(a) / "reid_models").exists()
    assert list((reid_train.reid_dir(a) / "train").rglob("ckpt_*.pt"))  # the recording's own, for its resume
    monkeypatch.setattr(reid_train, "train", real)
    r = train(a)
    assert r["train"]["start_step"] == 3 and (media.root(a) / r["media"]["model"] / "model.pt").is_file()
    assert not (reid_train.reid_dir(a) / "train").exists()


def test_a_recording_with_its_own_model_file_is_read_as_before(tmp_path):
    a, _ = make_ws(tmp_path)
    own = reid_train.reid_dir(a) / "model.pt"
    own.parent.mkdir(parents=True)
    own.write_bytes(b"weights")
    (own.parent / "model.json").write_text(json.dumps({"weights_sha256": "x", "trained_at": "then"}))
    assert reid_train.model_file(a) == own and media.references(a) == {}


# --------------------------------------------------------------------------- the pipeline's reid stage
def test_the_second_recording_needs_no_gpu_job_and_its_markers_say_where_the_result_came_from(tmp_path, small,
                                                                                                    monkeypatch):
    a, _ = make_ws(tmp_path)
    a_sample(a)
    pa = Pipeline("unit", tmp_path)
    first = stages.run_reid(pa)  # the first recording on this media: both queue lines, crops cut on the CPU
    assert first.status == "waiting_gpu" and set(first.evidence["queue"]) == {"reid-finetune", "embed"}
    train(a)       # what its two queue jobs do
    run_embed(a)
    for n in ("reid-finetune", "embed"):
        gpu.marker(pa, n).write_text(json.dumps({"name": n, "finished": f"t-{n}", "job": "a job"}))
    held = {n: gpu.marker(pa, n).read_bytes() for n in ("reid-finetune", "embed")}
    assert stages.run_reid(pa).status == "done"
    assert {n: gpu.marker(pa, n).read_bytes() for n in held} == held  # existing markers are never rewritten
    assert json.loads(a.source_json.read_text())["media"] == media.references(a)
    before = tree(media.root(a))
    # the second recording
    b, _ = second(a, "unit@b")
    a_sample(b)
    pb = Pipeline("unit@b", tmp_path)
    fp = stages.fingerprint_reid(pb)
    r = stages.run_reid(pb)
    assert r.status == "done" and r.metrics["reused"] == ["reid-finetune", "embed"]
    assert not list((pb.dir / "gpu").glob("*.json"))  # no queue line: nothing to submit
    for n in ("reid-finetune", "embed"):
        m = gpu.done(pb, n)
        assert m["reused_from"] and m["job"] is None and m["finished"] == r.outputs[n]
    assert gpu.done(pb, "reid-finetune")["reused_from"]["made_by"] == "unit"
    assert stages.fingerprint_reid(pb) != fp  # decide runs once, as after a real job
    assert tree(media.root(a)) == before
    src = json.loads(b.source_json.read_text())
    assert src["media"] == media.references(b) == media.references(a)
    assert not list(Path(b.cache).rglob("*.pt")) and not list(embed.default_out(b).glob("*.vec.npy"))
    va, vb = embed.load_dense(a), embed.load_dense(b)
    assert np.array_equal(np.asarray(va["recording"][1]), np.asarray(vb["recording"][1]))
    again = stages.run_reid(pb)  # a rerun changes nothing
    assert again.outputs == r.outputs
    # a queue line submitted before the stage found the results runs later: it makes nothing and keeps the markers
    monkeypatch.setenv("GPUQ_JOB_ID", "a job queued earlier")
    for n in ("reid-finetune", "embed"):
        assert gpu.run_job("unit@b", n, tmp_path, log=quiet)["finished"] == r.outputs[n]
    assert stages.run_reid(pb).outputs == r.outputs and tree(media.root(a)) == before


def test_a_second_recording_whose_sample_differs_gets_its_queue_lines(tmp_path, small, monkeypatch):
    a, _ = make_ws(tmp_path)
    a_sample(a)
    train(a)
    run_embed(a)
    b, _ = second(a, "unit@b")
    a_sample(b, n_classes=3)
    r = stages.run_reid(Pipeline("unit@b", tmp_path))
    assert r.status == "waiting_gpu" and set(r.evidence["queue"]) == {"reid-finetune", "embed"}
    # trained (its own model), then: the generic vectors are the same media and weights -> only what differs is made
    train(b)
    monkeypatch.setattr(embed, "model_identity", lambda ws, m: {"name": m, "weights_sha256": "test" if m == "generic" else json.loads(
        (reid_train.reid_dir(ws) / "model.json").read_text())["weights_sha256"]})
    refs = embed.reuse(b, log=quiet)  # its own model's vectors are not in the store; the generic ones are
    assert refs["generic"]["reused_from"]["made_by"] == "unit" and refs["recording"] is None
    r = stages.run_reid(Pipeline("unit@b", tmp_path))
    assert r.status == "waiting_gpu" and set(r.evidence["queue"]) == {"embed"}  # only the job that is still needed
    # (b's model was trained without its job writing the marker - a job that died after training: the stage
    #  finds the model in the store and writes the marker, saying it is b's own)
    assert gpu.done(Pipeline("unit@b", tmp_path), "reid-finetune")["reused_from"]["made_by"] == "unit@b"


# --------------------------------------------------------------------------- adopting a recording built before the store
def old_layout(ws, monkeypatch):
    """A recording as it was built before the store: its own vector files, its own model file and checkpoints."""
    with monkeypatch.context() as mp:
        mp.setattr(embed, "share", lambda ws, o, p, models, ids, log: embed.read_manifest(o) or {})
        run_embed(ws)
    d = reid_train.reid_dir(ws)
    (d / "train" / "run").mkdir(parents=True)
    (d / "train" / "run" / "ckpt_000003.pt").write_bytes(b"c" * 1000)
    (d / "model.pt").write_bytes(b"weights")
    s = a_sample(ws)
    (d / "model.json").write_text(json.dumps({"weights_sha256": sha(d / "model.pt"), "base": "tiny", "seed": 0,
                                              "base_weights_sha256": "0" * 64, "epochs": 2, "recipe": reid_train.recipe()}))
    # its crops, in the old cache: chunks keyed by det id and content key
    from de2.detstore import content_key
    cols = embed.read_table(ws)[0]
    n = len(s["det"])
    reid_train.CropCache(d / "crops").add(s["det"], content_key(cols, s["det"]), np.full((n, 384, 128, 3), 5, np.uint8),
                                          np.zeros((n, 384, 128), np.uint8), np.ones(n, bool))
    return d


def test_adopting_recordings_built_before_the_store_keeps_every_byte_and_one_copy(tmp_path, small, monkeypatch):
    a, _ = make_ws(tmp_path)
    b, stb = second(a, "unit@b")
    da, db = old_layout(a, monkeypatch), old_layout(b, monkeypatch)
    va = {m: np.asarray(v[1]).copy() for m, v in embed.load_dense(a, reduced=False).items()}
    ra = {m: np.asarray(v[1]).copy() for m, v in embed.load_dense(a).items()}
    used = lambda: sum(p.stat().st_size for p in tmp_path.rglob("*") if p.is_file())  # noqa: E731
    media.Keys(a)  # (the store id's memo in the recording's cache is written on first use)
    size0 = used()
    before = tree(a.root, times=False)
    dry = media.adopt(a, log=quiet)
    assert dry["pristine"]["is"] and tree(a.root, times=False) == before and not media.root(a).exists()  # a dry run
    first = media.adopt(a, apply=True, log=quiet)
    assert {x["kind"] for x in first["actions"]} == {"move"} and first["freed_bytes"] == 1000  # only the checkpoints
    assert not list(embed.default_out(a).glob("*.npy")) and not list(da.rglob("*.pt")) and not (da / "crops").exists()
    for m in va:  # the recording reads the same bytes from the store
        assert np.array_equal(np.asarray(embed.load_dense(a, reduced=False)[m][1]), va[m])
        assert np.array_equal(np.asarray(embed.load_dense(a)[m][1]), ra[m])
    assert reid_train.model_file(a).read_bytes() == b"weights"
    assert json.loads(a.source_json.read_text())["media"] == media.references(a)
    store = tree(media.root(a))
    # b is labeled meanwhile (a person's bad-pose report): not pristine, but its files are the same bytes
    stb.close()
    flags = np.load(b.flags_npy)
    flags[int(np.flatnonzero(np.load(b.tracklet_of_npy) < 0)[0])] |= BAD_POSE
    np.save(b.flags_npy, flags)
    monkeypatch.setattr(Pipeline, "human_statements", lambda self: 1 if self.dataset == "unit@b" else 0)
    second_ = media.adopt(b, apply=True, log=quiet)
    assert not second_["pristine"]["is"] and {x["kind"] for x in second_["actions"]} == {"reference"}
    assert tree(media.root(a)) == store  # nothing added, nothing rewritten
    assert media.references(b) == media.references(a) and not list(Path(b.cache).rglob("*.pt"))
    for m in va:
        assert np.array_equal(np.asarray(embed.load_dense(b, reduced=False)[m][1]), va[m])
    assert second_["freed_bytes"] > 0.4 * size0 and size0 - used() > 0.4 * size0  # two copies became one
    assert media.adopt(b, apply=True, log=quiet)["actions"] == []  # nothing left to do
    # a recording whose own vectors differ from the store's (another run) and that is not pristine keeps them
    c, stc = second(a, "unit@c")
    with monkeypatch.context() as mp:
        mp.setattr(embed, "share", lambda ws, o, p, models, ids, log: embed.read_manifest(o) or {})
        embed.run(c, device="cpu", nets={"recording": Fake(salt=3.0), "generic": Fake(salt=4.0)}, batch=8, processes=2, log=quiet)
    monkeypatch.setattr(Pipeline, "human_statements", lambda self: 1)
    kept = media.adopt(c, apply=True, log=quiet)
    assert kept["actions"] == [] and len(kept["kept"]) == 2 and (embed.default_out(c) / "generic.vec.npy").is_file()
    assert tree(media.root(a)) == store

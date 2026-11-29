"""de2.reid_train on the CPU: the strict sample's rules on the synthetic 3D scene, resumable training with a tiny fake
model, the manifest, and the recording model's precedence and invalidation in de2.embed."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from de2 import config, embed, reid_train
from test_geometry3d import build_scene

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def small_samples_allowed(monkeypatch):
    """The synthetic scenes are tiny; the minimum sample size is tested on its own below."""
    monkeypatch.setattr(config, "REID_MIN_CLASSES", 2)
    monkeypatch.setattr(config, "REID_MIN_CROPS", 1)


@pytest.fixture
def loose(monkeypatch):
    """The synthetic scene is small (60 instants, small boxes): shorter runs and margins, no height gate."""
    for k, v in {"REID_RUN_MIN_INSTANTS": 10, "REID_MARGIN_INSTANTS": 2, "REID_MIN_HEIGHT_PX": 0,
                 "REID_BORDER_PX": -1e9, "REID_STEP_INSTANTS": 5, "REID_HOLDOUT_SHARE": 0.0}.items():
        monkeypatch.setattr(config, k, v)
    monkeypatch.setattr(reid_train, "_sizes", lambda ws, cams: [(1e6, 1e6)] * len(cams))


def scene_with_rules(tmp_path):
    s = build_scene(tmp_path, join=False)
    st, d = s.state, s.dets
    assoc = [(d["p1c0"][0], d["p1c1"][0], 1.0), (d["p1c1"][0], d["p1c2"][0], 1.0), (d["p0c0"][0], d["p0c1"][0], 1.0)]
    st.add_machine_edges("import:assoc", assoc, checks=False)
    st.add_machine_edges("import:link", [(d["p0c1"][0], d["p0c2"][0], 0.5)], checks=False)  # continuation: no vouch
    st.say_same([d["p2c0"][0]], [d["p2c1"][0]], author="t")  # a person vouches
    return s


def tracklets_in_pairs(s, sample):
    sp = sample["_pairs"]
    st = s.state
    return {(int(st.tracklet_of[sp["obs"][a]]), int(st.tracklet_of[sp["obs"][b]])) for a, b in zip(sp["A"], sp["B"])}


def test_positives_come_only_from_geometry_or_people_and_negatives_from_seen_apart(tmp_path, loose):
    s = scene_with_rules(tmp_path)
    st, tl = s.state, s.tracklets
    sample = reid_train.build_sample(st, log=lambda m: None)
    pairs = tracklets_in_pairs(s, sample)
    allowed = {(tl["p1c0"], tl["p1c1"]), (tl["p1c0"], tl["p1c2"]), (tl["p1c1"], tl["p1c2"]),
               (tl["p0c0"], tl["p0c1"]), (tl["p2c0"], tl["p2c1"])}
    assert pairs and pairs <= allowed
    assert not any(tl["p0c2"] in p or tl["p0c3"] in p or tl["p2c2"] in p for p in pairs)  # machine link / alone
    # one identity holds p0c0..p0c2 (the link joined them), yet p0c2 is no positive of p0c0 / p0c1
    assert st.identity_of(tl["p0c2"]) == st.identity_of(tl["p0c0"])
    # p1 and p2 are measured apart at the same time (t 32-59): their classes are negatives
    lab_t = {int(c): {int(st.tracklet_of[x]) for x in sample["det"][sample["label"] == c]} for c in np.unique(sample["label"])}
    p1 = [c for c, tls in lab_t.items() if tl["p1c0"] in tls]
    p2 = [c for c, tls in lab_t.items() if tl["p2c0"] in tls]
    assert p1 and p2 and all(sample["different"][a, b] for a in p1 for b in p2)
    names = [c["stage"] for c in sample["cascade"]]
    assert names[0].startswith("same vouched part") and sample["cascade"][-1]["note"].startswith("not applied")
    # the occlusions of this little room remove pairs and are counted (overlapping boxes, others projected near)
    assert {c["stage"]: c for c in sample["cascade"]}["no other person projected near"]["removed"] > 0


def test_windows_of_one_run_are_unknown_to_each_other(tmp_path, loose, monkeypatch):
    monkeypatch.setattr(config, "REID_CLASS_WINDOW_INSTANTS", 10)
    s = scene_with_rules(tmp_path)
    st, tl = s.state, s.tracklets
    sample = reid_train.build_sample(st, log=lambda m: None)
    lab_t = {int(c): {int(st.tracklet_of[x]) for x in sample["det"][sample["label"] == c]} for c in np.unique(sample["label"])}
    p1 = [c for c, tls in lab_t.items() if tl["p1c0"] in tls]
    assert len(p1) >= 2  # one run, several windows: several classes
    assert not any(sample["different"][a, b] for a in p1 for b in p1)  # never negatives of each other


def test_flagged_detections_are_never_positives(tmp_path, loose):
    s = scene_with_rules(tmp_path)
    st = s.state
    out = s.dets["p1c1"][20:30]
    st.reject(dets=out, reason="not_object", author="t")
    st.reject(dets=s.dets["p1c2"][40:45], reason="bad_pose", author="t")
    sample = reid_train.build_sample(st, log=lambda m: None)
    sp = sample["_pairs"]
    used = set(sp["obs"][sp["A"]].tolist()) | set(sp["obs"][sp["B"]].tolist())
    assert not used & set(out) and not used & set(s.dets["p1c2"][40:45])
    assert not set(sample["det"].tolist()) & set(out)


def test_a_competing_detection_removes_the_pair(tmp_path, loose):
    """A second, nearly identical detection of p1 in camera 1 (a double detection): p1's pairs with camera 1 have
    a competitor at every instant and leave the sample."""
    s = build_scene(tmp_path, join=False, extra=[("dup", 1, 1, 0, 59, 1.0)])
    st, d, tl = s.state, s.dets, s.tracklets
    st.add_machine_edges("import:assoc", [(d["p1c0"][0], d["p1c1"][0], 1.0), (d["p1c1"][0], d["p1c2"][0], 1.0)],
                         checks=False)
    sample = reid_train.build_sample(st, log=lambda m: None)
    pairs = tracklets_in_pairs(s, sample)
    assert (tl["p1c0"], tl["p1c2"]) in pairs
    assert not any(tl["p1c1"] in p for p in pairs)
    row = {c["stage"]: c for c in sample["cascade"]}
    assert row["no other kept box overlapping"]["removed"] > 0


# --------------------------------------------------------------------------- training (CPU, fake model)
class Tiny(torch.nn.Module):
    """Parameter names the old trainer trains (backbone.layer3..., heads...); a cheap function of the crop."""

    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Module()
        self.backbone.layer3 = torch.nn.Conv2d(3, 4, 3, stride=8)
        self.heads = torch.nn.Linear(4, 16)

    def forward(self, x):
        return self.heads(self.backbone.layer3(x / 255.0).mean(dim=(2, 3)))


def tiny_sample(n_classes=6, per=6, seed=0):
    rng = np.random.default_rng(seed)
    n = n_classes * per
    label = np.repeat(np.arange(n_classes), per)
    t = np.tile(np.arange(per), n_classes) * 10
    images = rng.integers(0, 255, (n, 384, 128, 3), np.uint8)
    others = rng.integers(0, 255, (n, 384, 128), np.uint8)
    different = ~np.eye(n_classes, dtype=bool)
    return {"label_train": label, "t_train": t, "different": different, "fingerprint": "unit", "counts": {"crops": n},
            "det_table": None}, images, others


class WS:
    def __init__(self, root):
        self.cache = root / "cache"
        self.dataset = "unit"


BASE = {"base": "tiny", "base_weights_sha256": "0" * 64}


def test_training_resumes_from_its_last_checkpoint_and_ignores_torn_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REID_EPOCH_STEPS", 3)
    sample, images, others = tiny_sample()
    quiet = lambda m: None  # noqa: E731
    ws_a = WS(tmp_path / "a")
    torch.manual_seed(0)
    net = Tiny()
    init = {k: v.clone() for k, v in net.state_dict().items()}
    r = reid_train.train(ws_a, sample, images, others, epochs=3, device="cpu", net=net, base=BASE, log=quiet,
                         stop_after_epochs=1)
    assert r["stopped_at"] == 3
    run_dir = reid_train.reid_dir(ws_a) / "train" / r["run"]
    assert [p.name for p in reid_train._ckpts(run_dir)] == ["ckpt_000003.pt"]
    (run_dir / "ckpt_000006.pt").write_bytes(b"torn")  # a newer file that does not load: not trusted
    (run_dir / "ckpt_000009.tmp").write_bytes(b"half")  # a temporary: never read
    assert not (reid_train.reid_dir(ws_a) / "model.pt").exists()
    net2 = Tiny()
    net2.load_state_dict(init)
    done = reid_train.train(ws_a, sample, images, others, epochs=3, device="cpu", net=net2, base=BASE, log=quiet)
    assert done["start_step"] == 3 and done["steps_run"] == 6
    # the same as one uninterrupted run
    ws_b = WS(tmp_path / "b")
    net3 = Tiny()
    net3.load_state_dict(init)
    whole = reid_train.train(ws_b, sample, images, others, epochs=3, device="cpu", net=net3, base=BASE, log=quiet)
    for k, v in net2.state_dict().items():
        assert torch.allclose(v, net3.state_dict()[k], atol=1e-6), k
    assert done["loss_curve"] == whole["loss_curve"]
    # the model and its manifest
    d = reid_train.reid_dir(ws_a)
    m = json.loads((d / "model.json").read_text())
    assert m["weights_sha256"] == hashlib.sha256((d / "model.pt").read_bytes()).hexdigest()
    assert m["steps"] == 9 and m["epochs"] == 3 and m["sample_fingerprint"] == "unit" and m["base_weights_sha256"] == "0" * 64
    assert not list(d.rglob("*.tmp"))


def test_a_trial_writes_only_its_report(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REID_EPOCH_STEPS", 3)
    sample, images, others = tiny_sample()
    ws = WS(tmp_path)
    r = reid_train.train(ws, sample, images, others, limit=2, device="cpu", net=Tiny(), base=BASE, log=lambda m: None)
    assert r["steps_run"] == 2 and r["extrapolated_minutes"] >= 0
    assert sorted(p.name for p in reid_train.reid_dir(ws).rglob("*") if p.is_file()) == ["trial.json"]


def test_the_gpu_is_used_only_under_the_queue(tmp_path, monkeypatch):
    monkeypatch.delenv("GPUQ_JOB_ID", raising=False)
    sample, images, others = tiny_sample()
    with pytest.raises(RuntimeError, match="not_in_queue"):
        reid_train.train(WS(tmp_path), sample, images, others, device="cuda", net=Tiny(), base=BASE, log=lambda m: None)


def test_crop_cache_trusts_only_finished_chunks(tmp_path):
    c = reid_train.CropCache(tmp_path / "crops")
    im = np.full((2, 384, 128, 3), 7, np.uint8)
    ot = np.zeros((2, 384, 128), np.uint8)
    c.add([5, 9], [50, 90], im, ot, [True, False])
    half = tmp_path / "crops" / "c00001"
    half.mkdir()
    np.save(half / "det.npy", np.array([11]))  # no done.json: a chunk cut half-way
    images, _, valid, held = c.gather([5, 9, 11, 5], [50, 90, 110, 51])
    assert held.tolist() == [True, True, False, False]  # 11 not trusted; 5 with another content key: cut again
    assert valid.tolist() == [True, False, False, False] and (images[0] == 7).all()


# --------------------------------------------------------------------------- embed: the de2 model first, never mixed
def test_embed_prefers_the_de2_model_and_recomputes_vectors_of_another(tmp_path, monkeypatch):
    from test_embed import make_ws, nets, quiet

    monkeypatch.setattr(config, "EMBED_CHUNK_CROPS", 40)
    ws, _ = make_ws(tmp_path)
    own = ws.cache / "reid" / "model.pt"
    own.parent.mkdir(parents=True)
    own.write_bytes(b"weights")
    assert embed.model_paths(ws)["recording"] == own
    out = tmp_path / "dense"
    first = embed.run(ws, out=out, device="cpu", nets=nets(), batch=8, processes=2, log=quiet)
    assert first["crops"] == first["rows"]
    m = embed.read_manifest(out)
    m["models"]["recording"]["weights_sha256"] = "an older model"
    embed._write_json(out / "manifest.json", m)
    again = embed.run(ws, out=out, device="cpu", nets=nets(), batch=8, processes=2, log=quiet)
    assert again["rows_todo"] == first["rows"]  # every recording chunk again; the generic ones stay done
    m = embed.read_manifest(out)
    assert m["models"]["recording"]["weights_sha256"] == "test" and m["complete"]["recording"]
    assert m["complete"]["generic"]


# --------------------------------------------------------------------------- natively grouped workspaces
def test_every_machine_rule_declares_whether_it_is_simultaneous():
    from de2 import grouping
    from de2.grouping import rules

    assert set(rules.SIMULTANEOUS) == set(grouping.RULES)  # a new rule must declare itself
    assert {r: rules.simultaneous(r) for r in ("autofit", "geometry", "colocated", "attach", "import:assoc", "recover")}         == dict.fromkeys(("autofit", "geometry", "colocated", "attach", "import:assoc", "recover"), True)
    assert not any(rules.simultaneous(r) for r in ("handoff", "continuation", "import:link"))
    assert rules.simultaneous("made-up") is None
    with pytest.raises(RuntimeError, match="undeclared_rule"):
        reid_train.vouching({"source": "machine:made-up"})


def test_a_natively_grouped_workspace_gives_a_sample_and_time_joins_make_no_part(tmp_path, loose):
    from test_grouping import group_tmp

    st, report, person, _ = group_tmp(tmp_path)
    assert report["rules"]["autofit"]["committed"] >= 1
    sample = reid_train.build_sample(st, log=lambda m: None)
    assert sample["counts"]["pairs_kept"] > 0 and sample["counts"]["classes"] > 0
    # P2 continues P0 after a gap (handoff / continuation): the identity may hold both, a part never does
    groups = reid_train.parts(st)
    for g in groups:
        people = set(np.unique(person[np.concatenate([st.dets_of(t) for t in g])]).tolist()) - {9}
        assert not ({0, 2} <= people), people
    # and no positive pair mixes people
    sp = sample["_pairs"]
    assert (person[sp["obs"][sp["A"]]] == person[sp["obs"][sp["B"]]]).all()


def test_an_empty_sample_is_a_failure_and_is_never_trained_on(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "REID_MIN_CLASSES", 20)
    monkeypatch.setattr(config, "REID_MIN_CROPS", 1000)
    empty = {"counts": {"classes_usable": 0, "crops": 0, "parts": 0},
             "cascade": [{"stage": "same vouched part, two cameras, one instant", "pairs_before": 900, "pairs": 0,
                          "removed": 900}]}
    with pytest.raises(RuntimeError, match="same vouched part.*left 0 of 900"):
        reid_train.check_sample(empty)
    sample, images, others = tiny_sample()
    with pytest.raises(ValueError, match="sample_too_small"):
        reid_train.train(WS(tmp_path), sample, images, others, device="cpu", net=Tiny(), base=BASE, log=lambda m: None)

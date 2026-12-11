"""The autofit stage with a State (de2.pipeline.stages.autofit_state_inputs / run_autofit): which store row is which
detection, the State's kept mask, identity mode while human statements exist, the new passes waiting as pending;
the passes read back per detection (de2.grouping._autofit_by_det); and the change path's previewed plan
(de2.pipeline.change.preview / rebase with a plan fingerprint)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from de2 import grouping
from de2.pipeline import change, stages
from de2.pipeline.core import Pipeline
from synthetic import make_tiny

NAME = "rec_20250101000000_20250101010000"
FRAMES = 200


def _store(root: Path, st) -> None:
    """A detection store whose rows are exactly the State's detections (frame order, idx within a frame)."""
    cam, frame, idx = (np.asarray(st.det[k]) for k in ("cam", "frame", "idx"))
    for c, name in enumerate(st.cameras):
        m = cam == c
        counts = np.bincount(frame[m], minlength=FRAMES)
        assert (np.sort(idx[m]) >= 0).all()
        n = int(counts.sum())
        (root / name).mkdir(parents=True, exist_ok=True)
        np.savez(root / name / "000000.npz", frames=np.arange(FRAMES), counts=counts,
                 boxes=np.zeros((n, 5), np.float32), keypoints=np.zeros((n, 17, 3), np.float32))


@pytest.fixture
def ws(tmp_path):
    from data_engine.dataset import Camera, Dataset, Part
    st, dets = make_tiny(tmp_path, [(0, 0, 30), (1, 0, 30), (0, 32, 39)], name=NAME)
    p = Pipeline(NAME, tmp_path)
    p.dir.mkdir(parents=True)
    p.set_options()
    ds = Dataset(NAME, "rec", "20250101000000", "20250101010000")
    for c in ("cam0", "cam1"):
        ds.cameras[c] = Camera(camera_id=c, calibration_id=None, width=100, height=80, fps=30.0,
                               parts=[Part("x.mp4", 0, FRAMES, True)], issues=[], notes=[])
    p.inputs.mkdir(parents=True, exist_ok=True)
    ds.save(p.dataset_json)
    _store(p.root / "detections" / "raw", st)
    p.update_source(dataset_json={"path": str(p.dataset_json)})
    return p, st, dets


def _row_of(st, store: Path):
    """{det id: (camera name, store row)} by the store's frame counts."""
    out = {}
    cam, frame, idx = (np.asarray(st.det[k]) for k in ("cam", "frame", "idx"))
    for c, name in enumerate(st.cameras):
        starts = stages.store_row_starts(store, name, FRAMES)
        for d in np.flatnonzero(cam == c):
            out[int(d)] = (name, int(starts[frame[d]] + idx[d]))
    return out


def test_without_statements_rows_and_kept_but_no_identities(ws, tmp_path):
    p, st, dets = ws
    store = p.root / "detections" / "raw"
    out = stages.autofit_state_inputs(p, store, 0, tmp_path / "run")
    assert out["hints"] is None
    with np.load(out["rows"]["path"]) as z:
        rows = {k: z[k] for k in z.files}
    for d, (name, r) in _row_of(st, store).items():
        assert rows[f"det_{name}"][r] == d
    with np.load(Path(out["tracklets"]) / "cam0.npz") as z:
        assert z["kept"].all() and len(z["kept"]) == len(rows["det_cam0"])


def test_with_statements_every_usable_detection_carries_its_identity(ws, tmp_path):
    p, st, dets = ws
    st.say_same([dets[0][3]], [dets[1][3]], "ana")
    flagged = dets[2][:2]
    st.commit([{"action": "verdict", "dets": flagged, "verdict": "not_object"}], "ana")
    store = p.root / "detections" / "raw"
    out = stages.autofit_state_inputs(p, store, 0, tmp_path / "run")
    assert out["hints"]["gate"] == 3.0 and out["hints"]["reanchor_after"] == 1
    with np.load(out["hints"]["path"]) as z:
        hints = {k: z[k] for k in z.files}
    assert float(hints["identity_gate"]) == 3.0 and int(hints["identity_reanchor_after"]) == 1
    rows = _row_of(st, store)
    joined = st.identity_of(st.tracklet_of_det(dets[0][0]))
    assert joined == st.identity_of(st.tracklet_of_det(dets[1][0]))
    for d in dets[0] + dets[1]:
        name, r = rows[d]
        assert hints[f"identity_{name}"][r] == joined
    for d in flagged:  # out of every identity: nothing is said about it
        name, r = rows[d]
        assert hints[f"identity_{name}"][r] == -1
    alone = st.identity_of(st.tracklet_of_det(dets[2][-1]))
    name, r = rows[dets[2][-1]]
    assert hints[f"identity_{name}"][r] == alone != joined


def test_a_pass_with_a_rows_file_is_read_per_named_detection(ws, tmp_path):
    p, st, dets = ws
    store = p.root / "detections" / "raw"
    out = stages.autofit_state_inputs(p, store, 0, tmp_path / "run")
    with np.load(out["rows"]["path"]) as z:
        rows = {k: z[k].copy() for k in z.files}
    # a pass whose track ids are 1000 + the detection id; the rows file names the detection of every row
    labels = {f"raw_{name.split('_', 1)[1]}": np.where(r >= 0, 1000 + r, -1) for name, r in rows.items()}
    np.savez(tmp_path / "fwd.npz", **labels)
    p.update_source(autofit={"forward": {"path": str(tmp_path / "fwd.npz")}, "backward": None, "rows": out["rows"],
                             "generation": 0})
    fwd, bwd = grouping._autofit_by_det(st)
    assert (fwd == 1000 + np.arange(st.n_det)).all() and (bwd == -1).all()
    # a rows file that does not fit the pass: read as no pass
    labels["raw_cam0"] = labels["raw_cam0"][:-1]
    np.savez(tmp_path / "fwd.npz", **labels)
    fwd, _ = grouping._autofit_by_det(st)
    assert (fwd == -1).all()


def _fake_autofit(monkeypatch, tmp_path, native=True):
    calls = []
    tool, weights = tmp_path / "run_native_worker.py", tmp_path / "w.afw"
    tool.write_text("")
    weights.write_text("")

    class Site:
        def repo(self, name):
            return tmp_path

        def interpreter(self, name):
            return str(tool)

    monkeypatch.setattr(stages, "_autofit_setup", lambda: (Site(), {}, (tool, weights) if native else None, True))
    monkeypatch.setattr(stages, "autofit_calibration_args", lambda p: [])
    monkeypatch.setattr(stages, "autofit_env", lambda: {})

    def run_process(cmd, log, timeout, cwd=None, env=None):
        calls.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "labels.npz", raw_cam0=np.zeros(3))
        return 0, ""

    monkeypatch.setattr(stages, "run_process", run_process)
    return calls


def test_with_statements_new_passes_wait_as_pending_with_identities(ws, tmp_path, monkeypatch):
    p, st, dets = ws
    p.update_source(autofit={"forward": {"path": "old_fwd"}, "backward": {"path": "old_bwd"}, "hints": None})
    st.say_same([dets[0][3]], [dets[1][3]], "ana")
    calls = _fake_autofit(monkeypatch, tmp_path)
    r = stages.run_autofit(p)
    assert r.status == "done", r.message
    assert len(calls) == 2 and all("--hints" in c and "--tracklets" in c for c in calls)
    assert "--reverse" in calls[1] and "--reverse" not in calls[0]
    src = p.source()
    assert src["autofit"]["forward"]["path"] == "old_fwd"  # what the State's links were made from stays in use
    pend = src["pending"]["autofit"]
    assert Path(pend["forward"]["path"]).is_file() and "run-" in pend["forward"]["path"]
    assert pend["hints"]["identities"] == 2 and pend["generation"] == 0 and pend["rows"]["path"]
    assert change.plan(p)["choice"] == "rebase" and change.plan(p)["pending"]["autofit"]["identities"] == 2
    assert not change.geometric({"autofit": pend})


def test_without_a_state_the_passes_are_used_directly(tmp_path, monkeypatch):
    p = Pipeline(NAME, tmp_path)
    p.dir.mkdir(parents=True)
    p.set_options()
    p.inputs.mkdir(parents=True, exist_ok=True)
    calls = _fake_autofit(monkeypatch, tmp_path)
    r = stages.run_autofit(p)
    assert r.status == "done" and all("--hints" not in c and "--tracklets" not in c for c in calls)
    a = p.source()["autofit"]
    assert a["rows"] is None and a["hints"] is None
    assert Path(a["forward"]["path"]) == p.inputs / "autofit" / "forward" / "labels.npz"


def test_the_python_tracker_is_never_the_fallback(ws, tmp_path, monkeypatch):
    p, st, dets = ws
    calls = _fake_autofit(monkeypatch, tmp_path, native=False)
    r = stages.run_autofit(p)
    assert r.status == "failed" and "native tracker" in r.message and not calls


def test_rebase_applies_exactly_the_previewed_plan_and_refuses_a_stale_one(ws, tmp_path, monkeypatch):
    p, st, dets = ws
    st.say_same([dets[0][3]], [dets[1][3]], "ana")
    old = {"forward": {"path": "old_fwd"}, "backward": None, "hints": None}
    new = {"forward": {"path": "new_fwd", "sha256": "f"}, "backward": None, "hints": {"identities": 2}}
    p.update_source(autofit=old, pending={"autofit": new})
    from de2 import recalibrate, reconcile
    from de2.geometry3d import Geometry
    monkeypatch.setattr(Geometry, "of", classmethod(lambda cls, s: None))
    rplan = {"items": [], "counts": {"remove": 0, "add": 0}, "notes": []}
    done = {"reconcile_plan": rplan, "reconcile": {"decide": None}, "same_time": {"withdrawn": []}}
    monkeypatch.setattr(recalibrate, "_baseline", lambda cs, d, progress=None: done)
    seen = {}

    def rules(cs, desc, author, ident, progress=None, switched=None):
        seen["copy_autofit"] = cs.ws.source()["autofit"]["forward"]["path"]
        return done

    monkeypatch.setattr(recalibrate, "_rules", rules)
    monkeypatch.setattr(reconcile, "_effect", lambda *a: {"splits": [], "merges": [], "dets_changing": 0,
                                                          "identities_changing": 0, "newly_alone": [],
                                                          "no_longer_alone": []})
    monkeypatch.setattr(recalibrate, "digest", lambda s: "D")
    shown = change.preview(p, log=lambda m: None)
    assert seen["copy_autofit"] == "new_fwd"  # the copy switched to the pending passes
    assert p.source()["autofit"]["forward"]["path"] == "old_fwd"  # the recording did not
    applied = []
    monkeypatch.setattr(reconcile.Plan, "from_dict", staticmethod(lambda d: ("PLAN", d["counts"]["add"])))
    monkeypatch.setattr(reconcile, "apply", lambda s, plan, author, ident=None: applied.append(plan) or
                        {"id": "r1", "accepted": [], "effect": {}})
    with pytest.raises(change.Stale):
        change.run(p, apply=True, author="boss", plan_fingerprint="not-it")
    out = change.run(p, apply=True, author="boss", plan_fingerprint=shown["fingerprint"])
    assert applied == [("PLAN", 0)] and out["result"]["exact"] is True
    assert Path(out["result"]["backup"]).is_dir()
    assert p.source()["autofit"]["forward"]["path"] == "new_fwd" and not p.source().get("pending")
    st.verify()


def test_a_statement_after_the_preview_makes_it_stale(ws, monkeypatch):
    p, st, dets = ws
    st.say_same([dets[0][3]], [dets[1][3]], "ana")
    p.update_source(autofit={"forward": {"path": "a"}}, pending={"autofit": {"forward": {"path": "b"}}})
    fp = change.fingerprint(st, change.pending(p))
    from de2.pipeline.core import write_json
    write_json(p.dir / "changes" / change.PREVIEW, {"fingerprint": fp, "reconcile": {}, "digest": "D"})
    st.say_same([dets[0][5]], [dets[2][0]], "ana")
    with pytest.raises(change.Stale):
        change.rebase(p, "boss", log=lambda m: None, plan_fingerprint=fp)

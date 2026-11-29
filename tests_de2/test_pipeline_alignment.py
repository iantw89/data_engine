"""Alignment generations and the calibration decision (de2.pipeline.alignment / calibration): the gate, proposed ->
confirmed, rejected, a corrected offset -> a new generation, later stages refusing an unconfirmed generation, the
automatic confirmation setting; the calibration decision. data_management's library is replaced by a fake worker
that writes what the real one writes (the files' shapes), so no other interpreter runs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from de2 import config
from de2.pipeline import alignment, calibration, core, stages
from de2.pipeline.core import Pipeline, Result

TRUTH = {"cam0": [0, 0], "cam1": [3, 5]}  # per camera, per segment: the right offset in frames
FPS = 10.0


def fake_worker(p, mode, out, model=None):
    """What workers/align_worker.py writes; residuals small where the offset is TRUTH's, one frame off otherwise."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if mode == "propose":
        offsets = {"cam0": [0, 0], "cam1": [3, 4]}  # the machine gets cam1's second segment wrong by one frame
        rows = {c: [{"segment": s, "first_frame": 1000 * s, "last_frame": 1000 * s + 999, "start_time": 100.0 * s,
                     "end_time": 100.0 * s + 99.9, "begins": "start" if s == 0 else "unverified_join",
                     "begin_note": "", "status": "resolved", "offset_seconds": o / FPS, "offset_frames": o,
                     "sources": ["visual"], "windows": 9, "discovery_windows": 2, "spread_frames": 0.0,
                     "confidence": "high", "notes": []} for s, o in enumerate(v)] for c, v in offsets.items()}
        model_d = {"anchor": "cam0", "sample_fps": FPS, "cameras": rows}
    else:
        model_d = json.loads(Path(model).read_text(encoding="utf-8"))
        for c, rs in model_d["cameras"].items():
            for r in rs:
                r["offset_frames"] = int(round(r["offset_seconds"] * FPS))
    cams = {}
    for c, rs in model_d["cameras"].items():
        segs, blocks = [], []
        for r in rs:
            off = TRUTH[c][r["segment"]] - r["offset_frames"]
            segs.append({"segment": r["segment"], "best_shift": off, "subframe": off + 0.1, "n": 900,
                         "status": r["status"], "offset_seconds": r["offset_seconds"]})
            for b in range(3):
                blocks.append({"segment": r["segment"], "block": b, "t": [300.0 * b, 300.0 * (b + 1)], "n": 300,
                               "best_shift": off, "subframe": off + 0.1, "contrast": 0.2, "peak_inside": True,
                               "lags": [-2, -1, 0, 1, 2], "curve": [abs(x - off) * 0.1 for x in (-2, -1, 0, 1, 2)]})
        cams[c] = {"segments": segs, "blocks": blocks, "drift_frames_per_hour": 0.1, "drift": False}
    files = {"proposal.json": {"model": model_d, "notes": [], "mode": mode},
             "verification.json": {"lags": [-2, -1, 0, 1, 2], "cameras": cams},
             "segments.json": {c: [{"segment": r["segment"], "first_frame": r["first_frame"],
                                    "last_frame": r["last_frame"], "first_index": r["first_frame"],
                                    "last_index": r["last_frame"], "begins": r["begins"]} for r in rs]
                               for c, rs in model_d["cameras"].items()},
             "settings.json": {"sample_fps": FPS}, "library.json": {"data_management": {"git_commit": "abc"}}}
    for name, value in files.items():
        (out / name).write_text(json.dumps(value), encoding="utf-8")
    t = np.arange(2000)
    native = np.stack([t, t + 3], axis=1).astype(np.int32)
    np.savez(out / "sync_table.npz", cameras=np.array(["cam0", "cam1"]), aligned_time=t / FPS, native=native,
             offsets_seconds=np.zeros(native.shape))


@pytest.fixture
def p(tmp_path, monkeypatch):
    monkeypatch.setattr(alignment, "_worker", fake_worker)
    pipe = Pipeline("rec_20250101000000_20250101010000", tmp_path)
    pipe.dir.mkdir(parents=True)
    pipe.set_options()
    for stage, out in (("ingest", {"dataset_json": "d1"}), ("detect", {"store": "s1"}),
                       ("calibration", {"calibration": "c1"})):
        pipe.write_manifest(stage, {}, Result(outputs=out), 0.0, {})
    return pipe


def test_propose_gates_each_segment_and_waits_for_the_admin(p):
    g = alignment.propose(p)
    assert g["gen"] == 1 and g["state"] == "proposed" and g["made_by"] == "propose"
    assert g["gate"]["cam0"]["0"]["passes"] and g["gate"]["cam1"]["0"]["passes"]
    bad = g["gate"]["cam1"]["1"]
    assert not bad["passes"] and set(bad["reasons"]) == {"pooled_shift", "block_residual"}
    assert all(v["state"] == "proposed" for cam in g["segments"].values() for v in cam.values())  # no auto-confirm
    assert alignment.confirmed(p) is None


def test_confirm_segment_by_segment_logs_who_when_what(p):
    alignment.propose(p)
    g = alignment.confirm(p, 1, [{"camera": "cam0", "segment": 0}], "boss", {"moment": 123, "shifts": [-2, 2]})
    assert g["state"] == "proposed" and g["segments"]["cam0"]["0"]["state"] == "confirmed"
    g = alignment.confirm(p, 1, None, "boss")
    assert g["state"] == "confirmed" and alignment.confirmed(p)["gen"] == 1
    said = alignment.statements(p)
    assert [s["action"] for s in said] == ["confirm"] * 4 and said[0]["by"] == "boss" and said[0]["gen"] == 1
    assert said[0]["shown"]["moment"] == 123 and said[0]["shown"]["gate"]["passes"] is True and said[0]["ts"]


def test_rejected_segment_blocks_confirmation_until_corrected(p):
    alignment.propose(p)
    g = alignment.reject(p, 1, "cam1", 1, "boss", "the wrists are off by a frame")
    assert g["state"] == "needs_correction"
    with pytest.raises(alignment.AlignmentError) as e:
        alignment.confirm(p, 1, [{"camera": "cam1", "segment": 1}], "boss")
    assert e.value.code == "alignment.rejected_segment"


def test_a_corrected_offset_is_verified_again_and_stored_as_a_new_generation(p):
    alignment.propose(p)
    alignment.confirm(p, 1, [{"camera": "cam0", "segment": 0}, {"camera": "cam1", "segment": 1}], "boss")
    g2 = alignment.correct(p, 1, "cam1", 1, 5, "boss", {"center": 1})
    assert g2["gen"] == 2 and g2["parent"] == 1 and g2["made_by"] == "correction"
    assert alignment.generation(p, 1)["state"] == "superseded"
    assert g2["segments"]["cam0"]["0"]["state"] == "confirmed" and g2["segments"]["cam0"]["0"]["carried_from"] == 1
    assert g2["segments"]["cam1"]["1"]["state"] == "proposed"  # changed: confirmed again on its new evidence
    assert g2["gate"]["cam1"]["1"]["passes"]  # the library's verification of the corrected model
    model = json.loads((alignment.gen_dir(p, 2) / "proposal.json").read_text())["model"]
    assert model["cameras"]["cam1"][1]["offset_seconds"] == 0.5
    said = alignment.statements(p)[-1]
    assert said["action"] == "correct" and said["offset_frames"] == 5 and said["new_gen"] == 2
    with pytest.raises(alignment.AlignmentError) as e:
        alignment.confirm(p, 1, None, "boss")
    assert e.value.code == "alignment.superseded"
    assert alignment.confirm(p, 2, None, "boss")["state"] == "confirmed"


def test_later_stages_refuse_an_unconfirmed_generation(p):
    r = stages.run_align(p)
    assert r.status == "needs_admin" and r.evidence["generation"] == 1
    assert p.manifest("align") is None  # not done: nothing downstream runs on it
    assert core.state_of(p, "autofit")["state"] == "blocked"
    alignment.confirm(p, 1, None, "boss")
    r = stages.run_align(p)
    assert r.status == "done" and r.outputs["generation"] == 1
    src = p.source()
    assert src["sync_table"]["generation"] == 1 and "gen_001" in src["sync_table"]["path"]
    assert (p.inputs / "alignment" / "sync_table.npz").is_file()  # where the old workers read it
    payload = json.loads((p.inputs / "alignment" / "alignment.json").read_text())
    assert payload["nominal_fps"] == FPS and payload["offsets"] == {"cam0": 0, "cam1": 3}


def test_a_generation_from_other_inputs_is_stale(p):
    alignment.propose(p)
    p.write_manifest("detect", {}, Result(outputs={"store": "s2"}), 0.0, {})
    assert alignment.current(p) is None
    with pytest.raises(alignment.AlignmentError) as e:
        alignment.confirm(p, 1, None, "boss")
    assert e.value.code == "alignment.stale_generation"


def test_auto_confirm_only_when_every_segment_passes(p, monkeypatch):
    monkeypatch.setattr(config, "ALIGN_AUTO_CONFIRM", True)
    g = alignment.propose(p)
    assert g["state"] == "proposed"  # cam1 segment 2 fails the gate: still the admin's
    g2 = alignment.correct(p, 1, "cam1", 1, 5, "boss")
    assert g2["state"] == "proposed"  # corrected generations are confirmed by the admin
    monkeypatch.setitem(TRUTH, "cam1", [3, 4])  # a recording where the machine's proposal is right everywhere
    p.write_manifest("detect", {}, Result(outputs={"store": "s3"}), 0.0, {})
    g3 = alignment.propose(p)
    assert g3["state"] == "confirmed"
    assert alignment.statements(p)[-1]["action"] == "auto_confirm" and alignment.statements(p)[-1]["by"] == "gate"


# --------------------------------------------------------------------------- calibration decision
def _check(p, shifted=True):
    base = p.root / "base.json"
    base.write_text(json.dumps({"padding": [0, 0], "scale": 1.0, "cameras": {
        "0": {"K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "D": [0], "rvec": [0, 0, 0], "tvec": [0, 0, 0]},
        "1": {"K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "D": [0], "rvec": [0, 0, 0], "tvec": [0, 0, 0]}}}))
    cams = {"cam0": {"status": "unchanged", "calibration_id": "0", "median_shift_px": 0.3},
            "cam1": {"status": "shifted" if shifted else "unchanged", "calibration_id": "1", "median_shift_px": 2.8,
                     "rotation_deg": 0.2, "residual_px": 0.3, "corrected_rvec": [0.1, 0, 0],
                     "corrected_tvec": [0, 0, 1]}}
    folder = calibration.folder(p)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "mount_check.json").write_text(json.dumps({"cameras": cams}))
    return {"base": {"source": "default", "path": str(base), "cameras_overridden": []}, "mount_check": {"cameras": cams},
            "mount_check_sha256": "m1" if shifted else "m2"}


@pytest.fixture
def cal(p, monkeypatch):
    from data_engine.dataset import Camera, Dataset, Part
    ds = Dataset(p.dataset, "rec", "20250101000000", "20250101010000")
    for c, cid in (("cam0", "0"), ("cam1", "1")):
        ds.cameras[c] = Camera(camera_id=c, calibration_id=cid, width=100, height=80, fps=10.0,
                               parts=[Part("x.mp4", 0, 50, True)], issues=[], notes=[])
    p.inputs.mkdir(parents=True, exist_ok=True)
    ds.save(p.dataset_json)
    return p


def test_unchanged_cameras_confirm_themselves_a_shifted_one_waits(cal, monkeypatch):
    monkeypatch.setattr(calibration, "check", lambda p: _check(p))
    r = stages.run_calibration(cal)
    assert r.status == "needs_admin" and list(r.evidence["cameras"]) == ["cam1"]
    d = calibration.decision(cal)
    assert d["cameras"]["cam0"]["state"] == "confirmed" and d["cameras"]["cam0"]["by"] == "pipeline"
    assert d["cameras"]["cam1"]["state"] == "proposed"
    assert core.state_of(cal, "align")["state"] == "blocked"
    with pytest.raises(calibration.CalibrationError) as e:
        calibration.confirm(cal, "cam1", "move_it", "boss")
    assert e.value.code == "calibration.bad_choice"
    calibration.confirm(cal, "cam1", "use_corrected", "boss")
    r = stages.run_calibration(cal)
    assert r.status == "done"
    data = json.loads(Path(cal.source()["calibration"]["path"]).read_text())
    assert data["cameras"]["1"]["rvec"] == [0.1, 0, 0] and data["data_engine"]["cameras"]["cam1"]["applied"] == "corrected"
    said = calibration.statements(cal)
    assert said[-1]["by"] == "boss" and said[-1]["choice"] == "use_corrected" and said[-1]["shown"]["status"] == "shifted"


def test_no_correction_offered_cannot_be_chosen(cal, monkeypatch):
    monkeypatch.setattr(calibration, "check", lambda p: _check(p, shifted=False))
    r = stages.run_calibration(cal)
    assert r.status == "done"  # every camera unchanged: confirmed without the admin
    d = calibration.decision(cal)
    d["cameras"]["cam1"]["correction_available"] = False
    core.write_json(calibration.folder(cal) / "decision.json", d)
    with pytest.raises(calibration.CalibrationError) as e:
        calibration.confirm(cal, "cam1", "use_corrected", "boss")
    assert e.value.code == "calibration.no_correction"

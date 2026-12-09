"""Alignment generations and the calibration decision (de2.pipeline.alignment / calibration) on the windowed shared
alignment: stretches (runs of equal offset; an alternation near a half frame is one stretch), the gate (the solver's own
evidence), proposed -> confirmed, rejected, a correction -> a new generation, later stages refusing an unconfirmed
generation, the automatic confirmation setting, the grouping self-check against a window-wise generation; the
calibration decision. data_management's library is replaced by a fake worker that writes what the real one writes
(the files' shapes), so no other interpreter runs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from de2 import config
from de2.pipeline import alignment, calibration, core, stages
from de2.pipeline.core import Pipeline, Result

# per camera, per window: offset and status the fake solver gives ("s" solved, "c" carried, "u" unresolved)
PLAN = {"cam0": [(0, "s")] * 6, "cam1": [(3, "s"), (3, "s"), (3, "s"), (3, "c"), (4, "s"), (4, "s")]}
RATE = 10.0
STEP = 30.0
CODE = {"s": "solved", "c": "carried", "u": "unresolved"}


def alignment_doc(plan: dict, breaks: dict | None = None) -> dict:
    """An Alignment.to_dict() of the given plan (the library's format)."""
    n = len(next(iter(plan.values())))
    windows = []
    for k in range(n):
        cams = {}
        for c, rows in plan.items():
            off, st = rows[k]
            solved = CODE[st] == "solved"
            cams[c] = {"offset": None if CODE[st] == "unresolved" else off, "status": CODE[st],
                       "lags": [-3, -2, -1, 0, 1, 2, 3] if solved else [],
                       "profile": [6.0, 3.0, 1.0, 0.0, 1.0, 3.0, 6.0] if solved else [],
                       "subframe": 0.0 if solved else None, "position": float(off) if solved else None,
                       "depth": 3.0 if solved else None, "mass": 50.0 if solved else 0.0,
                       "uncertainty": 0.5, "search": [0, 0] if off is None else [off - 2, off + 2], "note": ""}
        windows.append({"index": k, "span": [k * STEP, (k + 1) * STEP], "evidence": [k * STEP, (k + 1) * STEP],
                        "objective": 1.0, "seconds": 0.1, "cameras": cams})
    return {"format": "data_management.alignment/1", "settings": {"rate_hz": RATE, "window_s": STEP, "step_s": STEP},
            "cameras": sorted(plan), "breaks": breaks or {c: [] for c in plan}, "windows": windows,
            "summary": {}, "seconds": {"total": 1.0}}


def fake_stretches(doc: dict) -> dict:
    """What the library's Alignment.stretches gives for these small plans (runs of equal offset; flags as the library
    names them - the rules themselves are the library's and are tested there)."""
    out = {}
    for c in doc["cameras"]:
        runs = []
        for w in doc["windows"]:
            cw = w["cameras"][c]
            if runs and runs[-1]["offsets"] == ([] if cw["offset"] is None else [cw["offset"]]):
                runs[-1]["last_window"] = w["index"]
                runs[-1]["end"] = w["span"][1]
                runs[-1]["windows"][cw["status"]] = runs[-1]["windows"].get(cw["status"], 0) + 1
            else:
                runs.append({"first_window": w["index"], "last_window": w["index"], "start": w["span"][0],
                             "end": w["span"][1], "offsets": [] if cw["offset"] is None else [cw["offset"]],
                             "position": cw.get("position"), "windows": {cw["status"]: 1}, "flags": []})
        for k, r in enumerate(runs):
            if not r["offsets"]:
                r["flags"].append("unresolved")
            if r["windows"].get("manual"):
                r["flags"].append("manual")
            if k and r["offsets"] and runs[k - 1]["offsets"] and r["offsets"] != runs[k - 1]["offsets"]:
                r["flags"].append("step_not_at_break")
            r["label"] = "unresolved" if not r["offsets"] else f"{r['offsets'][0]:+d}"
        out[c] = runs
    return out


def fake_worker(p, mode, out, **kw):
    """What workers/align_worker.py writes: alignment.json, stretches.json, sync_table.npz, timeline.npz, settings,
    library, run. A correction: with_offset over the stretch's windows, which check_correction marks manual with
    vs_solver."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if mode == "propose":
        doc = alignment_doc(PLAN)
    else:
        doc = json.loads(Path(kw["alignment"]).read_text(encoding="utf-8"))
        assert Path(kw["solved"]).name == "alignment.json"
        offset = None if str(kw["offset"]) == "none" else int(kw["offset"])
        for w in doc["windows"]:
            if int(kw["first"]) <= w["index"] <= int(kw["last"]):
                cw = w["cameras"][kw["camera"]]
                cw.update(offset=offset, status="manual" if offset is not None else "unresolved",
                          vs_solver=0.42 if offset is not None else None, note=kw.get("note", ""))
    (out / "alignment.json").write_text(json.dumps(doc), encoding="utf-8")
    (out / "stretches.json").write_text(json.dumps(fake_stretches(doc)), encoding="utf-8")
    for name, value in (("settings.json", doc["settings"]), ("library.json", {"data_management": {"git_commit": "abc"}}),
                        ("run.json", {"mode": mode, "seconds": {"solve": 1.0}})):
        (out / name).write_text(json.dumps(value), encoding="utf-8")
    t = np.arange(int(len(doc["windows"]) * STEP * RATE))
    cams = doc["cameras"]
    native = np.stack([t + (doc["windows"][0]["cameras"][c]["offset"] or 0) for c in cams], axis=1).astype(np.int32)
    np.savez(out / "sync_table.npz", cameras=np.array(cams), aligned_time=t / RATE, native=native)
    np.savez(out / "timeline.npz", cameras=np.array(cams), **{f"frames_{c}": t for c in cams},
             **{f"times_{c}": t / RATE for c in cams})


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


def test_the_page_presents_the_library_stretches(p):
    alignment.propose(p)
    items = alignment.stretches(alignment.gen_dir(p, 1))
    assert [(s["key"], s["kind"], s["offsets"], s["flags"]) for s in items] == [
        ("cam0:0-5", "constant", [0], []), ("cam1:0-3", "constant", [3], []),
        ("cam1:4-5", "constant", [4], ["step_not_at_break"])]
    assert items[1]["windows"] == {"solved": 3, "carried": 1} and items[1]["vs_solver"] is None
    v = alignment.view(p, 1)
    assert v["attention"] == ["cam1:4-5"] and v["flagged"] == 1
    cam1 = v["cameras"][1]
    assert [w[3] for w in cam1["windows"]] == [0, 0, 0, 1, 0, 0] and cam1["stretches"][1]["step"] == 1.0


def test_propose_gates_and_waits_for_the_admin(p):
    g = alignment.propose(p)
    assert g["gen"] == 1 and g["state"] == "proposed" and g["made_by"] == "propose"
    assert [k for k, v in g["gate"].items() if not v["passes"]] == ["cam1:4-5"]
    assert g["summary"]["cam1"] == {"solved": 0.833, "carried": 0.167, "unresolved": 0.0, "manual": 0.0}
    assert alignment.confirmed(p) is None


def test_confirm_the_unflagged_stretches_then_the_flagged_one(p):
    alignment.propose(p)
    g = alignment.confirm(p, 1, None, "boss", {"page": "alignment-all", "note": "on the owner's behalf"})
    assert g["state"] == "proposed" and g["stretches"]["cam1:4-5"]["state"] == "proposed"
    g = alignment.confirm(p, 1, ["cam1:4-5"], "boss", {"moment": 123, "shifts": [-2, 2]})
    assert g["state"] == "confirmed" and alignment.confirmed(p)["gen"] == 1
    said = alignment.statements(p)
    assert [s["stretch"] for s in said] == ["cam0:0-5", "cam1:0-3", "cam1:4-5"]
    assert said[0]["shown"]["note"] == "on the owner's behalf" and said[2]["shown"]["moment"] == 123
    assert said[2]["shown"]["gate"]["flags"] == ["step_not_at_break"] and said[0]["by"] == "boss"


def test_rejected_stretch_blocks_confirmation(p):
    alignment.propose(p)
    g = alignment.reject(p, 1, "cam1:4-5", "boss", "the wrists are off by a frame")
    assert g["state"] == "needs_correction"
    with pytest.raises(alignment.AlignmentError) as e:
        alignment.confirm(p, 1, ["cam1:4-5"], "boss")
    assert e.value.code == "alignment.rejected_stretch"
    with pytest.raises(alignment.AlignmentError) as e:
        alignment.confirm(p, 1, ["cam9:0-1"], "boss")
    assert e.value.code == "alignment.unknown_stretch"


def test_a_correction_is_checked_and_stored_as_a_new_generation(p):
    alignment.propose(p)
    alignment.confirm(p, 1, None, "boss")
    g2 = alignment.correct(p, 1, "cam1:4-5", 3, "boss", {"center": -1})
    assert g2["gen"] == 2 and g2["parent"] == 1 and g2["made_by"] == "correction"
    assert alignment.generation(p, 1)["state"] == "superseded"
    assert list(g2["stretches"]) == ["cam0:0-5", "cam1:0-5"]  # cam1 is one stretch at 3 now
    assert g2["stretches"]["cam0:0-5"]["state"] == "confirmed" and g2["stretches"]["cam0:0-5"]["carried_from"] == 1
    assert g2["stretches"]["cam1:0-5"]["state"] == "proposed" and g2["gate"]["cam1:0-5"]["flags"] == ["manual"]
    corrected = [s for s in alignment.stretches(alignment.gen_dir(p, 2)) if s["key"] == "cam1:0-5"][0]
    assert corrected["vs_solver"] == 0.42 and corrected["windows"] == {"solved": 3, "carried": 1, "manual": 2}
    said = alignment.statements(p)[-1]
    assert said["action"] == "correct" and said["offset_frames"] == 3 and said["new_gen"] == 2 and said["was"] == [4]
    with pytest.raises(alignment.AlignmentError) as e:
        alignment.confirm(p, 1, None, "boss")
    assert e.value.code == "alignment.superseded"
    assert alignment.confirm(p, 2, ["cam1:0-5"], "boss")["state"] == "confirmed"


def test_later_stages_refuse_an_unconfirmed_generation(p):
    r = stages.run_align(p)
    assert r.status == "needs_admin" and r.evidence["generation"] == 1 and r.evidence["flagged"] == ["cam1:4-5"]
    assert p.manifest("align") is None  # not done: nothing downstream runs on it
    assert core.state_of(p, "autofit")["state"] == "blocked"
    alignment.confirm(p, 1, None, "boss")
    alignment.confirm(p, 1, ["cam1:4-5"], "boss")
    r = stages.run_align(p)
    assert r.status == "done" and r.outputs["generation"] == 1
    src = p.source()
    assert src["sync_table"]["generation"] == 1 and "gen_001" in src["sync_table"]["path"]
    assert src["alignment_generation"]["windowed"] is True
    assert (p.inputs / "alignment" / "sync_table.npz").is_file()  # where the old workers read it
    payload = json.loads((p.inputs / "alignment" / "alignment.json").read_text())
    assert payload["nominal_fps"] == RATE and payload["offsets"] == {"cam0": 0, "cam1": 3}


def test_a_generation_from_other_inputs_is_stale(p):
    alignment.propose(p)
    p.write_manifest("detect", {}, Result(outputs={"store": "s2"}), 0.0, {})
    assert alignment.current(p) is None
    with pytest.raises(alignment.AlignmentError) as e:
        alignment.confirm(p, 1, None, "boss")
    assert e.value.code == "alignment.stale_generation"


def test_auto_confirm_only_when_nothing_is_flagged(p, monkeypatch):
    monkeypatch.setattr(config, "ALIGN_AUTO_CONFIRM", True)
    assert alignment.propose(p)["state"] == "proposed"  # cam1's step is flagged: still the admin's
    monkeypatch.setitem(PLAN, "cam1", [(3, "s")] * 6)
    p.write_manifest("detect", {}, Result(outputs={"store": "s3"}), 0.0, {})
    g = alignment.propose(p)
    assert g["state"] == "confirmed"
    assert alignment.statements(p)[-1]["action"] == "auto_confirm" and alignment.statements(p)[-1]["by"] == "gate"


def test_grouping_self_check_against_a_windowed_generation(p):
    alignment.propose(p)
    alignment.confirm(p, 1, None, "boss")
    alignment.confirm(p, 1, ["cam1:4-5"], "boss")
    stages.run_align(p)
    # blocks of 300 s = the whole 180 s recording: cam0 constant & solved -> a flagged block disagrees; cam1 steps
    check = {"cam0": [{"t0": 0, "best_shift": 2, "flag": True}], "cam1": [{"t0": 0, "best_shift": 1, "flag": True}]}
    # (a manual offset would be held like a solved one: stages.alignment_agreement)
    v = stages.alignment_agreement(p, check)
    assert v["disagree"] == [{"camera": "cam0", "t0_s": 0.0, "shift": 2}]
    assert v["per_camera"]["cam1"]["flags"][0]["explained"] is True


def test_self_check_takes_a_half_frame_camera_from_its_stretch(p):
    """A block whose only window holds a half-frame camera at one of its two offsets (a recording's short last
    block) is explained by a shift of one instant, as the library's stretch says; a shift of two is not."""
    alignment.propose(p)
    alignment.confirm(p, 1, None, "boss")
    alignment.confirm(p, 1, ["cam1:4-5"], "boss")
    stages.run_align(p)
    d = alignment.gen_dir(p, 1)
    raw = json.loads((d / "stretches.json").read_text(encoding="utf-8"))
    last = max(r["last_window"] for r in raw["cam0"])
    raw["cam0"] = [{**raw["cam0"][0], "first_window": 0, "last_window": last, "offsets": [0, 1], "flags": []}]
    (d / "stretches.json").write_text(json.dumps(raw), encoding="utf-8")
    one = stages.alignment_agreement(p, {"cam0": [{"t0": 0, "best_shift": -1, "flag": True}]})
    assert one["disagree"] == [] and one["per_camera"]["cam0"]["flags"][0]["explained"] is True
    two = stages.alignment_agreement(p, {"cam0": [{"t0": 0, "best_shift": 2, "flag": True}]})
    assert two["disagree"] == [{"camera": "cam0", "t0_s": 0.0, "shift": 2}]


def _old_format_generation(p, n=3):
    """A generation this code cannot read (an earlier aligner's, as felix's gen_003 was): a per-segment status, no
    stretches; in use by the recording (source.json)."""
    d = alignment.gen_dir(p, n)
    d.mkdir(parents=True)
    segs = {"cam0": {"0": {"state": "confirmed", "by": "local", "at": "2026-11-29T05:40:00+00:00", "statement": 3}},
            "cam1": {"0": {"state": "confirmed", "by": "local", "at": "2026-11-29T05:40:00+00:00", "statement": 4}}}
    status = {"gen": n, "made_by": "correction", "parent": n - 1, "created": "2026-11-29T05:37:30+00:00",
              "inputs_key": alignment.inputs_key(p), "inputs": alignment.inputs_of(p),
              "gate": {"cam0": {"0": {"passes": True, "reasons": []}}, "cam1": {"0": {"passes": False,
                                                                                     "reasons": ["block_residual"]}}},
              "gate_settings": {"frames": 0.5, "min_instants": 100}, "segments": segs, "state": "confirmed",
              "sync_table_sha256": "x", "library": {"data_management": {"git_commit": "3d054b8"}}, "note": None,
              "updated": "2026-11-29T05:40:00+00:00"}
    (d / "status.json").write_text(json.dumps(status), encoding="utf-8")
    for name in ("proposal.json", "verification.json", "segments.json", "settings.json", "library.json"):
        (d / name).write_text("{}", encoding="utf-8")
    np.savez(d / "sync_table.npz", cameras=np.array(["cam0", "cam1"]), aligned_time=np.arange(10) / 10.,
             native=np.stack([np.arange(10), np.arange(10) + 3], axis=1).astype(np.int32))
    with open(alignment.statements_path(p), "a", encoding="utf-8") as fh:
        for i, cam in ((3, "cam0"), (4, "cam1")):
            fh.write(json.dumps({"id": i, "ts": "2026-11-29T05:40:00+00:00", "by": "local", "action": "confirm",
                                 "gen": n, "camera": cam, "segment": 0,
                                 "shown": {"note": "on the owner's behalf"}}) + "\n")
    p.update_source(sync_table={"path": str(d / "sync_table.npz"), "generation": n},
                    alignment_generation={"generation": n, "dir": str(d)})


def test_generations_it_cannot_read_are_set_aside_and_it_starts_at_one(p):
    _old_format_generation(p)
    r = stages.run_align(p)
    assert r.status == "needs_admin" and r.evidence["generation"] == 1
    aside = list((p.dir / "replaced").glob("*/alignment"))
    assert len(aside) == 1 and (aside[0] / "gen_003" / "status.json").is_file()
    assert (aside[0] / "statements.jsonl").is_file() and [g["gen"] for g in alignment.generations(p)] == [1]
    assert alignment.statements(p) == []  # a fresh log for the new generations; the old one moved with them
    assert "replaced" in p.source()["sync_table"]["path"]  # what the State was made with: still found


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

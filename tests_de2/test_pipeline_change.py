"""A new alignment generation on a workspace that already has a State (de2.pipeline.change), the group stage's refusal
to regroup over human statements, and publication's write-back against temporary stores (de2.pipeline.writeback)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from de2.pipeline import alignment, change, core, stages, writeback
from de2.pipeline.core import Pipeline, Result
from synthetic import FPS_MULT, make_tiny

NAME = "rec_20250101000000_20250101010000"
T = 40


def _table(path: Path, shift_cam1: int) -> dict:
    t = np.arange(T)
    native = np.stack([t * FPS_MULT, (t + shift_cam1) * FPS_MULT + 1], axis=1)
    native[native < 0] = -1
    np.savez(path, cameras=np.array(["cam0", "cam1"]), native=native.astype(np.int32), aligned_time=t / 10.0)
    return {"path": str(path), "sha256": core.file_sha256(path)}


@pytest.fixture
def ws(tmp_path):
    from data_engine.dataset import Camera, Dataset, Part
    st, dets = make_tiny(tmp_path, [(0, 0, 30), (1, 0, 30)], name=NAME)
    p = Pipeline(NAME, tmp_path)
    p.dir.mkdir(parents=True)
    p.set_options()
    ds = Dataset(NAME, "rec", "20250101000000", "20250101010000")
    for c in ("cam0", "cam1"):
        ds.cameras[c] = Camera(camera_id=c, calibration_id=None, width=100, height=80, fps=30.0,
                               parts=[Part("x.mp4", 0, 200, True)], issues=[], notes=[])
    p.inputs.mkdir(parents=True, exist_ok=True)
    ds.save(p.dataset_json)
    old = _table(p.inputs / "old.npz", 0)
    p.update_source(sync_table=old, dataset_json={"path": str(p.dataset_json)})
    return p, st, dets


def test_no_pending_generation_means_nothing_to_do(ws):
    p, st, dets = ws
    assert change.plan(p)["needed"] is False


def test_without_statements_a_regroup_from_scratch_is_offered(ws):
    p, st, dets = ws
    p.use_source(sync_table=_table(p.inputs / "new.npz", 1))  # no statements: the source is updated directly
    assert "pending" not in p.source() or not p.source()["pending"]
    p.update_source(pending={"sync_table": p.source()["sync_table"]})
    out = change.plan(p)
    assert out["needed"] and out["choice"] == "regroup" and out["human_statements"] == 0
    assert out["detections_moving"] > 0 and "regroup" in out["cost"]


def test_with_statements_new_inputs_wait_as_pending_and_the_group_stage_refuses(ws):
    p, st, dets = ws
    st.say_same([dets[0][3]], [dets[1][3]], "ana")
    p.use_source(sync_table=_table(p.inputs / "new.npz", 1))
    assert p.source()["pending"]["sync_table"]["path"].endswith("new.npz")
    assert p.source()["sync_table"]["path"].endswith("old.npz")  # what the State was timed with
    r = stages.run_group(p)
    assert r.status == "failed" and r.message.startswith("pipeline.regroup_refused")
    out = change.plan(p)
    assert out["choice"] == "rebase" and out["human_statements"] == 1
    assert [s["author"] for s in out["moved_statements"]] == ["ana"]
    assert out["moved_statements"][0]["cameras"] == ["cam1"]


def test_rebase_retimes_detections_keeps_statements_and_reconciles(ws, monkeypatch):
    p, st, dets = ws
    o = st.say_same([dets[0][3]], [dets[1][3]], "ana")
    before = st.statements()
    p.use_source(sync_table=_table(p.inputs / "new.npz", 1))
    calls = []
    from de2 import reconcile
    from de2.geometry3d import Geometry
    monkeypatch.setattr(reconcile, "plan", lambda s, scope=None, progress=None: calls.append("plan") or "PLAN")
    monkeypatch.setattr(reconcile, "apply", lambda s, plan, author, ident=None: calls.append(("apply", plan, author)) or
                        {"id": "r1", "accepted": [], "effect": {}})
    monkeypatch.setattr(Geometry, "of", classmethod(lambda cls, s: None))
    out = change.run(p, apply=True, author="boss")
    assert out["choice"] == "rebase" and out["result"]["retimed"] > 0
    assert calls == ["plan", ("apply", "PLAN", "generation:boss")]
    t = np.asarray(st.det["t"])
    cam1 = np.asarray(st.det["cam"]) == 1
    frames = np.asarray(st.det["frame"])
    assert (t[cam1] == (frames[cam1] - 1) // FPS_MULT - 1).all()  # cam1 one instant earlier on the new table
    assert p.source()["sync_table"]["path"].endswith("new.npz") and not p.source().get("pending")
    assert [s["id"] for s in st.statements()] == [s["id"] for s in before]  # statements untouched
    assert st.evidence(o.evidence_id)["status"] == "applied"
    st.verify()


# --------------------------------------------------------------------------- publication's write-back
def _confirmed_generation(p, monkeypatch):
    from test_pipeline_alignment import fake_worker
    monkeypatch.setattr(alignment, "_worker", fake_worker)
    for stage, out in (("ingest", {"dataset_json": "d1"}), ("detect", {"store": "s1"}),
                       ("calibration", {"calibration": "c1"})):
        p.write_manifest(stage, {}, Result(outputs=out), 0.0, {})
    alignment.propose(p)
    alignment.confirm(p, 1, None, "boss", {"note": "checked on the page"})
    g = alignment.confirm(p, 1, ["cam1:4-5"], "boss")
    alignment.activate(p, g)


def test_writeback_refuses_without_a_confirmed_generation_and_the_real_store(ws, tmp_path, monkeypatch):
    p, st, dets = ws
    st.close()
    with pytest.raises(writeback.Refused) as e:
        writeback.plan(p)
    assert e.value.code == "writeback.no_alignment"
    from de2 import dm_adapter
    reader = dm_adapter.DMStore(None, real=True, writable=False)  # the real store, opened for reading (no call made)
    with pytest.raises(writeback.Refused) as e:
        writeback.write_back(p, reader, real=True)
    assert e.value.code == "writeback.real_store"
    with pytest.raises(writeback.Refused) as e:
        writeback.write_back(p, dm_adapter.DMStore(None, real=True, writable=True))  # not publication's own call
    assert e.value.code == "writeback.real_store"


def test_writeback_into_a_temporary_label_store(tmp_path, monkeypatch):
    """data_management's one call (alignment_record.save_confirmed) in its interpreter, into a temporary store."""
    p = Pipeline(NAME, tmp_path)
    p.dir.mkdir(parents=True)
    p.set_options()
    _confirmed_generation(p, monkeypatch)
    plan = writeback.plan(p)
    assert plan["generation"] == 1 and plan["confirmed_by"] == "boss" and plan["calibration"] is None
    assert plan["alignment"].endswith("alignment.json") and plan["notes"] == "checked on the page"
    assert plan["evidence"]["de2_generation"] == 1 and len(plan["evidence"]["statements"]) == 3
    from data_engine.config import load_site
    if not Path(load_site().interpreter("data_management")).is_file():
        pytest.skip("data_management's interpreter is not here")
    from de2 import dm_adapter
    store = tmp_path / "labels"
    out = writeback.write_back(p, dm_adapter.DMStore(store, real=False, calibration_root=tmp_path / "cal"))
    written = Path(out["written"]["alignment_set"])
    assert store.resolve() in written.resolve().parents and out["written"]["calibration"] is None
    data = json.loads(next((store / "data").rglob("alignment.json")).read_text(encoding="utf-8"))
    assert data["offsets"] == {"cam0": 0, "cam1": 3} and data["review"]["status"] == "human_confirmed"
    assert data["review"]["confirmed_by"] == "boss" and data["review"]["evidence"]["de2_generation"] == 1
    assert len(data["review"]["windows"]) == 6 and data["checkpoints"]


def test_publication_is_still_refused():
    from de2 import publish
    with pytest.raises(publish.Refused):
        publish.publish(None)


def test_a_regroup_over_human_statements_needs_the_explicit_discard(ws, monkeypatch, tmp_path):
    import sqlite3
    from de2 import grouping
    from de2.grouping import inputs as ginputs
    p, st, dets = ws
    st.say_same([dets[0][3]], [dets[1][3]], "ana")
    st.close()
    r = stages.run_group(p)
    assert r.status == "failed" and r.message.startswith("pipeline.regroup_refused") and "--discard-statements" in r.message

    def fake_group(inputs, workspace, log=print):  # the native grouping, made small: a fresh state, no statements
        made, _ = make_tiny(workspace.root.parent, [(0, 0, 30), (1, 0, 30)], name=workspace.dataset)
        made.close()
        return {"result": {"identities": 2, "identities_2plus_tracklets": 0, "tracklets": 2}, "partition": {},
                "rules": {}, "timings": {"total_s": 0.1}, "alignment": {}}
    monkeypatch.setattr(ginputs, "from_pipeline", lambda pp: None)
    monkeypatch.setattr(grouping, "group", fake_group)
    monkeypatch.setattr(stages, "alignment_agreement", lambda pp, check: {"per_camera": {}, "disagree": []})
    core.write_json(p.discard_path, {"by": "owner via orchestrator", "note": "just playing around", "at": core.now()})
    r = stages.run_group(p)
    assert r.status == "done"
    from de2.state import State
    assert State.open(p.ws).statements() == []  # gone from the new state
    old = next((p.dir / "replaced").glob("*/state.sqlite3"))
    conn = sqlite3.connect(f"file:{old.as_posix()}?mode=ro", uri=True)
    try:
        assert conn.execute("SELECT COUNT(*) FROM evidence WHERE source='human'").fetchone()[0] == 1  # recoverable
    finally:
        conn.close()
    log = p.log_path("group").read_text(encoding="utf-8")
    assert "discarding 1 human statement(s) on the instruction of owner via orchestrator" in log
    assert "just playing around" in log and not p.discard_path.exists()


def test_discard_statements_needs_by_and_note(tmp_path):
    from de2 import cli
    assert cli.main(["new", "x_1_2", "--data-root", str(tmp_path), "--from", "group", "--discard-statements"]) == 2

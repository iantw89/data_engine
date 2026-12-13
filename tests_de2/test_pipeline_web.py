"""The pipeline's admin routes (de2/web/api_admin.py): admins only; a recording being prepared is invisible to
labelers (also the one assigned to it) and listed for admins as preparing; the alignment confirmation through the
page's route. Throwaway accounts in a temporary data root."""
from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from de2.pipeline import alignment, core
from de2.pipeline.core import Pipeline, Result
from de2.web.app import create_app
from accounts import accounts, login
from synthetic import make_tiny
from test_pipeline_alignment import fake_worker

PASSWORD = "correct horse battery"
POST = {"X-Requested-With": "de2"}
NAME = "rec_20250101000000_20250101010000"


@pytest.fixture()
def data(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(alignment, "_worker", fake_worker)
    root = tmp_path / "data"
    root.mkdir()
    with accounts(root) as book:
        book.add_user("boss", PASSWORD, "admin")
        book.add_user("ana", PASSWORD, "labeler")
        book.assign(NAME, "ana", by="boss")
    st, _ = make_tiny(root, [(0, 0, 20), (1, 0, 20)], name=NAME)
    st.close()
    p = Pipeline(NAME, root)
    p.dir.mkdir(parents=True)
    p.set_options(no_reid=True)
    for stage, out in (("ingest", {"dataset_json": "d1"}), ("detect", {"store": "s1"}),
                       ("calibration", {"calibration": "c1"})):
        p.write_manifest(stage, {}, Result(outputs=out), 0.0, {})
    return root


def client(root: Path, who: str) -> TestClient:
    c = TestClient(create_app(root), follow_redirects=False)
    assert login(c, who).status_code == 200
    return c


def test_labelers_get_403_on_every_pipeline_route(data):
    ana = client(data, "ana")
    for path in ("pipeline", "alignment", "calibration", "change", "alignment/job"):
        r = ana.get(f"/api/r/{NAME}/admin/{path}")
        assert r.status_code == 403 and r.json()["code"] == "auth.admin_only", path
    r = ana.post(f"/api/r/{NAME}/admin/alignment/confirm", json={"gen": 1, "items": None}, headers=POST)
    assert r.status_code == 403
    r = ana.post(f"/api/r/{NAME}/admin/pipeline/continue", headers=POST)
    assert r.status_code == 403


def test_a_preparing_recording_is_invisible_to_labelers_and_listed_for_admins(data):
    ana, boss = client(data, "ana"), client(data, "boss")
    assert ana.get("/api/recordings").json()["recordings"] == []
    assert ana.get(f"/api/r/{NAME}/summary").status_code == 404
    assert ana.get(f"/api/r/{NAME}/people").status_code == 404
    items = boss.get("/api/recordings").json()["recordings"]
    assert len(items) == 1 and items[0]["dataset"] == NAME and items[0]["preparing"]["stage"] is not None
    assert boss.get(f"/api/r/{NAME}/summary").status_code == 404  # no State routes until it is ready
    st = boss.get(f"/api/r/{NAME}/admin/pipeline").json()
    assert not st["ready"] and [r["stage"] for r in st["stages"]][0] == "ingest"
    assert "detections_from" not in st["options"]  # no paths on the page's data
    core.write_json(Pipeline(NAME, data).ready_path, {"ready": core.now()})
    assert [r["dataset"] for r in ana.get("/api/recordings").json()["recordings"]] == [NAME]
    assert ana.get(f"/api/r/{NAME}/summary").status_code == 200
    assert "appearance" not in ana.get("/api/recordings").json()["recordings"][0]  # admins only
    seen = []
    for _ in range(100):  # made in the background ("checking"), then from its cache (de2.embed.status)
        seen.append(boss.get("/api/recordings").json()["recordings"][0]["appearance"]["state"])
        if seen[-1] != "checking":
            break
        time.sleep(0.05)
    assert seen[-1] == "missing", seen


def test_admin_confirms_the_alignment_through_the_page_routes(data):
    p = Pipeline(NAME, data)
    alignment.propose(p)
    boss = client(data, "boss")
    view = boss.get(f"/api/r/{NAME}/admin/alignment").json()
    assert view["generation"]["state"] == "proposed" and [c["camera"] for c in view["cameras"]] == ["cam0", "cam1"]
    assert view["attention"] == ["cam1:4-5"] and view["flagged"] == 1
    cam1 = view["cameras"][1]
    assert len(cam1["windows"]) == 6 and cam1["windows"][3][3] == 1  # carried
    assert [s["key"] for s in cam1["stretches"]] == ["cam1:0-3", "cam1:4-5"]
    r = boss.post(f"/api/r/{NAME}/admin/alignment/confirm",
                  json={"gen": 1, "stretches": None, "shown": {"page": "alignment-all", "note": "orchestrator"}},
                  headers=POST)
    assert r.status_code == 200 and r.json()["generation"]["state"] == "proposed"  # the flagged one waits
    r = boss.post(f"/api/r/{NAME}/admin/alignment/reject",
                  json={"gen": 1, "stretch": "cam1:4-5", "reason": "off"}, headers=POST)
    assert r.json()["generation"]["state"] == "needs_correction"
    r = boss.post(f"/api/r/{NAME}/admin/alignment/confirm", json={"gen": 1, "stretches": ["cam1:4-5"]}, headers=POST)
    assert r.status_code == 409 and r.json()["code"] == "alignment.rejected_stretch"
    r = boss.post(f"/api/r/{NAME}/admin/alignment/confirm", json={"gen": 9, "stretches": None}, headers=POST)
    assert r.status_code == 409 and r.json()["code"] == "alignment.unknown_generation"
    r = boss.get(f"/api/r/{NAME}/admin/alignment/check", params={"gen": 1, "stretch": "cam7:0-1"})
    assert r.status_code == 409 and r.json()["code"] == "alignment.unknown_stretch"
    said = alignment.statements(p)
    assert said[0]["by"] == "boss@example.com" and said[0]["shown"]["note"] == "orchestrator"


def test_every_error_code_of_the_pipeline_routes_has_text(data):
    import json
    from de2.web.app import STATIC
    catalog = json.loads((STATIC / "i18n.json").read_text(encoding="utf-8"))
    for code in ("pipeline.unknown", "pipeline.busy", "pipeline.job_running", "pipeline.job_failed",
                 "alignment.unknown_generation", "alignment.unknown_stretch", "alignment.superseded",
                 "alignment.stale_generation", "alignment.rejected_stretch", "alignment.not_confirmed",
                 "calibration.bad_choice", "calibration.unknown_camera", "calibration.no_correction",
                 "calibration.not_confirmed"):
        assert set(catalog[code]) == {"en", "es"}, code

def _ready(root: Path):
    p = Pipeline(NAME, root)
    core.write_json(p.ready_path, {"ready": core.now()})
    return p


def test_the_server_releases_a_recording_the_pipeline_rebuilds_and_reopens_it_when_ready(data):
    import os
    from de2.pipeline import stages
    from de2.state import State
    p = _ready(data)
    ana = client(data, "ana")
    assert ana.get(f"/api/r/{NAME}/people").status_code == 200  # the server has the State open now
    key = str(p.root.resolve())
    assert key in State._instances
    core.write_json(p.rebuild_path, {"since": core.now(), "pid": os.getpid(), "stage": "group"})
    r = ana.get(f"/api/r/{NAME}/people")
    assert r.status_code == 409 and r.json()["code"] == "recording.preparing"
    assert key not in State._instances and p.released_path.is_file()  # let go of the files, said so
    stages.remove_state(p)  # the pipeline can move them now (no sharing violation)
    assert not p.ws.db.exists() and list((p.dir / "replaced").glob("*/state.sqlite3"))
    st, _ = make_tiny(data, [(0, 0, 30), (1, 0, 30)], name=NAME)  # the regroup's new state
    st.close()
    p.rebuild_path.unlink()
    p.released_path.unlink()
    core.write_json(p.ready_path, {"ready": core.now()})
    assert ana.get(f"/api/r/{NAME}/people").status_code == 200  # reopened by itself, no restart


def test_the_periodic_check_releases_a_recording_nobody_asks_for(data):
    import os
    from de2.state import State
    from de2.web import app as web
    p = _ready(data)
    State.open(p.ws)
    images = web.Images(data)
    core.write_json(p.rebuild_path, {"since": core.now(), "pid": os.getpid(), "stage": "group"})
    assert web.release_rebuilding(data, images) == [NAME]
    assert str(p.root.resolve()) not in State._instances


@pytest.mark.skipif(__import__("os").name != "nt", reason="a file held open blocks a move only on Windows")
def test_the_group_stage_names_who_holds_the_files_instead_of_failing_on_a_sharing_violation(data, monkeypatch):
    from de2 import config
    from de2.pipeline import stages
    p = _ready(data)
    monkeypatch.setitem(config.__dict__, "PIPELINE_RELEASE_TIMEOUT_S", 1)
    with open(p.ws.db, "rb"):  # another process holding the state (a server of older code)
        with pytest.raises(RuntimeError) as e:
            stages.remove_state(p)
    assert str(e.value).startswith("pipeline.files_held: state.sqlite3") and "restarted once" in str(e.value)


def test_align_confirm_from_the_command_line_logs_the_same_statement(data):
    from de2 import cli
    p = Pipeline(NAME, data)
    alignment.propose(p)
    assert cli.main(["align-confirm", NAME, "--data-root", str(data), "--by", "orchestrator",
                     "--note", "the owner asked to use the generated alignment"]) == 0
    assert alignment.generation(p, 1)["state"] == "proposed"  # as the page: the flagged stretch waits
    assert cli.main(["align-confirm", NAME, "--data-root", str(data), "--by", "orchestrator", "--note", "same",
                     "--all"]) == 0
    g = alignment.generation(p, 1)
    assert g["state"] == "confirmed"
    said = alignment.statements(p)
    assert all(s["action"] == "confirm" and s["by"] == "orchestrator" and s["shown"]["page"] == "command line"
               for s in said)
    assert said[0]["shown"]["note"] == "the owner asked to use the generated alignment"

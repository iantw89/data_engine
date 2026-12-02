"""The boundary with data_management (docs/REDESIGN.md "Boundary with data_management"; de2.dm_adapter, dm_migrate).

Unit tests run against the in-process fake of the adapter's interface (FakeStore); ``test_real_data_management_*`` run
data_management's own code in its interpreter on TEMPORARY stores (never its real ones). No model, no GPU."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from de2 import config, dm_adapter, dm_migrate
from de2.pipeline import calibration, core, stages
from de2.pipeline.core import Pipeline, Result

ROOT = Path(__file__).resolve().parents[1]
DS = "rec_20250101000000_20250101010000"


def _cal(path: Path, rvec=(0.0, 0.0, 0.0), note: dict | None = None, cameras=("0", "1")) -> Path:
    data = {"padding": [0, 160], "scale": 1.0, "output_resolution": [1280, 960], "world_units": "inches",
            "cameras": {c: {"K": [[1000, 0, 640], [0, 1000, 640], [0, 0, 1]], "D": [0.0] * 5, "rvec": list(rvec),
                            "tvec": [0.0, 0.0, 100.0]} for c in cameras}}
    if note is not None:
        data["data_engine"] = note
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return path


@pytest.fixture
def store(tmp_path):
    s = dm_adapter.FakeStore(tmp_path / "dm")
    s.register_calibration(DS, _cal(tmp_path / "src" / "v1.json"), "v1", {"by": "test"}, datasets=[])
    s.register_calibration(DS, _cal(tmp_path / "src" / "v2.json", rvec=(0.01, 0, 0)), "v2", {"by": "test"},
                           base_version="v1", cameras_overridden=["0", "1"])
    s.activate_calibration(DS, "v2", "test", "per-date poses")
    return s


# --------------------------------------------------------------------------- resolve, copy, verify
def test_materialize_copies_the_version_and_verifies_it_by_sha(store, tmp_path):
    d = dm_adapter.materialize(store, DS + "@tag", None, tmp_path / "data")  # the active one, by dataset id
    assert d["version"] == "v2" and d["dataset"] == DS and d["base_version"] == "v1"
    assert Path(d["path"]).parent == tmp_path / "data" / "_dm_cache" / "calibrations"
    assert Path(d["path"]).name == d["sha256"] + ".json" and dm_adapter._sha256(Path(d["path"])) == d["sha256"]
    assert dm_adapter.calibration_file(d) == Path(d["path"])
    v1 = dm_adapter.materialize(store, DS, "v1", tmp_path / "data")
    assert v1["version"] == "v1" and v1["sha256"] != d["sha256"]
    with pytest.raises(dm_adapter.StoreError) as e:
        dm_adapter.materialize(store, DS, "nope", tmp_path / "data")
    assert e.value.code == "dm.unknown_version"


def test_a_hash_mismatch_is_refused_never_used(store, tmp_path):
    d = dm_adapter.materialize(store, DS, "v1", tmp_path / "data")
    Path(d["path"]).write_text(Path(d["path"]).read_text() + " ")  # the cached copy edited
    with pytest.raises(dm_adapter.StoreError) as e:
        dm_adapter.calibration_file(d)
    assert e.value.code == "dm.hash_mismatch"
    # a missing copy is fetched again through data_management and checked against the recorded sha256
    Path(d["path"]).unlink()
    assert dm_adapter.calibration_file(d, store=store) == Path(d["path"])
    wrong = dict(d, sha256="0" * 64)
    Path(d["path"]).unlink()
    with pytest.raises(dm_adapter.StoreError) as e:
        dm_adapter.calibration_file(wrong, store=store)
    assert e.value.code == "dm.hash_mismatch"
    # data_management's own file not its sha256: refused on copy
    stored = store.root / "calibrations" / "v2.json"
    stored.write_text(stored.read_text() + "\n")
    with pytest.raises(dm_adapter.StoreError) as e:
        dm_adapter.materialize(store, DS, "v2", tmp_path / "other")
    assert e.value.code == "dm.hash_mismatch"


def test_a_file_matches_its_version_by_bytes_or_by_content_without_the_note(store, tmp_path):
    same = tmp_path / "same.json"
    shutil.copyfile(store.root / "calibrations" / "v1.json", same)
    assert dm_adapter.match_version(store, DS, same)["match"] == "sha256"
    noted = _cal(tmp_path / "noted.json", note={"source": "x", "cameras": {}})
    m = dm_adapter.match_version(store, DS, noted)
    assert m["version"] == "v1" and m["match"] == "content" and m["file_sha256"] == dm_adapter._sha256(noted)
    assert m["sha256"] == store.calibration_file(DS, "v1")["sha256"] != m["file_sha256"]
    assert dm_adapter.match_version(store, DS, _cal(tmp_path / "other.json", rvec=(0.5, 0, 0))) is None


def test_dataset_id_is_the_one_mapping():
    assert dm_adapter.dataset_id("golden_20250505071549_20250505080000@refix") == "golden_20250505071549_20250505080000"
    assert dm_adapter.dataset_id("felix_20251222153033_20251222163044") == "felix_20251222153033_20251222163044"


# --------------------------------------------------------------------------- migration
def _recording(root: Path, name: str, cal: Path, pipeline_base: Path | None = None) -> Path:
    ws = root / name
    ws.mkdir(parents=True)
    desc = {"path": str(cal), "sha256": dm_adapter._sha256(cal)}
    (ws / "source.json").write_text(json.dumps({"calibration": desc, "dataset_json": {"path": "x"}}), encoding="utf-8")
    if pipeline_base is not None:
        d = ws / "inputs" / "calibration"
        d.mkdir(parents=True)
        (d / "decision.json").write_text(json.dumps({"base": {"source": "default", "path": str(pipeline_base)},
                                                     "cameras": {}}), encoding="utf-8")
    return ws


def test_migration_dry_run_then_apply_is_idempotent_and_keeps_the_files_own_hash(store, tmp_path):
    data = tmp_path / "_next_scratch"
    noted = _cal(tmp_path / "old" / "calibration.json", note={"source": "v1.json"})
    exact = tmp_path / "v1_copy.json"
    shutil.copyfile(store.root / "calibrations" / "v1.json", exact)
    lone = _cal(tmp_path / "lone.json", rvec=(0.3, 0, 0))
    a = _recording(data, DS + "@refix", noted)
    b = _recording(data, DS, noted, pipeline_base=exact)
    c = _recording(data, "rec_20250102000000_20250102010000", lone)
    before = {p: (p / "source.json").read_text() for p in (a, b, c)}

    dry = dm_migrate.run(data, store, apply=False)
    assert sorted(dry["to_rewrite"]) == sorted([a.name, b.name]) and not dry["nothing_to_do"]
    assert [u["recording"] for u in dry["unregistered"]] == [c.name]
    assert {p: (p / "source.json").read_text() for p in (a, b, c)} == before  # a dry run writes nothing
    assert not (data / "_dm_cache").exists()

    done = dm_migrate.run(data, store, apply=True)
    assert sorted(done["to_rewrite"]) == sorted([a.name, b.name])
    src = json.loads((a / "source.json").read_text())
    cal = src["calibration"]
    v1 = store.calibration_file(DS, "v1")
    assert cal["version"] == "v1" and cal["sha256"] == v1["sha256"] and cal["match"] == "content"
    assert cal["file_sha256"] == dm_adapter._sha256(noted) and cal["file_path"] == str(noted)
    assert dm_adapter.calibration_file(cal) == Path(cal["path"])  # the verified local copy
    assert src["calibration_file_before_dm"]["calibration"]["path"] == str(noted)
    assert (a / "source.json.before_dm").is_file()
    dec = json.loads((b / "inputs" / "calibration" / "decision.json").read_text())
    assert dec["base"]["version"] == "v1" and dec["base"]["source"] == "data_management" and dec["base_before_dm"]
    assert (c / "source.json").read_text() == before[c]  # unregistered: left as it is, reported

    again = dm_migrate.run(data, store, apply=True)
    assert again["nothing_to_do"] and again["to_rewrite"] == []
    assert all(r["source"]["calibration"]["state"] in ("already", "unregistered") for r in again["recordings"])
    assert json.loads((a / "source.json").read_text()) == src
    # migrating keeps the positions memo: it was computed with the same calibration
    from de2.geometry3d import memo_identity
    assert memo_identity(src) == src["calibration_file_before_dm"]["calibration"]


def test_the_migration_never_writes_data_management(store, tmp_path):
    data = tmp_path / "_next_scratch"
    _recording(data, DS, _cal(tmp_path / "x.json", note={"source": "v1.json"}))
    snapshot = {p: p.read_bytes() for p in store.root.rglob("*") if p.is_file()}
    dm_migrate.run(data, store, apply=True)
    assert {p: p.read_bytes() for p in store.root.rglob("*") if p.is_file()} == snapshot


# --------------------------------------------------------------------------- no data path of data_management in de2
# What de2 and the old-engine code it calls must not name: data_management's data directory (labels, calibrations,
# catalogue), the recordings root, cvat_labeling's calibration files, Autofit's camera registry.
FORBIDDEN = [
    (r"""data_management["')\s]*\s*/\s*["']data["']""", "a path into data_management's data directory"),
    (r"""["']data["']\s*/\s*["'](?:labels|calibrations|catalog)""", "a path into data_management's data directory"),
    (r"data[\/]+(?:labels|calibrations)[\/]", "a path into data_management's data directory"),
    (r"calibrations[\/]+_versions", "data_management's calibration store layout"),
    (r"cvat_labeling_data[^\n]*calibration", "a cvat_labeling calibration file"),
    (r"pseudo3d_\d+[\/]+calibration", "a cvat_labeling calibration file"),
    (r"FitnessData[\/]+Reolink", "the recordings root (data_management finds the videos)"),
    (r"video_root", "the recordings root (data_management finds the videos)"),
    (r"CAMERA_REGISTRY|camera_registry|INSTALLED_CALIBRATION", "Autofit's camera registry"),
    (r"""site\[\s*["']calibration["']\s*\]|load_site\(\)\[\s*["']calibration["']""", "the old site calibration file"),
]
# the old-engine code de2 runs or imports for the boundary (workers in other interpreters, the calibration helpers)
OLD_CODE = ["src/data_engine/config.py", "src/data_engine/workers/ingest_dm.py",
            "src/data_engine/workers/calibration_dm.py", "src/data_engine/workers/autofit_tracks.py",
            "src/data_engine/workers/publish_dm.py", "src/data_engine/geometry.py", "src/data_engine/dataset.py"]
ALLOWED = {  # (file, pattern): why it may stay
    ("src/data_engine/workers/ingest_dm.py", "video_root"): "the old engine's stages pass a folder; de2 never does",
    ("src/data_engine/workers/calibration_dm.py", "video_root"): "the old engine's stages pass a folder; de2 never does",
}


def _scan(files):
    found = []
    for f in files:
        rel = f.relative_to(ROOT).as_posix() if ROOT in f.parents else f.name
        for n, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            for pat, why in FORBIDDEN:
                if re.search(pat, line) and not any(rel == a and k in line for a, k in ALLOWED):
                    found.append(f"{rel}:{n}: {why}: {line.strip()[:140]}")
    return found


def test_no_path_into_data_management_cvat_calibrations_or_the_registry():
    files = sorted((ROOT / "src" / "de2").rglob("*.py")) + [ROOT / f for f in OLD_CODE if (ROOT / f).is_file()]
    assert _scan(files) == []


def test_the_scan_finds_what_it_looks_for(tmp_path):
    bad = tmp_path / "probe.py"
    bad.write_text('x = load_site().repo("data_management") / "data" / "labels"\n'
                   'y = r"C:\\cvat_labeling_data\\2025\\pseudo3d_20261031\\calibration\\v5.json"\n'
                   'z = site["video_root"]\n', encoding="utf-8")
    assert len(_scan([bad])) >= 3


# --------------------------------------------------------------------------- pipeline stages: what workers are told
@pytest.fixture
def pipe(tmp_path, monkeypatch, store):
    from data_engine.dataset import Camera, Dataset, Part
    monkeypatch.setattr(config, "PUBLISH_STORE_KIND", "fake")
    monkeypatch.setattr(config, "PUBLISH_STORE_ROOT", store.root)
    monkeypatch.setattr(dm_adapter, "interpreter", lambda: Path("C:/dm/python.exe"))
    p = Pipeline(DS, tmp_path / "data")
    p.dir.mkdir(parents=True)
    p.set_options()
    ds = Dataset(DS, "rec", "20250101000000", "20250101010000")
    for c, cid in (("cam0", "0"), ("cam1", "1")):
        ds.cameras[c] = Camera(camera_id=c, calibration_id=cid, width=100, height=80, fps=10.0,
                               parts=[Part("x.mp4", 0, 50, True)], issues=[], notes=[])
    p.inputs.mkdir(parents=True, exist_ok=True)
    ds.save(p.dataset_json)
    return p


def _capture(monkeypatch, module):
    calls = []

    def fake(cmd, log, timeout, **kw):
        calls.append({"cmd": [str(c) for c in cmd], "env": kw.get("env")})
        return 0, ""
    monkeypatch.setattr(module, "run_process", fake)
    return calls


def test_the_mount_check_is_given_the_dataset_and_version_not_a_file(pipe, monkeypatch):
    calls = _capture(monkeypatch, calibration)
    with pytest.raises(RuntimeError):  # the fake worker writes nothing: the stage fails after the call
        calibration.check(pipe)
    cmd = calls[0]["cmd"]
    assert cmd[0].endswith("python.exe") and "calibration_dm.py" in cmd[1]
    i = cmd.index("--calibration-version")
    assert cmd[i + 1] == "v2" and cmd[cmd.index("--dataset") + 1] == DS
    assert "--calibration" not in cmd and "--video-root" not in cmd
    # the first run pins the dataset's active version; a later change of the active version does not move it
    core.write_json(calibration.folder(pipe) / "decision.json", {"base": {"version": "v2", "sha256": "x"},
                                                                 "cameras": {}})
    dm = dm_adapter.FakeStore(config.PUBLISH_STORE_ROOT)
    dm.activate_calibration(DS, "v1", "test", "back")
    assert calibration.base_of(pipe)["version"] == "v2"
    core.write_json(calibration.folder(pipe) / "decision.json", {"base": {"source": "default", "path": "x.json"},
                                                                 "cameras": {}})
    with pytest.raises(RuntimeError, match="pipeline.calibration_unmigrated"):
        calibration.base_of(pipe)


def test_a_camera_the_version_overrides_is_offered_no_correction(pipe):
    base = dm_adapter.materialize(dm_adapter.reader(), DS, "v2", pipe.data_root)
    cams = {"cam0": {"status": "shifted", "calibration_id": "0", "median_shift_px": 4.0, "rotation_deg": 0.3,
                     "residual_px": 0.4, "corrected_rvec": [0.1, 0, 0], "corrected_tvec": [0, 0, 1]},
            "cam1": {"status": "unchanged", "calibration_id": "1", "median_shift_px": 0.2}}
    calibration.folder(pipe).mkdir(parents=True, exist_ok=True)
    (calibration.folder(pipe) / "mount_check.json").write_text(json.dumps({"cameras": cams}))
    checked = {"base": {"source": "data_management", **base, "cameras_overridden": ["0"]},
               "mount_check": {"cameras": cams}, "mount_check_sha256": "m1"}
    value = calibration.propose(pipe, checked)
    cam0 = value["cameras"]["cam0"]
    assert cam0["correction_available"] is False and "rotate the camera twice" in cam0["reason"]
    assert cam0["state"] == "proposed"  # still the admin's decision
    with pytest.raises(calibration.CalibrationError):
        calibration.confirm(pipe, "cam0", "use_corrected", "boss")
    value = calibration.confirm(pipe, "cam0", "use_standard", "boss")
    path, desc = calibration.write_calibration(pipe, value)
    assert desc["version"] == "v2" and desc["sha256"] == base["sha256"] and not desc.get("candidate")


def test_a_decision_that_changes_a_camera_is_a_candidate_until_published(pipe):
    base = dm_adapter.materialize(dm_adapter.reader(), DS, "v1", pipe.data_root)
    cams = {"cam0": {"status": "shifted", "calibration_id": "0", "median_shift_px": 4.0, "rotation_deg": 0.3,
                     "residual_px": 0.4, "corrected_rvec": [0.1, 0, 0], "corrected_tvec": [0, 0, 1]},
            "cam1": {"status": "unchanged", "calibration_id": "1", "median_shift_px": 0.2}}
    calibration.folder(pipe).mkdir(parents=True, exist_ok=True)
    (calibration.folder(pipe) / "mount_check.json").write_text(json.dumps({"cameras": cams}))
    value = calibration.propose(pipe, {"base": {"source": "data_management", **base}, "mount_check": {"cameras": cams},
                                       "mount_check_sha256": "m2"})
    value = calibration.confirm(pipe, "cam0", "use_corrected", "boss")
    path, desc = calibration.write_calibration(pipe, value)
    assert desc["candidate"] and desc["version"] is None and desc["base_version"] == "v1"
    assert json.loads(path.read_text())["cameras"]["0"]["rvec"] == [0.1, 0, 0]
    pipe.update_source(calibration=desc)
    assert calibration.worker_args(pipe) == ["--calibration", str(path)]


def test_autofit_and_alignment_are_given_the_dataset_and_version(pipe, monkeypatch):
    desc = dm_adapter.materialize(dm_adapter.reader(), DS, "v2", pipe.data_root)
    pipe.update_source(calibration=desc, detection_store={"path": "store"})
    assert stages.autofit_calibration_args(pipe) == ["--dataset", DS, "--calibration-version", "v2"]
    env = stages.autofit_env()
    assert env["DATA_MANAGEMENT_PYTHON"].endswith("python.exe") and "PYTHONPATH" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    from de2.pipeline import alignment
    calls = _capture(monkeypatch, alignment)
    with pytest.raises(RuntimeError):
        alignment._worker(pipe, "propose", pipe.root / "gen")
    cmd = calls[0]["cmd"]
    assert cmd[cmd.index("--calibration-version") + 1] == "v2" and "--calibration" not in cmd
    # the pending decision (the State still holds the previous one) is what the later stages work with
    other = dm_adapter.materialize(dm_adapter.reader(), DS, "v1", pipe.data_root)
    pipe.update_source(pending={"calibration": other})
    assert stages.autofit_calibration_args(pipe)[-1] == "v1"
    fp = stages.fingerprint_autofit(pipe) if Path(stages._site().repo("autofit")).is_dir() else None
    if fp is not None:
        assert fp["calibration"] == ["v1", other["sha256"]]


def test_ingest_names_only_the_dataset(pipe, monkeypatch):
    calls = _capture(monkeypatch, stages)
    stages.run_ingest(pipe)
    cmd = calls[0]["cmd"]
    assert "ingest_dm.py" in cmd[1] and cmd[cmd.index("--dataset") + 1] == DS and "--video-root" not in cmd
    assert "video_root" not in json.dumps(stages.fingerprint_ingest(pipe))


# --------------------------------------------------------------------------- write-back and publish gate
def test_the_write_back_writes_the_alignment_never_a_calibration(tmp_path, monkeypatch):
    from de2.pipeline import writeback
    p = Pipeline(DS, tmp_path / "data")
    monkeypatch.setattr(writeback, "plan", lambda p: {"dataset": DS, "alignment": str(_cal(tmp_path / "a.json")),
                                                      "calibration": None})
    store = dm_adapter.FakeStore(tmp_path / "dm")
    out = writeback.write_back(p, store)
    assert out["written"]["calibration"] is None and store.alignment(DS)["set"].endswith(".confirmed")
    assert store.calibration_versions(DS) == []


def test_the_real_store_gate_is_a_site_setting(monkeypatch, tmp_path):
    import data_engine.config as dec
    from data_engine.config import Site
    assert config.publish_real_store_cleared() is False  # the default
    monkeypatch.setattr(dec, "load_site", lambda: Site({**dec.SITE_DEFAULTS, "publish_real_store_cleared": True}))
    assert config.publish_real_store_cleared() is True
    assert "calibration" not in dec.SITE_DEFAULTS and "video_root" not in dec.SITE_DEFAULTS


def test_the_importer_records_the_version_the_old_file_is(store, tmp_path):
    from de2 import importer
    old = tmp_path / "old_ws"
    _cal(old / "calibration" / "calibration.json", note={"source": "v1.json"})
    d = importer.calibration_descriptor(old, DS, store)
    assert d["version"] == "v1" and d["match"] == "content" and d["file_sha256"] != d["sha256"]
    _cal(old / "calibration" / "calibration.json", rvec=(0.7, 0, 0))
    with pytest.raises(ValueError, match="import.calibration_unregistered"):
        importer.calibration_descriptor(old, DS, store)
    # without a reachable data_management (tests forbid the real one): recorded as it is, publication blocked
    d = importer.calibration_descriptor(old, DS, None)
    assert d["version"] is None and d["unresolved"] == "publish.real_store"


# --------------------------------------------------------------------------- the real data_management, temporary stores
def _real(tmp_path):
    from data_engine.config import load_site
    if not Path(load_site().interpreter("data_management")).is_file():
        pytest.skip("data_management's interpreter is not here")
    return dm_adapter.DMStore(tmp_path / "labels", real=False, calibration_root=tmp_path / "calibrations")


def test_real_data_management_versions_resolve_activate_and_copy(tmp_path):
    s = _real(tmp_path)
    assert s.format()["ok"]
    v1 = _cal(tmp_path / "src" / "v1.json")
    assert s.register_calibration(DS, v1, "t_v1", {"by": "test", "method": "test"}) == "t_v1"
    with pytest.raises(dm_adapter.StoreError) as e:
        s.calibration_file(DS, "nope")
    assert e.value.code == "dm.unknown_version"
    s.activate_calibration(DS, "t_v1", "test", "test")
    c = s.calibration_file(DS)
    assert c["version"] == "t_v1" and c["active"] and c["sha256"] == dm_adapter._sha256(v1)
    assert s.find_version(c["sha256"]) == "t_v1"
    rows = s.calibration_versions(DS)
    assert [(r["version"], r["active"], r["for_dataset"]) for r in rows] == [("t_v1", True, True)]
    assert s.calibration_history(DS)[-1]["version"] == "t_v1"
    d = dm_adapter.materialize(s, DS + "@x", None, tmp_path / "data")
    assert d["version"] == "t_v1" and dm_adapter.calibration_file(d) == Path(d["path"])
    noted = _cal(tmp_path / "noted.json", note={"source": "t_v1"})
    assert dm_adapter.match_version(s, DS, noted)["match"] == "content"
    assert s.alignment(DS) is None
    desc = s.describe(DS)
    assert desc["calibration"]["version"] == "t_v1"

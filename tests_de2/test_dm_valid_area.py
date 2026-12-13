"""The site's valid area, read through the boundary with data_management (de2.dm_adapter; data_management
docs/valid_area.md). The read path only: nothing in de2 calls it yet.

Every test of an answer runs twice on the same world: against the in-process fake (FakeStore) and against
data_management's own code in its interpreter on TEMPORARY stores (never its real ones; skipped when its interpreter is
not here - a skip is not a pass). The world is built once per kind and only read. No model, no GPU."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from de2 import dm_adapter

START, END = "20250101000000", "20250101010000"
HALL, DRAFTY, BARE, NOWHERE = (f"{scene}_{START}_{END}" for scene in ("hall", "drafty", "bare", "nowhere"))
AREA_KEYS = {"site", "dataset", "version", "sha256", "status", "source", "active", "enforceable", "unbounded", "reason",
             "units", "boundary_tolerance", "world_frame", "calibration", "geometry_version", "geometry_digest",
             "approval", "activated_at", "provenance", "path"}


def _cal(path: Path, focal: float) -> Path:
    data = {"padding": [0, 160], "scale": 1.0, "output_resolution": [1280, 960], "world_units": "inches",
            "cameras": {c: {"K": [[focal, 0, 640], [0, focal, 640], [0, 0, 1]], "D": [0.0] * 5, "rvec": [0.0, 0.0, 0.0],
                            "tvec": [0.0, 0.0, 100.0]} for c in ("0", "1")}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return path


def _document(path: Path, site: str, calibration: str, width: float) -> Path:
    doc = {"site": site, "calibration": calibration, "world_units": "inches", "boundary_tolerance": 6.0,
           "polygons": [{"exterior": [[0, 0], [width, 0], [width, 300], [0, 300]],
                         "exterior_edge_kinds": ["wall", "wall", "door", "wall"], "holes": []}]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return path


def _dm_python() -> Path:
    from data_engine.config import load_site
    return Path(load_site().interpreter("data_management"))


def _build(kind: str, base: Path):
    """One world in either store. Calibrations: cal_hall (hall's world frame), cal_hall_date (derived from it),
    cal_drafty and cal_bare (the other sites' frames), cal_x (no site's frame). Sites: ``hall`` (v1 approved and
    active, v2 a later draft), ``drafty`` (v1 a draft, active: shown, never enforced), ``bare`` (no version). A
    dataset of scene ``nowhere`` belongs to no site."""
    src = base / "src"
    cals = {"cal_hall": (1000.0, None), "cal_hall_date": (1001.0, "cal_hall"), "cal_drafty": (1100.0, None),
            "cal_bare": (1200.0, None), "cal_x": (1300.0, None)}
    areas = [("hall", "v1", 400.0, "cal_hall"), ("hall", "v2", 420.0, "cal_hall_date"),
             ("drafty", "v1", 500.0, "cal_drafty")]
    if kind == "fake":
        store = dm_adapter.FakeStore(base / "dm")
        for name, (focal, parent) in cals.items():
            store.register_calibration(HALL, _cal(src / f"{name}.json", focal), name, {"by": "test"},
                                       base_version=parent, datasets=[])
        for site in ("hall", "drafty", "bare"):
            store.add_site(site, "inches", [f"cal_{site}"], scenes=[site])
        for site, version, width, cal in areas:
            store.add_valid_area(site, version, _document(src / f"{site}_{version}.json", site, cal, width))
        store.approve_valid_area("hall", "v1", "test person", "yes (a synthetic test store)")
        store.activate_valid_area("hall", "v1", "test", "the approved outline")
        store.activate_valid_area("drafty", "v1", "test", "shown for review")
        return store
    python = _dm_python()
    if not python.is_file():
        pytest.skip("data_management's interpreter is not here")
    store = dm_adapter.DMStore(base / "labels", real=False, calibration_root=base / "calibrations",
                               sites_root=base / "sites")
    for name, (focal, parent) in cals.items():
        store.register_calibration(HALL, _cal(src / f"{name}.json", focal), name, {"by": "test", "method": "test"},
                                   base_version=parent)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

    def cli(*args):  # the set-up acts are data_management's own CLI on the temporary stores (the adapter only reads)
        p = subprocess.run([str(python), "-m", "data_management.valid_area.cli", "--root", str(base / "sites"),
                            "--calibration-root", str(base / "calibrations"), *args], capture_output=True, text=True,
                           timeout=120, env=env)
        assert p.returncode == 0, p.stderr[-2000:]
    for site in ("hall", "drafty", "bare"):
        cli("site-add", site, "--name", site, "--units", "inches", "--calibration-version", f"cal_{site}", "--scene",
            site, "--by", "test", "--reason", "synthetic")
    for site, version, width, cal in areas:
        cli("import-draft", str(_document(src / f"{site}_{version}.json", site, cal, width)), "--site", site,
            "--version", version, "--produced-by", "test", "--method", "drawn for the test", "--git-commit", "0000000")
    cli("approve", "hall", "v1", "--approved-by", "test person", "--quote", "yes (a synthetic test store)")
    cli("activate", "hall", "v1", "--by", "test", "--reason", "the approved outline")
    cli("activate", "drafty", "v1", "--by", "test", "--reason", "shown for review")
    return store


@pytest.fixture(scope="module", params=["fake", "real"])
def store(request, tmp_path_factory):
    return _build(request.param, tmp_path_factory.mktemp(f"valid_area_{request.param}"))


# --------------------------------------------------------------------------- no area
def test_a_dataset_of_no_site_and_a_site_without_a_version_are_explicitly_unbounded(store, tmp_path):
    assert store.site(NOWHERE) is None and store.valid_area_versions(NOWHERE) == []
    assert store.site(BARE + "@tag")["id"] == "bare" and store.valid_area_versions(BARE) == []
    for dataset, site in ((NOWHERE, None), (BARE, "bare")):
        for area in (store.valid_area(dataset), store.enforced_valid_area(dataset, "cal_bare")):
            assert area["unbounded"] and area["version"] is None and area["sha256"] is None and area["path"] is None
            assert area["site"] == site and area["status"] == "none" and area["reason"]  # said, never silent
            assert not dm_adapter.enforces(area)
            desc = dm_adapter.materialize_valid_area(area, tmp_path / "data")
            assert desc["unbounded"] and desc["path"] is None and desc["reason"] == area["reason"]
            assert dm_adapter.valid_area_file(desc) is None
    assert not (tmp_path / "data").exists()  # nothing to copy
    assert store.valid_area_frame_check(NOWHERE, "cal_hall") == "unknown"  # no site: no frame to be in


# --------------------------------------------------------------------------- a draft
def test_a_draft_is_shown_and_enforces_nothing(store):
    shown = store.valid_area(DRAFTY, calibration_version="cal_drafty")
    assert shown["version"] == "v1" and shown["status"] == "draft" and shown["active"] and not shown["enforceable"]
    assert not shown["unbounded"] and Path(shown["path"]).is_file() and shown["frame_check"]["result"] == "same"
    assert not dm_adapter.enforces(shown)  # even in its own frame, and whoever asks
    for version in (None, "v1"):  # the active one, and the same draft asked by id
        area = store.enforced_valid_area(DRAFTY, "cal_drafty", version=version)
        assert area["unbounded"] and area["version"] is None and "draft" in area["reason"]
        assert area["frame_check"]["result"] == "same" and not dm_adapter.enforces(area)
    later = store.enforced_valid_area(HALL, "cal_hall", version="v2")  # a draft beside an approved active version
    assert later["unbounded"] and "draft" in later["reason"] and not dm_adapter.enforces(later)
    assert store.valid_area(HALL, "v2")["status"] == "draft" and not store.valid_area(HALL, "v2")["active"]


# --------------------------------------------------------------------------- approved
def test_an_approved_version_is_enforced_only_with_a_calibration_in_its_world_frame(store):
    for cal, base in (("cal_hall", None), ("cal_hall_date", None), (None, "cal_hall"), ("not_registered", "cal_hall")):
        area = store.enforced_valid_area(HALL + "@refix", cal, base)  # the frame's version, one derived, candidates
        assert area["version"] == "v1" and area["status"] == "approved" and area["enforceable"] and area["active"]
        assert area["approval"]["approved_by"] == "test person" and area["approval"]["sha256"] == area["sha256"]
        assert area["dataset"] == HALL and area["site"] == "hall" and area["units"] == "inches"
        assert area["calibration"]["version"] == "cal_hall" and area["world_frame"]["id"] == "hall_world"
        assert area["frame_check"] == {"calibration_version": cal, "base_version": base, "result": "same"}
        assert dm_adapter.enforces(area)
    pinned = store.enforced_valid_area(HALL, "cal_hall", version="v1")
    assert pinned["source"] == "pinned" and pinned["sha256"] == area["sha256"] and dm_adapter.enforces(pinned)
    # the answer to SHOW names no calibration unless asked, so it can never be mistaken for the one to enforce
    assert "frame_check" not in store.valid_area(HALL) and not dm_adapter.enforces(store.valid_area(HALL))


def test_a_calibration_in_another_or_an_unknown_frame_enforces_nothing(store):
    cases = {("cal_drafty", None): "different",   # another site's world frame
             ("cal_x", None): "unknown",          # registered, in no site's frame
             ("not_registered", None): "unknown",  # data_management does not hold it
             (None, None): "unknown",             # a candidate that names no base
             (None, "cal_x"): "unknown"}
    for (cal, base), result in cases.items():
        assert store.valid_area_frame_check(HALL, cal, base) == result
        area = store.enforced_valid_area(HALL, cal, base)
        assert area["status"] == "approved" and area["enforceable"]  # the area itself is approved ...
        assert area["frame_check"]["result"] == result and not dm_adapter.enforces(area)  # ... and still not applied
    assert store.valid_area_frame_check(HALL, "cal_hall_date") == "same"
    assert store.valid_area_frame_check(DRAFTY, "cal_hall") == "different"


def test_enforces_needs_every_condition():
    good = {"unbounded": False, "enforceable": True, "status": "approved", "version": "v1",
            "frame_check": {"result": "same"}}
    assert dm_adapter.enforces(good)
    for change in ({"unbounded": True}, {"enforceable": False}, {"status": "draft"}, {"version": None},
                   {"frame_check": {"result": "different"}}, {"frame_check": {"result": "unknown"}},
                   {"frame_check": None}):
        assert not dm_adapter.enforces({**good, **change})
    assert not dm_adapter.enforces(None) and not dm_adapter.enforces({})


# --------------------------------------------------------------------------- versions
def test_versions_say_status_approval_and_the_active_one(store):
    rows = {r["version"]: r for r in store.valid_area_versions(HALL)}
    assert set(rows) == {"v1", "v2"}
    assert (rows["v1"]["status"], rows["v1"]["active"]) == ("approved", True)
    assert (rows["v2"]["status"], rows["v2"]["active"], rows["v2"]["approval"]) == ("draft", False, None)
    assert rows["v1"]["sha256"] == store.valid_area(HALL)["sha256"] != rows["v2"]["sha256"]
    assert rows["v2"]["calibration"]["version"] == "cal_hall_date" and rows["v1"]["world_frame"] == "hall_world"
    with pytest.raises(dm_adapter.StoreError) as e:
        store.valid_area(HALL, "nope")
    assert e.value.code == "dm.unknown_version"
    with pytest.raises(dm_adapter.StoreError) as e:
        store.enforced_valid_area(HALL, "cal_hall", version="nope")  # an unknown version is not "unbounded"
    assert e.value.code == "dm.unknown_version"


def test_every_answer_has_data_managements_keys(store):
    for area in (store.valid_area(HALL), store.valid_area(DRAFTY), store.valid_area(BARE), store.valid_area(NOWHERE)):
        assert set(area) == AREA_KEYS
    for area in (store.enforced_valid_area(HALL, "cal_hall"), store.enforced_valid_area(NOWHERE, None)):
        assert set(area) == AREA_KEYS | {"frame_check"}
    assert set(store.site(HALL)) == {"id", "name", "scenes", "datasets", "world_frame"}
    assert set(store.site(HALL)["world_frame"]) == {"id", "units", "up_axis", "floor_z", "calibration_versions"}
    assert set(store.valid_area(HALL)["world_frame"]) == {"id", "units", "calibration_versions"}
    assert {frozenset(r) for r in store.valid_area_versions(HALL)} == {frozenset({
        "version", "site", "sha256", "status", "active", "approval", "units", "boundary_tolerance", "world_frame",
        "calibration", "registered_at"})}
    assert set(store.valid_area(HALL)["approval"]) >= {"approved_by", "approved_at", "quote", "recorded_by", "sha256"}


# --------------------------------------------------------------------------- the verified copy
def test_the_version_file_is_copied_and_verified_by_sha256(store, tmp_path):
    area = store.enforced_valid_area(HALL, "cal_hall")
    desc = dm_adapter.materialize_valid_area(area, tmp_path / "data")
    copy = Path(desc["path"])
    assert copy == tmp_path / "data" / "_dm_cache" / "valid_areas" / f"{area['sha256']}.json"
    assert dm_adapter._sha256(copy) == area["sha256"] and copy.read_bytes() == Path(area["path"]).read_bytes()
    assert {k: desc[k] for k in area if k != "path"} == {k: area[k] for k in area if k != "path"}
    assert dm_adapter.enforces(desc) and dm_adapter.valid_area_file(desc) == copy
    assert json.loads(copy.read_text(encoding="utf-8"))["polygons"]  # the document, to hand to data_management's geometry
    copy.write_text(copy.read_text(encoding="utf-8") + " ", encoding="utf-8")  # the cached copy edited
    with pytest.raises(dm_adapter.StoreError) as e:
        dm_adapter.valid_area_file(desc)
    assert e.value.code == "dm.hash_mismatch"
    copy.unlink()  # a missing copy is fetched again BY VERSION and checked against the recorded sha256
    assert dm_adapter.valid_area_file(desc, store=store) == copy and dm_adapter._sha256(copy) == area["sha256"]
    copy.unlink()
    with pytest.raises(dm_adapter.StoreError) as e:
        dm_adapter.valid_area_file(dict(desc, sha256="0" * 64), store=store)
    assert e.value.code == "dm.hash_mismatch" and not copy.exists()
    # a superseded or never-active version stays readable by id (a recording keeps the version it applied)
    other = dm_adapter.materialize_valid_area(store.valid_area(HALL, "v2"), tmp_path / "data")
    assert other["sha256"] != desc["sha256"] and dm_adapter.valid_area_file(other) == Path(other["path"])


def test_a_stored_file_that_is_not_its_sha256_is_refused_on_copy(tmp_path):
    store = _build("fake", tmp_path / "world")
    area = store.valid_area(HALL)
    stored = Path(area["path"])
    stored.write_text(stored.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(dm_adapter.StoreError) as e:
        dm_adapter.materialize_valid_area(area, tmp_path / "data")
    assert e.value.code == "dm.hash_mismatch"
    assert not list((tmp_path / "data").rglob("*.json"))  # nothing usable was left behind


# --------------------------------------------------------------------------- data_management unreachable
def test_unreachable_is_an_error_never_no_area(tmp_path):
    gone = dm_adapter.DMStore(tmp_path / "labels", real=False, interpreter=tmp_path / "no_such_python.exe",
                              calibration_root=tmp_path / "calibrations", sites_root=tmp_path / "sites")
    for ask in (lambda: gone.site(HALL), lambda: gone.valid_area(HALL), lambda: gone.valid_area_versions(HALL),
                lambda: gone.enforced_valid_area(HALL, "cal_hall"),
                lambda: gone.valid_area_frame_check(HALL, "cal_hall")):
        with pytest.raises(dm_adapter.StoreError) as e:  # raised: the caller cannot read it as "unbounded"
            ask()
        assert e.value.code == "dm.unreachable"
    # what was resolved while it answered keeps working from the verified copy, without asking
    fake = _build("fake", tmp_path / "world")
    desc = dm_adapter.materialize_valid_area(fake.enforced_valid_area(HALL, "cal_hall"), tmp_path / "data")
    assert dm_adapter.valid_area_file(desc, store=gone) == Path(desc["path"]) and dm_adapter.enforces(desc)
    Path(desc["path"]).unlink()  # a missing copy cannot be replaced while it is unreachable
    with pytest.raises(dm_adapter.StoreError) as e:
        dm_adapter.valid_area_file(desc, store=gone)
    assert e.value.code == "dm.unreachable"


def test_a_scratch_store_never_answers_from_the_real_site_store(tmp_path):
    if not _dm_python().is_file():
        pytest.skip("data_management's interpreter is not here")
    scratch = dm_adapter.DMStore(tmp_path / "labels", real=False, calibration_root=tmp_path / "calibrations")
    for ask in (lambda: scratch.site(HALL), lambda: scratch.valid_area(HALL),
                lambda: scratch.enforced_valid_area(HALL, "cal_hall"), lambda: scratch.valid_area_versions(HALL),
                lambda: scratch.valid_area_frame_check(HALL, "cal_hall")):
        with pytest.raises(dm_adapter.StoreError) as e:
            ask()
        assert e.value.code == "publish.real_store"

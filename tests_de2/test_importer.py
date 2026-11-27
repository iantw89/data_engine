"""de2.importer: extraction from a tiny fake old workspace, and (when present) the real golden workspace."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from de2 import importer

GOLDEN = Path(r"C:\data_engine_data\golden_20250505071549_20250505080000@refix")
CAMS = ["cam-a", "cam-b"]
W, H = 1000, 800


def _box(x: float, y: float = 100.0, w: float = 100.0, h: float = 300.0, score: float = 0.9):
    return [x, y, x + w, y + h, score]


def _pose(box):
    x0, y0, x1, y1 = box[:4]
    xs = np.linspace(x0 + 5, x1 - 5, 17)
    ys = np.linspace(y0 + 5, y1 - 5, 17)
    return np.stack([xs, ys, np.full(17, 0.9)], axis=1)


def build_old_workspace(root: Path) -> Path:
    """Two cameras, 6 frames each (one sync instant per frame).

    cam-a: rows per frame [P1, P2]; P1 frames 0-2 atom 0, frames 3-5 atom 1 (component 0); P2 atom 2 (component 1).
    cam-b: row 0 per frame is P1: frames 0-4 atom 3 (component 0), frame 5 attached by projection (component 0, no
    atom); frame 5 has a second, NOT kept row overlapping row 0. Components 0 and 1 form linked track 5.
    """
    root.mkdir(parents=True)
    frames = 6
    dataset = {"dataset_id": root.name, "scene": "fake", "start": "0", "end": "1", "cameras": {
        cam: {"camera_id": cam, "calibration_id": str(i), "width": W, "height": H, "fps": 10.0,
              "parts": [{"path": f"V:/{cam}.mp4", "trim": 0, "count": frames}]} for i, cam in enumerate(CAMS)}}
    (root / "dataset.json").write_text(json.dumps(dataset), encoding="utf-8")
    (root / "calibration").mkdir()
    (root / "calibration" / "calibration.json").write_text("{}", encoding="utf-8")
    (root / "alignment").mkdir()
    native = np.stack([np.arange(frames), np.arange(frames)], axis=1).astype(np.int32)
    np.savez(root / "alignment" / "sync_table.npz", cameras=np.array(CAMS), native=native,
             aligned_time=np.arange(frames) / 10.0, offsets_seconds=np.zeros(2))
    per_frame = {"cam-a": [[_box(100), _box(600)] for _ in range(frames)],
                 "cam-b": [[_box(200)] for _ in range(frames - 1)] + [[_box(200), _box(210)]]}
    per_frame["cam-a"][2][1] = _box(898)  # P2 cut by the right border at frame 2 (x1 = 998 >= 1000 - 4)
    (root / "tracklets").mkdir()
    for cam in CAMS:
        boxes = [b for frame in per_frame[cam] for b in frame]
        directory = root / "detections" / "raw" / cam
        directory.mkdir(parents=True)
        np.savez(directory / "000.npz", frames=np.arange(frames), counts=np.array([len(f) for f in per_frame[cam]]),
                 boxes=np.array(boxes, np.float32), keypoints=np.array([_pose(b) for b in boxes], np.float32))
        kept = np.ones(len(boxes), bool)
        if cam == "cam-b":
            kept[-1] = False
        np.savez(root / "tracklets" / f"{cam}.npz", kept=kept, tracklet=np.zeros(len(boxes), np.int32),
                 tracker=np.zeros(len(boxes), np.int32))
    # solution: cam-a rows (frame f): 2f = P1, 2f+1 = P2; cam-b rows f (0..5) = P1, row 6 = the extra one
    atom_a = np.array([0, 2, 0, 2, 0, 2, 1, 2, 1, 2, 1, 2], np.int32)
    comp_a = np.array([0, 1] * 6, np.int32)
    atom_b = np.array([3, 3, 3, 3, 3, -1, -1], np.int32)
    comp_b = np.array([0, 0, 0, 0, 0, 0, -1], np.int32)
    arrays = {"cameras": np.array(CAMS), "component_identity": np.array([5, 5], np.int32)}
    for cam, atom, comp in (("cam-a", atom_a, comp_a), ("cam-b", atom_b, comp_b)):
        arrays[f"atom_{cam}"], arrays[f"component_{cam}"] = atom, comp
        arrays[f"identity_{cam}"] = np.where(comp >= 0, 5, -1).astype(np.int32)
        arrays[f"source_{cam}"] = np.where(atom >= 0, 1, np.where(comp >= 0, 4, 0)).astype(np.uint8)
        arrays[f"duplicate_of_{cam}"] = np.full(len(atom), -1, np.int32)
    for number, complete in ((1, True), (2, False)):
        directory = root / "rounds" / f"r{number:03d}"
        directory.mkdir(parents=True)
        np.savez(directory / "solution.npz", **arrays)
        if complete:
            np.savez(directory / "tracks3d.npz", identity=np.zeros(0))
            (directory / "solve.json").write_text("{}", encoding="utf-8")
    _constraints(root / "engine.sqlite3")
    return root


def _constraints(path: Path) -> None:
    from data_engine.db import Database

    db = Database(path)
    c = db.connection
    c.execute("PRAGMA foreign_keys=OFF")  # superseded_by names a later row
    shown = json.dumps({"reference": {"panels": [{"highlight": ["cam-b/0/0"]}]}})  # what the triage screen showed
    tasks = [(1, "reidentify", 100.0, "ana", "{}"), (2, "reidentify", 50.0, "bo", "{}"),
             (3, "detection_triage", 850.0, "di", shown)]
    for task_id, kind, answered, who, payload in tasks:
        c.execute("INSERT INTO tasks(id, type, status, priority, round, subject, payload, answer, answered_by, created, "
                  "answered) VALUES (?, ?, 'applied', 0, 0, ?, ?, '{}', ?, 0, ?)", (task_id, kind, f"s{task_id}", payload,
                                                                                   who, answered))
    rows = [  # id, kind, a, b, source, task, detail, created, active, superseded_by
        (1, "same", ["cam-a/0/0"], ["cam-b/0/0"], "human", 1, {"task_type": "reidentify"}, 500, 1, None),
        (2, "different", ["cam-a/1/1"], ["cam-a/1/0"], "human", 2, {"image_flag": "other_person"}, 600, 1, None),
        (3, "split", ["cam-a/0/0"], ["cam-a/4/0", "cam-a/5/0"], "human", None, {"answered_by": "cy"}, 700, 1, None),
        (4, "duplicate", ["cam-a/5/0"], ["cam-a/5/1"], "human", None, {}, 710, 1, None),
        (5, "not_person", ["cam-a/2/1"], [], "human", None, {"scope": "detection", "problem": "mixed_pose"}, 720, 1, None),
        (6, "not_person", ["cam-b/1/0"], [], "human", None, {"problem": "not_person"}, 730, 1, None),
        (7, "bad_pose", ["cam-a/3/0"], [], "human", None, {}, 740, 1, None),
        (8, "undeterminable", ["policy:short:cam-a"], [], "human", None, {"reason": "x"}, 750, 1, None),
        (9, "calibration", ["cam-a"], [], "human", None, {"choice": "use_corrected"}, 760, 1, None),
        (10, "same", ["yolo-unmatched:abc", "cam-a/0/0"], ["cam-a/3/0"], "human", None, {}, 770, 1, None),
        (11, "different", ["cam-a/0/0"], ["yolo-unmatched:x", "cam-a/3/9"], "human", None, {}, 780, 1, None),
        (12, "same", ["cam-a/0/1"], ["cam-a/5/0"], "human", None, {}, 790, 0, 13),
        (13, "different", ["cam-a/0/1"], ["cam-a/5/0"], "human", None, {}, 800, 1, None),
        (14, "same", ["cam-a/0/1"], ["cam-a/4/0"], "human", None, {}, 810, 0, None),
        (15, "undeterminable", ["cam-a/0/0"], [], "machine:triage_rule:v1", None, {}, 820, 1, None),
        (16, "duplicate", ["cam-b/5/0"], ["cam-b/5/1"], "human", None, {}, 830, 1, None),  # b: in no tracklet
        (17, "split", ["cam-b/2/0"], ["cam-b/3/0"], "human", None, {}, 840, 1, None),  # a break inside one tracklet
        # "someone else" flags of a triage: b holds the whole reference, only cam-b/0/0 (and frames near it) was shown
        (18, "different", ["cam-a/0/1"], ["cam-b/0/0", "cam-b/4/0"], "human", 3,
         {"task_type": "detection_triage", "image_flag": "other_person"}, 850, 1, None),
        (19, "different", ["cam-a/1/1"], ["cam-b/1/0", "cam-b/4/0"], "human", 3,
         {"task_type": "detection_triage", "image_flag": "other_person"}, 851, 1, None),
    ]
    for row_id, kind, a, b, source, task, detail, created, active, by in rows:
        c.execute("INSERT INTO constraints(id, kind, a, b, source, task_id, detail, round, created, active, superseded_by) "
                  "VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)",
                  (row_id, kind, json.dumps(a), json.dumps(b), source, task, json.dumps(detail), created, active, by))
    c.commit()
    db.close()


@pytest.fixture()
def fake(tmp_path):
    return importer.extract(build_old_workspace(tmp_path / "fake_old"))


def key(imported, k):
    return imported.det_of_key(k)


def test_round_and_detections(fake):
    assert fake.round == 1  # r002 lacks tracks3d.npz and solve.json: not complete
    assert fake.n == 19 and fake.cameras == CAMS
    det = fake.det
    assert det["cam"].dtype == np.int16 and det["frame"].dtype == np.int32 and det["t"].dtype == np.int32
    assert fake.key_of_det(key(fake, "cam-b/5/1")) == "cam-b/5/1"
    assert np.array_equal(det["t"], det["frame"])
    assert not det["kept"][key(fake, "cam-b/5/1")] and det["kept"].sum() == 18
    assert not det["gen"].any()


def test_clear_view_rule(fake):
    clear = fake.det["clear"]
    assert clear[key(fake, "cam-a/0/0")] and clear[key(fake, "cam-a/0/1")]
    assert not clear[key(fake, "cam-a/2/1")]  # cut by the border
    assert clear[key(fake, "cam-b/5/0")]  # the box over it is not kept: not counted as an overlap
    assert not clear[key(fake, "cam-b/5/1")]  # overlapped by a kept box


def test_tracklets(fake):
    t = fake.tracklet_of
    origins = fake.tracklets["origin"]
    assert len(origins) == 6
    assert origins[t[key(fake, "cam-a/0/0")]] == "import:cam-a:0"
    assert origins[t[key(fake, "cam-a/3/0")]] == "import:cam-a:1"
    assert origins[t[key(fake, "cam-b/5/0")]] == "import:cam-b:component0:run0"
    assert origins[t[key(fake, "cam-b/5/1")]] == "import:named:cam-b:5:1"  # named by a human statement
    assert t[key(fake, "cam-a/0/0")] == t[key(fake, "cam-a/2/0")] != t[key(fake, "cam-a/3/0")]
    assert fake.tracklets["camera"] == ["cam-a", "cam-a", "cam-a", "cam-b", "cam-b", "cam-b"]
    assert fake.grouping["named_tracklets"] == 1


def test_edges_reproduce_grouping(fake):
    rules = [rule for rule, *_ in fake.edges]
    assert rules.count("import:assoc") == 3 and rules.count("import:link") == 1
    t = fake.tracklet_of
    for rule, a, b, score in fake.edges:
        assert 0 < score <= 1
        if rule == "import:assoc":  # anchored inside the overlap
            assert fake.det["t"][a] == fake.det["t"][b] and t[a] != t[b]
    strongest = max((e for e in fake.edges if e[0] == "import:assoc"), key=lambda e: e[3])
    assert {fake.key_of_det(strongest[1]).split("/")[0], fake.key_of_det(strongest[2]).split("/")[0]} == set(CAMS)
    assert strongest[3] == pytest.approx(3 / importer.ASSOC_CAP_INSTANTS)
    link = next(e for e in fake.edges if e[0] == "import:link")
    assert link[3] == importer.LINK_SCORE and fake.old_component[link[1]] == 0 and fake.old_component[link[2]] == 1
    assert fake.grouping["components"]["equal"] and fake.grouping["linked_tracks"]["equal"]
    assert fake.grouping["linked_tracks"]["groups"] == 2  # the old linked track + the named tracklet alone


def test_grouping_check_reports_mismatch(fake):
    edges = [e for e in fake.edges if e[0] != "import:link"]
    tracklet_component = np.asarray(fake.tracklets["old_component"])
    result = importer.check_grouping(edges, fake.tracklet_of, len(tracklet_component), tracklet_component,
                                     np.array([5, 5]))
    assert result["components"]["equal"] and not result["linked_tracks"]["equal"]
    assert result["linked_tracks"]["mismatch"]["old_groups_split"] == 1


def test_statements_translation(fake):
    s = fake.statements
    by = {}
    for op in s:
        by.setdefault(op["constraint"], []).append(op)
    k = lambda name: key(fake, name)  # noqa: E731
    # order: given time (task answered, else created); constraint 2 was answered first
    assert [op["constraint"] for op in s[:2]] == [2, 1]
    assert by[2][0]["op"] == "say_different" and by[2][0]["odd"] == "a" and by[2][0]["author"] == "bo"
    assert by[1][0] == {**by[1][0], "op": "say_same", "a": [k("cam-a/0/0")], "b": [k("cam-b/0/0")], "force": False,
                        "author": "ana", "ts": 100.0}
    cut, different = by[3]
    # a lies in another tracklet: the cut parts were not both judged, so only a and b are kept apart
    assert cut["op"] == "cut" and cut["at"] == k("cam-a/4/0") and not cut["keep_apart"] and cut["author"] == "cy"
    assert by[17] == [{**by[17][0], "op": "cut", "at": k("cam-b/3/0"), "keep_apart": True}]
    assert different["op"] == "say_different" and different["a"] == [k("cam-a/0/0")]
    assert by[4][0]["op"] == "say_same" and by[4][0]["force"]
    assert by[5][0] == {**by[5][0], "op": "reject", "dets": [k("cam-a/2/1")], "tracklet": None, "reason": "mixed"}
    assert by[6][0] == {**by[6][0], "op": "reject", "dets": None, "tracklet": int(fake.tracklet_of[k("cam-b/1/0")]),
                        "reason": "not_object"}
    assert by[7][0]["reason"] == "bad_pose"
    assert by[10][0]["a"] == [k("cam-a/0/0")]  # the unparsable key is dropped
    assert 11 not in by  # nothing valid left on one side
    # superseded: replayed, then retracted just before the answer that superseded it
    ops12 = [op["op"] for op in by[12]]
    assert ops12 == ["say_same", "retract"]
    order = [(op["constraint"], op["op"]) for op in s]
    assert order.index((12, "retract")) == order.index((13, "say_different")) - 1
    assert 14 not in by and 15 not in by
    assert by[16][0]["op"] == "say_same" and by[16][0]["force"]  # its b had no tracklet: now a named one
    assert [op["seq"] for op in s] == list(range(len(s)))


def test_counts_and_notes(fake):
    counts = fake.counts
    assert counts["dropped_keys"] == {"same": 1, "different": 2}
    assert counts["skipped"] == {"different_empty_side": 1}
    assert counts["dropped_no_tracklet"] == {}
    assert counts["inactive_skipped"] == {"same": 1}
    assert counts["inactive_replayed_then_retracted"] == 1
    assert counts["machine_rows"] == 1
    assert counts["notes"] == {"undeterminable": 1, "calibration": 1}
    assert {n["kind"] for n in fake.notes} == {"undeterminable", "calibration"}


def test_source_and_copies(fake):
    source = fake.source
    assert source["round"]["number"] == 1 and source["sync_table"]["sha256"]
    assert source["videos"]["cam-a"] == ["V:/cam-a.mp4"]
    assert {p.name for p in fake.copies} == {"solution.npz", "solve.json", "tracks3d.npz"}


def test_old_database_is_opened_read_only(tmp_path):
    root = build_old_workspace(tmp_path / "ro")
    before = (root / "engine.sqlite3").stat().st_mtime_ns
    importer.extract(root)
    assert (root / "engine.sqlite3").stat().st_mtime_ns == before
    assert not (root / "engine.sqlite3-wal").exists() or (root / "engine.sqlite3-wal").stat().st_size == 0


# --------------------------------------------------------------------------- the real golden workspace

@pytest.mark.skipif(not GOLDEN.is_dir(), reason="golden workspace not present")
def test_golden_extraction():
    imported = importer.extract(GOLDEN)
    with np.load(imported.round_dir / "solution.npz") as solution:
        rows = sum(len(solution[f"atom_{c}"]) for c in imported.cameras)
    assert imported.n == rows
    assert imported.grouping["components"]["equal"] and imported.grouping["linked_tracks"]["equal"]
    assert imported.counts["translated"].get("same", 0) > 0
    for op in imported.statements:
        for name in ("a", "b", "dets"):
            if op.get(name):
                assert all(0 <= d < imported.n for d in op[name])


@pytest.mark.skipif(not GOLDEN.is_dir(), reason="golden workspace not present")
def test_golden_clear_equals_old_head_table():
    from data_engine.config import RECIPE
    from data_engine.solve import head
    from data_engine.solve.scene import load_scene
    from data_engine.workspace import Workspace as OldWorkspace

    imported = importer.extract(GOLDEN)
    scene = load_scene(OldWorkspace(GOLDEN.name, root=GOLDEN), joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)
    table = head.table(head.View.from_round(scene, imported.round_dir), RECIPE["link_ranking"])
    for c, camera in enumerate(scene.cameras):
        lo, hi = imported.cam_offset[c], imported.cam_offset[c + 1]
        used = table.used[c]
        assert np.array_equal(imported.det["clear"][lo:hi][used], table.clear[c][used])
        assert np.array_equal(imported.det["t"][lo:hi], camera.t)


# --------------------------------------------------------------------------- load and replay

def test_load_replays_into_state(tmp_path):
    from de2.state import State
    from de2.workspace import Workspace

    imported = importer.extract(build_old_workspace(tmp_path / "old"))
    workspace = Workspace("fake", tmp_path / "next" / "fake")
    report = importer.load(imported, workspace)
    assert report["verify"] == "ok"
    assert (workspace.imported / "solution.npz").is_file() and workspace.source_json.is_file()
    replay = report["replay"]
    total = sum(v["applied"] + v["noop"] + sum(v["conflict"].values()) + sum(v["other"].values())
                for v in replay.values())
    assert total == len(imported.statements)
    assert replay["split:cut"]["applied"] == 2
    assert report["machine"]["import:assoc"]["edges"] == 3
    assert replay["retract"]["applied"] + replay["retract"]["noop"] == 1
    state = State.open(workspace)
    log = state.log(limit=100)
    assert all(row["source"] in ("import:human", "machine:import:assoc", "machine:import:link") for row in log)
    first = state.evidence(min(row["id"] for row in log if row["source"] == "import:human"))
    assert first["author"] == "bo" and first["ts"].startswith("1970-01-01T00:00:50")
    flags = state.flags
    assert flags[imported.det_of_key("cam-a/2/1")] & 2  # mixed
    assert flags[imported.det_of_key("cam-a/3/0")] & 4  # bad pose
    state.close()


@pytest.mark.skipif(not GOLDEN.is_dir(), reason="golden workspace not present")
def test_golden_load(tmp_path):
    from de2.workspace import Workspace

    report = importer.load(importer.extract(GOLDEN), Workspace(GOLDEN.name, tmp_path / GOLDEN.name))
    assert report["verify"] == "ok"



# --------------------------------------------------------------------------- saying no more than the person saw

def test_triage_flag_narrowed_to_what_was_shown(fake):
    by = {}
    for op in fake.statements:
        by.setdefault(op["constraint"], []).append(op)
    k = lambda name: key(fake, name)  # noqa: E731
    assert by[18][0]["b"] == [k("cam-b/0/0")] and by[18][0]["context"]["narrowed"]["rule"] == "triage_shown"
    assert by[19][0]["b"] == [k("cam-b/1/0")]  # a frame next to a shown one counts as shown (backfill tolerance)
    assert fake.counts["narrowed"] == {"triage_shown": 2}


def test_camera_verdict_paired_by_stretch():
    t = np.array([0, 10, 3000, 3010, 5, 2990, 1500, 4000])  # dets 0-3: the camera's; 4-7: its other cameras'
    pairs, dropped = importer.stretches([0, 1, 2, 3], [4, 5, 6, 7], t, 50)
    assert pairs == [([0, 1], [4]), ([2, 3], [5])]
    assert dropped == 2  # 1500 and 4000: nothing of the camera's near them
    pairs, dropped = importer.stretches([0], [6], t, 50)
    assert pairs == [] and dropped == 2


def _broad_import(tmp_path, monkeypatch):
    """A workspace imported the way the first importer did (no narrowing), from the fake old workspace."""
    from de2.workspace import Workspace

    old = build_old_workspace(tmp_path / "fake_old")
    with monkeypatch.context() as m:
        m.setattr(importer, "_was_shown", lambda key, shown: True)
        imported = importer.extract(old)
    assert not imported.counts["narrowed"]
    workspace = Workspace("fake_old", tmp_path / "next" / "fake_old")
    importer.load(imported, workspace)
    return workspace


def _of_constraint(state, cid):
    return [r for r in state.log(limit=1000) if r["source"] == "import:human" and r["kind"] != "retract"
            and ((r["payload"] or {}).get("context") or {}).get("old_constraint") == cid
            and not r["payload"]["context"].get("repair")]


def test_repair_import(tmp_path, monkeypatch):
    from de2.state import State

    workspace = _broad_import(tmp_path, monkeypatch)
    state = State.open(workspace)
    assert len(_of_constraint(state, 18)[0]["payload"]["b"]) == 2
    old18 = _of_constraint(state, 18)[0]["id"]
    before = len(state.log(limit=1000))
    lines = []
    dry = importer.repair_import("fake_old", data_root=tmp_path / "next", dry_run=True, out=lines.append)
    assert [i["constraint"] for i in dry["items"]] == [18, 19] and dry["left_alone"] == []
    assert len(state.log(limit=1000)) == before  # the dry run wrote nothing
    assert any(line.startswith("constraint 18 (triage_shown): retract") for line in lines)
    report = importer.repair_import("fake_old", data_root=tmp_path / "next", out=lines.append)
    assert report["verify"] == "ok"
    assert state.evidence(old18)["status"] == "retracted"
    added = [r for r in state.log(limit=1000) if r["kind"] == "different"
             and r["payload"]["context"].get("repair") and r["payload"]["context"]["old_constraint"] == 18]
    assert len(added) == 1 and added[0]["payload"]["b"] == [state.det_of_key("cam-b/0/0")]
    assert added[0]["author"] == "di" and added[0]["source"] == "import:human" and added[0]["ts"].startswith("1970")
    assert added[0]["payload"]["context"]["replaces"] == [old18]
    again = importer.repair_import("fake_old", data_root=tmp_path / "next", dry_run=True, out=lines.append)
    assert again["items"] == [] and again["already_done"] == [18, 19]
    # undoable: retracting the repair's retract restores the statement it replaced
    retract = next(r for r in state.log(limit=1000) if r["kind"] == "retract" and r["payload"]["target"] == old18)
    state.retract(retract["id"], author="owner", source="human")
    assert state.evidence(old18)["status"] != "retracted"
    state.verify()
    state.close()


def test_repair_leaves_statements_people_acted_on(tmp_path, monkeypatch):
    from de2.state import State

    workspace = _broad_import(tmp_path, monkeypatch)
    state = State.open(workspace)
    state.retract(_of_constraint(state, 19)[0]["id"], author="owner", source="human")  # the owner withdrew it himself
    plan = importer.repair_import("fake_old", data_root=tmp_path / "next", dry_run=True, out=lambda *_: None)
    assert [i["constraint"] for i in plan["items"]] == [18]
    assert [i["constraint"] for i in plan["left_alone"]] == [19]
    assert plan["left_alone"][0]["why"][0].startswith("retracted by statement")
    state.close()

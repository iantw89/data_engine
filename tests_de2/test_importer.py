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


def _screen(*groups) -> str:
    """A reference_candidates payload: the first group is the reference, the others candidates (keys shown)."""
    panels = [[{"camera": k.split("/")[0], "frame": int(k.split("/")[1]), "highlight": [k]} for k in keys]
              for keys in groups]
    return json.dumps({"ui": "reference_candidates", "reference": {"id": "A", "panels": panels[0]},
                       "candidates": [{"id": chr(66 + i), "panels": ps} for i, ps in enumerate(panels[1:])]})


def _constraints(path: Path) -> None:
    """Old answers covering each case of docs/REDESIGN.md 12.6 (P1: cam-a row 0 = atoms 0, 1, cam-b row 0 = atom 3;
    P2: cam-a row 1 = atom 2; all of them one old linked track)."""
    from data_engine.db import Database

    db = Database(path)
    c = db.connection
    c.execute("PRAGMA foreign_keys=OFF")  # superseded_by names a later row
    strip = json.dumps({"ui": "strip", "panels": [{"camera": "cam-a", "frame": f, "highlight": [f"cam-a/{f}/0"]}
                                                  for f in range(6)]})
    tasks = [  # id, type, answered, by, payload
        (1, "reidentify", 100.0, "ana", _screen(["cam-a/0/0"], ["cam-b/0/0"], ["cam-a/0/1"])),
        (2, "continuity", 200.0, "bo", strip),
        (3, "detection_triage", 900.0, "cy", _screen(["cam-b/1/0"])),
        (4, "cross_view_match", 400.0, "di", _screen(["cam-a/3/1"], ["cam-b/2/0"])),
        (5, "reidentify", 500.0, "ana", _screen(["cam-b/5/1", "cam-a/5/1"], ["cam-a/5/0"])),
        (6, "cross_view_match", 600.0, "di", _screen(["cam-a/0/0"], ["cam-a/1/0"])),
        (7, "reidentify", 700.0, "ana", _screen(["cam-a/0/1"], ["cam-b/2/0"])),
    ]
    for task_id, kind, answered, who, payload in tasks:
        c.execute("INSERT INTO tasks(id, type, status, priority, round, subject, payload, answer, answered_by, created, "
                  "answered) VALUES (?, ?, 'applied', 0, 0, ?, ?, '{}', ?, 0, ?)",
                  (task_id, kind, f"s{task_id}", payload, who, answered))
    rows = [  # id, kind, a, b, source, task, detail, created, active, superseded_by
        # a chain: atom 0 = atom 3 (1), atom 3 = atom 2 (13), atom 2 != atom 0 (2): all three are dropped
        (1, "same", ["cam-a/0/0"], ["cam-b/0/0"], "human", 1, {"task_type": "reidentify"}, 10, 1, None),
        (2, "different", ["cam-a/0/1"], ["cam-a/0/0"], "human", 1, {"task_type": "reidentify"}, 11, 1, None),
        (13, "same", ["cam-a/0/1"], ["cam-b/2/0"], "human", 7, {"task_type": "reidentify"}, 12, 1, None),
        (3, "same", ["cam-a/0/0"], ["cam-b/0/0", "cam-a/0/1"], "human", 1, {"task_type": "reidentify"}, 13, 1,
         None),  # side b: two candidates
        (4, "same", ["cam-a/1/0"], ["cam-b/1/0"], "human", None, {}, 14, 1, None),  # no task: shown images unknown
        (5, "different", ["yolo-unmatched:x"], ["cam-a/0/0"], "human", 1, {}, 15, 1, None),  # key missing
        (6, "same", ["cam-a/3/1"], ["cam-b/2/0"], "human", 4, {"task_type": "cross_view_match"}, 16, 0, 7),
        (7, "different", ["cam-a/3/1"], ["cam-b/2/0"], "human", 4, {"task_type": "cross_view_match"}, 17, 1, None),
        (8, "split", ["cam-a/3/0"], ["cam-a/4/0", "cam-a/5/0"], "human", 2, {"task_type": "continuity"}, 18, 1, None),
        (9, "split", ["cam-a/2/0"], ["cam-a/3/0"], "human", 2, {"task_type": "continuity"}, 19, 1, None),
        (10, "bad_pose", ["cam-a/3/0"], [], "human", None, {}, 20, 1, None),
        (11, "not_person", ["cam-a/2/1"], [], "human", None, {"scope": "detection", "problem": "mixed_pose"}, 21, 1,
         None),
        (16, "same", ["cam-b/5/1", "cam-a/5/1"], ["cam-a/5/0"], "human", 5, {"task_type": "reidentify"}, 22, 1,
         None),  # side a: one group on screen, but two identities now
        (17, "different", ["cam-a/0/0"], ["cam-a/1/0"], "human", 6, {"task_type": "cross_view_match"}, 23, 1, None),
        (12, "not_person", ["cam-b/1/0"], [], "human", 3, {"task_type": "detection_triage", "problem": "not_person"},
         24, 1, None),
        (18, "undeterminable", ["policy:short:cam-a"], [], "human", None, {"reason": "x"}, 25, 1, None),
        (19, "calibration", ["cam-a"], [], "human", None, {"choice": "use_corrected"}, 26, 1, None),
        (20, "undeterminable", ["cam-a/0/0"], [], "machine:triage_rule:v1", None, {}, 27, 1, None),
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
    assert fake.grouping["linked_tracks"]["groups"] == 1  # checked before named tracklets are added


def test_grouping_check_reports_mismatch(fake):
    edges = [e for e in fake.edges if e[0] != "import:link"]
    tracklet_component = np.asarray(fake.tracklets["old_component"])
    result = importer.check_grouping(edges, fake.tracklet_of, len(tracklet_component), tracklet_component,
                                     np.array([5, 5]))
    assert result["components"]["equal"] and not result["linked_tracks"]["equal"]
    assert result["linked_tracks"]["mismatch"]["old_groups_split"] == 1


def test_exact_only_classification(fake):
    by = {s["constraint"]: s for s in fake.statements}
    reasons = {d["constraint"]: d["reason"] for d in fake.dropped}
    assert sorted(by) == [7, 8, 9, 10, 11, 12, 16]
    assert reasons == {1: "contradicted", 2: "contradicted", 13: "contradicted", 3: "several_objects",
                       4: "shown_unknown", 5: "key_missing", 6: "inactive", 17: "one_tracklet_both_sides"}
    chain = next(d for d in fake.dropped if d["constraint"] == 2)
    assert chain["with"] == [1, 13]
    k = lambda name: key(fake, name)  # noqa: E731
    assert by[8] == {**by[8], "op": "cut", "at": k("cam-a/4/0"), "author": "bo", "ts": 200.0}  # inside atom 1
    assert by[9] == {**by[9], "op": "different", "a": [k("cam-a/2/0")], "b": [k("cam-a/3/0")]}  # two tracklets
    assert by[7] == {**by[7], "op": "different", "a": [k("cam-a/3/1")], "b": [k("cam-b/2/0")], "author": "di"}
    assert by[10]["op"] == "reject" and by[10]["reason"] == "bad_pose"
    assert by[11] == {**by[11], "op": "reject", "dets": [k("cam-a/2/1")], "reason": "mixed"}
    assert by[12] == {**by[12], "op": "reject", "seen": [k("cam-b/1/0")], "reason": "not_object"}
    assert [s["constraint"] for s in fake.statements] == [10, 11, 8, 9, 7, 16, 12]  # in the order given


def test_counts_and_notes(fake):
    counts = fake.counts
    assert counts["totals"]["exact"] == 7 and counts["machine_rows"] == 1 and counts["notes"] == 2
    assert counts["by_type"]["reidentify:same"] == {"exact": 1, "contradicted": 2, "several_objects": 1}
    assert {n["kind"] for n in fake.notes} == {"undeterminable", "calibration"}
    support = counts["grouping_support"]
    assert support["linked_tracks_multi"] == 1 and support["differents_not_imported"] == 3


def test_screen_groups_of_old_payloads():
    payload = {"ui": "decision", "panels": [{"camera": "c", "frame": 1, "label": "A", "highlight": ["c/1/0"]}],
               "contradiction": {"groups": {"A": ["c/1/0"], "B": ["c/9/2"]}},
               "context_panels": [{"camera": "c", "frame": 3, "label": "person 1 before", "highlight": ["c/3/0"]},
                                  {"camera": "d", "frame": 3, "label": "person 1 before", "highlight": ["d/3/1"]}]}
    groups = {(g, k) for g, k, _ in importer.screen_groups({"payload": json.dumps(payload), "answer": "{}"})}
    assert groups == {("group:A", "c/1/0"), ("group:B", "c/9/2"), ("context:person 1 before", "c/3/0"),
                      ("context:person 1 before", "d/3/1")}
    camera_verdict = {"apart": {"a": ["c/1/0"], "b": ["d/1/0", "e/1/0"]}}
    groups = importer.screen_groups({"payload": json.dumps(payload), "answer": json.dumps(camera_verdict)})
    assert {g for g, _, _ in groups} == {"apart:a", "apart:b"}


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
    assert imported.counts["totals"]["exact"] > 0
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
    assert report["verify"] == "ok" and report["conflicts_open"] == 0
    assert (workspace.imported / "solution.npz").is_file() and workspace.source_json.is_file()
    dropped = json.loads((workspace.imported / "dropped.json").read_text(encoding="utf-8"))["dropped"]
    assert {d["constraint"]: d["reason"] for d in dropped}[16] == "side_spans_identities"
    assert report["imported"]["totals"]["exact"] == 6
    state = State.open(workspace)
    log = state.log(limit=100)
    assert {row["source"] for row in log} == {"import:human", "machine:import:assoc", "machine:import:link"}
    seven = next(r for r in log if (r["payload"] or {}).get("context", {}).get("old_constraint") == 7)
    assert seven["author"] == "di" and seven["ts"].startswith("1970-01-01T00:06:40")  # answered at 400 s
    flags = state.flags
    assert flags[imported.det_of_key("cam-a/2/1")] & 2  # mixed
    assert flags[imported.det_of_key("cam-a/3/0")] & 4  # bad pose
    assert flags[imported.det_of_key("cam-b/1/0")] & 1  # its tracklet is not a person
    state.close()


@pytest.mark.skipif(not GOLDEN.is_dir(), reason="golden workspace not present")
def test_golden_load(tmp_path):
    from de2.workspace import Workspace

    report = importer.load(importer.extract(GOLDEN), Workspace(GOLDEN.name, tmp_path / GOLDEN.name))
    assert report["verify"] == "ok" and report["conflicts_open"] == 0


def test_reimport_keeps_de2_statements(tmp_path):
    from de2.state import State
    from de2.workspace import Workspace

    old = build_old_workspace(tmp_path / "fake_old")
    workspace = Workspace("fake_old", tmp_path / "next" / "fake_old")
    importer.load(importer.extract(old), workspace)
    state = State.open(workspace)
    k = state.det_of_key
    made = state.say_different([k("cam-a/0/1")], [k("cam-a/4/0")], author="owner", source="human")
    state.reject(dets=[k("cam-b/4/0")], reason="bad_pose", author="owner", source="human")
    state.retract(made.evidence_id, author="owner", source="human")
    state.say_same([k("cam-a/4/1")], [k("cam-a/5/1")], author="owner", source="human")
    state.close()
    lines = []
    report = importer.reimport("fake_old", data_root=tmp_path / "next", out=lines.append)
    backups = [p for p in (tmp_path / "next").iterdir() if p.name.startswith("fake_old.backup-")]
    assert len(backups) == 1 and (backups[0] / "state.sqlite3").is_file()
    result = report["reimport"]
    assert result["own_statements"] == 4 and result["stale"] == []
    assert [x["kind"] for x in result["replayed"]] == ["different", "reject", "retract", "same"]
    state = State.open(workspace)
    mine = [r for r in state.log(limit=200) if r["source"] == "human"]
    assert len(mine) == 4 and all(r["payload"]["context"]["reimport"]["was"] for r in mine)
    assert state.flags[k("cam-b/4/0")] & 4
    state.verify()
    state.close()


def test_reimport_reports_stale_statements(tmp_path):
    from de2.state import State
    from de2.workspace import Workspace

    old = build_old_workspace(tmp_path / "fake_old")
    workspace = Workspace("fake_old", tmp_path / "next" / "fake_old")
    importer.load(importer.extract(old), workspace)
    state = State.open(workspace)
    # statements as a de2 workspace may hold them: two about detections the store does not have, one withdrawing an
    # imported answer that the import no longer holds
    own = [{"id": 901, "ts": "2026-11-27T10:00:00+00:00", "author": "owner", "kind": "same", "status": "applied",
            "payload": {}, "keys": {"a": ["cam-b/5/1", "cam-a/0/0"], "b": ["cam-b/0/9"]}, "old_constraint": None},
           {"id": 902, "ts": "2026-11-27T10:01:00+00:00", "author": "owner", "kind": "reject", "status": "applied",
            "payload": {"reason": "bad_pose"}, "keys": {"dets": ["cam-a/9/0"]}, "old_constraint": None},
           {"id": 903, "ts": "2026-11-27T10:02:00+00:00", "author": "owner", "kind": "retract", "status": "applied",
            "payload": {"target": 1}, "keys": {}, "old_constraint": 99}]
    result = importer._replay_own(state, own)
    assert result["replayed"] == []
    assert [(x["was"], x["why"]) for x in result["stale"]] == [
        (901, "a seen detection no longer exists or is in no tracklet"), (902, "a seen detection no longer exists")]
    assert [x["was"] for x in result["moot"]] == [903]  # it withdrew an imported answer the import no longer holds
    state.verify()
    state.close()

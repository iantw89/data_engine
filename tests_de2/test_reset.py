"""Reset a recording to its pristine state while a server serves it (de2/reset.py, docs/REDESIGN.md 19.5).

Principles: which backup is pristine is said, never guessed (a mark; refused for another recording's backup, other
inputs, a backup from before the last pipeline step, a state that does not verify); a reset keeps the current state in
a backup first and records who asked and why where the reset does not reach; it is all-or-nothing (a refusal touches
nothing; a failure at any step, and a crash, leave the recording exactly as it was); a serving process lets go and
serves the pristine state again without a restart, and its pages see another version; the people's working time
survives; accounts, caches and everything else in the data root stay."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import de2
from de2 import cli, config, reconcile, reset
from de2.pipeline import core
from de2.state import State
from de2.web import timespent
from de2.web.app import create_app
from de2.web.auth import Book
from de2.workspace import Workspace
from synthetic import make_tiny

NAME = "rec_20250101000000_20250101010000"
SPANS = [(0, 0, 9), (1, 0, 9), (0, 20, 29), (1, 20, 29)]
EDGES = [(0, 1, 0.9), (2, 3, 0.9), (0, 2, 0.5)]
KEPT = ("cache/keep.bin", "drafts/note.txt", "grouping/report.json")


def _files(root: Path) -> dict:
    """Every file of a folder with a digest of its bytes (SQLite's write-ahead files apart: they come and go with
    connections; the database's content is compared through ``_meaning``)."""
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and not p.name.startswith("state.sqlite3")}


def _meaning(ws: Workspace) -> tuple:
    st = State.open(ws)
    try:
        st.verify()
        return (len(st.log(limit=1 << 30)), len(st.statements()),
                sorted(json.dumps(x, sort_keys=True, default=str) for x in st.identities()))
    finally:
        st.close()


def _leftovers(ws: Workspace) -> list[str]:
    root = Path(ws.root)
    out = [p.name for p in root.iterdir() if p.name.startswith("reset.")]
    out += [n for n in ("rebuild.json", "released.json", "run.lock") if (root / "pipeline" / n).exists()]
    out += [n for n in ("journal.json", "lock") if (root / reset.DIR / n).exists()]
    return out


def _dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


@pytest.fixture()
def scene(tmp_path, monkeypatch):
    """A recording with a pristine backup, then two human answers on top; other things of the data root beside it."""
    monkeypatch.setitem(config.__dict__, "PIPELINE_RELEASE_CHECK_S", 0.1)  # nobody answers in most tests: do not wait
    monkeypatch.setitem(config.__dict__, "RESET_RELEASE_TIMEOUT_S", 2)
    root = tmp_path / "data"
    st, d = make_tiny(root, SPANS, edges=EDGES, name=NAME)
    ws = st.ws
    backup = Path(reconcile.backup(st)["path"]).parent
    pristine = (len(st.log(limit=1 << 30)), 0, sorted(json.dumps(x, sort_keys=True, default=str)
                                                      for x in st.identities()))
    st.reject(dets=[int(d[0][0])], reason="bad_pose", author="ana", ts="2026-12-08T10:00:00+00:00")
    st.reject(dets=[int(d[1][0])], reason="bad_pose", author="ana", ts="2026-12-08T10:02:00+00:00")
    st.close()
    for rel in KEPT:
        (ws.root / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws.root / rel).write_bytes(rel.encode())
    with Book(root):  # the accounts database, as a server makes it
        pass
    (root / "_media").mkdir()
    (root / "_media" / "entry.bin").write_bytes(b"media")
    return ws, backup, pristine, d


def _unchanged(ws, before) -> None:
    files, meaning = before
    assert _files(ws.root.parent) == files and _meaning(ws) == meaning and _leftovers(ws) == []


def _before(ws) -> tuple:
    return _files(ws.root.parent), _meaning(ws)


# --------------------------------------------------------------------------- the pristine mark
def test_the_mark_names_the_backup_and_what_it_holds(scene):
    ws, backup, pristine, _ = scene
    m = reset.mark(ws, backup.name, "boss", "as the pipeline left it")
    assert m["backup"] == backup.name and m["by"] == "boss" and m["note"] == "as the pipeline left it"
    assert m["facts"]["human_statements"] == 0 and m["facts"]["identities"] == len(pristine[2])
    assert reset.pristine(ws) == m and _leftovers(ws) == []
    assert not list((backup / "ws").glob("state.sqlite3-*"))  # the backup was read, never opened in place


def test_the_mark_refuses_what_is_not_this_recordings_state(scene, tmp_path):
    ws, backup, _, _ = scene

    def refused(code, target):
        with pytest.raises(reset.Refused) as e:
            reset.mark(ws, target, "boss")
        assert e.value.code == code and reset.pristine(ws) is None and _leftovers(ws) == []

    refused("pristine.no_backup", "nothing-here")
    other = backup.with_name("another_recording.backup-20260101-000000")
    shutil.copytree(backup, other)
    refused("pristine.other_recording", other.name)
    part = backup.with_name(f"{NAME}.backup-20260101-000001")
    shutil.copytree(backup, part)
    (part / "ws" / "arrays" / "flags.npy").unlink()
    refused("pristine.incomplete", part.name)
    moved = backup.with_name(f"{NAME}.backup-20260101-000002")
    shutil.copytree(backup, moved)
    (moved / "ws" / "source.json").write_text(json.dumps({"tiny": True, "calibration": {"sha256": "x"}}))
    refused("pristine.inputs_changed", moved.name)
    opened = backup.with_name(f"{NAME}.backup-20260101-000004")  # somebody opened the backup as a workspace and wrote
    shutil.copytree(backup, opened)
    (opened / "ws" / "state.sqlite3-wal").write_bytes(bytes(64))
    refused("pristine.in_use", opened.name)
    dets = backup.with_name(f"{NAME}.backup-20260101-000003")
    shutil.copytree(backup, dets)
    with open(dets / "ws" / "arrays" / "det.npz", "ab") as f:
        f.write(b"\0")
    refused("pristine.inputs_changed", dets.name)


def test_the_mark_refuses_a_backup_from_before_the_last_pipeline_step(scene):
    ws, backup, _, _ = scene
    version = reset.facts(backup / "ws" / "state.sqlite3", still=True)["version"]
    p = core.Pipeline(NAME, ws.root.parent)
    p.set_options(no_reid=True)
    core.write_json(p.ready_path, {"ready": core.now(), "state_version": version + 3})  # a later stage wrote more
    with pytest.raises(reset.Refused) as e:
        reset.mark(ws, backup.name, "boss")
    assert e.value.code == "pristine.pipeline_changed" and reset.pristine(ws) is None
    core.write_json(p.ready_path, {"ready": core.now(), "state_version": version})
    assert reset.mark(ws, backup.name, "boss")["pipeline"]["state_version"] == version


def test_the_mark_refuses_a_state_that_does_not_verify(scene, monkeypatch):
    ws, backup, _, _ = scene

    def broken(_ws):
        raise AssertionError("tracklet 1: identity 2 != rebuilt 3")
    monkeypatch.setattr(reset, "_verified", broken)
    with pytest.raises(reset.Refused) as e:
        reset.mark(ws, backup.name, "boss")
    assert e.value.code == "pristine.not_consistent" and reset.pristine(ws) is None and _leftovers(ws) == []


# --------------------------------------------------------------------------- the reset
def test_a_reset_gives_the_pristine_state_keeps_the_work_and_says_who_and_why(scene):
    ws, backup, pristine, _ = scene
    reset.mark(ws, backup.name, "boss")
    files = _files(ws.root.parent)
    worked = _meaning(ws)
    assert worked[1] == 2
    record = reset.reset(ws, "overseer", "the labeler asked to start again")
    assert _meaning(ws) == pristine and _leftovers(ws) == []
    assert record["after"]["human_statements"] == 0 and record["before"]["human"] == 2
    # the labeler's work: a backup that restores to the state before the reset
    kept = Path(record["before"]["backup"])
    assert kept.parent == ws.root.parent / "_backups" and f".{reset.WHY}-" in kept.name
    target = Workspace(NAME, ws.root.parent.parent / "restored" / NAME)
    shutil.copytree(kept / "ws", target.root)
    assert _meaning(target) == worked
    # who and why: in the recording (where a reset does not reach) and beside the backup
    assert [(r["by"], r["note"]) for r in reset.history(ws)] == [("overseer", "the labeler asked to start again")]
    assert json.loads((kept / "reset.json").read_text())["id"] == record["id"]
    # everything else is as it was: the mark, caches, drafts, accounts, the media store, the pristine backup
    after = _files(ws.root.parent)
    same = [k for k in files if not k.startswith(f"{NAME}/arrays/") and k != f"{NAME}/source.json"]
    assert all(after[k] == files[k] for k in same)
    assert {f"{NAME}/{rel}" for rel in KEPT} | {"app.sqlite3", "_media/entry.bin", f"{NAME}/{reset.PRISTINE}"} <= set(same)
    # and again, after more work: the second reset keeps only what was done since
    st = State.open(ws)
    st.reject(dets=[int(scene[3][2][0])], reason="bad_pose", author="ana")
    st.close()
    second = reset.reset(ws, "overseer", "again")
    assert _meaning(ws) == pristine and second["before"]["human"] == 1 and len(reset.history(ws)) == 2


def test_a_recording_that_does_not_exist_is_refused(scene):
    ws, backup, _, _ = scene
    nowhere = Workspace.of("no_such_recording", ws.root.parent)
    for call in (lambda: reset.reset(nowhere, "overseer", "why"), lambda: reset.mark(nowhere, backup.name, "boss"),
                 lambda: reset.check(nowhere)):
        with pytest.raises(reset.Refused) as e:
            call()
        assert e.value.code == "reset.no_recording"
    assert not nowhere.root.exists()
    assert cli.main(["reset", "no_such_recording", "--data-root", str(ws.root.parent), "--by", "a", "--note", "b",
                     "--apply"]) == 1


def test_who_and_why_are_required(scene):
    ws, backup, _, _ = scene
    reset.mark(ws, backup.name, "boss")
    before = _before(ws)
    for by, note in (("", "why"), ("overseer", ""), (None, None)):
        with pytest.raises(reset.Refused) as e:
            reset.reset(ws, by, note)
        assert e.value.code == "reset.who_and_why"
    _unchanged(ws, before)


def test_every_refusal_leaves_the_recording_untouched(scene):
    ws, backup, _, _ = scene
    root = ws.root
    before = _before(ws)

    def refused(code):
        with pytest.raises(reset.Refused) as e:
            reset.reset(ws, "overseer", "why")
        assert e.value.code == code, e.value
        with pytest.raises(reset.Refused):
            reset.check(ws)  # the dry run says the same

    refused("reset.no_pristine")
    _unchanged(ws, before)
    reset.mark(ws, backup.name, "boss")
    before = _before(ws)
    other = os.getppid()  # a process that is alive and is not this one
    # the pipeline is working on it / it is not READY
    p = core.Pipeline(NAME, root.parent)
    core.write_json(p.lock_path, {"pid": other, "since": core.now()})
    refused("reset.pipeline_running")
    p.lock_path.unlink()
    core.write_json(p.rebuild_path, {"since": core.now(), "pid": other, "stage": "decide"})
    refused("reset.being_prepared")
    p.rebuild_path.unlink()
    p.dir.rmdir()
    # a locked operation
    st = State.open(ws)
    with reconcile.hold(st, "boss", "reconcile"):
        refused("reset.locked")
    st.close()
    # a publication that has not finished, a draft being built
    record = root / "drafts" / "de2_x_v1" / "publish.json"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"tag": "de2_x_v1", "status": "publishing", "by": "boss"}))
    refused("reset.publication_in_progress")
    record.write_text(json.dumps({"tag": "de2_x_v1", "status": "published"}))
    job = root / "drafts" / "job.progress.json"
    job.write_text(json.dumps({"stage": "export", "updated": core.now()}))
    refused("reset.publication_in_progress")
    job.write_text(json.dumps({"stage": "finished", "updated": core.now()}))
    shutil.rmtree(record.parent)
    job.unlink()
    # another reset
    (root / reset.DIR).mkdir(exist_ok=True)
    (root / reset.DIR / "lock").write_text(json.dumps({"pid": other, "by": "someone"}))
    refused("reset.busy")
    (root / reset.DIR / "lock").unlink()
    (root / reset.DIR).rmdir()
    _unchanged(ws, before)


def test_a_reset_is_refused_when_the_marked_backup_or_the_recording_moved_since_the_mark(scene):
    ws, backup, _, _ = scene
    reset.mark(ws, backup.name, "boss")
    mark = (ws.root / reset.PRISTINE).read_text()

    def refused(code):
        before = _before(ws)
        with pytest.raises(reset.Refused) as e:
            reset.reset(ws, "overseer", "why")
        assert e.value.code == code, e.value
        _unchanged(ws, before)

    # the backup's files changed after the mark
    flags = backup / "ws" / "import" / "extra.json"
    flags.parent.mkdir(exist_ok=True)
    flags.write_text("{}")
    refused("reset.pristine_changed")
    flags.unlink()
    # the pipeline changed the recording after the mark
    m = json.loads(mark)
    (ws.root / reset.PRISTINE).write_text(json.dumps({**m, "pipeline": {"stages": {"decide": "old"},
                                                                        "state_version": 1}}))
    refused("pristine.pipeline_changed")
    (ws.root / reset.PRISTINE).write_text(mark)
    # the recording's inputs changed after the mark
    source = ws.source_json.read_text()  # (replaced, never written in place: a backup's files are hard links)
    core.write_json(ws.source_json, {**json.loads(source), "detection_store": {"path": "elsewhere"}})
    refused("pristine.inputs_changed")
    core.write_json(ws.source_json, json.loads(source))
    # the backup is gone
    shutil.move(str(backup), str(backup) + ".away")
    refused("reset.pristine_missing")


@pytest.mark.parametrize("at", ["staged", "backed_up", "aside:state.sqlite3-shm", "aside:state.sqlite3",
                                "aside:import", "in:state.sqlite3", "in:arrays", "in:import", "verified"])
def test_a_failure_at_any_step_leaves_the_recording_exactly_as_it_was(scene, at):
    ws, backup, _, _ = scene
    reset.mark(ws, backup.name, "boss")
    before = _before(ws)
    with pytest.raises(reset.Failed):
        reset.reset(ws, "overseer", "why", _fail_at=at)
    files, meaning = before
    after = _files(ws.root.parent)
    made = {k for k in after if k not in files}  # a failed reset may leave the backup it took: nothing else
    assert all(k.startswith(f"_backups/{NAME}.{reset.WHY}-") for k in made)
    assert {k: v for k, v in after.items() if k not in made} == files
    assert _meaning(ws) == meaning and _leftovers(ws) == [] and reset.history(ws) == []
    assert not list((ws.root / reset.DIR).glob("*.events.json")) if (ws.root / reset.DIR).is_dir() else True


def test_a_state_that_does_not_verify_in_place_is_not_served(scene, monkeypatch):
    ws, backup, _, _ = scene
    reset.mark(ws, backup.name, "boss")
    before = _before(ws)
    real, calls = reset._verified, []

    def second_fails(w):
        calls.append(w)
        if len(calls) == 2:
            raise AssertionError("memory differs from the files")
        return real(w)
    monkeypatch.setattr(reset, "_verified", second_fails)
    with pytest.raises(reset.Failed) as e:
        reset.reset(ws, "overseer", "why")
    assert "reset.not_consistent" in str(e.value)
    monkeypatch.setattr(reset, "_verified", real)
    assert _meaning(ws) == before[1] and _leftovers(ws) == []


def test_an_answer_saved_after_the_backup_stops_the_reset_and_is_kept(scene, monkeypatch):
    ws, backup, _, d = scene
    reset.mark(ws, backup.name, "boss")
    real = reset._events

    def late_answer(db):  # a request that was in flight when the server released the recording
        st = State.open(ws)
        st.reject(dets=[int(d[2][0])], reason="bad_pose", author="ana")
        st.close()
        return real(db)
    monkeypatch.setattr(reset, "_events", late_answer)
    with pytest.raises(reset.Failed) as e:
        reset.reset(ws, "overseer", "why")
    assert "reset.changed_meanwhile" in str(e.value)
    assert _meaning(ws)[1] == 3 and _leftovers(ws) == []  # the late answer is in the recording, nothing was reset


def test_two_resets_at_once_one_runs_the_other_is_refused(scene):
    ws, backup, _, _ = scene
    reset.mark(ws, backup.name, "boss")
    lock = reset._claim(ws.root, "first")
    with pytest.raises(reset.Refused) as e:
        reset._claim(ws.root, "second")
    assert e.value.code == "reset.busy"
    lock.unlink()
    lock.write_text(json.dumps({"pid": _dead_pid(), "by": "gone"}))  # a claimant that died is replaced, once
    assert reset._claim(ws.root, "third").is_file()


# --------------------------------------------------------------------------- a crash
@pytest.mark.parametrize("at", ["staged", "backed_up", "aside:state.sqlite3", "aside:arrays", "in:state.sqlite3",
                                "in:source.json", "verified"])
def test_a_crash_before_the_commit_point_is_rolled_back_by_the_next_command(scene, monkeypatch, at):
    ws, backup, pristine, _ = scene
    reset.mark(ws, backup.name, "boss")
    before = _before(ws)
    with monkeypatch.context() as m:  # the process dies at `at`: nothing is put back
        m.setattr(reset, "_rollback", lambda root, j: None)
        with pytest.raises(reset.Failed):
            reset.reset(ws, "overseer", "why", _fail_at=at)
    journal = ws.root / reset.DIR / "journal.json"
    j = json.loads(journal.read_text())
    journal.write_text(json.dumps({**j, "pid": _dead_pid()}))
    (ws.root / reset.DIR / "lock").write_text(json.dumps({"pid": _dead_pid()}))
    if j["marker"]:
        assert core.rebuilding(ws.root)  # a server answers "being prepared" until it is settled
    assert reset.interrupted(ws)["phase"] in ("preparing", "swapping")
    assert reset.recover(ws) == "rolled_back"
    assert _meaning(ws) == before[1] and _leftovers(ws) == [] and not core.rebuilding(ws.root)
    assert reset.recover(ws) is None
    reset.reset(ws, "overseer", "now it works")  # and a reset works afterwards
    assert _meaning(ws) == pristine


def test_a_crash_in_the_middle_of_the_rollback_is_finished_by_the_next_one(scene, monkeypatch):
    ws, backup, _, _ = scene
    reset.mark(ws, backup.name, "boss")
    before = _before(ws)
    real_move, moved = reset._move, []

    def dies_after_two(src, dst, deadline):
        if "reset.aside-" in str(src) and len(moved) == 2:
            raise KeyboardInterrupt  # the process is killed while putting the files back
        if "reset.aside-" in str(src):
            moved.append(src)
        return real_move(src, dst, deadline)
    with monkeypatch.context() as m:
        m.setattr(reset, "_move", dies_after_two)
        with pytest.raises(KeyboardInterrupt):
            reset.reset(ws, "overseer", "why", _fail_at="verified")
    journal = ws.root / reset.DIR / "journal.json"
    journal.write_text(json.dumps({**json.loads(journal.read_text()), "pid": _dead_pid()}))
    assert reset.recover(ws) == "rolled_back"
    assert _meaning(ws) == before[1] and _leftovers(ws) == []


def test_a_crash_after_the_commit_point_is_completed(scene, monkeypatch):
    ws, backup, pristine, _ = scene
    reset.mark(ws, backup.name, "boss")
    with monkeypatch.context() as m:
        def dies(root, j):
            raise KeyboardInterrupt
        m.setattr(reset, "_finish", dies)
        with pytest.raises(KeyboardInterrupt):
            reset.reset(ws, "overseer", "why")
    journal = ws.root / reset.DIR / "journal.json"
    journal.write_text(json.dumps({**json.loads(journal.read_text()), "pid": _dead_pid()}))
    assert reset.interrupted(ws)["phase"] == "committed" and core.rebuilding(ws.root)
    assert reset.recover(ws) == "completed"
    assert _meaning(ws) == pristine and _leftovers(ws) == []
    assert [(r["by"], r["note"]) for r in reset.history(ws)] == [("overseer", "why")]


# --------------------------------------------------------------------------- held files
def test_a_database_another_connection_has_open_is_seen(scene):
    ws, _, _, _ = scene
    assert not reset._held(ws.db)
    st = State.open(ws)
    assert reset._held(ws.db)
    st.close()
    assert not reset._held(ws.db)


def test_a_connection_that_appears_during_the_exchange_stops_the_reset(scene, monkeypatch):
    """Linux moves a file a process has open (the process then writes into the moved file): the database set aside is
    checked for other connections before anything is put in its place."""
    ws, backup, _, _ = scene
    reset.mark(ws, backup.name, "boss")
    before = _before(ws)
    real = reset._held
    monkeypatch.setattr(reset, "_held", lambda db: "reset.aside-" in str(db) or real(db))
    with pytest.raises(reset.Failed) as e:
        reset.reset(ws, "overseer", "why")
    assert "reset.files_held" in str(e.value)
    monkeypatch.setattr(reset, "_held", real)
    assert _meaning(ws) == before[1] and _leftovers(ws) == []


@pytest.mark.skipif(os.name != "nt", reason="a file held open blocks a move only on Windows")
def test_files_that_stay_held_fail_the_reset_and_everything_is_put_back(scene, monkeypatch):
    ws, backup, _, _ = scene
    reset.mark(ws, backup.name, "boss")
    before = _before(ws)
    monkeypatch.setitem(config.__dict__, "RESET_RELEASE_TIMEOUT_S", 1)
    with open(ws.arrays / "flags.npy", "rb"):  # a process that does not let go (no de2 server: it would have)
        with pytest.raises(reset.Failed) as e:
            reset.reset(ws, "overseer", "why")
    assert "reset.files_held" in str(e.value)
    assert _meaning(ws) == before[1] and _leftovers(ws) == []


# --------------------------------------------------------------------------- time spent
def test_working_time_survives_a_reset(scene):
    ws, backup, _, _ = scene
    reset.mark(ws, backup.name, "boss")
    def number_answers():  # as the edit path does (State.reject alone leaves the answer number empty)
        conn = sqlite3.connect(ws.db)
        conn.execute("UPDATE evidence SET answer = id WHERE source = 'human'")
        conn.commit()
        conn.close()

    table = lambda: timespent.table([], [], {NAME: timespent.with_kept(timespent.answer_events(ws.db), ws.root)})  # noqa: E731
    number_answers()
    before = table()["rows"]
    assert [(r["user"], r["active_s"], r["answers"]) for r in before] == [("ana", 120.0, 2)]
    record = reset.reset(ws, "overseer", "why")
    assert timespent.answer_events(ws.db)[0] == []  # the state itself holds none of it any more
    assert table()["rows"] == before
    # the work done after the reset adds to it (answer numbers start again: they are not confused)
    st = State.open(ws)
    st.reject(dets=[int(scene[3][2][0])], reason="bad_pose", author="ana", ts="2026-12-08T10:03:00+00:00")
    st.close()
    number_answers()
    assert [(r["active_s"], r["answers"]) for r in table()["rows"]] == [(180.0, 3)]
    # the backup put back by hand brings the same events back: counted once
    reset.reset(ws, "overseer", "again")
    for name in ("state.sqlite3", "arrays", "source.json"):
        src, dst = Path(record["before"]["backup"]) / "ws" / name, ws.root / name
        if src.is_dir():
            shutil.rmtree(dst)
            shutil.copytree(src, dst)
        else:
            shutil.copyfile(src, dst)
    assert [(r["active_s"], r["answers"]) for r in table()["rows"]] == [(180.0, 3)]
    # ... and a reset of that restored work keeps the same events a second time: still counted once
    reset.reset(ws, "overseer", "once more")
    assert len(reset.kept_events(ws.root)) == 3
    assert [(r["active_s"], r["answers"]) for r in table()["rows"]] == [(180.0, 3)]


# --------------------------------------------------------------------------- a serving process
def _cli(*args) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(Path(de2.__file__).resolve().parents[1]), "CUDA_VISIBLE_DEVICES": ""}
    return subprocess.run([sys.executable, "-m", "de2", *args], env=env, capture_output=True, text=True, timeout=120)


def test_a_server_that_has_the_recording_open_lets_go_and_serves_the_pristine_state_without_a_restart(scene):
    """The server is this process (the application with its release watcher running, the State open); the reset is
    another process, as ``docker exec`` beside the serving container."""
    ws, backup, pristine, _ = scene
    reset.mark(ws, backup.name, "boss")
    data = ws.root.parent
    with TestClient(create_app(data, dev=True, warm=False)) as server:
        people = server.get(f"/api/r/{NAME}/people")
        assert people.status_code == 200
        key = str(ws.root.resolve())
        held = State._instances[key]  # the server holds the state open (on Windows: its files cannot be moved)
        assert len(held.statements()) == 2
        version = server.get(f"/api/r/{NAME}/epoch").json()["version"]
        done = _cli("reset", NAME, "--data-root", str(data), "--by", "overseer", "--note", "start again", "--apply")
        assert done.returncode == 0, done.stderr + done.stdout
        record = json.loads(done.stdout[done.stdout.index("{"):])
        assert record["server_released"] is True and record["after"]["human_statements"] == 0
        # no restart: the next request opens the pristine state; the page's version token is another one
        assert server.get(f"/api/r/{NAME}/people").status_code == 200
        now = State._instances[key]
        assert now is not held and len(now.statements()) == 0
        assert server.get(f"/api/r/{NAME}/epoch").json()["version"] != version
        assert server.get("/api/recordings").json()["recordings"][0]["dataset"] == NAME
    assert _meaning(ws) == pristine and _leftovers(ws) == []


def test_while_the_reset_runs_the_server_answers_being_prepared(scene):
    ws, backup, _, _ = scene
    data = ws.root.parent
    server = TestClient(create_app(data, dev=True, warm=False))
    assert server.get(f"/api/r/{NAME}/people").status_code == 200
    core.write_json(ws.root / "pipeline" / core.REBUILD, {"since": core.now(), "pid": os.getpid(), "stage": "reset"})
    for call in (server.get(f"/api/r/{NAME}/people"), server.get(f"/api/r/{NAME}/epoch"),
                 server.post(f"/api/r/{NAME}/edit/commit", json={}, headers={"X-Requested-With": "de2"})):
        assert call.status_code == 409 and call.json()["code"] == "recording.preparing"
    assert str(ws.root.resolve()) not in State._instances  # released: an answer cannot be saved into the old state
    assert server.get("/api/recordings").json()["recordings"] == []


def test_every_opening_of_a_state_has_its_own_version_token(scene):
    ws, _, _, _ = scene
    a = State.open(ws)
    first = a.opening
    a.close()
    b = State.open(ws)
    assert b.opening != first  # the epoch alone (0 again after a restart) would not tell the two apart
    b.close()


# --------------------------------------------------------------------------- the command line
def test_the_command_line_is_a_dry_run_unless_told_to_apply(scene, capsys):
    ws, backup, pristine, _ = scene
    data = str(ws.root.parent)
    assert cli.main(["reset", NAME, "--data-root", data, "--by", "overseer", "--note", "why"]) == 1
    assert "reset.no_pristine" in capsys.readouterr().err
    assert cli.main(["pristine", NAME, "--data-root", data]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["pristine"] is None and [b["name"] for b in listed["backups"]] == [backup.name]
    assert cli.main(["pristine", NAME, backup.name, "--data-root", data]) == 1  # who says so?
    assert cli.main(["pristine", NAME, backup.name, "--data-root", data, "--by", "boss"]) == 0
    capsys.readouterr()
    before = _before(ws)
    assert cli.main(["reset", NAME, "--data-root", data, "--by", "overseer", "--note", "why"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["dry_run"] and shown["current"]["human"] == 2 and shown["pristine"]["human_statements"] == 0
    _unchanged(ws, before)
    assert cli.main(["reset", NAME, "--data-root", data, "--note", "why", "--apply"]) == 1  # by whom?
    _unchanged(ws, before)
    assert cli.main(["reset", NAME, "--data-root", data, "--by", "overseer", "--note", "why", "--apply"]) == 0
    assert _meaning(ws) == pristine
    assert cli.main(["reset", NAME, "--data-root", data, "--recover"]) == 0

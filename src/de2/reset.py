"""Reset a recording to its pristine state while a server serves it (docs/REDESIGN.md 19.5; docs/operations.md).

Why it exists. Labelers practise on their own recordings and are told a recording can always be put back. The manual
restore (19.4) needs the server stopped; this does the same exchange of files with the server running, through the
mechanism by which the pipeline already makes a server let go of a recording (``pipeline/rebuild.json`` ->
``de2.web.app.release_recording`` -> ``pipeline/released.json`` -> 409 ``recording.preparing`` until the marker goes).
Two processes, no call between them: this module runs in the command's process (``python -m de2 reset``; inside the
container while it serves), the server only reads the marker.

**Which state is pristine is said, never guessed.** ``mark(ws, backup, by, note)`` writes ``<recording>/pristine.json``:
the backup's folder name, a digest of its content, the pipeline's results at that moment, who and when. It refuses a
backup of another recording, an incomplete one, one whose inputs (``source.json`` apart from the pipeline's time stamp;
the detection table) differ from the recording's, one older than the recording's last pipeline step, and one that does
not pass ``State.verify``.

**The reset** (``reset(ws, by, note)``), in this order - everything that can refuse or fail without touching the
recording comes first:

1. Refusals (``check``): no pristine mark, the marked backup gone or changed, inputs or pipeline results changed since
   the mark, the pipeline running or the recording not READY, a locked operation, a publication or a draft in progress,
   another reset running.
2. ``resets/lock`` (exclusive), the pipeline's ``run.lock``, and the journal ``resets/journal.json`` (phase
   ``preparing``).
3. The pristine files are COPIED into ``<recording>/reset.staging-<id>/`` and verified there (``State.verify``).
4. The rebuild marker is written; a server closes the recording within ``PIPELINE_RELEASE_CHECK_S`` and says so.
5. The current state is backed up (``reconcile.snapshot``, from the released files: the database and the arrays of
   one moment) into ``_backups/<recording>.before_reset-<time>/``; the people's events (answers, undos, skips) are
   copied to ``resets/<id>.events.json`` for the time table (``kept_events``).
6. Nobody else may have the database open (``_held``; a rename fails on Windows, the WAL file stays on Linux).
7. Journal phase ``swapping``: the live state files move to ``reset.aside-<id>/`` (temporary names inside the
   recording: renames on one volume); the database set aside must again be open nowhere else and equal the backup of
   step 5 (an answer that slipped in between makes the reset fail and roll back); the staged files move in. The
   state is verified again in place.
8. Journal phase ``committed``; the record goes to ``resets/log.jsonl`` (and beside the step-5 backup); the aside and
   staging folders, the marker, the locks and the journal are removed. The server opens the recording on the next
   request; pages see a new version token (``GET epoch``) and re-read.

Any failure in 3-7 puts everything back (``_rollback``: the aside files return, the marker goes) and raises. A crash
leaves the journal: the next ``reset`` or ``reset --recover`` rolls back (phases ``preparing``, ``swapping``) or finishes
(``committed``) before anything else; until then the server answers ``recording.preparing``.

Untouched: ``app.sqlite3`` (accounts, assignments, sessions, the activity signal), ``_guide``, ``_media``, the
recording's ``cache/``, ``inputs/``, ``pipeline/`` (apart from the marker), ``grouping/``, ``drafts/``, ``pristine.json``
and ``resets/``.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import config
from .workspace import Workspace

PRISTINE = "pristine.json"
DIR = "resets"
STATE_ITEMS = ("state.sqlite3", "state.sqlite3-wal", "state.sqlite3-shm", "arrays", "source.json", "import")
BACKUP_ITEMS = ("state.sqlite3", "arrays", "source.json", "import")  # what a backup holds (reconcile.snapshot)
WAL_FILES = ("state.sqlite3-wal", "state.sqlite3-shm")
ASIDE_ORDER = WAL_FILES + ("state.sqlite3", "arrays", "source.json", "import")  # the write-ahead files leave first
ROLLBACK_ORDER = WAL_FILES + ("arrays", "source.json", "import", "state.sqlite3")  # and the database returns last
REQUIRED = ("state.sqlite3", "arrays/det.npz", "arrays/tracklet_of.npy", "arrays/flags.npy", "source.json")
WHY = "before_reset"
STAGE = "reset"


class Refused(Exception):
    """The reset or the mark is refused; nothing was changed. ``code`` names the reason."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


class Failed(RuntimeError):
    """The reset started and failed; the recording is as it was before."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _alive(pid) -> bool:
    from .reconcile import _alive as alive
    try:
        return alive(int(pid))
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------- what a state folder holds
def _quiet(db: Path) -> bool:
    """No write-ahead content beside the database: none, or an empty log (a read-only reader leaves an empty one)."""
    wal = Path(db).with_name(Path(db).name + "-wal")
    return not wal.exists() or wal.stat().st_size == 0


def _read_only(db: Path, still: bool) -> sqlite3.Connection:
    """A read-only connection. ``still`` (a backup, a file nobody writes): opened as immutable, so that SQLite writes
    nothing beside it - a plain read-only connection to a WAL database creates ``-wal`` / ``-shm`` files there."""
    uri = f"{Path(db).resolve().as_uri()}?mode=ro" + ("&immutable=1" if still and _quiet(db) else "")
    return sqlite3.connect(uri, uri=True, timeout=5)


def facts(db: Path, still: bool = False) -> dict:
    """Counts read from a state database without opening a State: ``{version, evidence, human, asked, asked_by,
    identities}``. ``still``: see ``_read_only``."""
    conn = _read_only(db, still)
    try:
        n, last = conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM evidence").fetchone()
        human = conn.execute("SELECT COUNT(*) FROM evidence WHERE source = 'human'").fetchone()[0]
        asked, asked_last = conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM asked").fetchone()
        people = conn.execute("SELECT COUNT(*) FROM asked WHERE by IS NOT NULL").fetchone()[0]
        identities = conn.execute("SELECT COUNT(*) FROM identities").fetchone()[0]
    finally:
        conn.close()
    return {"version": int(last), "evidence": int(n), "human": int(human), "asked": int(asked),
            "asked_last": int(asked_last), "asked_by": int(people), "identities": int(identities)}


def _same_moment(a: dict, b: dict) -> bool:
    return all(a[k] == b[k] for k in ("version", "evidence", "human", "asked", "asked_last", "asked_by"))


def _sha(path: Path, h=None):
    h = h or hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h


def content_digest(folder: Path) -> str:
    """A digest of a backup's files (``BACKUP_ITEMS``; names and bytes)."""
    folder = Path(folder)
    h = hashlib.sha256()
    for name in BACKUP_ITEMS:
        p = folder / name
        files = sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else ([p] if p.is_file() else [])
        for f in files:
            h.update(f.relative_to(folder).as_posix().encode() + b"\0")
            _sha(f, h)
            h.update(b"\0")
    return h.hexdigest()


def pipeline_digest(root: Path) -> dict | None:
    """What the pipeline last made of the recording: each stage's output digest and the READY state version; None for a
    recording the pipeline did not make."""
    d = Path(root) / "pipeline"
    if not (d / "options.json").is_file():
        return None
    stages = {p.stem: (_read(p, {}) or {}).get("output_digest") for p in sorted((d / "manifests").glob("*.json"))}
    return {"stages": stages, "state_version": (_read(d / "ready.json", {}) or {}).get("state_version")}


def _source_differences(a: dict, b: dict) -> list[str]:
    skip = {"pipeline"}  # {version, updated}: the time of the pipeline's last write, not an input
    return sorted(k for k in (set(a) | set(b)) - skip if a.get(k) != b.get(k))


# --------------------------------------------------------------------------- backups and the pristine mark
def backups_root(ws: Workspace) -> Path:
    return Path(ws.root).parent / "_backups"


def backups(ws: Workspace) -> list[dict]:
    """The recording's backups under ``<data root>/_backups``, oldest first: ``{name, taken, ...facts}``."""
    out = []
    root = backups_root(ws)
    for p in sorted(root.glob(f"{ws.dataset}.*")) if root.is_dir() else []:
        db = p / "ws" / "state.sqlite3"
        if not db.is_file():
            continue
        try:
            f = facts(db, still=True)
        except sqlite3.Error as exc:
            f = {"error": str(exc)}
        out.append({"name": p.name, "taken": datetime.fromtimestamp(db.stat().st_mtime).isoformat(timespec="seconds"),
                    **f})
    return out


def resolve_backup(ws: Workspace, backup) -> Path:
    """The backup folder (the one that holds ``ws/``) from a folder name under ``_backups`` or a path."""
    given = Path(str(backup))
    for p in (backups_root(ws) / given.name if given.parent == Path(".") else given, given):
        if p.name == "ws" and p.is_dir():
            p = p.parent
        if (p / "ws").is_dir():
            return p
    raise Refused("pristine.no_backup", f"no backup at {backup} (looked under {backups_root(ws)})")


def check_backup(ws: Workspace, backup: Path) -> dict:
    """The backup's facts, or ``Refused``: another recording's, incomplete, in use, other inputs, older than the
    recording's last pipeline step."""
    backup = Path(backup)
    copy = backup / "ws"
    if not backup.name.startswith(ws.dataset + "."):
        raise Refused("pristine.other_recording", f"{backup.name} is not a backup of {ws.dataset}")
    missing = [n for n in REQUIRED if not (copy / n).is_file()]
    if missing:
        raise Refused("pristine.incomplete", f"{backup.name} lacks {', '.join(missing)}")
    if not _quiet(copy / "state.sqlite3"):
        raise Refused("pristine.in_use", f"{backup.name} has a write-ahead log with content beside its database: "
                                         "something opened it as a workspace and wrote; a backup is never opened in "
                                         "place")
    differs = _source_differences(_read(copy / "source.json", {}) or {}, _read(ws.source_json, {}) or {})
    if differs:
        raise Refused("pristine.inputs_changed", f"source.json of {backup.name} and of the recording differ in "
                                                 f"{', '.join(differs)}: the backup was taken on other inputs")
    live = ws.det_npz
    if not live.is_file() or not (os.path.samefile(live, copy / "arrays" / "det.npz")
                                  or _sha(live).digest() == _sha(copy / "arrays" / "det.npz").digest()):
        raise Refused("pristine.inputs_changed", f"the detection table of {backup.name} is not the recording's "
                                                 "(detections were replaced or recovered since)")
    f = facts(copy / "state.sqlite3", still=True)
    pipe = pipeline_digest(ws.root)
    ready = (pipe or {}).get("state_version")
    if ready is not None and f["version"] < int(ready):
        raise Refused("pristine.pipeline_changed",
                      f"{backup.name} ends at statement {f['version']}; the pipeline's last step left the recording "
                      f"at {ready}: the backup is from before it")
    return f


def _stage(backup: Path, target: Path) -> None:
    """Copy the backup's state files into ``target`` (copies, never links: the backup must stay as it is)."""
    target.mkdir(parents=True)
    for name in BACKUP_ITEMS:
        src = backup / "ws" / name
        if src.is_dir():
            shutil.copytree(src, target / name)
        elif src.is_file():
            shutil.copyfile(src, target / name)


def _verified(ws: Workspace) -> dict:
    """Open the state folder as a State, run ``State.verify`` (what ``python -m de2 verify`` runs), close it."""
    from .state import State
    st = State.open(ws)
    try:
        st.verify()
        return {"identities": len(st.identities()), "human_statements": len(st.statements()),
                "version": st.version()}
    finally:
        st.close()


def _verify_staged(ws: Workspace, staging: Path) -> dict:
    try:
        out = _verified(Workspace(ws.dataset, staging))
    except AssertionError as exc:
        raise Refused("pristine.not_consistent", f"the backup's state does not verify: {str(exc)[:500]}") from None
    shutil.rmtree(staging / "cache", ignore_errors=True)  # what opening it made; the recording keeps its own cache
    return out


def pristine(ws: Workspace) -> dict | None:
    return _read(Path(ws.root) / PRISTINE)


def mark(ws: Workspace, backup, by: str, note: str = "") -> dict:
    """Say which backup is the recording's pristine state. Returns the mark written to ``<recording>/pristine.json``."""
    if not ws.db.is_file():
        raise Refused("reset.no_recording", f"no recording at {ws.root}")
    folder = resolve_backup(ws, backup)
    f = check_backup(ws, folder)
    staging = Path(ws.root) / f"reset.staging-mark-{uuid.uuid4().hex[:8]}"
    try:
        _stage(folder, staging)
        seen = _verify_staged(ws, staging)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    inside = folder.parent.resolve() == backups_root(ws).resolve()
    value = {"backup": folder.name if inside else str(folder), "digest": content_digest(folder / "ws"),
             "pipeline": pipeline_digest(ws.root), "facts": {**f, **seen}, "by": str(by), "at": _now(),
             "note": str(note or "")}
    _write(Path(ws.root) / PRISTINE, value)
    return value


def _marked_backup(ws: Workspace, m: dict) -> Path:
    b = Path(m["backup"])
    return b if b.is_absolute() else backups_root(ws) / b


# --------------------------------------------------------------------------- refusals
def _publication(ws: Workspace) -> str | None:
    drafts = Path(ws.root) / "drafts"
    for rec in sorted(drafts.glob("*/publish.json")) if drafts.is_dir() else []:
        r = _read(rec, {}) or {}
        if r.get("status") == "publishing":
            return f"the publication of {r.get('tag', rec.parent.name)} (by {r.get('by', '?')}, {r.get('at', '?')}) " \
                   "has not finished"
    job = _read(drafts / "job.progress.json", {}) or {}
    if job and job.get("stage") not in ("finished", "failed", "cancelled", "interrupted"):
        try:
            age = time.time() - datetime.fromisoformat(job.get("updated")).timestamp()
        except (TypeError, ValueError):
            age = 0.0
        if age < config.RESET_DRAFT_FRESH_S:
            return f"a label-set draft is being built (stage {job.get('stage')})"
    return None


def interrupted(ws: Workspace) -> dict | None:
    """The journal of a reset that did not finish and whose process is gone."""
    j = _read(Path(ws.root) / DIR / "journal.json")
    return j if j and not _alive(j.get("pid")) else None


def check(ws: Workspace) -> dict:
    """Everything that refuses a reset, in one place (the dry run and the reset both call it). Returns the plan:
    ``{pristine (the mark), backup (its folder), current (the recording's counts now)}``."""
    from . import reconcile
    from .pipeline import core
    root = Path(ws.root)
    if not ws.db.is_file():
        raise Refused("reset.no_recording", f"no recording at {root}")
    j = _read(root / DIR / "journal.json")
    lock = _read(root / DIR / "lock")
    for held in (j, lock):
        if held and _alive(held.get("pid")) and int(held["pid"]) != os.getpid():
            raise Refused("reset.busy", f"another reset (pid {held['pid']}, by {held.get('by', '?')}, since "
                                        f"{held.get('since', '?')}) is running on {ws.dataset}")
    run = _read(root / "pipeline" / "run.lock")
    if run and _alive(run.get("pid")) and int(run["pid"]) != os.getpid():
        raise Refused("reset.pipeline_running", f"the pipeline (pid {run['pid']}, since {run.get('since', '?')}) is "
                                                f"working on {ws.dataset}")
    if not j and (core.rebuilding(root) or not core.is_ready(root)):
        raise Refused("reset.being_prepared", f"{ws.dataset} is being prepared by the pipeline (not READY)")
    marker = reconcile.is_locked(ws)
    if marker is not None:
        raise Refused("reset.locked", f"{ws.dataset} is locked by {marker.get('what', 'an operation')} "
                                      f"({marker.get('by', '?')} since {marker.get('since', '?')})")
    busy = _publication(ws)
    if busy:
        raise Refused("reset.publication_in_progress", busy)
    m = pristine(ws)
    if not m:
        raise Refused("reset.no_pristine", f"{ws.dataset} has no pristine mark; say which backup is pristine first: "
                                           f"python -m de2 pristine {ws.dataset} BACKUP --by NAME")
    folder = _marked_backup(ws, m)
    if not (folder / "ws" / "state.sqlite3").is_file():
        raise Refused("reset.pristine_missing", f"the marked backup {m['backup']} is gone")
    check_backup(ws, folder)
    if pipeline_digest(root) != m.get("pipeline"):
        raise Refused("pristine.pipeline_changed", "the pipeline has changed the recording since the pristine mark "
                                                   f"({m.get('at')}): mark a backup taken after it")
    if content_digest(folder / "ws") != m.get("digest"):
        raise Refused("reset.pristine_changed", f"the marked backup {m['backup']} is not what was marked "
                                                f"({m.get('at')}, by {m.get('by')}): its files changed")
    return {"pristine": m, "backup": str(folder), "current": facts(ws.db)}


# --------------------------------------------------------------------------- the exchange
def _held(db: Path) -> bool:
    """Does another connection have the database open? SQLite removes the write-ahead log when the LAST connection
    closes; after ours closes, a log still there belongs to someone else. (On Windows a held file also refuses the
    rename; on Linux nothing else would tell.)"""
    conn = sqlite3.connect(str(db), timeout=5)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("SELECT COUNT(*) FROM meta").fetchone()
    finally:
        conn.close()
    return db.with_name(db.name + "-wal").exists()


def _move(src: Path, dst: Path, deadline: float) -> None:
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if time.time() > deadline:
                raise Failed(f"reset.files_held: {src.name} stayed open for {int(config.RESET_RELEASE_TIMEOUT_S)} s: "
                             "a process keeps it open (a server of code older than this command must be restarted "
                             "once, or another program holds it)") from None
            time.sleep(0.25)


def _claim(root: Path, by: str) -> Path:
    """``resets/lock``: created exclusively; a lock whose process is gone is taken over by one claimant only."""
    lock = root / DIR / "lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            held = _read(lock, {}) or {}
            if _alive(held.get("pid")):
                raise Refused("reset.busy", f"another reset (pid {held.get('pid')}, by {held.get('by', '?')}) is "
                                            f"running on {root.name}") from None
            stale = lock.with_name(f"lock.stale-{os.getpid()}")
            try:
                os.rename(lock, stale)  # one claimant wins the rename
            except OSError:
                continue
            stale.unlink(missing_ok=True)
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"pid": os.getpid(), "by": by, "since": _now()}, f)
        return lock
    raise Refused("reset.busy", f"another reset is starting on {root.name}")


def _journal(root: Path) -> Path:
    return root / DIR / "journal.json"


def _clear_marker(root: Path, j: dict) -> None:
    if j.get("marker"):
        (root / "pipeline" / "rebuild.json").unlink(missing_ok=True)
        (root / "pipeline" / "released.json").unlink(missing_ok=True)
    if j.get("run_lock"):
        held = _read(root / "pipeline" / "run.lock", {}) or {}
        if held.get("pid") == j.get("pid"):
            (root / "pipeline" / "run.lock").unlink(missing_ok=True)
    if j.get("made_pipeline_dir"):
        try:
            (root / "pipeline").rmdir()
        except OSError:
            pass


def _rollback(root: Path, j: dict) -> None:
    """Put the recording back as it was before the reset ``j`` (idempotent, also after a crash in the middle of
    itself): every file kept aside returns to its place, a staged file that took that place gives way; then the
    temporary folders and the marker go. The database returns LAST and its write-ahead files first: while the
    database is still aside, a write-ahead file in the recording belongs to the staged database (or to nothing) and
    is deleted; once the database is back nothing is deleted any more."""
    aside, staging = root / j["aside"], root / j["staging"]
    deadline = time.time() + float(config.RESET_RELEASE_TIMEOUT_S)
    if aside.is_dir():
        for name in ROLLBACK_ORDER:
            live = root / name
            mine = (aside / name).exists()
            if mine or (name in WAL_FILES and (aside / "state.sqlite3").exists()):
                if live.is_dir():
                    shutil.rmtree(live)
                elif live.exists():
                    live.unlink()
            if mine:
                _move(aside / name, live, deadline)
        shutil.rmtree(aside, ignore_errors=True)
    shutil.rmtree(staging, ignore_errors=True)
    _clear_marker(root, j)
    _journal(root).unlink(missing_ok=True)


def _finish(root: Path, j: dict) -> None:
    """After the commit point (idempotent): the record, then the temporary folders, the marker and the journal."""
    record = j["record"]
    log = root / DIR / "log.jsonl"
    done = {(_json(line) or {}).get("id") for line in log.read_text(encoding="utf-8").splitlines()} \
        if log.is_file() else set()
    if record["id"] not in done:
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
    before = Path(record["before"]["backup"])
    if before.is_dir():
        _write(before / "reset.json", record)
    shutil.rmtree(root / j["aside"], ignore_errors=True)
    shutil.rmtree(root / j["staging"], ignore_errors=True)
    _clear_marker(root, j)
    _journal(root).unlink(missing_ok=True)


def _json(line: str):
    try:
        return json.loads(line)
    except ValueError:
        return None


def recover(ws: Workspace) -> str | None:
    """Settle a reset that was interrupted (its process is gone): ``'rolled_back'`` (the recording is as before it),
    ``'completed'`` (it had passed its commit point), or None when there is none."""
    root = Path(ws.root)
    j = _read(_journal(root))
    if not j:
        lock = _read(root / DIR / "lock")
        if lock and not _alive(lock.get("pid")):
            (root / DIR / "lock").unlink(missing_ok=True)
        return None
    if _alive(j.get("pid")) and int(j["pid"]) != os.getpid():
        raise Refused("reset.busy", f"the reset by {j.get('by', '?')} (pid {j['pid']}) is still running")
    if j.get("phase") == "committed":
        _finish(root, j)
        out = "completed"
    else:
        _rollback(root, j)
        out = "rolled_back"
    lock = _read(root / DIR / "lock")
    if lock and (not _alive(lock.get("pid")) or lock.get("pid") == os.getpid()):
        (root / DIR / "lock").unlink(missing_ok=True)
    return out


def _events(db: Path) -> dict:
    """The people's moments in a state (what ``web.timespent.answer_events`` reads): answers and undos, skips and not
    sure."""
    conn = _read_only(db, still=True)
    try:
        ev = conn.execute("SELECT author, ts, kind, answer FROM evidence WHERE source = 'human'").fetchall()
        asked = conn.execute("SELECT by, ts, answer FROM asked WHERE by IS NOT NULL").fetchall()
    finally:
        conn.close()
    return {"evidence": [list(r) for r in ev], "asked": [list(r) for r in asked]}


def kept_events(root: Path) -> list[dict]:
    """The events every reset of the recording kept (``resets/<id>.events.json``): ``[{reset, evidence: [[author, ts,
    kind, answer]], asked: [[by, ts, answer]]}]``. Read by the time table; a recording never reset has none."""
    out = []
    d = Path(root) / DIR
    for p in sorted(d.glob("*.events.json")) if d.is_dir() else []:
        e = _read(p)
        if e:
            out.append(e)
    return out


def history(ws: Workspace) -> list[dict]:
    log = Path(ws.root) / DIR / "log.jsonl"
    return [r for r in map(_json, log.read_text(encoding="utf-8").splitlines()) if r] if log.is_file() else []


def reset(ws: Workspace, by: str, note: str, say=None, _fail_at: str | None = None) -> dict:
    """Put the recording back to its marked pristine state (module docstring). Returns the record written to
    ``resets/log.jsonl``. ``Refused``: nothing was touched. ``Failed`` or any other exception: the recording is as it
    was before. ``_fail_at`` (tests): raise at that step."""
    from . import reconcile
    from .pipeline import core
    from .state import State
    say = say or (lambda *_a: None)
    by, note = str(by or "").strip(), str(note or "").strip()
    if not by or not note:
        raise Refused("reset.who_and_why", "a reset needs --by NAME and --note TEXT (who asked, and why)")
    root = Path(ws.root)
    if interrupted(ws):
        say(f"an interrupted reset was found: {recover(ws)}")
    check(ws)
    lock = _claim(root, by)
    ident = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    started = time.time()
    j = {"id": ident, "pid": os.getpid(), "by": by, "note": note, "since": _now(), "phase": "preparing",
         "staging": f"reset.staging-{ident}", "aside": f"reset.aside-{ident}", "marker": False, "run_lock": False,
         "made_pipeline_dir": False}
    staging, aside = root / j["staging"], root / j["aside"]

    def step(name: str) -> None:
        if _fail_at == name:
            raise Failed(f"reset.test_failure at {name}")

    try:
        plan = check(ws)  # again, now that no other reset can start
        m, folder = plan["pristine"], Path(plan["backup"])
        pdir = root / "pipeline"
        if not (pdir / "run.lock").exists() and (pdir / "options.json").is_file():
            j["run_lock"] = True
        if not pdir.is_dir():
            j["made_pipeline_dir"] = True
        _write(_journal(root), j)
        if j["run_lock"]:
            core.write_json(pdir / "run.lock", {"pid": os.getpid(), "since": _now(), "what": STAGE})
        # 3. the pristine state, copied beside the live one and verified there: nothing live is touched yet
        say(f"copying and verifying the pristine state ({m['backup']})")
        _stage(folder, staging)
        staged = _verify_staged(ws, staging)
        step("staged")
        # 4. ask a server to let go
        asked = core.now()
        j["marker"] = True
        _write(_journal(root), j)
        core.write_json(pdir / core.REBUILD, {"since": asked, "pid": os.getpid(), "stage": STAGE, "by": by})
        say("asked a serving process to release the recording")
        answered = None
        wait = time.time() + 3 * float(config.PIPELINE_RELEASE_CHECK_S)
        while time.time() < wait:
            released = core.read_json(pdir / core.RELEASED) or {}
            if released.get("at", "") >= asked:
                answered = released
                break
            time.sleep(0.2)
        say(f"released by the server (pid {answered.get('pid')})" if answered else
            "no server answered (none has the recording open)")
        # 5. the labeler's work: a backup of the state as it is, and the events the time table needs
        target = backups_root(ws) / f"{root.name}.{WHY}-{time.strftime('%Y%m%d-%H%M%S')}"
        while target.exists():  # backups are named by the second
            time.sleep(0.2)
            target = backups_root(ws) / f"{root.name}.{WHY}-{time.strftime('%Y%m%d-%H%M%S')}"
        st = State.open(ws)
        try:
            if reconcile.is_locked(st):
                raise Failed("reset.locked: a locked operation started meanwhile")
            copy, _fp, _rows = reconcile.snapshot(st, target)
        finally:
            st.close()
        shutil.rmtree(copy.cache, ignore_errors=True)
        before = facts(copy.db, still=True)
        say(f"backed up the current state: {target}")
        events = _events(copy.db)
        kept = len(events["evidence"]) + len(events["asked"])
        if kept:
            _write(root / DIR / f"{ident}.events.json", {"reset": ident, "at": _now(), **events})
        step("backed_up")
        # 6. nobody else may hold the database
        deadline = time.time() + float(config.RESET_RELEASE_TIMEOUT_S)
        while _held(ws.db):
            if time.time() > deadline:
                raise Failed(f"reset.files_held: state.sqlite3 is still open in another process after "
                             f"{int(config.RESET_RELEASE_TIMEOUT_S)} s (a server of code older than this command "
                             "must be restarted once, or another program holds it)")
            time.sleep(0.5)
        # 7. the exchange: the live files aside, compared with the backup, the staged ones in
        aside.mkdir()
        j["phase"] = "swapping"
        _write(_journal(root), j)
        for name in ASIDE_ORDER:
            if (root / name).exists():
                _move(root / name, aside / name, deadline)
            step(f"aside:{name}")
        if _held(aside / "state.sqlite3"):
            # Linux renames a file a process has open, and that process then writes into the file set aside (measured
            # on the Windows-drive mount, 2026-12-08): a connection that appeared after step 6 is seen here
            raise Failed("reset.files_held: a process opened state.sqlite3 while it was being exchanged; nothing was "
                         "reset - run the reset again")
        if not _same_moment(facts(aside / "state.sqlite3", still=True), before):
            raise Failed("reset.changed_meanwhile: an answer was saved after the backup was taken; nothing was "
                         "reset - run the reset again")
        for name in BACKUP_ITEMS:
            if (staging / name).exists():
                os.replace(staging / name, root / name)
            step(f"in:{name}")
        try:
            after = _verified(ws)
        except AssertionError as exc:
            raise Failed(f"reset.not_consistent: the state does not verify in place: {str(exc)[:500]}") from None
        step("verified")
        record = {"id": ident, "at": _now(), "by": by, "note": note, "dataset": ws.dataset,
                  "pristine": {"backup": m["backup"], "digest": m["digest"], "marked_by": m.get("by"),
                               "marked_at": m.get("at")},
                  "before": {"backup": str(target), **before}, "after": {**facts(ws.db, still=True), **after},
                  "staged": staged, "events_kept": kept, "server_released": bool(answered),
                  "seconds": round(time.time() - started, 1)}
        # 8. the commit point
        j.update(phase="committed", record=record)
        _write(_journal(root), j)
    except BaseException:
        try:
            _rollback(root, j)
            (root / DIR / f"{ident}.events.json").unlink(missing_ok=True)
        finally:
            lock.unlink(missing_ok=True)
        raise
    try:
        _finish(root, j)
    finally:
        lock.unlink(missing_ok=True)
    say("the recording is served again from its pristine state")
    return record

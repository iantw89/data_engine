"""Web application: JSON API plus the static dashboard / task-runner front end.

Every request opens its own ``Workspace`` (and so its own SQLite connection); only the
``FrameSource`` and detection cache used for rendering panels are shared per dataset.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import Body, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ..config import Site, load_site
from ..engine import STAGES, Engine
from ..render import error_image, panel_overlay, render_panel
from ..taxonomy import ANSWER_MODEL, IMAGE_FLAGS, KINDS, TASK_TYPES, UI_KINDS
from ..timeline import panel_timeline
from ..workspace import Workspace, list_workspaces
from . import access
from .validate import AnswerError, validate_answer

STATIC = Path(__file__).parent / "static"
SRC_ROOT = Path(__file__).resolve().parents[2]
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]{0,127}$")
_advance_lock = threading.Lock()


# --------------------------------------------------------------------------- processes
def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def spawn_process(command: list[str], log_path: Path, env: dict, cwd: Path) -> int:
    """Start ``command`` detached from this server with output appended to ``log_path``; return its pid."""
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = 0x00000008 | 0x00000200 | 0x08000000  # DETACHED | NEW_GROUP | NO_WINDOW
    else:
        kwargs["start_new_session"] = True
    with open(log_path, "ab") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   env=env, cwd=str(cwd), close_fds=True, **kwargs)
    return process.pid


def _tail(path: Path, lines: int = 60, max_bytes: int = 24000) -> str:
    try:
        with open(path, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - max_bytes))
            data = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(data.splitlines()[-lines:])


def run_state(workspace: Workspace, *, tail: bool = False) -> dict:
    """Is a round in progress? By the detached process's lock file and by any stage 'running'."""
    logs = workspace.path("logs")
    info: dict[str, Any] = {"running": False, "reason": None, "pid": None, "started": None, "log": None,
                            "stages_running": []}
    # The CLI owns logs/run.lock (data_engine.runlock). A run started from this server also
    # leaves logs/web_run.json with its pid and log file, which covers the moment between
    # spawning the process and it taking the lock.
    from ..runlock import holder
    held = holder(workspace)
    if held:
        info.update(running=True, reason="process", pid=held.get("pid"), started=held.get("started"))
    marker = logs / "web_run.json"
    if marker.is_file():
        try:
            spawned = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            spawned = {}
        info["log"] = spawned.get("log")
        if spawned.get("pid") and pid_alive(int(spawned["pid"])):
            info.update(running=True, reason="process", pid=info["pid"] or spawned["pid"],
                        started=info["started"] or spawned.get("started"))
    for stage in STAGES:
        run = workspace.db.latest_stage_run(stage.name)
        if run and run["status"] == "running":
            info["stages_running"].append(stage.name)
    if info["stages_running"] and not info["running"]:
        info.update(running=True, reason="stage")
    if tail:
        log_path = (workspace.root / info["log"]) if info["log"] else None
        if log_path is None or not log_path.is_file():
            candidates = sorted(logs.glob("run_*.log")) if logs.is_dir() else []
            log_path = candidates[-1] if candidates else None
        info["log"] = str(log_path.relative_to(workspace.root)) if log_path else None
        info["tail"] = _tail(log_path) if log_path else ""
    return info


# --------------------------------------------------------------------------- render registry
class RenderRegistry:
    """One long-lived Workspace per dataset, used only for rendering (shared FrameSource and detections)."""

    def __init__(self, site: Site):
        self.site = site
        self._workspaces: dict[str, Workspace] = {}
        self._signature: dict[str, tuple[tuple, float]] = {}
        self._lock = threading.Lock()

    def _detections_signature(self, workspace: Workspace) -> tuple:
        files = list(workspace.detections_dir.glob("*/*.npz")) if workspace.detections_dir.is_dir() else []
        return len(files), max((f.stat().st_mtime_ns for f in files), default=0)

    def get(self, dataset_id: str) -> Workspace:
        with self._lock:
            workspace = self._workspaces.get(dataset_id)
            if workspace is None:
                workspace = self._workspaces[dataset_id] = Workspace(dataset_id, self.site)
                self._signature[dataset_id] = (self._detections_signature(workspace), time.time())
            else:
                signature, checked = self._signature[dataset_id]
                if time.time() - checked > 10:  # pick up detection shards written while the server runs
                    current = self._detections_signature(workspace)
                    if current != signature:
                        workspace.__dict__.pop("detections", None)
                    self._signature[dataset_id] = (current, time.time())
            return workspace

    def close(self) -> None:
        with self._lock:
            for workspace in self._workspaces.values():
                frames = workspace.__dict__.get("frames")
                if frames is not None:
                    frames.close()
                if "db" in workspace.__dict__:
                    workspace.db.close()
            self._workspaces.clear()


# --------------------------------------------------------------------------- helpers
def _task_summary(task: dict) -> dict:
    payload = task["payload"]
    return {"id": task["id"], "type": task["type"], "status": task["status"], "priority": task["priority"],
            "round": task["round"], "subject": task["subject"], "title": payload.get("title"),
            "ui": _task_ui(task),
            "time_seconds": payload.get("time_seconds"), "created": task["created"],
            "answered": task["answered"], "answered_by": task["answered_by"], "applied_round": task["applied_round"]}


def _task_ui(task: dict) -> str:
    ui = task["payload"].get("ui")
    if not ui and task["type"] in TASK_TYPES:
        ui = TASK_TYPES[task["type"]].ui
    return ui or ""


def _known_flags(workspace: Workspace, task: dict) -> dict:
    """Flags the person already put, in answers to other tasks, on images this open task shows too."""
    if task["status"] != "open" or _task_ui(task) != "reference_candidates":
        return {}
    from ..tasks.carry import carried_flags

    answered = workspace.db.tasks(status="answered") + workspace.db.tasks(status="applied")
    return carried_flags(task["payload"], answered, skip_task=task["id"])


def _task_detail(workspace: Workspace, task: dict) -> dict:
    info = TASK_TYPES.get(task["type"])
    return {**task, "ui": _task_ui(task), "known_flags": _known_flags(workspace, task),
            "type_info": {"title": info.title, "question": info.question, "ui": info.ui} if info else None,
            "unknown_ids": workspace.db.task_unknown_ids(task["id"])}


def _open_by_type(workspace: Workspace, scope: "access.Scope | None" = None) -> dict[str, int]:
    """Open tasks per type; with a ``scope``, only the types that user is offered on this dataset."""
    return {row["type"]: int(row["n"]) for row in workspace.db.query(
        "SELECT type, COUNT(*) AS n FROM tasks WHERE status = 'open' GROUP BY type")
        if scope is None or scope.offered(row["type"])}


def start_round(workspace: Workspace, dataset_id: str, by: str) -> dict:
    """Start ``data-engine run`` for a dataset as a detached process. The caller has checked that none runs."""
    logs = workspace.path("logs")
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
           "PYTHONPATH": os.pathsep.join(filter(None, [str(SRC_ROOT), os.environ.get("PYTHONPATH", "")]))}
    pid = spawn_process([sys.executable, "-m", "data_engine.cli", "run", dataset_id], log_path, env, SRC_ROOT.parent)
    started = time.time()
    (logs / "web_run.json").write_text(json.dumps(
        {"pid": pid, "started": started, "log": str(log_path.relative_to(workspace.root))}), encoding="utf-8")
    workspace.db.log(f"run started {by} (pid {pid})", stage="web")
    return {"started": True, "pid": pid, "log": str(log_path.relative_to(workspace.root)), "started_at": started}


# --------------------------------------------------------------------------- app
def create_app(site: Site | None = None) -> FastAPI:
    site = site or load_site()
    registry = RenderRegistry(site)
    @asynccontextmanager
    async def lifespan(_app):
        # Datasets that wait for the engine are moved on without anybody having to press a button (conduct, below).
        stop = threading.Event()

        def keep_conducting() -> None:
            while not stop.wait(30.0):
                try:
                    _app.state.conduct()
                except Exception as exc:  # the next half minute tries again
                    print(f"conduct: {type(exc).__name__}: {exc}", file=sys.stderr)

        threading.Thread(target=keep_conducting, name="conduct", daemon=True).start()
        yield
        stop.set()
        registry.close()

    app = FastAPI(title="Data Engine", docs_url="/api/docs", openapi_url="/api/openapi.json", lifespan=lifespan)
    app.state.site, app.state.registry = site, registry
    # Who is asking: every route below is behind the sign-in; SC gives a dataset route the user's scope there.
    SC = access.install(app, site, STATIC)

    def workspace_dep(dataset_id: str):
        if not ID_PATTERN.match(dataset_id) or not (site.data_root / dataset_id / "engine.sqlite3").is_file():
            raise HTTPException(404, f"unknown dataset '{dataset_id}'")
        workspace = Workspace(dataset_id, site)
        try:
            yield workspace
        finally:
            if "db" in workspace.__dict__:
                workspace.db.close()

    WS = Depends(workspace_dep)

    # ------------------------------------------------------------------ live state (tasks/live.py)
    live_jobs: dict[str, str] = {}  # dataset -> "running" | "again"
    live_lock = threading.Lock()

    def _refresh_now(dataset_id: str) -> dict:
        from ..tasks import live

        workspace = Workspace(dataset_id, site)
        try:
            if workspace.dataset_json.is_file():  # the long-lived store: questions and screens look up many keys
                workspace.__dict__["detections"] = registry.get(dataset_id).detections
            return live.refresh(workspace)
        finally:
            if "db" in workspace.__dict__:
                workspace.db.close()

    def refresh_live(dataset_id: str, *, wait: bool = False) -> dict | None:
        """Answers take effect the moment they are given: close the questions they answer, open what the queue has
        room for, and work out whether a round is worth it (``tasks/live.py``). In the background, one at a time
        per dataset (an answer given while one runs has it run once more); ``wait``, or RECIPE live.background
        False: here and now."""
        from ..tasks import live

        if not live.recipe().get("enabled"):
            return None
        if wait or not live.recipe().get("background", True):
            try:
                return _refresh_now(dataset_id)
            except Exception as exc:  # an answer is never refused for this
                print(f"live refresh of {dataset_id}: {type(exc).__name__}: {exc}", file=sys.stderr)
                return None

        def work() -> None:
            while True:
                try:
                    _refresh_now(dataset_id)
                except Exception as exc:
                    print(f"live refresh of {dataset_id}: {type(exc).__name__}: {exc}", file=sys.stderr)
                with live_lock:
                    if live_jobs.get(dataset_id) == "again":
                        live_jobs[dataset_id] = "running"
                        continue
                    live_jobs.pop(dataset_id, None)
                    return

        with live_lock:
            if dataset_id in live_jobs:
                live_jobs[dataset_id] = "again"
                return None
            live_jobs[dataset_id] = "running"
        threading.Thread(target=work, name=f"live-{dataset_id}", daemon=True).start()
        return None

    app.state.refresh_live = refresh_live

    @app.get("/api/datasets/{dataset_id}/live")
    def live_view(dataset_id: str, workspace: Workspace = WS, _scope: access.Scope = SC) -> dict:
        """What answers did between rounds (questions closed as already answered) and whether a round is worth
        running now, with its reasons."""
        from ..tasks import live

        return {"signal": workspace.db.get_meta(live.META_SIGNAL, None), "closed": live.closed_recently(workspace.db, 100),
                "refreshing": dataset_id in live_jobs}

    @app.post("/api/datasets/{dataset_id}/live/refresh")
    def live_refresh(dataset_id: str, _workspace: Workspace = WS, scope: access.Scope = SC) -> dict:
        if not scope.admin:
            raise HTTPException(403, "for the admin")
        found = refresh_live(dataset_id, wait=True) or {}
        return {"closed": len(found.get("closed") or []), "opened": found.get("opened") or {}, "signal": found.get("signal"),
                "skipped": found.get("skipped")}

    # ------------------------------------------------------------------ datasets / status
    @app.get("/api/datasets")
    def datasets() -> list[dict]:
        rows = []
        for workspace in list_workspaces(site):
            try:
                status = Engine(workspace).status()
                rows.append({"id": workspace.dataset_id, "phase": status["phase"],
                             "phase_detail": status["phase_detail"], "round": status["round"],
                             "open_unknowns": status["unknowns"]["open_total"],
                             "open_tasks": status["tasks"]["open_total"],
                             "answered_pending": status["tasks"]["answered_pending"],
                             "cameras": len(status["cameras"])})
            except Exception as exc:  # one broken workspace must not hide the others
                rows.append({"id": workspace.dataset_id, "phase": "error", "phase_detail": f"{type(exc).__name__}: {exc}",
                             "round": None, "open_unknowns": None, "open_tasks": None, "answered_pending": None,
                             "cameras": None})
            finally:
                if "db" in workspace.__dict__:
                    workspace.db.close()
        return rows

    @app.get("/api/datasets/{dataset_id}/status")
    def status(dataset_id: str, workspace: Workspace = WS) -> dict:
        result = Engine(workspace).status()
        try:  # the people as built so far, with the Build people answers no round has applied yet (tasks/cluster.py)
            from ..tasks import cluster
            result["build_people"] = cluster.overview(_cluster_workspace(dataset_id, workspace))
        except Exception as exc:  # the dashboard does not depend on it
            result["build_people"] = {**(result.get("build_people") or {}), "overview_error": f"{type(exc).__name__}: {exc}"}
        try:  # suspected inconsistencies (tasks/inconsistency.py): a count by kind, for the open human work
            from ..tasks import inconsistency
            result["inconsistencies"] = inconsistency.summary(_cluster_workspace(dataset_id, workspace))
        except Exception:
            result["inconsistencies"] = {"available": False, "count": 0, "by_kind": {}}
        result["run"] = run_state(workspace)
        result["server_time"] = time.time()
        return result

    @app.get("/api/taxonomy")
    def taxonomy() -> dict:
        return {"kinds": [asdict(k) for k in KINDS.values()], "task_types": [asdict(t) for t in TASK_TYPES.values()],
                "ui_kinds": list(UI_KINDS), "answer_model": ANSWER_MODEL,
                "image_flags": {name: {"label": label, "meaning": meaning, "produces": produces}
                                for name, (label, meaning, produces) in IMAGE_FLAGS.items()}}

    # ------------------------------------------------------------------ tasks
    @app.get("/api/datasets/{dataset_id}/tasks")
    def list_tasks(dataset_id: str, status: str | None = None, type: str | None = None,
                   limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0),
                   workspace: Workspace = WS) -> dict:
        clauses, parameters = [], []
        if status:
            clauses.append("status = ?"), parameters.append(status)
        if type:
            clauses.append("type = ?"), parameters.append(type)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        total = workspace.db.query(f"SELECT COUNT(*) AS n FROM tasks{where}", parameters)[0]["n"]
        rows = workspace.db.query(f"SELECT id FROM tasks{where} ORDER BY priority DESC, id LIMIT ? OFFSET ?",
                                  [*parameters, limit, offset])
        tasks = [_task_summary(workspace.db.task(row["id"])) for row in rows]
        return {"total": total, "offset": offset, "limit": limit, "tasks": tasks}

    def _cluster_workspace(dataset_id: str, workspace: Workspace) -> Workspace:
        """The request's workspace with the long-lived detection store (a cluster screen looks up many keys)."""
        workspace.__dict__["detections"] = registry.get(dataset_id).detections
        return workspace

    @app.get("/api/datasets/{dataset_id}/cluster/next")
    def next_cluster(dataset_id: str, workspace: Workspace = WS, scope: access.Scope = SC) -> dict:
        """Build a person: the open screen, or the next one, made now from everything answered so far
        (``tasks/cluster.py``). ``task`` is None when nobody is left to build in this pass - or there is no index."""
        from ..tasks import cluster

        info = cluster.available(workspace) if scope.offered("cluster") else {"available": False}
        task = cluster.open_or_next(_cluster_workspace(dataset_id, workspace)) if info["available"] else None
        if info["available"] and task is None:  # the pass is through: how much was left undecided
            info = {**info, **cluster.progress(_cluster_workspace(dataset_id, workspace))}
        result = {"task": _task_detail(workspace, task) if task is not None else None, "remaining": 1 if task else 0,
                  "remaining_by_type": _open_by_type(workspace, scope), "cluster": info}
        return result

    @app.post("/api/datasets/{dataset_id}/cluster/again")
    def cluster_again(dataset_id: str, workspace: Workspace = WS, scope: access.Scope = SC) -> dict:
        """Build people: another pass over the tracks that were left undecided (``tasks/cluster.look_again``)."""
        from ..tasks import cluster

        scope.need("cluster")
        started = cluster.look_again(_cluster_workspace(dataset_id, workspace), scope.user["name"])
        return {"started": started, **next_cluster(dataset_id, workspace, scope)}

    @app.get("/api/datasets/{dataset_id}/tasks/next")
    def next_task(dataset_id: str, type: str | None = None, after: int | None = None,
                  workspace: Workspace = WS, scope: access.Scope = SC) -> dict:
        if type == "cluster":
            return next_cluster(dataset_id, workspace, scope)
        if type in TASK_TYPES:
            scope.need(type)  # a type nobody has is simply empty
        db = workspace.db
        # a 'build a person' screen is made on demand, in its own queue; the rest: what this user is offered here
        offered = [type] if type else [name for name in scope.types if name != "cluster"]
        rows = db.query(f"SELECT id, priority FROM tasks WHERE status = 'open' AND type IN ({', '.join('?' for _ in offered)}) "
                        "ORDER BY priority DESC, id", offered) if offered else []
        chosen = None
        if rows:
            ids = [row["id"] for row in rows]
            if after is not None:
                anchor = db.query("SELECT priority FROM tasks WHERE id = ?", (after,))
                if after in ids:
                    following = ids[ids.index(after) + 1:]
                elif anchor:  # the anchor was answered/skipped: continue from its place in the order
                    key = (-anchor[0]["priority"], after)
                    following = [row["id"] for row in rows if (-row["priority"], row["id"]) > key]
                else:
                    following = ids
                chosen = following[0] if following else next((i for i in ids if i != after), None)
            else:
                chosen = ids[0]
        task = _task_detail(workspace, db.task(chosen)) if chosen is not None else None
        from ..tasks import cluster
        result = {"task": task, "remaining": len(rows), "remaining_by_type": _open_by_type(workspace, scope),
                  "cluster": cluster.available(workspace) if scope.offered("cluster") else {"available": False}}
        return result

    def _own_task(workspace: Workspace, task_id: int, scope: access.Scope) -> dict:
        """The task, when it exists and its type is among those this user is offered on the dataset."""
        task = workspace.db.task(task_id)
        if task is None:
            raise HTTPException(404, f"no task {task_id}")
        scope.need(task["type"])
        return task

    @app.get("/api/datasets/{dataset_id}/tasks/{task_id}")
    def get_task(dataset_id: str, task_id: int, workspace: Workspace = WS, scope: access.Scope = SC) -> dict:
        return _task_detail(workspace, _own_task(workspace, task_id, scope))

    @app.post("/api/datasets/{dataset_id}/tasks/{task_id}/answer")
    def answer_task(dataset_id: str, task_id: int, body: dict = Body(...), workspace: Workspace = WS,
                    scope: access.Scope = SC) -> dict:
        db = workspace.db
        task = _own_task(workspace, task_id, scope)
        if task["status"] not in ("open", "answered"):
            raise HTTPException(409, f"task {task_id} is '{task['status']}' and can no longer be answered")
        try:
            cleaned = validate_answer(_task_ui(task), task["payload"], body.get("answer"), task["type"])
        except AnswerError as exc:
            raise HTTPException(422, str(exc)) from exc
        db.answer_task(task_id, cleaned, scope.user["name"])  # who answered is who is signed in
        asked = []
        if task["type"] == "cluster":  # its flags can ask about their tracks now (tasks/continuity.after_screen)
            asked = _ask_continuity_after_screen(dataset_id, workspace, db.task(task_id), scope.user["name"])
        refresh_live(dataset_id)
        return {"task": _task_detail(workspace, db.task(task_id)), "remaining_by_type": _open_by_type(workspace, scope),
                "continuity": asked if scope.offered("continuity") else []}

    def _ask_continuity_after_screen(dataset_id: str, workspace: Workspace, task: dict, user: str) -> list[int]:
        """Crops flagged out of their group on a Build people screen (any flag but a bad pose) whose single-camera track keeps
        detections in the person: whether that track changes person is asked now (``tasks/continuity.after_screen``),
        not at the next round."""
        from ..tasks import cluster, continuity

        try:
            index = cluster.load_index(workspace)
            if index is None:
                return []
            return continuity.after_screen(_cluster_workspace(dataset_id, workspace), index, task, user=user)
        except Exception as exc:  # the answer is recorded; the question then comes with the next round
            workspace.db.log(f"continuity question after Build people screen {task['id']} not opened: {exc}",
                             stage="tasks", level="warning")
            return []

    @app.post("/api/datasets/{dataset_id}/tasks/{task_id}/skip")
    def skip_task(dataset_id: str, task_id: int, workspace: Workspace = WS, scope: access.Scope = SC) -> dict:
        task = _own_task(workspace, task_id, scope)
        if task["status"] != "open":
            raise HTTPException(409, f"task {task_id} is '{task['status']}', only open tasks can be skipped")
        workspace.db.set_task_status(task_id, "skipped")
        # a skipped task is how a labeler sets something aside for the final check (owner, 2026-11-23: no separate
        # flag): who set it aside, and when, is kept with it
        workspace.db.execute("UPDATE tasks SET answered_by = ?, answered = ? WHERE id = ?", (scope.user["name"], time.time(), task_id))
        refresh_live(dataset_id)
        return {"task": _task_detail(workspace, workspace.db.task(task_id)),
                "remaining_by_type": _open_by_type(workspace, scope)}

    @app.post("/api/datasets/{dataset_id}/tasks/{task_id}/reopen")
    def reopen_task(dataset_id: str, task_id: int, workspace: Workspace = WS, scope: access.Scope = SC) -> dict:
        db = workspace.db
        task = _own_task(workspace, task_id, scope)
        if task["status"] not in ("answered", "skipped"):
            raise HTTPException(409, f"task {task_id} is '{task['status']}'; only answered or skipped tasks "
                                     "can be reopened (applied answers are already constraints)")
        if not scope.admin and task["status"] == "answered" and task["answered_by"] != scope.user["name"]:
            raise HTTPException(403, "this answer is somebody else's")
        try:
            cursor = db.execute(
                "UPDATE tasks SET status = 'open', answer = NULL, answered_by = NULL, answered = NULL "
                "WHERE id = ? AND status IN ('answered', 'skipped')", (task_id,))
        except Exception as exc:  # a same-subject task was opened meanwhile (unique index)
            raise HTTPException(409, f"cannot reopen: {exc}") from exc
        if cursor.rowcount:
            db.log(f"task {task_id} reopened by {scope.user['name']} (was {task['status']})", stage="tasks")
            if task["type"] == "cluster":
                from ..tasks import continuity

                continuity.withdraw_screen(workspace, task_id)  # its flags' questions go with its answer
                # The screens made after it were made from its answer: they are withdrawn and made again.
                for later in db.tasks(status="open", task_type="cluster"):
                    if later["id"] != task_id:
                        db.set_task_status(later["id"], "superseded")
            refresh_live(dataset_id)
        return {"task": _task_detail(workspace, db.task(task_id)), "remaining_by_type": _open_by_type(workspace, scope)}

    # ------------------------------------------------------------------ a worker's view of their datasets
    def _work(dataset_id: str, workspace: Workspace, scope: access.Scope) -> dict:
        """What a dataset is to the signed-in user, in their terms: its stage, what they are offered there and how
        much of it is open, the people as built so far. No paths, no engine stages, no counts they cannot act on."""
        from ..tasks import cluster

        open_by = _open_by_type(workspace, scope)
        try:
            people = cluster.overview(_cluster_workspace(dataset_id, workspace))
        except Exception:  # the page does not depend on it
            people = {"available": False}
        user, assignment = scope.user, scope.assignment
        types = [{"type": name, "title": TASK_TYPES[name].title, "question": TASK_TYPES[name].question,
                  "open": int(people.get("to_build") or 0) if name == "cluster" else open_by.get(name, 0)}
                 for name in scope.types if name not in ("person_review", "inconsistency")  # marks on a page, never a queue
                 and (name != "cluster" or people.get("available"))]
        return {"dataset_id": dataset_id, "stage": assignment["stage"],
                "as": "labeler" if assignment["labeler"] == user["id"] else "validator" if assignment["validator"] == user["id"] else "admin",
                "in_hand": access.in_hand(assignment, user), "types": types, "people": people,
                "undecided": int(people.get("undecided") or 0),
                "inconsistencies": _inconsistency_count(dataset_id, workspace, scope),
                "answers_waiting": int(workspace.db.query("SELECT COUNT(*) AS n FROM tasks WHERE status = 'answered'")[0]["n"]),
                "engine_running": bool(run_state(workspace)["running"])}

    @app.get("/api/datasets/{dataset_id}/work")
    def work(dataset_id: str, workspace: Workspace = WS, scope: access.Scope = SC) -> dict:
        return _work(dataset_id, workspace, scope)

    @app.get("/api/work")
    def my_work(request: Request) -> dict:
        """The signed-in user's datasets: the one in hand first, then the ones that wait for the engine or the check."""
        from ..accounts import Accounts, task_types

        user = request.state.user
        with Accounts(site.data_root) as book:
            mine = book.datasets_of(user) if user["role"] != "admin" else [
                {**row, "as": "admin"} for row in book.assignments() if row["stage"] != "setup"]
        found = []
        for row in mine:
            if not (site.data_root / row["dataset_id"] / "engine.sqlite3").is_file():
                continue
            workspace = Workspace(row["dataset_id"], site)
            try:
                found.append(_work(row["dataset_id"], workspace, access.Scope(user, row, task_types(user, row, TASK_TYPES))))
            finally:
                if "db" in workspace.__dict__:
                    workspace.db.close()
        found.sort(key=lambda item: (not item["in_hand"], item["dataset_id"]))
        return {"user": user, "datasets": found}

    # ------------------------------------------------------------------ the people, for everybody who may see the dataset
    def _people_state(dataset_id: str, workspace: Workspace):
        from ..tasks import cluster

        index = cluster.load_index(workspace)  # before anything that needs the detections: there may be none yet
        if index is None:
            raise HTTPException(404, "the people of this dataset are not available yet")
        return _cluster_workspace(dataset_id, workspace), index

    @app.get("/api/datasets/{dataset_id}/people")
    def people_board(dataset_id: str, workspace: Workspace = WS, scope: access.Scope = SC) -> dict:
        """The completeness board: the people as built so far, what is left over, what was left undecided, and
        what was set aside (skipped) for the final check."""
        from ..tasks import cluster

        try:
            overview = cluster.overview(_cluster_workspace(dataset_id, workspace))
        except Exception:
            overview = {"available": False}
        aside = [{"id": row["id"], "type": row["type"], "title": TASK_TYPES[row["type"]].title if row["type"] in TASK_TYPES else row["type"],
                  "by": row["answered_by"], "time": row["answered"]}
                 for row in workspace.db.query("SELECT id, type, answered_by, answered FROM tasks WHERE status = 'skipped' ORDER BY id")]
        open_by = _open_by_type(workspace, scope)
        return {"dataset_id": dataset_id, "stage": scope.assignment["stage"], "people": overview,
                "set_aside": aside, "set_aside_mine": [item["id"] for item in aside if scope.offered(item["type"])],
                "open": {name: count for name, count in open_by.items() if name != "cluster"},
                "answers_waiting": int(workspace.db.query("SELECT COUNT(*) AS n FROM tasks WHERE status = 'answered'")[0]["n"]),
                "inconsistencies": _inconsistency_count(dataset_id, workspace, scope),
                "can_mark": scope.offered("person_review")}

    # ------------------------------------------------------------------ suspected inconsistencies, for everybody
    # who may see the dataset; a verdict needs the task type "inconsistency" among theirs (tasks/inconsistency.py)
    ADMIN_FIELDS = ("own", "generic", "round", "score", "strength", "task_type", "raw")  # the engine's numbers

    def _inconsistency_count(dataset_id: str, workspace: Workspace, scope: access.Scope) -> int:
        from ..tasks import inconsistency

        try:
            return inconsistency.count(_cluster_workspace(dataset_id, workspace), scope.user["name"])
        except Exception:  # a count on a summary page never breaks the page
            return 0

    def _for_reader(value, scope: access.Scope):
        """What a labeler or validator gets: without the engine's numbers (an admin sees them)."""
        if scope.admin:
            return value
        if isinstance(value, dict):
            return {name: _for_reader(item, scope) for name, item in value.items() if name not in ADMIN_FIELDS}
        if isinstance(value, list):
            return [_for_reader(item, scope) for item in value]
        return value

    @app.get("/api/datasets/{dataset_id}/inconsistencies")
    def inconsistencies(dataset_id: str, workspace: Workspace = WS, scope: access.Scope = SC) -> dict:
        """The list: suspicions that what people said cannot all be right, strongest first."""
        from ..tasks import inconsistency

        ready = _cluster_workspace(dataset_id, workspace)
        try:
            items = inconsistency.listing(ready, scope.user["name"])
        except Exception as exc:
            raise HTTPException(500, f"the list could not be made: {type(exc).__name__}") from exc
        by_kind: dict[str, int] = {}
        for item in items:
            by_kind[item["kind"]] = by_kind.get(item["kind"], 0) + 1
        rows = [{name: item.get(name) for name in ("id", "kind", "tracks", "clashes", "looks", "track", "score", "overlap_s",
                                                    "people", "strength") if item.get(name) is not None} for item in items]
        return _for_reader({"dataset_id": dataset_id, "stage": scope.assignment["stage"], "count": len(items), "by_kind": by_kind,
                            "items": rows, "pending": inconsistency.recent(ready, scope.user["name"], scope.admin),
                            "can_resolve": scope.offered("inconsistency")}, scope)

    @app.get("/api/datasets/{dataset_id}/inconsistencies/item")
    def inconsistency_item(dataset_id: str, item: str, workspace: Workspace = WS, scope: access.Scope = SC) -> dict:
        from ..tasks import inconsistency

        found = inconsistency.view(_cluster_workspace(dataset_id, workspace), item, scope.user["name"], scope.admin)
        if found is None:
            raise HTTPException(404, "this item is no longer listed")
        return _for_reader({**found, "dataset_id": dataset_id, "can_resolve": scope.offered("inconsistency")}, scope)

    @app.post("/api/datasets/{dataset_id}/inconsistencies/resolve")
    def inconsistency_resolve(dataset_id: str, body: dict = Body(...), workspace: Workspace = WS,
                              scope: access.Scope = SC) -> dict:
        """A person's verdict on an item: a new answer of its own, applied by the next round."""
        from ..tasks import inconsistency

        scope.need("inconsistency")
        ready = _cluster_workspace(dataset_id, workspace)
        if body.get("choice") == "mixed_tracklet":  # opens continuity questions; records nothing itself
            try:
                opened = inconsistency.ask_tracklets(ready, scope.user["name"], str(body.get("item") or ""))
            except inconsistency.InconsistencyError as exc:
                raise HTTPException(422, str(exc)) from exc
            refresh_live(dataset_id)
            return {"tasks": opened, "answerable": scope.offered("continuity"),
                    "count": inconsistency.count(ready, scope.user["name"])}
        try:
            task = inconsistency.resolve(ready, scope.user["name"], str(body.get("item") or ""), str(body.get("choice") or ""),
                                         statement=body.get("statement"), shown=body.get("shown") if isinstance(body.get("shown"), dict) else {})
        except inconsistency.InconsistencyError as exc:
            raise HTTPException(422, str(exc)) from exc
        refresh_live(dataset_id)
        return {"task": task["id"], "count": inconsistency.count(ready, scope.user["name"])}

    @app.post("/api/datasets/{dataset_id}/inconsistencies/{task_id}/undo")
    def inconsistency_undo(dataset_id: str, task_id: int, workspace: Workspace = WS, scope: access.Scope = SC) -> dict:
        from ..tasks import inconsistency

        scope.need("inconsistency")
        try:
            undone = inconsistency.undo(workspace, task_id, scope.user["name"], scope.admin)
        except inconsistency.InconsistencyError as exc:
            raise HTTPException(403, str(exc)) from exc
        refresh_live(dataset_id)
        return {"undone": undone}

    @app.get("/api/datasets/{dataset_id}/people/{track}")
    def person_page(dataset_id: str, track: int, workspace: Workspace = WS, scope: access.Scope = SC) -> dict:
        from ..tasks import cluster, review

        ready, index = _people_state(dataset_id, workspace)
        found = review.person(ready, index, cluster.state_of(ready, index), track)
        if found is None:
            raise HTTPException(404, f"no track {track} among the people of this dataset")
        return {**found, "dataset_id": dataset_id, "can_mark": scope.offered("person_review"),
                "me": scope.user["name"], "admin": scope.admin}

    @app.post("/api/datasets/{dataset_id}/people/{track}/review")
    def person_review(dataset_id: str, track: int, body: dict = Body(...), workspace: Workspace = WS,
                      scope: access.Scope = SC) -> dict:
        """Marks on a person's page: tracks or crops that are not this person (``tasks/review.py``)."""
        from ..tasks import cluster, review

        scope.need("person_review")
        ready, index = _people_state(dataset_id, workspace)
        try:
            task = review.record(ready, index, scope.user["name"], track, remove_tracks=body.get("tracks") or [],
                                 crops=body.get("crops") or [], shown=body.get("shown") or {})
        except review.ReviewError as exc:
            raise HTTPException(422, str(exc)) from exc
        except (TypeError, ValueError) as exc:
            raise HTTPException(422, f"bad marks: {exc}") from exc
        remaining = body.get("stay") if isinstance(body.get("stay"), int) else track
        found = review.person(ready, index, cluster.state_of(ready, index), remaining)
        asked = _ask_continuity_after_review(ready, index, task, scope.user["name"])
        refresh_live(dataset_id)
        return {"task": task["id"], "person": found, "continuity": asked if scope.offered("continuity") else []}

    def _ask_continuity_after_review(ready: Workspace, index, task: dict, user: str) -> list[int]:
        """Crops marked "not this person" whose single-camera track keeps detections in the person: the question
        whether that track changes person is opened now (``tasks/continuity.py``), not at the next round."""
        from ..tasks import continuity

        marked = [item["key"] for item in task["payload"].get("crops") or []]
        if not marked:
            return []
        try:
            strips = continuity.around_marked(ready, index, marked, set(task["payload"]["person"]["tracks"]))
            return [continuity.open_task(ready, strip, user=user, origin={"from": "person_review", "review": int(task["id"])})
                    for strip in strips]
        except Exception as exc:  # the marks are recorded; the question then comes with the next round
            ready.db.log(f"continuity question after person review {task['id']} not opened: {exc}", stage="tasks", level="warning")
            return []

    @app.post("/api/datasets/{dataset_id}/people/review/{task_id}/undo")
    def person_review_undo(dataset_id: str, task_id: int, workspace: Workspace = WS, scope: access.Scope = SC) -> dict:
        from ..tasks import review

        scope.need("person_review")
        try:
            return {"undone": review.undo(workspace, task_id, scope.user["name"], scope.admin)}
        except review.ReviewError as exc:
            raise HTTPException(403, str(exc)) from exc

    @app.get("/api/datasets/{dataset_id}/signals")
    def signals(dataset_id: str, workspace: Workspace = WS) -> dict:
        """Admin only (not in ``WORKER_API``): how each person has been answering on this dataset."""
        from ..tasks import signals as measure

        return {"dataset_id": dataset_id, "people": measure.per_person(workspace.db)}

    @app.post("/api/datasets/{dataset_id}/done")
    def done(dataset_id: str, request: Request, workspace: Workspace = WS, scope: access.Scope = SC) -> dict:
        """The person whose turn it is says the step is finished: the dataset moves on and nobody has to be asked.
        A labeler's people or questions -> the engine (it applies the answers; ``conduct`` starts the round);
        the validator's check -> back to the admin. Refused while something they are offered is still open."""
        from ..accounts import AccountError, Accounts

        user, assignment = scope.user, scope.assignment
        state = _work(dataset_id, workspace, scope)
        left = sum(item["open"] for item in state["types"])
        if access.in_hand(assignment, user):
            if left:
                raise HTTPException(409, f"{left} are still open")
            target = "engine" if state["answers_waiting"] else "check"
        elif assignment["validator"] == user["id"] and assignment["stage"] == "check" or (scope.admin and assignment["stage"] == "check"):
            target = "handover"
        else:
            raise HTTPException(409, "this dataset is not waiting for you")
        with Accounts(site.data_root) as book:
            try:
                book.assign(dataset_id, by=user["name"], stage=target, note="step finished")
            except AccountError as exc:
                raise HTTPException(409, str(exc)) from exc
        workspace.db.log(f"{user['name']} finished '{assignment['stage']}': the dataset is now at '{target}'", stage="web")
        conduct()
        return {"stage": target}

    def conduct() -> list[str]:
        """Move on the datasets that wait for the engine. Where the answers have been applied (none waits and no
        round runs), the dataset goes back to its labeler when the round left something for them - and they have no
        other dataset in hand - or on to the final check. Where answers wait and nothing runs on this machine, the
        round is started, one at a time, when the site allows it (``auto_rounds``; the recover stage and the GPU
        stay the admin's: ``hold_stages``). Called by the server every half minute and after a step is finished."""
        from ..accounts import LABELER_STAGES, AccountError, Accounts, task_types

        moved: list[str] = []
        for other in list_workspaces(site):  # answers given by any route, or by a CLI, take effect here too
            try:
                if not run_state(other)["running"]:
                    refresh_live(other.dataset_id)
            except Exception as exc:
                print(f"conduct: live refresh of {other.dataset_id}: {type(exc).__name__}: {exc}", file=sys.stderr)
            finally:
                if "db" in other.__dict__:
                    other.db.close()
        with Accounts(site.data_root) as book:
            waiting = [row for row in book.assignments() if row["stage"] == "engine"]
            if not waiting:
                return moved
            busy = False
            for other in list_workspaces(site):
                try:
                    busy = busy or bool(run_state(other)["running"])
                finally:
                    if "db" in other.__dict__:
                        other.db.close()
            for row in sorted(waiting, key=lambda item: item["updated"] or 0):
                dataset_id = row["dataset_id"]
                if not (site.data_root / dataset_id / "engine.sqlite3").is_file():
                    continue
                workspace = Workspace(dataset_id, site)
                try:
                    if run_state(workspace)["running"]:
                        continue
                    pending = int(workspace.db.query("SELECT COUNT(*) AS n FROM tasks WHERE status = 'answered'")[0]["n"])
                    labeler = book.user(user_id=row["labeler"]) if row["labeler"] is not None else None
                    left = 0
                    if pending:
                        # answers count already (tasks/live.py): a round only where solving again pays off, or
                        # where nothing is left to ask without one
                        found = (refresh_live(dataset_id, wait=True) or {}).get("signal") or {}
                    if labeler is not None:
                        as_questions = {**row, "stage": "questions"}
                        scope = access.Scope(book.public(labeler), as_questions, task_types(book.public(labeler), as_questions, TASK_TYPES))
                        left = sum(item["open"] for item in _work(dataset_id, workspace, scope)["types"])
                    if pending and (found.get("suggest") or not left or not found):
                        if not busy and site.values.get("auto_rounds", True):
                            why = "; ".join(found.get("reasons") or []) or "the labeler finished a step"
                            start_round(workspace, dataset_id, f"by the server: {why}")
                            busy = True
                            moved.append(f"{dataset_id}: round started")
                        continue
                    try:
                        book.assign(dataset_id, by="server", stage="questions" if left else "check",
                                    note=f"the engine's round is through; {left} open for the labeler")
                        moved.append(f"{dataset_id}: {'questions' if left else 'check'}")
                    except AccountError:  # the labeler has another dataset in hand: this one waits for them
                        continue
                finally:
                    if "db" in workspace.__dict__:
                        workspace.db.close()
        return moved

    app.state.conduct = conduct

    # ------------------------------------------------------------------ panels
    def _panel_spec(spec: str) -> dict:
        try:
            parsed = json.loads(spec)
            if not isinstance(parsed, dict) or "camera" not in parsed or "frame" not in parsed:
                raise ValueError("spec needs camera and frame")
        except (json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(422, f"bad panel spec: {exc}") from exc
        return parsed

    @app.get("/api/datasets/{dataset_id}/panel")
    def panel(dataset_id: str, spec: str, full: int = 0, w: int = Query(720, ge=64, le=4096), skeletons: int = 1,
              _workspace: Workspace = WS, _scope: access.Scope = SC) -> Response:
        parsed = _panel_spec(spec)
        try:
            data = render_panel(registry.get(dataset_id), parsed, max_side=w, full=bool(full), skeletons=bool(skeletons))
        except Exception as exc:
            # A placeholder (not a 5xx) keeps the review screen usable; never cached.
            return Response(error_image(f"{type(exc).__name__}: {exc}"), media_type="image/jpeg",
                            headers={"Cache-Control": "no-store", "X-Render-Error": type(exc).__name__})
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/datasets/{dataset_id}/panel_overlay")
    def panel_overlay_route(dataset_id: str, spec: str, full: int = 0, w: int = Query(720, ge=64, le=4096),
                            _workspace: Workspace = WS, _scope: access.Scope = SC) -> dict:
        """Skeleton geometry for a panel; the UI draws it over the skeleton-free image and hides it on hover."""
        parsed = _panel_spec(spec)
        try:
            return panel_overlay(registry.get(dataset_id), parsed, max_side=w, full=bool(full))
        except Exception:
            return {"skeletons": []}  # the image shows the render error; nothing to draw

    @app.get("/api/datasets/{dataset_id}/panel_timeline")
    def panel_timeline_route(dataset_id: str, spec: str, seconds: float = Query(10.0, ge=0.0, le=30.0),
                             step: float = Query(0.1, ge=0.02, le=5.0), _workspace: Workspace = WS, _scope: access.Scope = SC) -> dict:
        """The frames around a panel along the single-camera raw tracklet of its person (the time slider)."""
        parsed = _panel_spec(spec)
        try:
            return panel_timeline(registry.get(dataset_id), parsed, seconds=seconds, step=step)
        except Exception:
            return {"steps": []}  # no detections or raw tracklets to follow: the image stays as it is

    # ------------------------------------------------------------------ unknowns / constraints
    @app.get("/api/datasets/{dataset_id}/unknowns")
    def unknowns(dataset_id: str, status: str | None = "open", kind: str | None = None,
                 limit: int = Query(200, ge=1, le=5000), workspace: Workspace = WS) -> dict:
        rows = workspace.db.unknowns(None if status in (None, "", "all") else status, kind or None)
        return {"total": len(rows), "unknowns": rows[:limit]}

    @app.get("/api/datasets/{dataset_id}/constraints")
    def constraints(dataset_id: str, kind: str | None = None, active_only: bool = True,
                    limit: int = Query(500, ge=1, le=10000), workspace: Workspace = WS) -> dict:
        rows = workspace.db.constraints(kind or None, active_only)
        return {"total": len(rows), "constraints": rows[-limit:]}

    # ------------------------------------------------------------------ running rounds
    @app.post("/api/datasets/{dataset_id}/advance")
    def advance(dataset_id: str, request: Request, workspace: Workspace = WS) -> dict:
        with _advance_lock:
            state = run_state(workspace)
            if state["running"]:
                what = (f"process {state['pid']}" if state["reason"] == "process"
                        else f"stage(s) {', '.join(state['stages_running'])} marked running")
                raise HTTPException(409, f"a run is already in progress ({what})")
            return start_round(workspace, dataset_id, f"from the web UI by {request.state.user['name']}")

    @app.get("/api/datasets/{dataset_id}/run")
    def run(dataset_id: str, workspace: Workspace = WS) -> dict:
        return run_state(workspace, tail=True)

    # ------------------------------------------------------------------ pages and static files
    def page() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/", include_in_schema=False)
    def index_page() -> FileResponse:
        return page()

    @app.get("/d/{dataset_id}", include_in_schema=False)
    def dataset_page(dataset_id: str) -> FileResponse:
        return page()

    @app.get("/d/{dataset_id}/tasks", include_in_schema=False)
    def tasks_page(dataset_id: str) -> FileResponse:
        return page()

    @app.get("/users", include_in_schema=False)
    def users_page() -> FileResponse:
        return page()

    @app.get("/help", include_in_schema=False)
    def help_page() -> FileResponse:
        return page()

    @app.get("/d/{dataset_id}/people", include_in_schema=False)
    def people_page(dataset_id: str) -> FileResponse:
        return page()

    @app.get("/d/{dataset_id}/inconsistencies", include_in_schema=False)
    def inconsistencies_page(dataset_id: str) -> FileResponse:
        return page()

    @app.get("/d/{dataset_id}/people/{track}", include_in_schema=False)
    def one_person_page(dataset_id: str, track: int) -> FileResponse:
        return page()

    @app.middleware("http")
    async def no_cache_static(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    app.mount("/static", StaticFiles(directory=str(STATIC), check_dir=False), name="static")
    return app


def serve(host: str = "127.0.0.1", port: int = 8610, site: Site | None = None) -> None:
    import uvicorn
    uvicorn.run(create_app(site), host=host, port=port, log_level="warning")

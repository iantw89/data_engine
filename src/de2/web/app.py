"""The de2 web application (docs/REDESIGN.md section 9): JSON API plus static pages (vanilla ES modules, no build).

``create_app(data_root=None, dev=False)`` builds it. Routes:

* signing in and accounts (``/login``, ``/auth/google``, ``/oauth2callback``, ``/api/login/*``, ``/api/logout``,
  ``/api/me``, ``/api/accounts``): ``auth.py``
* ``GET /api/recordings``: the recordings this user may see, each with ``summary`` (``recording_summary``); for
  admins and managers also ``labeler``; for admins ``appearance`` (``appearance_of``: ``embed.status``)
* ``GET /api/r/{dataset}/summary``; ``POST /api/r/{dataset}/labeler`` ``{name | null}`` (admin, manager)
* ``GET /api/r/{dataset}/crop?det=&h=`` (``h``: pixel height, rounded up to ``images.SIZES``), ``/room?det=&w=``
  (whole frame, box highlighted) and ``/frame``: JPEGs without skeletons (``images.py``);
  ``GET /api/r/{dataset}/dets?ids=``: captions (camera, sync instant) and ``pose`` (crop window, frame size, joints)
  of detections, from which the browser draws the skeleton over any image (``static/crop.js``);
  ``POST /api/r/{dataset}/prefetch``: a page's hint of the images it will probably show next, made in the background
  (``prefetch.py``, ``static/prefetch.js``)
* ``/static/...``: ``Cache-Control: no-cache`` (revalidated by ETag on every load), so that a changed file, ES-module
  imports included, reaches the browser the first time the page is loaded after it changed
* People, Person and Log (``people``, ``person/{id}``, ``log``, the direct edits): ``api_state.py``
* at start-up every recording's prompts and proposers are warmed in a background thread (``warm_all``); nothing a page
  calls waits for it (reads answer from what is ready; ``prompt/next`` says "getting ready")
* the edit tools (``edit/catalogue``, ``edit/preview``, ``edit/commit``, ``edit/undo``, ``edit/overrides``, the reads
  ``edit/person/{id}``, ``edit/about``, ``edit/reasons``, ``edit/someone-else``, ``edit/split-suggest``) and prompts
  (``prompt/next``, ``prompt/skip``, ``prompt/unsure``): ``api_edit.py`` (the one edit path, ``de2.edits``)
* the labelers' guide (``/api/guide``, ``/api/guide/images/{name}``), read from ``<data root>/_guide`` at request
  time: ``guide.py``
* pages: ``/``, ``/help``, ``/guide``, ``/users``, ``/r/{dataset}/...`` all serve ``static/index.html``;
  ``static/app.js`` routes on the client

Seams for the parts other modules provide:

* ``recording_summary(workspace, images) -> dict`` is what the recordings list and the header's progress show. Today it
  reports what ``arrays/det.npz`` says; once ``de2.state`` exists it adds ``state_summary(state)``.
* ``state_of(workspace) -> de2.state.State`` (lazily imported, ``State.open(workspace)``): the one process-wide state of
  a recording, for the Work / People / Person / Log routes that come next. Their expected API is described at the top
  of ``static/pages/work.js``, ``people.js``, ``person.js`` and ``log.js``; ``auth.LABELER_API`` already lists them.
"""
from __future__ import annotations

import mimetypes
import re
import sqlite3
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .. import workspace as workspaces
from ..config import SYNC_HZ
from ..workspace import Workspace
from . import api_admin, api_state, errors, timespent
from .auth import Auth, sees_all
from .errors import AppError
from .images import MAX_W, MIN_W, PAD, Images
from .prefetch import parse_items as parse_prefetch

STATIC = Path(__file__).parent / "static"
# Windows may map .js to text/plain from the registry; module scripts need a JavaScript type.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("application/json", ".json")
mimetypes.add_type("text/css", ".css")


class _Static(StaticFiles):
    """Static files that the browser must revalidate before every use (``no-cache``; the ETag makes that a 304).
    Without it a browser keeps an unchanged-looking module (``app.js`` imports ``pages/*.js``) for a heuristic time
    after a server restart and runs the old code."""

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


_INSTANTS: dict = {}


def _instants(workspace: Workspace):
    """The sync instant of every detection (det.npz column ``t``), loaded once per file version."""
    try:
        mtime = workspace.det_npz.stat().st_mtime_ns
    except OSError:
        return None
    held = _INSTANTS.get(str(workspace.root))
    if held is None or held[0] != mtime:
        import numpy as np
        with np.load(workspace.det_npz, allow_pickle=False) as z:
            held = _INSTANTS[str(workspace.root)] = (mtime, np.asarray(z["t"]))
    return held[1]


def state_of(workspace: Workspace):
    """The recording's ``State`` (seam: ``de2.state`` is written by another builder)."""
    from ..state import State
    return State.open(workspace)


def warm_all(data_root, state_of_) -> None:
    """Start-up: open every recording's state and warm its prompts and proposers in the background."""
    import logging

    from ..questions import Engine
    for dataset in workspaces.datasets(data_root):
        try:
            Engine.of(state_of_(Workspace.of(dataset, data_root))).start()
        except Exception:  # a recording that cannot be opened is reported by its own routes
            logging.getLogger("de2.web").exception("warm-up of %s not started", dataset)


# --------------------------------------------------------------------------- recordings the pipeline rebuilds
# The pipeline's group stage replaces a recording's state.sqlite3 and arrays (de2.pipeline.stages.remove_state). It
# marks the recording (pipeline/rebuild.json); this server, on every request to that recording and every
# PIPELINE_RELEASE_CHECK_S, closes everything it holds open on the recording's own files (the State's sqlite
# connection - which takes the geometry, its memo and the proposers' index with it -, the detection store's
# memory-mapped arrays, the image source and det-table caches; the video readers are on the shared store), writes
# pipeline/released.json, and answers 409 ``recording.preparing`` until the pipeline marks the recording READY again.
# Then the next request opens it afresh. No call between the two processes.
_RECORDING_API = re.compile(r"^/api/r/([^/]+)/")
_REBUILD_ROUTES = re.compile(r"^/api/r/([^/]+)/(?!admin/(pipeline|alignment|calibration|change))")

_RELEASE_RECORD = threading.Lock()  # one writer of a release record at a time (release_recording)


def release_recording(data_root: Path, dataset: str, images: Images) -> bool:
    """Close what this process holds open on ``dataset``'s files; True when something was open."""
    import json
    import os
    import time

    from ..detstore import DetStore
    from ..pipeline.core import RELEASED
    from ..state import State
    ws = Workspace.of(dataset, data_root)
    key = str(Path(ws.root).resolve())
    held = False
    with State._instances_lock:
        st = State._instances.get(key)
    if st is not None:
        st.close()  # notifies its listeners: the geometry flushes its memo and closes, the proposers' index goes
        held = True
    with DetStore._lock_of:
        ds = DetStore._by_root.pop(key, None)
    if ds is not None:
        ds.close()
        held = True
    images.prefetch.forget(dataset)  # queued warm-ups must not reopen it (they never open a closed source)
    with images._lock:
        images._tables.pop(dataset, None)
        source = images._sources.pop(dataset, None)
    if source is not None:
        source.close()
        held = True
    _INSTANTS.pop(str(ws.root), None)
    marker = ws.root / "pipeline" / RELEASED
    # Every request to a released recording comes through here, several threads of this process at once. One at a
    # time: with a temporary name shared by the threads, one thread's rename took the file of another (a 500 instead
    # of "being prepared"; seen in the container under six readers, 2026-12-08), and on Windows two renames onto one
    # name refuse each other.
    with _RELEASE_RECORD:
        try:
            since = json.loads((ws.root / "pipeline" / "rebuild.json").read_text(encoding="utf-8")).get("since", "")
            done = json.loads(marker.read_text(encoding="utf-8")).get("at", "") if marker.is_file() else ""
        except (OSError, ValueError):
            since, done = "", ""
        if held or not done or done < since:
            tmp = marker.with_name(marker.name + f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"pid": os.getpid(),
                                       "at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())}),
                           encoding="utf-8")
            os.replace(tmp, marker)
    return held


def release_rebuilding(data_root: Path, images: Images) -> list[str]:
    """The periodic check: release every recording this process has open that the pipeline is rebuilding."""
    from ..detstore import DetStore
    from ..pipeline.core import rebuilding
    from ..state import State
    root = Path(data_root).resolve()
    with State._instances_lock:
        open_ = {Path(k) for k in State._instances}
    with DetStore._lock_of:
        open_ |= {Path(k) for k in DetStore._by_root}
    with images._lock:
        open_ |= {root / d for d in images._sources}
    out = []
    for path in open_:
        if path.parent == root and rebuilding(path):
            release_recording(data_root, path.name, images)
            out.append(path.name)
    return out


def _watch_rebuilds(data_root: Path, images: Images, stop: threading.Event) -> None:
    import logging

    from ..config import PIPELINE_RELEASE_CHECK_S
    while not stop.wait(PIPELINE_RELEASE_CHECK_S):
        try:
            for name in release_rebuilding(data_root, images):
                logging.getLogger("de2.web").info("released %s: the pipeline is rebuilding it", name)
        except Exception:  # never let the watcher die
            logging.getLogger("de2.web").exception("release check failed")


def recording_summary(workspace: Workspace, images: Images) -> dict:
    """What the recordings list and the header show about a recording. ``progress`` (``api_state.progress``) is None
    while the recording has no usable state."""
    summary: dict = {"imported": False, "detections": 0, "cameras": 0, "progress": None}
    try:
        table = images.table(workspace.dataset)
    except AppError:
        return summary
    summary.update(imported=True, detections=len(table), cameras=len(table.cameras))
    try:
        summary["progress"] = api_state.progress(state_of(workspace))
    except (OSError, sqlite3.Error, KeyError, ValueError, RuntimeError):
        pass
    return summary


_APPEARANCE_RUN = threading.Lock()  # one status made at a time (a few seconds of CPU each)
_APPEARANCE_BUSY: set = set()


def appearance_of(workspace: Workspace) -> dict:
    """The recording's appearance vectors as the recordings list shows them to an admin (``embed.status``): from its
    cache, or ``{"state": "checking"}`` while a background thread makes it (after the detections or the pass changed;
    the next look has it)."""
    from .. import embed

    held = embed.status(workspace, compute=False)
    if held is not None:
        return held
    key = str(workspace.root)

    def make() -> None:
        try:
            with _APPEARANCE_RUN:
                embed.status(workspace)
        except Exception:  # a recording whose files cannot be read: the list keeps saying "checking"
            import logging
            logging.getLogger("de2.web").exception("appearance status of %s", workspace.dataset)
        finally:
            _APPEARANCE_BUSY.discard(key)

    if key not in _APPEARANCE_BUSY:
        _APPEARANCE_BUSY.add(key)
        threading.Thread(target=make, name="de2-appearance-status", daemon=True).start()
    return {"state": "checking"}


def create_app(data_root: Path | str | None = None, dev: bool = False, warm: bool = True, **auth_seams) -> FastAPI:
    """``auth_seams``: ``send_code`` / ``exchange`` for ``auth.Auth`` (tests replace e-mail and Google)."""
    data_root = Path(data_root or workspaces.DATA_ROOT)
    images = Images(data_root)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # warm every recording's geometry and question caches in the background (warm_all): the first
        # question or statement then does not wait for the geometry to load. ``warm=False`` (serve --no-warm): no
        # recording is opened at start-up (a server that must not touch the other recordings of the data root)
        if warm:
            threading.Thread(target=warm_all, args=(data_root, state_of), name="de2-warm-all", daemon=True).start()
        stop = threading.Event()
        threading.Thread(target=_watch_rebuilds, args=(data_root, images, stop), name="de2-rebuilds",
                         daemon=True).start()
        yield
        stop.set()
        images.close()

    app = FastAPI(title="de2", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    errors.install(app, log_dir=Path(data_root) / "_logs")
    auth = Auth(data_root, dev, STATIC, **auth_seams)
    @app.middleware("http")
    async def rebuilding(request: Request, call_next):
        """A recording the pipeline is rebuilding: release it and answer "being prepared" (runs after the sign-in
        gate, which is installed later and so runs first)."""
        m = _REBUILD_ROUTES.match(request.url.path)
        if m:
            from ..pipeline.core import rebuilding as marked
            ws = Workspace.of(m.group(1), data_root)
            if marked(ws.root):
                from starlette.concurrency import run_in_threadpool
                await run_in_threadpool(release_recording, data_root, m.group(1), images)
                return errors.response(409, "recording.preparing", recording=m.group(1)[:120])
        return await call_next(request)

    @app.middleware("http")
    async def in_flight(request: Request, call_next):
        """Requests in flight per open recording, on its activity board (de2.activity: ``GET .../activity`` says how
        many wait and for how long)."""
        m = _RECORDING_API.match(request.url.path)
        st = None
        if m:
            from ..state import State
            st = State.opened(Workspace.of(m.group(1), data_root))
        if st is None:
            return await call_next(request)
        from .. import activity
        b = activity.board(st)
        k = b.request_started(request.url.path)
        request.state.activity_id = k
        try:
            return await call_next(request)
        finally:
            b.request_ended(k)

    api_admin.install(app)  # refuses changes while a recording is locked; runs after the sign-in gate
    auth.install(app)
    app.state.images, app.state.auth, app.state.data_root = images, auth, data_root
    timespent.install(app, auth, data_root)  # the page's activity signal and the admin's time table

    def recording(request: Request, dataset: str) -> Workspace:
        auth.check(request, dataset, workspaces.datasets(data_root))
        return Workspace.of(dataset, data_root)

    # ------------------------------------------------------------------ recordings
    @app.get("/api/recordings")
    def recordings(request: Request) -> dict:
        user = request.state.user
        found = []
        with auth.book() as book:
            for dataset in workspaces.datasets(data_root):
                if not sees_all(user) and book.recording_of(user["id"]) != dataset:
                    continue
                item = {"dataset": dataset, "summary": recording_summary(Workspace.of(dataset, data_root), images)}
                if sees_all(user):
                    labeler = book.labeler_of(dataset)
                    item["labeler"] = labeler["name"] if labeler else None
                if user["role"] == "admin" and item["summary"]["imported"]:
                    item["appearance"] = appearance_of(Workspace.of(dataset, data_root))
                found.append(item)
        if user["role"] == "admin":  # recordings the pipeline is preparing: admins only (api_admin.preparing_item)
            found += [api_admin.preparing_item(dataset, data_root) for dataset in workspaces.preparing(data_root)]
        return {"recordings": found}

    @app.get("/api/r/{dataset}/summary")
    def summary(request: Request, dataset: str) -> dict:
        return {"dataset": dataset, "summary": recording_summary(recording(request, dataset), images)}

    @app.get("/api/r/{dataset}/activity")
    async def activity_of(request: Request, dataset: str) -> dict:
        """What the server is doing for this recording (de2.activity), read without the State's lock and on the event
        loop (no worker thread: when every worker waits for the State's lock, this still answers)."""
        from .. import activity
        from ..state import State
        st = State.opened(recording(request, dataset))
        if st is None:
            return {"open": False, "tasks": [], "requests": {"n": 0, "oldest": 0.0}}
        return {"open": True, **activity.board(st).snapshot(exclude=getattr(request.state, "activity_id", None))}

    @app.post("/api/r/{dataset}/labeler")
    def assign(request: Request, dataset: str, body: dict = Body(...)) -> dict:
        """Admin or manager (the gate lets no one else through): give the recording to a labeler
        (``{"name": "ana@example.com"}``) or to nobody (``{"name": null}``)."""
        user = request.state.user
        recording(request, dataset)
        name = body.get("name")
        with auth.book() as book:
            labeler = book.assign(dataset, str(name) if name is not None else None, by=user["name"])
        return {"dataset": dataset, "labeler": labeler["name"] if labeler else None}

    # ------------------------------------------------------------------ images
    @app.get("/api/r/{dataset}/crop")
    def crop(request: Request, dataset: str, det: int = Query(..., ge=0),
             h: int = Query(256, ge=MIN_W, le=MAX_W), pad: float = Query(PAD, ge=0.0, le=1.0)) -> Response:
        recording(request, dataset)
        tag, _gen = images.crop_tag(dataset, det, h, pad)
        headers = {"ETag": tag, "Cache-Control": "private, max-age=600"}
        if request.headers.get("if-none-match") == tag:
            return Response(status_code=304, headers=headers)
        return Response(images.crop(dataset, det, h, pad), media_type="image/jpeg", headers=headers)

    @app.post("/api/r/{dataset}/crops")
    def crops(request: Request, dataset: str, body: dict = Body(...)) -> dict:
        """Render a batch of crops into the cache in one sequential decode per camera (strips, preloading); the page
        then loads each with GET crop (a cache hit). Body: {dets: [id, ...] (<= 200), h, pad}."""
        recording(request, dataset)
        try:
            dets = [int(d) for d in body.get("dets") or []][:200]
            height = int(body.get("h", 256))
            pad = float(body.get("pad", PAD))
        except (TypeError, ValueError):
            raise AppError(422, "error.invalid", field="dets") from None
        table = images.table(dataset)
        if not dets or any(d < 0 or d >= len(table) for d in dets) or not MIN_W <= height <= MAX_W or not 0 <= pad <= 1:
            raise AppError(422, "error.invalid", field="dets")
        return images.crops(dataset, dets, height, pad)

    @app.post("/api/r/{dataset}/prefetch")
    def prefetch(request: Request, dataset: str, body: dict = Body(...)) -> dict:
        """A hint: images this page will probably show next, most likely first (de2.web.prefetch). Body:
        ``{scope, items: [{det, kind: crop|room, size, pad?}]}`` (size: the crop's height or the room view's width
        the page will ask for); it replaces the scope's earlier hint, ``items: []`` cancels it. Answers at once."""
        recording(request, dataset)
        table = images.table(dataset)
        try:
            items = parse_prefetch(body, len(table), PAD)
            scope = str(body.get("scope") or "page")
        except (KeyError, TypeError, ValueError):
            raise AppError(422, "error.invalid", field="items") from None
        # the hint is the browser's: keyed by the session's own account, also while an admin views as someone (their
        # hints never replace the viewed person's own)
        return images.prefetch.hint(dataset, request.state.real_user["id"], scope, items)

    @app.get("/api/r/{dataset}/prefetch")
    def prefetch_status(request: Request, dataset: str) -> dict:
        """How the hints of this recording fared since the start: queued, hinted, made, cached (already there)."""
        recording(request, dataset)
        return images.prefetch.status(dataset)

    @app.get("/api/r/{dataset}/room")
    def room(request: Request, dataset: str, det: int = Query(..., ge=0),
             w: int = Query(1280, ge=MIN_W, le=MAX_W), also: int | None = Query(None, ge=0)) -> Response:
        """Room view: the detection's whole camera frame, its box highlighted, the frame's other detections faint;
        ``also``: a second detection of the same camera frame highlighted too (two people one camera shows at once,
        docs/REDESIGN.md 14; another camera or frame: not drawn)."""
        recording(request, dataset)
        data = images.room(dataset, det, w, also)
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=600"})

    @app.get("/api/r/{dataset}/dets")
    def dets(request: Request, dataset: str, ids: str = Query(..., min_length=1, max_length=4000)) -> dict:
        """Captions and poses of detections, for up to 200 ids: ``{det: {camera, t, frame, pose}}`` (``t``: sync
        instant, -1 none; ``pose``: ``images.pose_geometry``, absent when the observation cannot be read)."""
        recording(request, dataset)
        table = images.table(dataset)
        try:
            wanted = [int(x) for x in ids.split(",")][:200]
        except ValueError:
            raise AppError(422, "error.invalid", field="ids") from None
        t = _instants(Workspace.of(dataset, data_root))
        poses = images.poses(dataset, wanted)
        out = {}
        for d in wanted:
            if 0 <= d < len(table):
                out[str(d)] = {"camera": table.cameras[int(table.cam[d])], "frame": int(table.frame[d]),
                               "t": int(t[d]) if t is not None else -1}
                if d in poses:
                    out[str(d)]["pose"] = poses[d]
        return {"dets": out, "hz": SYNC_HZ}

    @app.get("/api/r/{dataset}/frame")
    def frame(request: Request, dataset: str, cam: str = Query(..., min_length=1, max_length=64),
              frame: int = Query(..., ge=0), w: int = Query(1024, ge=MIN_W, le=MAX_W)) -> Response:
        recording(request, dataset)
        data = images.frame(dataset, cam, frame, w)
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

    app.include_router(api_state.router)
    from . import api_edit  # the edit tools' one path and prompts (de2.edits, docs/REDESIGN.md section 12)
    app.include_router(api_edit.router)
    app.include_router(api_admin.router)
    from . import api_publish  # done / publish drafts (de2.done, de2.publish)
    app.include_router(api_publish.router)
    from . import guide  # the labelers' guide, read from <data root>/_guide (no recording, no lock)
    app.include_router(guide.router)

    # ------------------------------------------------------------------ pages
    def shell() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    for path in ("/", "/help", "/guide", "/users", "/r/{dataset}", "/r/{dataset}/{rest:path}"):
        app.add_api_route(path, shell, methods=["GET"], include_in_schema=False)

    app.mount("/static", _Static(directory=STATIC), name="static")
    return app

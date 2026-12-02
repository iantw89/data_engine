"""Admin: reconcile a recording (docs/REDESIGN.md sections 1 and 11; ``de2.reconcile``). Admin only: no route here is
in ``auth.LABELER_API``. Everything under ``/api/r/{dataset}/admin/``.

* ``GET reconcile`` -> ``{locked, job, last}``: the lock marker (who, since, what) while a locked operation runs; the
  plan job (``reconcile.Job.view``: status running | done | failed | cancelled | discarded, progress, the
  plan's counts / effect / timings, ``stale`` when the state changed since); the last applied reconcile.
* ``POST reconcile/plan {t0?, t1?, identities?}`` starts computing a plan in a background thread (on a snapshot: the
  recording stays usable). 409 ``recording.locked`` while a locked operation runs.
* ``GET reconcile/items?offset=&limit=&op=`` -> a page of the plan's items (most detections affected first; each with
  its reason, status and why, and for a seen-apart one a room view).
* ``POST reconcile/apply {items: [id] | null}`` applies the open items (null: all) and keeps the plan: applied items are
  marked, the rest re-checked against the new state (``job.result.refused`` / ``changed`` say which and why); 404
  ``reconcile.no_plan``.
* ``POST reconcile/keep {item}``: "not a problem - keep as is" (``reconcile.keep``).
* ``POST reconcile/discard``; ``POST reconcile/undo {id}`` withdraws an applied reconcile.

``install(app)`` adds the middleware that refuses every changing request on a recording (``POST`` etc. under
``/api/r/{dataset}/`` except ``admin/``) with 409 ``recording.locked`` while ``reconcile.is_locked`` says so.
It must be installed before ``auth.install`` (so that it runs after the sign-in gate).
"""
from __future__ import annotations

import re

from fastapi import APIRouter, FastAPI, Query, Request
from pydantic import BaseModel, Field

from .. import reconcile
from ..workspace import Workspace
from . import api_state
from .errors import AppError, response

router = APIRouter(prefix="/api/r/{dataset}/admin")
_CHANGING = re.compile(r"^/api/r/([^/]+)/(?!admin/)")


def install(app: FastAPI) -> None:
    @app.middleware("http")
    async def refuse_while_locked(request: Request, call_next):
        if request.method.upper() not in ("GET", "HEAD", "OPTIONS"):
            m = _CHANGING.match(request.url.path)
            if m:
                ws = Workspace.of(m.group(1), request.app.state.data_root)
                if ws.db.is_file():
                    marker = reconcile.is_locked(ws)
                    if marker:
                        return response(409, "recording.locked", by=str(marker.get("by", ""))[:80],
                                        what=str(marker.get("what", "")))
        return await call_next(request)


def _state(request: Request, dataset: str):
    user = request.state.user
    if user is None or user["role"] != "admin":
        raise AppError(403, "auth.admin_only")
    return api_state._state(request, dataset), user


def _marker(st) -> dict | None:
    m = reconcile.is_locked(st)
    return None if m is None else {"by": m.get("by"), "since": m.get("since"), "what": m.get("what")}


class ScopeBody(BaseModel):
    t0: int | None = Field(None, ge=0)
    t1: int | None = Field(None, ge=0)
    identities: list[int] | None = Field(None, max_length=1000)


class ApplyBody(BaseModel):
    items: list[int] | None = Field(None, max_length=200000)


class UndoBody(BaseModel):
    id: str = Field(..., min_length=4, max_length=40, pattern="^[0-9a-f]+$")


@router.get("/reconcile")
def status(request: Request, dataset: str) -> dict:
    st, _ = _state(request, dataset)
    job = reconcile.Job.of(st)
    done = [r for r in reconcile.records(st)]
    last = done[-1] if done else None
    if last:
        last = {"id": last["id"], "author": last["author"], "ts": last["ts"], "accepted": len(last["accepted"]),
                "of": last["of"], "effect": {k: (len(v) if isinstance(v, list) else v)
                                             for k, v in last["effect"].items()},
                "skipped": len(last["skipped"]), "undone": bool(last.get("undone"))}
    return {"locked": _marker(st), "job": job.view() if job else None, "last": last}


@router.post("/reconcile/plan")
def start(request: Request, dataset: str, body: ScopeBody) -> dict:
    st, user = _state(request, dataset)
    if reconcile.is_locked(st):
        raise AppError(409, "recording.locked", by="", what="reconcile")
    scope = {k: v for k, v in body.model_dump().items() if v is not None} or None
    job = reconcile.Job.start(st, scope, user["name"])
    return {"job": job.view()}


@router.get("/reconcile/items")
def items(request: Request, dataset: str, offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=500),
          op: str | None = Query(None, pattern="^(remove|add)$")) -> dict:
    st, _ = _state(request, dataset)
    job = reconcile.Job.of(st)
    if job is None or job.plan is None:
        raise AppError(404, "reconcile.no_plan")
    found = [i for i in job.plan.items if op is None or i["op"] == op]
    return {"total": len(found), "offset": offset, "items": found[offset:offset + limit]}


@router.post("/reconcile/apply")
def apply(request: Request, dataset: str, body: ApplyBody) -> dict:
    """Apply open items; the plan stays (applied items marked, the rest re-checked against the new state)."""
    st, user = _state(request, dataset)
    job = reconcile.Job.of(st)
    if job is None or job.plan is None or job.status != "done":
        raise AppError(404, "reconcile.no_plan")
    try:
        record = reconcile.apply(st, job.plan, user["name"], accept=body.items)
    except reconcile.Locked as exc:
        raise AppError(409, "recording.locked", by=str(exc.marker.get("by", ""))[:80],
                       what=str(exc.marker.get("what", ""))) from None
    job.result = {"id": record["id"], "accepted": len(record["accepted"]), "skipped": len(record["skipped"]),
                  "refused": record["refused"], "changed": record["changed_before"] + record["changed_after"],
                  "effect": {k: (len(v) if isinstance(v, list) else v) for k, v in record["effect"].items()},
                  "apply_s": record["apply_s"]}
    return {"job": job.view()}


class KeepBody(BaseModel):
    item: int = Field(..., ge=1)


@router.post("/reconcile/keep")
def keep(request: Request, dataset: str, body: KeepBody) -> dict:
    """"Not a problem - keep as is" on one item (reconcile.keep: a human say_same with force, or an asked row)."""
    st, user = _state(request, dataset)
    job = reconcile.Job.of(st)
    if job is None or job.plan is None or job.status != "done":
        raise AppError(404, "reconcile.no_plan")
    try:
        out = reconcile.keep(st, job.plan, body.item, user["name"])
    except KeyError:
        raise AppError(404, "error.not_found") from None
    return {"kept": out, "job": job.view()}


@router.post("/reconcile/discard")
def discard(request: Request, dataset: str) -> dict:
    st, _ = _state(request, dataset)
    job = reconcile.Job.of(st)
    if job is None:
        raise AppError(404, "reconcile.no_plan")
    job.cancel.set()
    if job.status in ("done", "running"):
        job.status = "discarded"
    job.plan = None
    return {"job": job.view()}


@router.post("/reconcile/undo")
def undo(request: Request, dataset: str, body: UndoBody) -> dict:
    st, user = _state(request, dataset)
    try:
        record = reconcile.undo(st, body.id, user["name"])
    except FileNotFoundError:
        raise AppError(404, "error.not_found") from None
    except reconcile.Locked as exc:
        raise AppError(409, "recording.locked", by=str(exc.marker.get("by", ""))[:80],
                       what=str(exc.marker.get("what", ""))) from None
    return {"undone": record["id"], "written": len(record["undone"]["written"])}


# --------------------------------------------------------------------------- the same-time rule over every person
# (de2.sametime, docs/REDESIGN.md 14). The SAME pass that runs after an import and after every answer, with the widest
# scope; shown first, applied only as shown.
#   POST same-time/plan                -> {fingerprint, epoch, counts {cut, held, odd}, items: [per person: status,
#                                         measurement, links + sides + comparison (cut) | held statements + the pair
#                                         asked (held) | odd], plan_s}
#   POST same-time/apply {fingerprint} -> {backup, withdrawn: [...], comparisons, held, odd, skipped, changed, apply_s};
#                                         409 same_time.stale (something was stated since the plan: plan again),
#                                         404 same_time.no_plan, 409 recording.locked
class SameTimeApply(BaseModel):
    fingerprint: str = Field(..., min_length=8, max_length=80, pattern="^[0-9a-f]+$")


@router.post("/same-time/plan")
def same_time_plan(request: Request, dataset: str) -> dict:
    from .. import sametime
    st, user = _state(request, dataset)
    if reconcile.is_locked(st):
        raise AppError(409, "recording.locked", by="", what="same_time")
    return sametime.admin_plan(st, user["name"])


@router.post("/same-time/apply")
def same_time_apply(request: Request, dataset: str, body: SameTimeApply) -> dict:
    from .. import sametime
    st, user = _state(request, dataset)
    try:
        return sametime.admin_apply(st, body.fingerprint, user["name"])
    except sametime.NoPlan:
        raise AppError(404, "same_time.no_plan") from None
    except sametime.Stale:
        raise AppError(409, "same_time.stale") from None
    except reconcile.Locked as exc:
        raise AppError(409, "recording.locked", by=str(exc.marker.get("by", ""))[:80],
                       what=str(exc.marker.get("what", ""))) from None


# --------------------------------------------------------------------------- a new calibration (imported recordings)
# (de2.recalibrate, docs/REDESIGN.md 16). Plan on a copy (the recording stays usable), apply exactly as shown.
#   GET  recalibration                 -> {current: {calibration, imported, pipeline, last}, data_management: {dataset,
#                                         active, active_differs, recording, versions[] | error}, locked, job}
#   POST recalibration/plan {version}  -> {job}: the plan for that data_management calibration version of the dataset,
#                                         computed in the background (job.result: the summary with its fingerprint);
#                                         409 recalibration.<why> / dm.<why> when it is refused at once
#   POST recalibration/apply {fingerprint} -> {job}: applied in the background under the recording lock (job.result:
#                                         the record: exact, backup, ...); the job fails with recalibration.stale /
#                                         no_plan / file_changed / busy or recording.locked
class RecalPlan(BaseModel):
    version: str = Field(..., min_length=1, max_length=200, pattern=r"^[A-Za-z0-9._+-]+$")


class RecalApply(BaseModel):
    fingerprint: str = Field(..., min_length=8, max_length=80, pattern="^[0-9a-f]+$")


def _recal_error(exc) -> AppError:
    return AppError(409, exc.code, **{k: str(v)[:300] for k, v in exc.values.items()})


@router.get("/recalibration")
def recalibration(request: Request, dataset: str) -> dict:
    from .. import recalibrate
    st, _ = _state(request, dataset)
    job = recalibrate.Job.of(st)
    return {"current": recalibrate.current(st), "data_management": recalibrate.data_management_view(st),
            "locked": _marker(st), "job": job.view() if job else None}


@router.post("/recalibration/plan")
def recalibration_plan(request: Request, dataset: str, body: RecalPlan) -> dict:
    from .. import recalibrate
    st, user = _state(request, dataset)
    if reconcile.is_locked(st):
        raise AppError(409, "recording.locked", by="", what="recalibrate")
    try:
        recalibrate.check_version(st, body.version)  # refused at once (the version, the recording); the plan re-checks
        job = recalibrate.Job.start(st, "plan", user["name"], lambda progress: recalibrate.plan_version(
            st, body.version, user["name"], progress=progress))
    except recalibrate.RecalError as exc:
        raise _recal_error(exc) from None
    return {"job": job.view()}


@router.post("/recalibration/apply")
def recalibration_apply(request: Request, dataset: str, body: RecalApply) -> dict:
    from .. import recalibrate
    st, user = _state(request, dataset)
    kept = st.derived.peek("recalibrate.plan")
    if not kept or kept["fingerprint"] != body.fingerprint:
        raise AppError(404, "recalibration.no_plan")
    try:
        job = recalibrate.Job.start(st, "apply", user["name"], lambda progress: recalibrate.apply(
            st, body.fingerprint, user["name"], progress=progress))
    except recalibrate.RecalError as exc:
        raise _recal_error(exc) from None
    return {"job": job.view()}


# --------------------------------------------------------------------------- the pipeline of a new recording
# (appended by the pipeline builder; de2.pipeline, docs/REDESIGN.md section 2). Admin only, like everything here; these
# routes work on a recording the pipeline is still PREPARING (no State yet, invisible to labelers), so they check the
# role and the pipeline workspace themselves instead of opening the State.
#   GET  pipeline                     status per stage (state, progress, timings, queue lines), the first prompts
#   POST pipeline/continue            run `python -m de2 new DATASET` in the background (refused while one runs)
#   GET  pipeline/frame?cam=&frame=&w=  a camera frame (JPEG) for the alignment check
#   GET  alignment[?gen=]             the generation: per camera the windows (offset, status, sub-frame, depth) and
#                                     breaks for the timeline, the stretches with gate and state; attention first
#   GET  alignment/check?gen=&stretch=&center=   the visual check of a stretch (moments, frames at shifts, curves)
#   POST alignment/confirm {gen, stretches: [key] | null, shown}   null: every unflagged proposed stretch
#   POST alignment/reject {gen, stretch, reason, shown}
#   POST alignment/correct {gen, stretch, offset_frames | null, shown}   checked in the background -> a new generation
#   GET  alignment/job                the correction's background job
#   GET  calibration; POST calibration/confirm {camera, choice}
#   GET  change; POST change/apply    a new generation on a workspace that has a State (de2.pipeline.change)
import os as _os
import subprocess as _subprocess
import sys as _sys
import threading as _threading

from fastapi.responses import Response as _Response

from ..pipeline import alignment as _alignment
from ..pipeline import calibration as _calibration
from ..pipeline import change as _change
from ..pipeline import core as _core

_JOBS: dict = {}
_JOBS_LOCK = _threading.Lock()
_RUNS: dict = {}


def _pipeline(request: Request, dataset: str):
    user = request.state.user
    if user is None or user["role"] != "admin":
        raise AppError(403, "auth.admin_only")
    p = _core.Pipeline(dataset, request.app.state.data_root)
    if not p.exists():
        raise AppError(404, "pipeline.unknown", recording=dataset[:120])
    return p, user


def preparing_item(dataset: str, data_root) -> dict:
    """A recording the pipeline is preparing, as the recordings list shows it to an admin (no paths)."""
    p = _core.Pipeline(dataset, data_root)
    st = _core.status(p)
    cur = next((r for r in st["stages"] if r["stage"] == st["current"]), None) if st["current"] else None
    prog = (cur or {}).get("progress") or {}
    return {"dataset": dataset, "summary": {"imported": False, "detections": 0, "cameras": 0, "progress": None},
            "preparing": {"stage": st["current"], "state": (cur or {}).get("state"), "status": prog.get("status"),
                          "done": prog.get("done"), "total": prog.get("total"), "running": st["running"]}}


def _public_status(p) -> dict:
    st = _core.status(p)
    for r in st["stages"]:
        prog = r.get("progress") or {}
        if prog.get("message"):
            prog["message"] = str(prog["message"])[:600]
    st["options"] = {k: v for k, v in st["options"].items() if k in ("no_reid", "limit_frames", "created")} | {
        "detections_shared": bool(st["options"].get("detections_from"))}
    st["first_prompts"] = _core.read_json(p.dir / "first_prompts.json")
    with _JOBS_LOCK:
        run = _RUNS.get(str(p.root))
    st["started_here"] = bool(run is not None and run.poll() is None)
    return st


@router.get("/pipeline")
def pipeline_status(request: Request, dataset: str) -> dict:
    p, _ = _pipeline(request, dataset)
    return _public_status(p)


@router.post("/pipeline/continue")
def pipeline_continue(request: Request, dataset: str) -> dict:
    p, user = _pipeline(request, dataset)
    held = _core.read_json(p.lock_path)
    if held and _core._alive(held.get("pid")):
        raise AppError(409, "pipeline.busy")
    src = _core.SRC
    env = {**_os.environ, "PYTHONPATH": str(src), "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"}
    log = open(p.dir / "logs" / "run.log", "a", encoding="utf-8")
    flags = 0x00000200 if _os.name == "nt" else 0
    proc = _subprocess.Popen([_sys.executable, "-m", "de2", "new", p.dataset, "--data-root", str(p.data_root)],
                             cwd=str(src.parent), env=env, stdout=log, stderr=_subprocess.STDOUT, creationflags=flags,
                             start_new_session=(_os.name != "nt"))
    log.close()
    with _JOBS_LOCK:
        _RUNS[str(p.root)] = proc
    return _public_status(p)


@router.get("/pipeline/frame")
def pipeline_frame(request: Request, dataset: str, cam: str = Query(..., min_length=1, max_length=64),
                   frame: int = Query(..., ge=0), w: int = Query(1024, ge=64, le=2048)):
    from .images import render_frame
    _pipeline(request, dataset)
    source = request.app.state.images.source(dataset)
    data = render_frame(source.image(cam, frame), w)
    return _Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


def _alignment_error(exc: _alignment.AlignmentError):
    return AppError(409, exc.code, **{k: v for k, v in exc.values.items()})


@router.get("/alignment")
def alignment_view(request: Request, dataset: str, gen: int | None = Query(None, ge=1)) -> dict:
    p, _ = _pipeline(request, dataset)
    try:
        return _alignment.view(p, gen)
    except _alignment.AlignmentError as exc:
        raise _alignment_error(exc) from None


@router.get("/alignment/check")
def alignment_check(request: Request, dataset: str, gen: int = Query(..., ge=1),
                    stretch: str = Query(..., min_length=3, max_length=120), center: int = Query(0, ge=-200, le=200)
                    ) -> dict:
    p, _ = _pipeline(request, dataset)
    try:
        _alignment.generation(p, gen)
        return _alignment.check(p, gen, stretch, center)
    except _alignment.AlignmentError as exc:
        raise _alignment_error(exc) from None


class StretchRef(BaseModel):
    gen: int = Field(..., ge=1)
    stretch: str = Field(..., min_length=3, max_length=120)
    shown: dict | None = None


class ConfirmBody(BaseModel):
    gen: int = Field(..., ge=1)
    stretches: list[str] | None = Field(None, max_length=5000)
    shown: dict | None = None


class RejectBody(StretchRef):
    reason: str = Field("", max_length=500)


class CorrectBody(StretchRef):
    offset_frames: int | None = Field(..., ge=-100000, le=100000)

def _small(shown: dict | None) -> dict | None:
    import json as _json
    if shown is None:
        return None
    text = _json.dumps(shown, default=str)
    if len(text) > 20000:
        raise AppError(422, "error.invalid", field="shown")
    return shown


@router.post("/alignment/confirm")
def alignment_confirm(request: Request, dataset: str, body: ConfirmBody) -> dict:
    p, user = _pipeline(request, dataset)
    try:
        status = _alignment.confirm(p, body.gen, body.stretches, user["name"], _small(body.shown))
    except _alignment.AlignmentError as exc:
        raise _alignment_error(exc) from None
    return {"generation": _alignment._brief(status)}


@router.post("/alignment/reject")
def alignment_reject(request: Request, dataset: str, body: RejectBody) -> dict:
    p, user = _pipeline(request, dataset)
    try:
        status = _alignment.reject(p, body.gen, body.stretch, user["name"], body.reason, _small(body.shown))
    except _alignment.AlignmentError as exc:
        raise _alignment_error(exc) from None
    return {"generation": _alignment._brief(status)}


def _job(p, kind: str) -> dict | None:
    with _JOBS_LOCK:
        return _JOBS.get((str(p.root), kind))


def _start(p, kind: str, fn) -> dict:
    with _JOBS_LOCK:
        held = _JOBS.get((str(p.root), kind))
        if held and held["status"] == "running":
            raise AppError(409, "pipeline.job_running")
        job = {"kind": kind, "status": "running", "started": _core.now(), "result": None, "error": None}
        _JOBS[(str(p.root), kind)] = job

    def work():
        try:
            job["result"] = fn()
            job["status"] = "done"
        except _alignment.AlignmentError as exc:
            job.update(status="failed", error={"code": exc.code, "values": exc.values})
        except Exception as exc:  # the page shows the failure; the log has the details
            import logging
            logging.getLogger("de2.web").exception("%s job failed", kind)
            job.update(status="failed", error={"code": "pipeline.job_failed", "values": {"what": type(exc).__name__}})
        job["finished"] = _core.now()
    _threading.Thread(target=work, name=f"de2-{kind}", daemon=True).start()
    return job


@router.post("/alignment/correct")
def alignment_correct(request: Request, dataset: str, body: CorrectBody) -> dict:
    p, user = _pipeline(request, dataset)
    try:
        _alignment._usable(p, body.gen)
        _alignment._stretch(p, body.gen, body.stretch)
    except _alignment.AlignmentError as exc:
        raise _alignment_error(exc) from None
    job = _start(p, "correct", lambda: _alignment._brief(_alignment.correct(
        p, body.gen, body.stretch, body.offset_frames, user["name"], _small(body.shown))))
    return {"job": job}


@router.get("/alignment/job")
def alignment_job(request: Request, dataset: str) -> dict:
    p, _ = _pipeline(request, dataset)
    return {"job": _job(p, "correct")}


@router.get("/calibration")
def calibration_view(request: Request, dataset: str) -> dict:
    p, _ = _pipeline(request, dataset)
    d = _calibration.decision(p)
    if d is None:
        return {"decision": None, "statements": []}
    cams = {c: {k: v.get(k) for k in ("calibration_id", "status", "median_shift_px", "rotation_deg", "residual_px",
                                      "matches", "inliers", "reason", "correction_available", "frames", "choice",
                                      "state", "by", "at", "automatic")}
            | ({"explanation": (v.get("evidence") or {}).get("explanation")} if v.get("evidence") else {})
            for c, v in d["cameras"].items()}
    return {"decision": {"state": d["state"], "cameras": cams, "base": (d.get("base") or {}).get("source"),
                         "samples": d.get("samples")}, "statements": _calibration.statements(p)[-50:]}


class CalibrationBody(BaseModel):
    camera: str = Field(..., min_length=1, max_length=64)
    choice: str = Field(..., pattern="^(use_standard|use_corrected|exclude_camera)$")


@router.post("/calibration/confirm")
def calibration_confirm(request: Request, dataset: str, body: CalibrationBody) -> dict:
    p, user = _pipeline(request, dataset)
    try:
        d = _calibration.confirm(p, body.camera, body.choice, user["name"])
    except _calibration.CalibrationError as exc:
        raise AppError(409, exc.code, **exc.values) from None
    return {"state": d["state"]}


@router.get("/change")
def change_plan(request: Request, dataset: str) -> dict:
    p, _ = _pipeline(request, dataset)
    return {"plan": _change.plan(p), "job": _job(p, "change")}


@router.post("/change/apply")
def change_apply(request: Request, dataset: str) -> dict:
    p, user = _pipeline(request, dataset)
    if reconcile.is_locked(p.ws) if p.ws.db.is_file() else False:
        raise AppError(409, "recording.locked", by="", what="reconcile")
    job = _start(p, "change", lambda: _change.run(p, apply=True, author=user["name"]).get("result"))
    return {"job": job}

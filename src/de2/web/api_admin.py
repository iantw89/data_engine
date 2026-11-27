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

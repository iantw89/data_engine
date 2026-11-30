"""Done and publish routes (``de2.done``, ``de2.publish``). Under ``/api/r/{dataset}/``.

* ``GET done`` -> ``{summary, lanes: {identity: {status, estimate, open: {undecided, who, inside, gaps}, whole}}}``;
  ``GET done?identity=N`` -> ``{identity: <of_identity>}`` (a labeler gets no candidate probabilities), answered at
  once (``of_identity(wait=False)``): ``pending: true`` while the questions' engine still ranks what its candidates
  depend on (its warm-up, the refill after an edit) - the page asks again. Labelers need
  ``("GET", _R + r"/done")`` in ``auth.LABELER_API``; until then it is the admin's.
* admin: ``GET publish`` -> ``{blocked_by: [{code, values}], notes, drafts: [...], job: {running, stage, done,
  total, seconds, tag, check_ok}}``; ``POST publish/draft`` -> starts the build + validation in its own process (202;
  409 ``publish.busy`` while one runs); ``POST publish/cancel`` stops it;
  ``POST publish/store`` -> always 409 ``publish.drafts_only`` (the confirmation flow is not designed yet).
Nothing returned carries a file path: a draft is named by its tag (it lives under the workspace's ``drafts/<tag>``).
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse

from .. import done as done_mod
from .. import publish as publish_mod
from .errors import AppError

log = logging.getLogger("de2.web.publish")

router = APIRouter(prefix="/api/r/{dataset}")


def _admin(request: Request) -> bool:
    user = request.state.user
    return bool(user) and user["role"] == "admin"


def _require_admin(request: Request) -> None:
    if not _admin(request):
        raise AppError(403, "auth.admin_only")


def _state(request: Request, dataset: str):
    from . import api_state
    return api_state._state(request, dataset)


def _safe(entry: dict, admin: bool) -> dict:
    if admin:
        return entry
    out = dict(entry, checks=dict(entry["checks"]))
    complete = dict(out["checks"]["complete"])
    complete["likeliest"] = [{k: v for k, v in c.items() if k not in ("p",)} for c in complete["likeliest"]]
    out["checks"]["complete"] = complete
    return out


@router.get("/done")
def done(request: Request, dataset: str, identity: int | None = Query(None, ge=0)) -> dict:
    st = _state(request, dataset)
    if identity is not None:
        try:
            entry = done_mod.of_identity(st, identity, wait=False)  # at once; ``pending`` while candidates are ranked
        except KeyError:
            raise AppError(404, "person.unknown", id=int(identity)) from None
        return {"identity": _safe(entry, _admin(request))}
    return done_mod.lanes(st)


@router.get("/publish")
def publish_status(request: Request, dataset: str) -> dict:
    _require_admin(request)
    st = _state(request, dataset)
    drafts = publish_mod.drafts(st)
    for d in drafts:
        d["where"] = f"{publish_mod.DRAFTS_DIR}/{d['tag']}"
    job = publish_mod.job_status(st.ws)
    notes = []
    last = drafts[0] if drafts else None
    if last and last.get("not_published", {}).get("single_camera_identities"):
        notes.append({"code": "publish.not_published.single_camera",
                      "values": {"count": last["not_published"]["single_camera_identities"]}})
    return {"blocked_by": publish_mod.can_publish(st), "notes": notes, "drafts": drafts, "job": job,
            "building": job["running"]}


@router.post("/publish/draft")
def publish_draft(request: Request, dataset: str):
    """Start building (and validating) a draft in its own process; poll ``GET publish`` for ``job``."""
    _require_admin(request)
    st = _state(request, dataset)
    try:
        job = publish_mod.start_job(st.ws, request.app.state.data_root)
    except publish_mod.Refused as exc:
        raise AppError(409, exc.code) from None
    return JSONResponse({"job": job}, status_code=202)


@router.post("/publish/cancel")
def publish_cancel(request: Request, dataset: str) -> dict:
    _require_admin(request)
    st = _state(request, dataset)
    return {"cancelled": publish_mod.cancel_job(st.ws), "job": publish_mod.job_status(st.ws)}


@router.post("/publish/store")
def publish_store(request: Request, dataset: str) -> dict:
    _require_admin(request)
    st = _state(request, dataset)
    try:
        publish_mod.publish(st)
    except publish_mod.Refused as exc:
        raise AppError(409, exc.code) from None
    raise AppError(409, "publish.drafts_only")  # pragma: no cover - publish always refuses

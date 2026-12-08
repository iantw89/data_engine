"""Done and publish routes (``de2.done``, ``de2.publish``, ``de2.interest``). Under ``/api/r/{dataset}/``.

* ``GET done`` -> ``{summary, lanes: {identity: {open: {undecided, who, inside, gaps}}}}`` (what is left: counts, never
  a verdict that a person is done);
  ``GET done?identity=N`` -> ``{identity: <of_identity>}`` (a labeler gets no candidate probabilities), answered at
  once (``of_identity(wait=False)``): ``pending: true`` while the questions' engine still ranks what its candidates
  depend on (its warm-up, the refill after an edit) - the page asks again. Labelers need
  ``("GET", _R + r"/done")`` in ``auth.LABELER_API``; until then it is the admin's.
* admin (docs/REDESIGN.md 17):
  ``GET publish`` -> ``{blocked_by, drafts, job, publishing, building}``;
  ``GET publish/identities?sort=&offset=`` -> the export's identity list (``interest.listing``, each row with its
  ``{open, pending}``: whether something is listed as left, answered at once: ``pending`` while candidates are ranked); ``GET publish/identities/tail?offset=``;
  ``POST publish/interest {seen: [det], of_interest: bool, note?}`` -> the human statement (``State.say_interest``);
  ``POST publish/draft`` -> starts the build + validation in its own process (202; 409 ``publish.busy`` while one runs);
  ``POST publish/cancel`` stops it;
  ``GET publish/preconditions?tag=&calibration=`` -> what the confirmation screen shows (``publish.preconditions``);
  ``GET publish/compare?tag=`` -> differences against the reference set and the previous de2 publication;
  ``POST publish/confirm {tag, typed, acknowledged: [identity], calibration: "recording"|null}`` -> 202, publishes in
  a background thread (``publish.start_publish``; refusals at once with their code); progress in ``GET publish``.
Nothing returned carries a file path: a draft is named by its tag (it lives under the workspace's ``drafts/<tag>``).
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Body, Query, Request
from fastapi.responses import JSONResponse

from .. import config, dm_adapter
from .. import done as done_mod
from .. import interest as interest_mod
from .. import publish as publish_mod
from ..state import EditError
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


def _refused(exc: publish_mod.Refused, status: int = 409):
    values = {k: v for k, v in (exc.values or {}).items() if isinstance(v, (int, float, str, list, type(None)))}
    return AppError(status, exc.code, **values)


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
    job = publish_mod.job_status(st.ws)
    return {"blocked_by": publish_mod.can_publish(st), "drafts": drafts, "job": job, "building": job["running"],
            "publishing": publish_mod.publish_status(st),
            "real_store_cleared": config.publish_real_store_cleared()}


def _status_of(st):
    def status(identity: int) -> dict | None:
        try:
            e = done_mod.of_identity(st, identity, wait=False)
        except KeyError:
            return None
        return {"open": bool(e["open"]), "pending": bool(e.get("pending"))}
    return status


@router.get("/publish/identities")
def publish_identities(request: Request, dataset: str, sort: str = Query("interest", max_length=20),
                       offset: int = Query(0, ge=0)) -> dict:
    _require_admin(request)
    if sort not in interest_mod.SORTS:
        raise AppError(422, "error.invalid", field="sort")
    st = _state(request, dataset)
    return interest_mod.listing(st, sort, offset, status_of=_status_of(st))


@router.get("/publish/identities/tail")
def publish_identities_tail(request: Request, dataset: str, offset: int = Query(0, ge=0)) -> dict:
    _require_admin(request)
    return interest_mod.tail(_state(request, dataset), offset)


@router.get("/publish/identities/thumbs")
def publish_thumbs(request: Request, dataset: str, identity: int = Query(..., ge=0)) -> dict:
    """The representative images of one identity (``looks.thumbs``; lazy: the page asks per visible row)."""
    from .. import looks
    _require_admin(request)
    st = _state(request, dataset)
    try:
        return {"identity": identity, "dets": [int(d) for d in looks.thumbs(st, identity, config.INTEREST_THUMBS)]}
    except KeyError:
        raise AppError(404, "person.unknown", id=int(identity)) from None


@router.post("/publish/interest")
def publish_interest(request: Request, dataset: str, body: dict = Body(...)) -> dict:
    """"Of interest" / "not of interest" for the identity the ``seen`` detections show (a human statement)."""
    _require_admin(request)
    st = _state(request, dataset)
    seen, value, note = body.get("seen"), body.get("of_interest"), body.get("note")
    if not isinstance(seen, list) or not seen or len(seen) > 64 or not isinstance(value, bool):
        raise AppError(422, "error.invalid", field="seen")
    try:
        out = st.say_interest([int(d) for d in seen], value, request.state.user["name"], note=note)
    except (EditError, ValueError, TypeError) as exc:
        code = exc.args[0] if isinstance(exc, EditError) and exc.args else "edit.stale"
        raise AppError(409, code if code in ("edit.stale", "edit.bad_interest") else "edit.stale") from None
    said = interest_mod.resolve(st)
    who = st.identity_of(st.tracklet_of_det(int(seen[0])))
    return {"evidence": out.evidence_id, "identity": who, "statement": said.get(who)}


@router.post("/publish/draft")
def publish_draft(request: Request, dataset: str):
    """Start building (and validating) a draft in its own process; poll ``GET publish`` for ``job``."""
    _require_admin(request)
    st = _state(request, dataset)
    try:
        job = publish_mod.start_job(st.ws, request.app.state.data_root)
    except publish_mod.Refused as exc:
        raise _refused(exc) from None
    return JSONResponse({"job": job}, status_code=202)


@router.post("/publish/cancel")
def publish_cancel(request: Request, dataset: str) -> dict:
    _require_admin(request)
    st = _state(request, dataset)
    return {"cancelled": publish_mod.cancel_job(st.ws), "job": publish_mod.job_status(st.ws)}


def _store(write: bool):
    try:
        return dm_adapter.open_store(real_ok=write, read_only=not write)
    except dm_adapter.StoreError as exc:
        raise AppError(409, exc.code) from None


@router.get("/publish/preconditions")
def publish_preconditions(request: Request, dataset: str, tag: str = Query(..., max_length=80),
                          calibration: str | None = Query(None, max_length=20)) -> dict:
    _require_admin(request)
    st = _state(request, dataset)
    try:
        store = dm_adapter.open_store(read_only=True)
    except dm_adapter.StoreError as exc:
        store = None
        store_error = exc.code
    try:
        if store is None:
            pre = publish_mod.preconditions(st, tag, _NoStore(store_error), calibration)
        else:
            pre = publish_mod.preconditions(st, tag, store, calibration)
    except publish_mod.Refused as exc:
        raise _refused(exc, 404) from None
    return pre


class _NoStore:
    """The store could not be opened: every store question answers with that refusal (shown as a blocker)."""
    real = False

    def __init__(self, code):
        self.code = code

    def __getattr__(self, name):
        def refuse(*a, **k):
            raise dm_adapter.StoreError(self.code)
        return refuse


@router.get("/publish/compare")
def publish_compare(request: Request, dataset: str, tag: str = Query(..., max_length=80)) -> dict:
    from .. import compare_ref
    _require_admin(request)
    st = _state(request, dataset)
    try:
        d = publish_mod.draft_dir(st, tag)
    except publish_mod.Refused as exc:
        raise _refused(exc, 404) from None
    return compare_ref.cached_report(st, d)


@router.post("/publish/confirm")
def publish_confirm(request: Request, dataset: str, body: dict = Body(...)):
    _require_admin(request)
    st = _state(request, dataset)
    tag, typed = body.get("tag"), body.get("typed")
    acks = body.get("acknowledged") or []
    choice = body.get("calibration")
    if not isinstance(tag, str) or not isinstance(typed, str) or not isinstance(acks, list) \
            or choice not in (None, "recording"):
        raise AppError(422, "error.invalid", field="body")
    store = _store(True)
    try:
        job = publish_mod.start_publish(st, tag, request.state.user["name"], typed, [int(i) for i in acks], choice,
                                        store)
    except publish_mod.Refused as exc:
        raise _refused(exc) from None
    return JSONResponse({"publishing": job}, status_code=202)

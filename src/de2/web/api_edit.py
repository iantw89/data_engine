"""The edit tools' API (docs/REDESIGN.md section 12): one edit path (``de2.edits``) and prompts (``de2.questions``).

Everything under ``/api/r/{dataset}/``; request and response shapes are documented in ``de2/edits.py`` (edits) and
below (prompts). Errors are ``{code, values}``: 409 ``edit.stale`` (the page is stale: reload), 409
``edit.needs_accept`` / ``edit.needs_choice`` (``values.preview``: the fresh preview, rendered), 409
``edit.undo_blocked``, 403 ``edit.not_yours``, 422 for every other ``edit.*`` code.

Edits
* ``GET edit/catalogue`` -> ``edits.catalogue()``: the action set of every level (every page renders this one).
* ``POST edit/preview`` request -> preview (nothing changes).
* ``POST edit/commit`` request -> result (one answer) at once; the follow-up of detached groups comes after
  (``follow_up_pending``): ``GET edit/follow-up?answer=`` -> ``{answer, pending, groups, seconds}``, or in a later
  commit's ``follow_ups_ready``.
* ``POST edit/undo {answer}`` -> ``{answer (the undo's id), undid, result, restored, rejoined, machine_undone,
  version}``.
* ``GET edit/overrides?author=&other_only=`` (admin) -> the supersessions, newest first (``State.overrides``).

Reads the tools fold away or open on demand
* ``GET edit/person/{identity}?per=`` -> ``edits.person_tracks``: tracks -> cameras -> tracklets, each with ``per``
  evenly spread usable detections ({det, camera, t}).
* ``GET edit/about?tracklets=1,2|identity=|det=`` -> ``{statements: [{evidence, answer, kind, author, ts, status,
  imported, mine, said, seen}]}``: earlier statements by people about this object.
* ``GET edit/reasons?tracklet=`` -> ``edits.machine_reasons``: why the machine put it there, in words.
* ``GET edit/someone-else?det=`` -> ``{det, tracklet, identity, camera, t0, t1, n, split_first, at, reasons}``.
* ``GET edit/split-suggest?tracklets=`` -> ``{items: [{tracklet, camera, t0, t1, n, identity, thumbs, at, at_t,
  reasons, suggested}]}`` (the likeliest to change person first).

Prompts (12.4)
* ``GET prompt/next`` -> ``{ready, status, prompt, upcoming, progress}``; ``prompt`` = ``{id, kind (compare | change |
  person), tool (identity | tracklet), sentence {code, values}, targets, focus, cause}`` with every detection id as
  ``{det, camera, t}``: compare: ``targets = {identity, seen: [det], candidates: [{n, kind (identity | tracklet),
  identity, tracklet, seen: [det]}]}``, focus null; change: ``targets = {tracklets: [id], identity, seen: [det] (the
  strip)}``, ``focus = {tracklet, at: det, index, reasons}``; person: ``targets = {tracklets: [id], identity, seen}``.
  An admin also gets ``details`` (leverage, scores). While the recording warms up ``ready`` is false.
* ``POST prompt/skip {prompt}`` and ``POST prompt/unsure {prompt, candidates?: [n]}`` -> ``{asked: [ids], next...}``
  (the same as ``GET prompt/next``). Answering a prompt is an ordinary ``edit/commit`` with ``prompt`` = its id.

Every handler is a plain ``def`` (FastAPI's thread pool) and never waits for the warm-up.
"""
from __future__ import annotations

import json
import logging

from fastapi import APIRouter, Body, Query, Request

from .. import edits, questions
from ..questions import BadAnswer, Engine
from ..questions import Stale as QuestionStale
from ..state import EditError, NeedsAccept, NeedsChoice, Stale
from . import api_state
from .errors import CODES, AppError

log = logging.getLogger("de2.web.edit")

router = APIRouter(prefix="/api/r/{dataset}")


def _admin(request: Request) -> bool:
    user = request.state.user
    return bool(user) and user["role"] == "admin"


def _user(request: Request) -> str:
    return request.state.user["name"]


def _lang(request: Request) -> str:
    """The reader's language (names in sentences: "Person 12" / "Persona 12")."""
    return (request.state.user or {}).get("language") or "en"


def _clean(values: dict) -> dict:
    return json.loads(json.dumps(values, default=lambda x: x.item() if hasattr(x, "item") else
                                 (sorted(x) if isinstance(x, (set, frozenset)) else str(x))))


def _guard(st, fn, reqs_for_plan=None, user=None, admin=False):
    try:
        return fn()
    except Stale as e:
        raise AppError(409, "edit.stale", **_clean(e.values)) from None
    except NeedsChoice as e:  # NeedsAccept too
        code = "edit.needs_accept" if isinstance(e, NeedsAccept) else "edit.needs_choice"
        rendered = None
        if reqs_for_plan is not None:
            try:
                rendered = edits.present(st, e.plan, reqs_for_plan, user, admin)
            except Exception:
                log.exception("presenting a refused plan failed")
        raise AppError(409, code, preview=_clean(rendered) if rendered else None) from None
    except EditError as e:
        code = e.code if e.code in CODES else "edit.invalid"
        status = {"edit.undo_blocked": 409, "edit.already_undone": 409, "edit.already_redone": 409,
                  "edit.not_yours": 403, "edit.unknown_answer": 404}.get(code, 422)
        raise AppError(status, code, **_clean(e.values)) from None
    except (QuestionStale,):
        raise AppError(409, "edit.stale") from None
    except BadAnswer as e:
        raise AppError(422, "edit.bad_request", field=e.field) from None
    except KeyError:
        raise AppError(404, "error.not_found") from None


def _reqs(body):
    try:
        return edits.parse(body)[0]
    except EditError:
        return None


# --------------------------------------------------------------------------- edits
@router.get("/edit/catalogue")
def edit_catalogue(request: Request, dataset: str) -> dict:
    api_state._state(request, dataset)
    return edits.catalogue()


@router.post("/edit/preview")
def edit_preview(request: Request, dataset: str, body: dict = Body(...)) -> dict:
    st = api_state._state(request, dataset)
    return _guard(st, lambda: edits.preview(st, body, _user(request), _admin(request), _lang(request)))


@router.post("/edit/commit")
def edit_commit(request: Request, dataset: str, body: dict = Body(...)) -> dict:
    st = api_state._state(request, dataset)
    return _guard(st, lambda: edits.commit(st, body, _user(request), _admin(request), _lang(request)), _reqs(body),
                  _user(request), _admin(request))


@router.post("/edit/undo")
def edit_undo(request: Request, dataset: str, body: dict = Body(...)) -> dict:
    st = api_state._state(request, dataset)
    return _guard(st, lambda: edits.undo(st, body.get("answer"), _user(request), _admin(request), _lang(request)))


@router.get("/edit/follow-up")
def edit_follow_up(request: Request, dataset: str, answer: int = Query(..., ge=1)) -> dict:
    """The follow-up of an answer (computed after its commit): {answer, pending, groups, seconds}."""
    st = api_state._state(request, dataset)
    return _guard(st, lambda: edits.follow_up_of(st, answer, _admin(request)))


@router.get("/edit/overrides")
def edit_overrides(request: Request, dataset: str, author: str | None = Query(None, max_length=80),
                   other_only: bool = Query(False), limit: int = Query(200, ge=1, le=500)) -> dict:
    if not _admin(request):
        raise AppError(403, "auth.admin_only")
    st = api_state._state(request, dataset)
    return {"overrides": st.overrides(author=author, other_only=other_only, limit=limit)}


def _id_list(text: str, field: str) -> list[int]:
    try:
        out = [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise AppError(422, "error.invalid", field=field) from None
    if not out:
        raise AppError(422, "error.invalid", field=field)
    return out[:200]


@router.get("/edit/person/{identity}")
def edit_person(request: Request, dataset: str, identity: int, per: int = Query(8, ge=1, le=24)) -> dict:
    st = api_state._state(request, dataset)
    try:
        return edits.person_tracks(st, identity, per)
    except KeyError:
        raise AppError(404, "person.unknown") from None


@router.get("/edit/about")
def edit_about(request: Request, dataset: str, tracklets: str | None = Query(None, max_length=2000),
               identity: int | None = Query(None, ge=0), det: int | None = Query(None, ge=0),
               limit: int = Query(30, ge=1, le=200)) -> dict:
    st = api_state._state(request, dataset)
    if tracklets:
        tls = _id_list(tracklets, "tracklets")
    elif identity is not None:
        try:
            tls = st.tracklets_of(identity)
            st.identity_summary(identity)
        except KeyError:
            raise AppError(404, "person.unknown") from None
    elif det is not None:
        if det >= st.n_det or int(st.tracklet_of[det]) < 0:
            raise AppError(404, "error.not_found")
        tls = [int(st.tracklet_of[det])]
    else:
        raise AppError(422, "error.invalid", field="tracklets")
    return {"statements": edits.statements_about(st, tls, user=_user(request), limit=limit)}


@router.get("/edit/reasons")
def edit_reasons(request: Request, dataset: str, tracklet: int = Query(..., ge=0)) -> dict:
    st = api_state._state(request, dataset)
    try:
        return edits.machine_reasons(st, tracklet, _admin(request))
    except KeyError:
        raise AppError(404, "tracklet.unknown") from None


@router.get("/edit/someone-else")
def edit_someone_else(request: Request, dataset: str, det: int = Query(..., ge=0)) -> dict:
    st = api_state._state(request, dataset)
    return _guard(st, lambda: edits.someone_else(st, det))


@router.get("/edit/split-suggest")
def edit_split_suggest(request: Request, dataset: str, tracklets: str = Query(..., min_length=1,
                                                                              max_length=2000)) -> dict:
    st = api_state._state(request, dataset)
    return {"items": edits.split_suggest(st, _id_list(tracklets, "tracklets"), _admin(request))}


# --------------------------------------------------------------------------- prompts
def _dets(st, dets) -> list[dict]:
    return edits.dets_info(st, dets)


def present_prompt(st, p: dict | None, admin: bool, lang: str = "en", user: str | None = None) -> dict | None:
    """A prompt as a page shows it: every detection id with its camera and instant; ``details`` for an admin."""
    if p is None:
        return None
    t = dict(p["targets"])
    t["seen"] = _dets(st, t.get("seen") or [])
    if "candidates" in t:
        t["candidates"] = [dict(c, seen=_dets(st, c["seen"])) for c in t["candidates"]]
    focus = p.get("focus")
    if focus and focus.get("at") is not None:
        focus = dict(focus, at=_dets(st, [focus["at"]])[0] if _dets(st, [focus["at"]]) else None)
    sentence = dict(p["sentence"], values=dict(p["sentence"]["values"]))
    if sentence["values"].get("identity") is not None:
        sentence["values"]["identity_name"] = edits.person_name(st, sentence["values"]["identity"], lang)
    out = {"id": p["id"], "kind": p["kind"], "tool": p["tool"], "sentence": sentence, "targets": t,
           "focus": focus, "cause": p.get("cause"), "said": questions.prompt_said(st, p["id"], user)}
    if admin:
        out["details"] = p.get("details")
    return out


def _next(request: Request, st) -> dict:
    eng = Engine.of(st).start()
    if not eng.ready:
        return {"ready": False, "status": dict(eng.status), "prompt": None, "upcoming": None, "progress": None}
    admin = _admin(request)
    opts = questions.prompt_options(st, _user(request))
    lang = _lang(request)
    return {"ready": True, "status": dict(eng.status),
            "prompt": present_prompt(st, opts[0] if opts else None, admin, lang, _user(request)),
            "upcoming": present_prompt(st, opts[1] if len(opts) > 1 else None, admin, lang, _user(request)),
            "progress": eng.progress()}


@router.get("/prompt/next")
def prompt_next(request: Request, dataset: str) -> dict:
    st = api_state._state(request, dataset)
    return _next(request, st)


def _prompt_id(body: dict) -> str:
    pid = body.get("prompt") if isinstance(body, dict) else None
    if not isinstance(pid, str) or not 3 <= len(pid) <= 4000:
        raise AppError(422, "error.invalid", field="prompt")
    return pid


@router.post("/prompt/skip")
def prompt_skip(request: Request, dataset: str, body: dict = Body(...)) -> dict:
    st = api_state._state(request, dataset)
    pid = _prompt_id(body)
    ids = _guard(st, lambda: questions.prompt_skip(st, pid, _user(request)))
    return {"asked": ids, **_next(request, st)}


@router.post("/prompt/unsure")
def prompt_unsure(request: Request, dataset: str, body: dict = Body(...)) -> dict:
    st = api_state._state(request, dataset)
    pid = _prompt_id(body)
    cands = body.get("candidates")
    if cands is not None and (not isinstance(cands, list) or not all(isinstance(x, int) and not isinstance(x, bool)
                                                                     for x in cands)):
        raise AppError(422, "error.invalid", field="candidates")
    ids = _guard(st, lambda: questions.prompt_unsure(st, pid, _user(request), cands))
    return {"asked": ids, **_next(request, st)}

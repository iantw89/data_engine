"""Work: the question runner's API (docs/REDESIGN.md section 8 and 9). Everything under ``/api/r/{dataset}/work/``.

* ``GET next`` -> ``{ready, status, question, upcoming, progress}``. While the recording is being warmed up (geometry,
  proposers; ``questions.Engine.start``) ``ready`` is false and ``question`` null: the page says "getting ready" and
  asks again. ``upcoming`` is the question that would come next if this one were set aside (its images are preloaded).
* ``POST answer {question, answer}`` -> ``{answer, summary, notes, auto, statuses, next, upcoming, progress}``;
  409 ``work.stale`` when the question no longer fits the state, 422 ``work.bad_answer`` (``field``).
* ``POST skip {question}`` -> ``{next, upcoming, progress}``.
* ``POST split {question, starts}`` -> like answer: a crop flagged "someone else" cuts its tracklet at once.
* ``POST undo {answer}`` -> ``{summary, next, upcoming, progress}``; 404 ``work.unknown_answer``.
* ``GET progress`` -> ``questions.progress``.
* ``POST move-out {question, tracklet}`` -> like answer: "this tracklet is not this person" (detach it from its person;
  held by people's answers only: nothing changes and ``held`` lists those answers).
* ``GET suspects?tracklets=&mode=switch|wrong&question=`` -> the tracklets as a compact list (camera, times, three
  thumbnails), the likeliest first with the reasons in words (``de2.suspects``).
* ``GET strip?tracklet=&lo=&hi=&n=`` -> ``n`` detections spread over positions lo..hi of a tracklet (the splitter's
  coarse strip and each zoom step); ``consecutive`` when every detection of the interval is in it.
* ``GET step?det=&by=`` -> the detection ``by`` places later (negative: earlier) in the same tracklet ``{det, t}``.
* admin: ``GET set-aside`` -> questions answered "not sure" or skipped; ``POST set-aside/reopen {id}``.

A labeler gets no scores, no proposer reasons and no statement internals: ``details`` (leverage, ids, reasons) and
``outcomes`` are only in an admin's replies. Every route is a plain ``def``: FastAPI runs it in its thread pool, so a
slow first computation never holds the event loop.
"""
from __future__ import annotations

import logging

import numpy as np
from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field

from .. import questions
from ..questions import BadAnswer, Engine, Stale, UnknownAnswer
from ..state import OUT
from . import api_state
from .errors import AppError

log = logging.getLogger("de2.web.work")

router = APIRouter(prefix="/api/r/{dataset}/work")


def _admin(request: Request) -> bool:
    user = request.state.user
    return bool(user) and user["role"] == "admin"


def _engine(request: Request, dataset: str):
    st = api_state._state(request, dataset)
    return st, Engine.of(st).start()


def _person(st, identity) -> dict | None:
    if identity is None:
        return None
    try:
        r = st.identity_summary(int(identity))
    except KeyError:
        return None
    return {"id": r["id"], "cls": r["cls"], "label": r["label"], "n": r["n"], "n_clear": r["n_clear"],
            "t0": r["t0"], "t1": r["t1"]}


def _dets(st, dets) -> list[dict]:
    return [{"det": int(d), "t": int(st.det["t"][d]), "camera": st.cameras[int(st.det["cam"][d])]} for d in dets]


def present(st, q: dict | None, admin: bool) -> dict | None:
    """What the page shows of a question (and, for an admin, why it is asked now)."""
    if q is None:
        return None
    out = {"id": q["id"], "shape": q["shape"]}
    details = {"leverage": q.get("leverage"), "settles": q.get("settles"), "seconds": q.get("seconds")}
    if q["shape"] == "same":
        ref = q["reference"]
        out["reference"] = {"person": _person(st, ref["identity"]), "crops": _dets(st, ref["crops"])}
        out["candidates"] = []
        details["candidates"] = []
        for c in q["candidates"]:
            item = {"n": c["n"], "kind": c["kind"], "person": _person(st, c["identity"]), "crops": _dets(st, c["crops"])}
            if c["kind"] == "tracklet":
                item["camera"] = st.tracklet_summary(c["tracklet"])["camera"]
            out["candidates"].append(item)
            details["candidates"].append({"n": c["n"], "identity": c["identity"], "tracklet": c.get("tracklet"),
                                          "p": round(c["p"], 3), "n_clear": c["n_clear"], "why": c.get("why")})
        details["reference"] = ref["identity"]
    elif q["shape"] == "conflict":
        row = st.evidence(q["evidence"])
        out["statement"] = api_state.entry(st, row)
        out["kind"] = q["conflict"]["kind"]
        out["earlier"] = [api_state.entry(st, e) for e in (st.evidence(x) for x in q["conflict"]["evidence"]) if e]
        out["a"], out["b"] = _dets(st, q["a"]), _dets(st, q["b"])
        out["choices"] = q["choices"]
        out["tracklets"] = []
        for item in q.get("tracklets", []):
            try:
                ts = st.tracklet_summary(item["tracklet"])
            except KeyError:
                continue
            out["tracklets"].append({"tracklet": ts["id"], "det": item["det"], "camera": ts["camera"], "t0": ts["t0"],
                                     "t1": ts["t1"], "n": ts["n"], "person": _person(st, ts["identity"])})
        out["people"] = [p for p in (_person(st, i) for i in sorted({_ident(st, d) for d in q["a"] + q["b"]} - {None}))
                         if p]
        details.update(evidence=q["evidence"], conflict=q["conflict"])
    elif q["shape"] == "cut":
        out["strip"] = _dets(st, q["strip"])
        out["hint"] = q["hint"]
        out["camera"] = q["camera"]
        out["count"] = q["n"]
        out["person"] = _person(st, q["identity"])
        details.update(tracklet=q["tracklet"], source=q.get("source"))
    else:
        out["crops"] = _dets(st, q["crops"])
        out["camera"] = q["camera"]
        out["count"] = q["n"]
        details.update(tracklet=q["tracklet"], identity=q["identity"])
    if admin:
        out["details"] = details
    return out


def _ident(st, d):
    tl = int(st.tracklet_of[d])
    return None if tl < 0 else st.identity_of(tl)


def _asked_for(st, eng, wanted: str | None):
    """The question a link asked for (``conflict:<evidence>`` or ``tracklet:<id>`` = where does it change), or None
    when it no longer fits the state."""
    if not wanted:
        return None
    try:
        if wanted.startswith("tracklet:"):
            return eng._cut(int(wanted.split(":", 1)[1]), None)
        return eng.resolve(wanted) if wanted.startswith("conflict:") else None
    except (Stale, BadAnswer, KeyError, ValueError):
        return None


def _next(st, eng, user: str, admin: bool, wanted: str | None = None) -> dict:
    if not eng.ready:
        return {"ready": False, "status": dict(eng.status), "question": None, "upcoming": None, "progress": None}
    opts = eng.options(user)
    first = _asked_for(st, eng, wanted)
    if first is not None:
        opts = [first] + [q for q in opts if q["id"] != first["id"]]
    return {"ready": True, "status": dict(eng.status), "question": present(st, opts[0] if opts else None, admin),
            "upcoming": present(st, opts[1] if len(opts) > 1 else None, admin), "progress": eng.progress()}


def _user(request: Request) -> str:
    return request.state.user["name"]


# --------------------------------------------------------------------------- routes
@router.get("/next")
def work_next(request: Request, dataset: str, question: str | None = Query(None, max_length=200)) -> dict:
    """``question``: a link from the Person page (``conflict:<evidence>`` or ``tracklet:<id>``) asked first."""
    st, eng = _engine(request, dataset)
    return _next(st, eng, _user(request), _admin(request), question)


class AnswerBody(BaseModel):
    question: str = Field(..., min_length=3, max_length=4000)
    answer: dict


class QuestionBody(BaseModel):
    question: str = Field(..., min_length=3, max_length=4000)


class SplitBody(BaseModel):
    question: str | None = Field(None, max_length=4000)
    starts: list[int] = Field(..., min_length=1, max_length=50)


class MoveBody(BaseModel):
    question: str | None = Field(None, max_length=4000)
    tracklet: int = Field(..., ge=0)


class UndoBody(BaseModel):
    answer: str = Field(..., min_length=1, max_length=64)


class ReopenBody(BaseModel):
    id: int = Field(..., ge=1)


def _guard(fn, *args):
    try:
        return fn(*args)
    except Stale:
        raise AppError(409, "work.stale") from None
    except BadAnswer as error:
        raise AppError(422, "work.bad_answer", field=error.field) from None
    except UnknownAnswer:
        raise AppError(404, "work.unknown_answer") from None
    except KeyError:
        raise AppError(404, "error.not_found") from None
    except PermissionError:
        raise AppError(403, "auth.admin_only") from None
    except (ValueError, TypeError, IndexError):
        raise AppError(422, "error.invalid", field="answer") from None


@router.post("/answer")
def work_answer(request: Request, dataset: str, body: AnswerBody) -> dict:
    st, eng = _engine(request, dataset)
    if not eng.ready:
        raise AppError(503, "work.not_ready")
    admin = _admin(request)
    out = _guard(eng.answer, body.question, body.answer, _user(request))
    reply = {"answer": out["answer"], "summary": out["summary"], "notes": out["notes"],
             "auto": len(out["auto"]), "statuses": [o["status"] for o in out["outcomes"]],
             "held": _held(st, out.get("held"))}
    if admin:
        reply["outcomes"] = out["outcomes"]
        reply["attached"] = out["auto"]
    reply.update(_next(st, eng, _user(request), admin))
    return reply


@router.post("/split")
def work_split(request: Request, dataset: str, body: SplitBody) -> dict:
    """A crop flagged "someone else": cut its tracklet where a different person starts, at once (undoable)."""
    st, eng = _engine(request, dataset)
    admin = _admin(request)
    out = _guard(eng.split, body.question, body.starts, _user(request))
    reply = {"answer": out["answer"], "summary": out["summary"], "notes": out["notes"], "auto": len(out["auto"]),
             "statuses": [o["status"] for o in out["outcomes"]]}
    if admin:
        reply["outcomes"] = out["outcomes"]
    reply.update(_next(st, eng, _user(request), admin))
    return reply


def _held(st, ids) -> list:
    return [api_state.entry(st, row) for row in (st.evidence(int(e)) for e in ids or ()) if row]


@router.post("/move-out")
def work_move_out(request: Request, dataset: str, body: MoveBody) -> dict:
    """"This tracklet is not this person" (a conflict's choice, a same question's tile, the Person page)."""
    st, eng = _engine(request, dataset)
    admin = _admin(request)
    out = _guard(eng.move_out, body.question, body.tracklet, _user(request))
    reply = {"answer": out["answer"], "summary": out["summary"], "notes": out["notes"], "auto": len(out["auto"]),
             "statuses": [o["status"] for o in out["outcomes"]], "held": _held(st, out["held"])}
    if admin:
        reply["outcomes"] = out["outcomes"]
    reply.update(_next(st, eng, _user(request), admin))
    return reply


def _ends(st, tracklet: int) -> list[int]:
    """Three thumbnails: near the start, the middle and the end (clear views where there are any)."""
    d = np.asarray(st.dets_of(tracklet), np.int64)
    if not len(d):
        return []
    good = st.det["clear"][d] & ((st.flags[d] & OUT) == 0)
    out = []
    for share in (0.0, 0.5, 1.0):
        i = int(round(share * (len(d) - 1)))
        pool = np.flatnonzero(good) if good.any() else np.arange(len(d))
        j = int(pool[np.argmin(np.abs(pool - i))])
        if int(d[j]) not in out:
            out.append(int(d[j]))
    return out


@router.get("/suspects")
def work_suspects(request: Request, dataset: str, tracklets: str = Query(..., min_length=1, max_length=2000),
                  mode: str = Query("switch", pattern="^(switch|wrong)$"),
                  question: str | None = Query(None, max_length=4000)) -> dict:
    from .. import suspects
    st, eng = _engine(request, dataset)
    try:
        ids = [int(x) for x in tracklets.split(",")][:20]
    except ValueError:
        raise AppError(422, "error.invalid", field="tracklets") from None
    sides = ()
    if question:
        try:
            q = eng.resolve(question)
            if q["shape"] == "conflict":
                sides = (q["a"], q["b"])
        except (Stale, BadAnswer):
            pass
    ranked = (suspects.switch_rank if mode == "switch" else suspects.wrong_rank)(st, ids, sides)
    admin = _admin(request)
    items = []
    for k, r in enumerate(ranked):
        try:
            ts = st.tracklet_summary(r["tracklet"])
        except KeyError:
            continue
        item = {"tracklet": ts["id"], "camera": ts["camera"], "t0": ts["t0"], "t1": ts["t1"], "n": ts["n"],
                "person": _person(st, ts["identity"]), "thumbs": _ends(st, ts["id"]), "at": r["at"],
                "reasons": r["reasons"], "suggested": k == 0 and bool(r["reasons"])}
        if admin:
            item["score"] = r["score"]
        items.append(item)
    return {"items": items}


@router.get("/strip")
def work_strip(request: Request, dataset: str, tracklet: int = Query(..., ge=0), lo: int = Query(0, ge=0),
               hi: int | None = Query(None, ge=0), n: int = Query(24, ge=2, le=60)) -> dict:
    st = api_state._state(request, dataset)
    try:
        d = np.asarray(st.dets_of(tracklet), np.int64)
        ts = st.tracklet_summary(tracklet)
    except KeyError:
        raise AppError(404, "tracklet.unknown") from None
    total = len(d)
    if not total:
        raise AppError(404, "tracklet.unknown")
    hi = total - 1 if hi is None else min(hi, total - 1)
    lo = min(lo, hi)
    idx = np.unique(np.linspace(lo, hi, min(n, hi - lo + 1)).round().astype(int))
    return {"tracklet": {"id": ts["id"], "camera": ts["camera"], "t0": ts["t0"], "t1": ts["t1"], "n": total,
                         "identity": ts["identity"]},
            "lo": int(lo), "hi": int(hi), "total": total, "consecutive": len(idx) == hi - lo + 1,
            "dets": [{"det": int(d[i]), "i": int(i), "t": int(st.det["t"][d[i]])} for i in idx]}


@router.post("/skip")
def work_skip(request: Request, dataset: str, body: QuestionBody) -> dict:
    st, eng = _engine(request, dataset)
    _guard(eng.skip, body.question, _user(request))
    return _next(st, eng, _user(request), _admin(request))


@router.post("/undo")
def work_undo(request: Request, dataset: str, body: UndoBody) -> dict:
    st, eng = _engine(request, dataset)
    out = _guard(eng.undo, body.answer, _user(request))
    reply = {"summary": out["summary"]}
    reply.update(_next(st, eng, _user(request), _admin(request)))
    return reply


@router.get("/progress")
def work_progress(request: Request, dataset: str) -> dict:
    _st, eng = _engine(request, dataset)
    return {"progress": eng.progress(), "status": dict(eng.status)}


@router.get("/step")
def work_step(request: Request, dataset: str, det: int = Query(..., ge=0), by: int = Query(..., ge=-200, le=200)) -> dict:
    st = api_state._state(request, dataset)
    if det >= st.n_det or int(st.tracklet_of[det]) < 0:
        raise AppError(404, "error.not_found")
    d = np.asarray(st.dets_of(int(st.tracklet_of[det])))
    i = int(np.flatnonzero(d == det)[0])
    j = min(len(d) - 1, max(0, i + by))
    return {"det": int(d[j]), "t": int(st.det["t"][d[j]]), "first": j == 0, "last": j == len(d) - 1,
            "tracklet": int(st.tracklet_of[det]), "i": int(j), "n": int(len(d))}


@router.get("/set-aside")
def work_set_aside(request: Request, dataset: str) -> dict:
    if not _admin(request):
        raise AppError(403, "auth.admin_only")
    _st, eng = _engine(request, dataset)
    return {"items": eng.set_aside()}


@router.post("/set-aside/reopen")
def work_reopen(request: Request, dataset: str, body: ReopenBody) -> dict:
    if not _admin(request):
        raise AppError(403, "auth.admin_only")
    _st, eng = _engine(request, dataset)
    row = _guard(eng.reopen, body.id)
    return {"reopened": row["id"]}


def warm_all(data_root, state_of) -> None:
    """Start-up: open every recording's state and warm its questions in the background."""
    from .. import workspace as workspaces
    from ..workspace import Workspace
    for dataset in workspaces.datasets(data_root):
        try:
            Engine.of(state_of(Workspace.of(dataset, data_root))).start()
        except Exception:  # a recording that cannot be opened is reported by its own routes
            log.exception("warm-up of %s not started", dataset)


__all__ = ["router", "present", "warm_all", "questions"]

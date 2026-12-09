"""People and Log: reading the state (docs/REDESIGN.md section 9; every change goes through api_edit.py).

All routes are under ``/api/r/{dataset}/`` behind the sign-in; a labeler reaches them on the recording assigned to them
(``auth.LABELER_API``). Nothing returned carries a file path. Errors are ``{code, values}`` (``errors.py``).

* ``GET people?min_clear=&sort=size|time|id&offset=&limit=&q=`` -> the identities as lanes (largest first by default),
  identities below ``min_clear`` (default ``config.PEOPLE_MIN_CLEAR``) hidden and counted, plus the recording's totals
  and ``progress``; each lane's thumbnails are the detections nearest the person's mean appearance (``looks.thumbs``).
* ``GET log?limit=&offset=&author=&kind=`` -> the evidence log, newest first; a row an answer made carries
  ``undo_answer`` (undone with ``POST edit/undo``).
* ``GET epoch`` -> ``{version}``: the State's version, a token that changes whenever committed memory changes (the
  epoch, docs/REDESIGN.md 5a) or the State is opened again. Pages ask it every few seconds to notice changes made
  elsewhere (another person, another tab, a machine job) and re-read what they show (``kit.js``, the change bus).

A summary is an i18n key plus values describing what a row said or changed (``describe``).
"""
from __future__ import annotations

import logging
import sqlite3

import numpy as np
from fastapi import APIRouter, Query, Request

from .. import config
from .. import workspace as workspaces
from ..state import EDIT_KINDS, OUT, REASONS, is_human
from ..workspace import Workspace
from .errors import AppError

log = logging.getLogger("de2.web.state")

router = APIRouter(prefix="/api/r/{dataset}")

LANE_REPS = 4            # thumbnails per lane
NAMED_DETS = 8           # crops shown per log entry


# --------------------------------------------------------------------------- access
def _state(request: Request, dataset: str):
    app = request.app
    data_root = app.state.data_root
    app.state.auth.check(request, dataset, workspaces.datasets(data_root))
    from .app import state_of
    try:
        return state_of(Workspace.of(dataset, data_root))
    except (OSError, sqlite3.Error, KeyError, ValueError, RuntimeError):
        raise AppError(404, "error.not_found") from None


def _sql(st, query: str, args=()) -> list:
    """Read-only query of the state's database (State has no API for filtered log reads or counts)."""
    with st.lock:
        return st._conn.execute(query, args).fetchall()


# --------------------------------------------------------------------------- figures
def progress(st) -> dict:
    """The honest header figure: the share of clear detections (in a tracklet, not flagged out) that are in identities
    with at least ``config.PEOPLE_MIN_CLEAR`` clear detections, and how many such identities."""
    n_min = config.PEOPLE_MIN_CLEAR
    nc = np.array([i["n_clear"] for i in st.identities(0)], np.int64)
    big = nc >= n_min
    det = st.det
    clear_total = int((det["clear"] & (st.tracklet_of >= 0) & ((st.flags & OUT) == 0)).sum())
    clear_in = int(nc[big].sum())
    return {"min_clear": n_min, "people": int(big.sum()), "clear_in_people": clear_in, "clear_total": clear_total,
            "share": round(clear_in / clear_total, 4) if clear_total else 0.0}


def _timeline(st) -> dict:
    t = st.det["t"]
    instants = int(t.max()) + 1 if len(t) and t.max() >= 0 else 0
    return {"instants": instants, "hz": config.SYNC_HZ, "seconds": round(instants / config.SYNC_HZ, 1)}


def _cameras(st, identity: int) -> list[str]:
    return sorted({st.tracklet_summary(t)["camera"] for t in st.tracklets_of(identity)})


# --------------------------------------------------------------------------- summaries
# machine rules said in plain words (never the raw rule name to a person); other rules keep summary.machine_links
RULE_SUMMARIES = {"import:assoc": "summary.machine.assoc", "import:link": "summary.machine.link",
                  "attach": "summary.machine.attach"}


def _machine(rule: str, count: int) -> dict:
    code = RULE_SUMMARIES.get(rule)
    if code:
        return {"code": code, "values": {"count": count}}
    return {"code": "summary.machine_links", "values": {"count": count, "rule": rule}}


def describe(kind: str, status: str, payload: dict | None, result: dict | None) -> dict:
    """What a statement changed, in words: {code, values} (an i18n key of static/i18n.json)."""
    payload, result = payload or {}, result or {}
    if kind in EDIT_KINDS:  # a statement made through State.commit (or its undo): what it said
        from .. import edits
        return edits.describe_statement({"kind": kind, "payload": payload})
    merged, split = result.get("merged") or [], result.get("split") or []
    count = int(result.get("dets") or 0)
    if payload.get("bulk"):
        return _machine(str(payload.get("rule")), int(result.get("edges") or 0))
    if kind == "same":
        if "rule" in payload:
            return _machine(str(payload["rule"]), len(payload.get("edges") or ()))
        if not merged:
            return {"code": "summary.same_noop", "values": {}}
        kept = merged[0][0]
        if len(merged) == 1:
            return {"code": "summary.joined", "values": {"kept": kept, "other": merged[0][1], "count": count}}
        return {"code": "summary.joined_many", "values": {"kept": kept, "people": len(merged) + 1, "count": count}}
    if kind in ("different", "cut"):
        if split:
            if len(split) == 1:
                return {"code": "summary.separated", "values": {"kept": split[0][0], "new": split[0][1],
                                                                "count": count}}
            return {"code": "summary.separated_many", "values": {"kept": split[0][0], "people": len(split),
                                                                 "count": count}}
        if kind == "cut":
            if result.get("cut"):
                return {"code": "summary.cut", "values": {"count": count}}
            return {"code": "summary.cut_noop", "values": {}}
        if count:
            return {"code": "summary.changed", "values": {"count": count}}
        return {"code": "summary.different_noop", "values": {}}
    if kind == "reject":
        reason = payload.get("reason")
        if status == "noop" or reason not in REASONS:
            return {"code": "summary.reject_noop", "values": {}}
        return {"code": f"summary.reject.{reason}", "values": {"count": len(payload.get("dets") or ())}}
    if kind == "retract":
        if status == "noop":
            return {"code": "summary.undo_noop", "values": {}}
        return {"code": "summary.undone", "values": {"target": payload.get("target"), "count": count}}
    return {"code": "summary.changed", "values": {"count": count}}


def _named_dets(payload: dict | None) -> list[int]:
    p = payload or {}
    found: list[int] = []
    at = p.get("at")
    if isinstance(at, list):  # an edit's cut: the points
        found += at[:NAMED_DETS]
    elif at is not None:
        found.append(at)
    if p.get("seen") and not isinstance(p.get("a"), dict):  # an edit's verdict / one_object: what was seen
        found += list(p["seen"])[:NAMED_DETS]
    for key in ("a", "b", "dets"):
        v = p.get(key) or []
        if isinstance(v, dict):  # a membership statement's side: the detections it saw
            v = v.get("seen") or []
        found += list(v)[:NAMED_DETS // 2 if key in ("a", "b") else NAMED_DETS]
    if p.get("anchor") is not None:
        found.append(p["anchor"])
    return [int(d) for d in dict.fromkeys(found)][:NAMED_DETS]


def entry(st, row: dict) -> dict:
    """One evidence row as the pages show it (no internals: payload context and edges are left out)."""
    p = row["payload"] or {}
    target = row["retracts"]
    dets = _named_dets(p)
    if row["kind"] == "retract" and target is not None:
        t = st.evidence(target)
        if t:
            dets = _named_dets(t["payload"])
    item = {"id": row["id"], "ts": row["ts"], "author": row["author"], "source": row["source"], "kind": row["kind"],
            "status": row["status"], "imported": row["source"] == "import:human", "human": is_human(row["source"]),
            "summary": describe(row["kind"], row["status"], p, row["result"]), "dets": dets, "target": target,
            # a statement made through State.commit is undone as its whole answer (POST edit/undo {answer}); rows of
            # the old path (imported or older) are history only
            "answer": row.get("answer"),
            "undo_answer": row.get("answer") if row.get("answer") == row["id"] and row["kind"] != "undo"
            and row["status"] in ("applied", "noop") and is_human(row["source"]) else None}
    if row["kind"] == "reject":
        item["reason"] = p.get("reason")
    if row["kind"] == "same" and p.get("force"):
        item["force"] = True
    return item


# --------------------------------------------------------------------------- reads
@router.get("/people")
def people(request: Request, dataset: str, min_clear: int | None = Query(None, ge=0),
           sort: str = Query("size", pattern="^(size|time|id)$"), offset: int = Query(0, ge=0),
           limit: int = Query(50, ge=1, le=200), q: str | None = Query(None, max_length=60),
           ids: str | None = Query(None, max_length=4000)) -> dict:
    """``ids``: only these identities, in this order (the People page's "open questions first": the people of the
    open prompts, questions.open_prompts)."""
    st = _state(request, dataset)
    min_clear = config.PEOPLE_MIN_CLEAR if min_clear is None else min_clear
    every = st.identities(0)
    shown = [r for r in every if r["n_clear"] >= min_clear]
    hidden = len(every) - len(shown)
    if ids:
        try:
            order = [int(x) for x in ids.split(",") if x.strip()]
        except ValueError:
            raise AppError(422, "error.invalid", field="ids") from None
        at = {r["id"]: r for r in every}
        shown = [at[i] for i in dict.fromkeys(order) if i in at]
        sort = "ids"
    if q and q.strip():
        needle = q.strip().lower()
        shown = [r for r in shown if str(r["id"]).startswith(needle) or (r["label"] or "").lower().find(needle) >= 0]
    if sort == "time":
        shown.sort(key=lambda r: (r["t0"] if r["t0"] >= 0 else 1 << 40, -r["n"], r["id"]))
    elif sort == "id":
        shown.sort(key=lambda r: r["id"])
    from .. import looks
    lanes = []
    for r in shown[offset:offset + limit]:
        i = r["id"]
        # thumbnails: detections nearest the person's mean appearance, per camera, over time (looks.thumbs); a person
        # who changed clothes: a row of images per look (looks.look_thumbs)
        lanes.append({**r, "cameras": _cameras(st, i), "reps": looks.thumbs(st, i, LANE_REPS),
                      "looks": looks.look_thumbs(st, i) or [],
                      "tracks": [{"k": tr["k"], "t0": tr["t0"], "t1": tr["t1"], "n_tracklets": len(tr["tracklets"])}
                                 for tr in st.tracks_of(i)]})
    return {"timeline": _timeline(st), "detections": st.n_det, "progress": progress(st), "min_clear": min_clear,
            "sort": sort, "total": len(shown), "hidden": hidden, "offset": offset, "limit": limit, "people": lanes}


@router.get("/epoch")
def epoch(request: Request, dataset: str) -> dict:
    st = _state(request, dataset)
    return {"version": f"{st.opening}.{st.epoch()}"}


@router.get("/log")
def evidence_log(request: Request, dataset: str, limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
                 author: str | None = Query(None, max_length=80),
                 kind: str | None = Query(None, pattern="^(same|different|cut|reject|retract|verdict|tracklet_cut|"
                                                        "one_object|member|label|undo)$")) -> dict:
    st = _state(request, dataset)
    where, args = [], []
    if author:
        where.append("author = ?")
        args.append(author)
    if kind:
        where.append("kind = ?")
        args.append(kind)
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    total = _sql(st, f"SELECT COUNT(*) FROM evidence{clause}", args)[0][0]
    rows = _sql(st, f"SELECT * FROM evidence{clause} ORDER BY id DESC LIMIT ? OFFSET ?", [*args, limit, offset])
    authors = [r[0] for r in _sql(st, "SELECT DISTINCT author FROM evidence ORDER BY author")]
    return {"entries": [entry(st, st._row_to_evidence(r)) for r in rows], "total": total, "offset": offset,
            "limit": limit, "authors": authors}

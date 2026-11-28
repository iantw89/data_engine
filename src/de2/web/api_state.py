"""People, Person and Log: reading the state and editing it directly (docs/REDESIGN.md section 9).

All routes are under ``/api/r/{dataset}/`` behind the sign-in; a labeler reaches them on the recording assigned to them
(``auth.LABELER_API``). Nothing returned carries a file path. Errors are ``{code, values}`` (``errors.py``).

Reads
* ``GET people?min_clear=&sort=size|time|id&offset=&limit=&q=`` -> the identities as lanes (largest first by default),
  identities below ``min_clear`` (default ``config.PEOPLE_MIN_CLEAR``) hidden and counted, plus the recording's totals
  and ``progress``.
* ``GET person/{id}?offset=&limit=&per=`` -> summary, tracks, a page of its tracklets with sampled detections, the edges
  that hold it together by source, and the statements that touched it.
* ``GET person/{id}/candidates?q=&limit=`` -> who it could be joined with: ``suggest_links`` first, then others.
* ``GET tracklet/{id}/strip?around=&n=`` -> the tracklet's detections in time order: ``n`` consecutive ones around
  ``around`` (dense), or ``n`` spread over the whole tracklet.
* ``GET log?limit=&offset=&author=&kind=`` -> the evidence log, newest first.

Edits (thin wrappers over ``State``; author = the signed-in user; each returns
``{outcome: {evidence_id, status, changes, conflict}, summary: {code, values}, conflict_with: [log entries]}``)
* ``POST say-same {a, b, force}``, ``say-different {a, b, odd}``, ``cut {at}``,
  ``reject {dets | tracklet, reason}``, ``retract {evidence}``, ``retry {evidence, force}`` (a statement in conflict,
  again on the same row: after an earlier answer was withdrawn, or ``force`` = "same person anyway").
  A retract re-tries every conflict that named its target (``State.retract``); those come back in ``retried``.
* ``POST rename {identity, label}`` -> ``{identity, label, previous, summary}``, through ``State.rename``: a logged,
  retractable statement (evidence kind ``rename``).

A summary is an i18n key plus values describing what changed, made from the operation's ``changes`` (``describe``).
"""
from __future__ import annotations

import logging
import sqlite3
from collections import Counter, defaultdict

import numpy as np
from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field

from .. import config
from .. import workspace as workspaces
from ..state import EDIT_KINDS, OUT, REASONS, is_human
from ..workspace import Workspace
from .errors import AppError

log = logging.getLogger("de2.web.state")

router = APIRouter(prefix="/api/r/{dataset}")

MAX_DETS = 2000          # detections one statement may name
LANE_REPS = 4            # representative detections per lane
PERSON_REPS = 8          # representative detections of a person (the "rest" of "not this person")
NAMED_DETS = 8           # crops shown per log entry
LABEL_MAX = 60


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


def _author(request: Request) -> str:
    return request.state.user["name"]


def _sql(st, query: str, args=()) -> list:
    """Read-only query of the state's database (State has no API for filtered log reads or counts)."""
    with st.lock:
        return st._conn.execute(query, args).fetchall()


# --------------------------------------------------------------------------- seams
def suggest_links(state, identity: int) -> list[dict]:
    """Identities that could be the same object as `identity`, best first: [{id, p}]. [] unless ``de2.propose``
    exists, in which case ``propose.links(state, identity)`` (``[{identity, p, ...}]``) ranks them."""
    try:
        from .. import propose
    except ImportError:
        return []
    try:
        found = propose.links(state, identity)
    except Exception:  # a proposer failing never breaks the page
        log.exception("propose.links failed for identity %s", identity)
        return []
    return [{"id": int(x["identity"]), "p": None if x.get("p") is None else round(float(x["p"]), 3)}
            for x in found if int(x["identity"]) != identity]


# --------------------------------------------------------------------------- figures
def progress(st) -> dict:
    """The honest header figure: the share of clear detections (in a tracklet, not flagged out) that are in identities
    with at least ``config.PEOPLE_MIN_CLEAR`` clear detections, how many such identities, and open conflicts."""
    n_min = config.PEOPLE_MIN_CLEAR
    nc = np.array([i["n_clear"] for i in st.identities(0)], np.int64)
    big = nc >= n_min
    det = st.det
    clear_total = int((det["clear"] & (st.tracklet_of >= 0) & ((st.flags & OUT) == 0)).sum())
    clear_in = int(nc[big].sum())
    conflicts = len(st.conflicts())
    return {"min_clear": n_min, "people": int(big.sum()), "clear_in_people": clear_in, "clear_total": clear_total,
            "share": round(clear_in / clear_total, 4) if clear_total else 0.0, "conflicts": int(conflicts)}


def _timeline(st) -> dict:
    t = st.det["t"]
    instants = int(t.max()) + 1 if len(t) and t.max() >= 0 else 0
    return {"instants": instants, "hz": config.SYNC_HZ, "seconds": round(instants / config.SYNC_HZ, 1)}


def _usable(st, dets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ok = (st.flags[dets] & OUT) == 0
    return ok, ok & st.det["clear"][dets]


def _det_near(st, tracklet: int, t_c: float) -> int | None:
    d = np.asarray(st.dets_of(tracklet))
    if not len(d):
        return None
    ok, good = _usable(st, d)
    pool = d[good] if good.any() else d[ok] if ok.any() else d
    tt = st.det["t"][pool].astype(np.float64)
    return int(pool[int(np.argmin(np.abs(tt - t_c)))])


def representatives(st, identity: int, k: int) -> list[int]:
    """Up to k clear views of an identity spread over its time and its cameras."""
    r = st.identity_summary(identity)
    tls = [st.tracklet_summary(t) for t in st.tracklets_of(identity)]
    tls = [x for x in tls if x["n_ok"] > 0]
    if not tls:
        return []
    timed = [x for x in tls if x["t0"] >= 0]
    if not timed or r["t0"] < 0:
        return [d for d in (_det_near(st, x["id"], 0) for x in sorted(tls, key=lambda x: -x["n_clear"])[:k])
                if d is not None]
    t0, t1 = r["t0"], r["t1"]
    out: list[int] = []
    cams, used = Counter(), set()
    for j in range(k):
        c = t0 + (t1 - t0) * (j + 0.5) / k
        cover = [x for x in timed if x["t0"] <= c <= x["t1"]]
        if not cover:
            gap = min(min(abs(x["t0"] - c), abs(x["t1"] - c)) for x in timed)
            cover = [x for x in timed if min(abs(x["t0"] - c), abs(x["t1"] - c)) == gap]
        best = min(cover, key=lambda x: (cams[x["camera"]], x["id"] in used, -x["n_clear"], x["id"]))
        d = _det_near(st, best["id"], c)
        if d is not None and d not in out:
            out.append(d)
            cams[best["camera"]] += 1
            used.add(best["id"])
    return out


def samples(st, tracklet: int, n: int) -> list[dict]:
    """n detections of a tracklet evenly over time, in each stretch the clear view nearest its middle."""
    d = np.asarray(st.dets_of(tracklet))
    if not len(d):
        return []
    ok, good = _usable(st, d)
    edges = np.linspace(0, len(d), min(n, len(d)) + 1).astype(int)
    picked = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        idx = np.arange(lo, hi)
        mid = (lo + hi - 1) / 2
        for mask in (good[lo:hi], ok[lo:hi], np.ones(hi - lo, bool)):
            if mask.any():
                cand = idx[mask]
                picked.append(int(cand[int(np.argmin(np.abs(cand - mid)))]))
                break
    return [_det_item(st, int(d[i])) for i in picked]


def _det_item(st, det: int) -> dict:
    return {"det": det, "t": int(st.det["t"][det]), "clear": bool(st.det["clear"][det]), "flags": int(st.flags[det])}


def _brief(st, identity: int, thumbs: int = 1) -> dict:
    r = st.identity_summary(identity)
    return {"id": r["id"], "cls": r["cls"], "label": r["label"], "n": r["n"], "n_clear": r["n_clear"],
            "t0": r["t0"], "t1": r["t1"], "thumbs": representatives(st, identity, thumbs)}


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
    conflict = result.get("conflict")
    if status == "conflict" and conflict:
        return {"code": f"summary.conflict.{conflict['kind']}", "values": {}}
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
            "undo": is_human(row["source"]) and row["status"] == "applied" and row["kind"] != "retract"
            and row.get("answer") is None,
            # a statement made through State.commit is undone as its whole answer (POST edit/undo {answer})
            "answer": row.get("answer"),
            "undo_answer": row.get("answer") if row.get("answer") == row["id"] and row["kind"] != "undo"
            and row["status"] in ("applied", "noop") and is_human(row["source"]) else None}
    if row["kind"] == "reject":
        item["reason"] = p.get("reason")
    if row["kind"] == "same" and p.get("force"):
        item["force"] = True
    return item


def _reply(st, outcome) -> dict:
    row = st.evidence(outcome.evidence_id)
    out = {"outcome": {"evidence_id": outcome.evidence_id, "status": outcome.status, "changes": outcome.changes,
                       "conflict": outcome.conflict},
           "summary": describe(row["kind"], outcome.status, row["payload"], {**outcome.changes,
                                                                             "conflict": outcome.conflict}),
           "conflict_with": [], "retried": []}
    for eid, _status in outcome.changes.get("retried") or ():
        again = st.evidence(eid)
        if again:
            out["retried"].append(entry(st, again))
    if outcome.conflict:
        for eid in outcome.conflict.get("evidence") or ():
            earlier = st.evidence(eid)
            if earlier:
                out["conflict_with"].append(entry(st, earlier))
        detail = outcome.conflict.get("detail") or {}
        if "tracklet" in detail:
            out["outcome"]["conflict"] = {**outcome.conflict, "detail": {"tracklet": int(detail["tracklet"])}}
        else:
            out["outcome"]["conflict"] = {**outcome.conflict, "detail": {}}
    return out


def _call(st, field: str, fn, *args, **kw) -> dict:
    try:
        outcome = fn(*args, **kw)
    except KeyError:
        raise AppError(404, "error.not_found") from None
    except PermissionError:
        raise AppError(403, "auth.admin_only") from None
    except (ValueError, TypeError, IndexError):
        raise AppError(422, "error.invalid", field=field) from None
    return _reply(st, outcome)


# --------------------------------------------------------------------------- reads
@router.get("/people")
def people(request: Request, dataset: str, min_clear: int | None = Query(None, ge=0),
           sort: str = Query("size", pattern="^(size|time|id)$"), offset: int = Query(0, ge=0),
           limit: int = Query(50, ge=1, le=200), q: str | None = Query(None, max_length=60)) -> dict:
    st = _state(request, dataset)
    min_clear = config.PEOPLE_MIN_CLEAR if min_clear is None else min_clear
    every = st.identities(0)
    shown = [r for r in every if r["n_clear"] >= min_clear]
    hidden = len(every) - len(shown)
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
        # thumbnails: detections nearest the person's mean appearance, per camera, over time (looks.thumbs)
        lanes.append({**r, "cameras": _cameras(st, i), "reps": looks.thumbs(st, i, LANE_REPS),
                      "tracks": [{"k": tr["k"], "t0": tr["t0"], "t1": tr["t1"], "n_tracklets": len(tr["tracklets"])}
                                 for tr in st.tracks_of(i)]})
    return {"timeline": _timeline(st), "detections": st.n_det, "progress": progress(st), "min_clear": min_clear,
            "sort": sort, "total": len(shown), "hidden": hidden, "offset": offset, "limit": limit, "people": lanes}


def _touching(st, identity: int) -> list[int]:
    """Evidence ids whose edges touch the identity's tracklets, or that flagged its detections."""
    members = set(st.tracklets_of(identity))
    found = set()
    with st.lock:
        for t in members:
            for e in st.edges_of_tracklet(t, active=False):  # every edge, in force or not
                found.add(e["evidence"])
        tl_of = st.tracklet_of
        for eid, held in st.verdicts_in_force().items():  # every verdict / rejection in force
            dets = held["dets"]
            if len(dets) and members.intersection(np.unique(tl_of[dets]).tolist()):
                found.add(eid)
    found.discard(None)
    from .. import edits  # statements that only saw it (one_object, a not_belong that changed nothing, ...)
    found |= {r["id"] for r in edits.statements_about(st, members, include_superseded=False, limit=200, raw=True)}
    return sorted(found, reverse=True)


@router.get("/person/{identity}")
def person(request: Request, dataset: str, identity: int, offset: int = Query(0, ge=0),
           limit: int = Query(40, ge=1, le=200), per: int = Query(8, ge=1, le=24),
           statements: int = Query(30, ge=0, le=200)) -> dict:
    st = _state(request, dataset)
    with st.lock:
        try:
            summary = st.identity_summary(identity)
        except KeyError:
            raise AppError(404, "error.not_found") from None
        tracks = st.tracks_of(identity)
        track_of = {t: tr["k"] for tr in tracks for t in tr["tracklets"]}
        rows = [st.tracklet_summary(t) for t in st.tracklets_of(identity)]
        for r in rows:
            r["track"] = track_of.get(r["id"])
        rows.sort(key=lambda r: (r["track"] if r["track"] is not None else 1 << 30, r["camera"], r["t0"], r["id"]))
        page = []
        for r in rows[offset:offset + limit]:
            page.append({"id": r["id"], "camera": r["camera"], "t0": r["t0"], "t1": r["t1"], "n": r["n"],
                         "n_clear": r["n_clear"], "n_ok": r["n_ok"], "origin": r["origin"], "track": r["track"],
                         "samples": samples(st, r["id"], per)})
        held = defaultdict(lambda: {"edges": 0, "statements": set()})
        for e in st.edges_between(identity, identity, "same"):
            h = held["human" if e["source"] == "human" else e["source"]]
            h["edges"] += 1
            h["statements"].add(e["evidence"])
        touched = _touching(st, identity)
        reps = representatives(st, identity, PERSON_REPS)
        cams = sorted({r["camera"] for r in rows})
    ev = [entry(st, st.evidence(eid)) for eid in touched[:statements]]
    return {
        "person": {**summary, "cameras": cams, "reps": reps},
        "timeline": _timeline(st),
        "tracks": [{"k": tr["k"], "t0": tr["t0"], "t1": tr["t1"], "n_tracklets": len(tr["tracklets"])}
                   for tr in tracks],
        "bars": [[r["id"], r["camera"], r["t0"], r["t1"], r["track"]] for r in rows if r["t0"] >= 0],
        "tracklets": page, "total_tracklets": len(rows), "offset": offset, "limit": limit,
        "held": [{"source": s, "edges": h["edges"], "statements": len(h["statements"])}
                 for s, h in sorted(held.items(), key=lambda kv: (kv[0] != "human", kv[0]))],
        "statements": ev, "total_statements": len(touched),
    }


@router.get("/person/{identity}/candidates")
def candidates(request: Request, dataset: str, identity: int, q: str | None = Query(None, max_length=60),
               limit: int = Query(20, ge=1, le=100)) -> dict:
    st = _state(request, dataset)
    try:
        st.identity_summary(identity)
    except KeyError:
        raise AppError(404, "error.not_found") from None
    needle = (q or "").strip().lower()

    def matches(r) -> bool:
        return not needle or str(r["id"]).startswith(needle) or needle in (r["label"] or "").lower()

    suggested = []
    for s in suggest_links(st, identity):
        try:
            b = _brief(st, s["id"], 2)
        except KeyError:
            continue
        if matches(b):
            suggested.append({**b, "p": s["p"]})
        if len(suggested) >= limit:
            break
    seen = {identity} | {s["id"] for s in suggested}
    floor = 0 if needle else config.PEOPLE_MIN_CLEAR
    others = [r for r in st.identities(floor) if r["id"] not in seen and matches(r)][:limit]
    return {"suggested": suggested, "people": [_brief(st, r["id"], 2) for r in others]}


@router.get("/tracklet/{tracklet}/strip")
def strip(request: Request, dataset: str, tracklet: int, around: int | None = Query(None, ge=0),
          n: int = Query(40, ge=2, le=200)) -> dict:
    st = _state(request, dataset)
    try:
        s = st.tracklet_summary(tracklet)
        d = np.asarray(st.dets_of(tracklet))
    except KeyError:
        raise AppError(404, "error.not_found") from None
    total = len(d)
    if around is not None:
        where = np.flatnonzero(d == around)
        if not len(where):
            raise AppError(422, "error.invalid", field="around")
        lo = max(0, min(int(where[0]) - n // 2, total - n))
        idx = np.arange(lo, min(total, lo + n))
        dense = True
    elif total <= n:
        idx, dense = np.arange(total), True
    else:
        idx, dense = np.unique(np.linspace(0, total - 1, n).round().astype(int)), False
    return {"tracklet": {"id": s["id"], "camera": s["camera"], "t0": s["t0"], "t1": s["t1"], "n": s["n"],
                         "identity": s["identity"]},
            "dense": dense, "first": int(idx[0]) if len(idx) else 0, "total": total,
            "dets": [{**_det_item(st, int(d[i])), "i": int(i)} for i in idx]}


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


# --------------------------------------------------------------------------- edits
Dets = Field(..., min_length=1, max_length=MAX_DETS)


class SameBody(BaseModel):
    a: list[int] = Dets
    b: list[int] = Dets
    force: bool = False


class DifferentBody(BaseModel):
    a: list[int] = Dets
    b: list[int] = Dets
    odd: str | None = Field(None, pattern="^(a|b)$")


class CutBody(BaseModel):
    at: int = Field(..., ge=0)


class RejectBody(BaseModel):
    dets: list[int] | None = Field(None, min_length=1, max_length=MAX_DETS)
    tracklet: int | None = Field(None, ge=0)
    reason: str = Field(..., pattern="^(not_object|mixed|bad_pose)$")


class RetractBody(BaseModel):
    evidence: int = Field(..., ge=1)


class RetryBody(BaseModel):
    evidence: int = Field(..., ge=1)
    force: bool = False


class RenameBody(BaseModel):
    identity: int = Field(..., ge=0)
    label: str | None = Field(None, max_length=LABEL_MAX)


CONTEXT = {"via": "web"}


@router.post("/say-same")
def say_same(request: Request, dataset: str, body: SameBody) -> dict:
    st = _state(request, dataset)
    return _call(st, "a", st.say_same, body.a, body.b, _author(request), force=body.force, context=CONTEXT)


@router.post("/say-different")
def say_different(request: Request, dataset: str, body: DifferentBody) -> dict:
    st = _state(request, dataset)
    return _call(st, "a", st.say_different, body.a, body.b, _author(request), odd=body.odd, context=CONTEXT)


@router.post("/cut")
def cut(request: Request, dataset: str, body: CutBody) -> dict:
    st = _state(request, dataset)
    return _call(st, "at", st.cut, body.at, _author(request), context=CONTEXT)


@router.post("/reject")
def reject(request: Request, dataset: str, body: RejectBody) -> dict:
    st = _state(request, dataset)
    if (body.dets is None) == (body.tracklet is None):
        raise AppError(422, "error.invalid", field="dets")
    if body.tracklet is not None and not st.has_tracklet(body.tracklet):
        raise AppError(404, "error.not_found")
    return _call(st, "dets", st.reject, dets=body.dets, tracklet=body.tracklet, reason=body.reason,
                 author=_author(request), context=CONTEXT)


@router.post("/retract")
def retract(request: Request, dataset: str, body: RetractBody) -> dict:
    st = _state(request, dataset)
    return _call(st, "evidence", st.retract, body.evidence, _author(request), context=CONTEXT)


@router.post("/retry")
def retry(request: Request, dataset: str, body: RetryBody) -> dict:
    st = _state(request, dataset)
    return _call(st, "evidence", st.retry, body.evidence, _author(request), force=body.force)


@router.post("/rename")
def rename(request: Request, dataset: str, body: RenameBody) -> dict:
    st = _state(request, dataset)
    label = " ".join((body.label or "").split()) or None
    try:
        outcome = st.rename(body.identity, label, _author(request), context=CONTEXT)
    except KeyError:
        raise AppError(404, "error.not_found") from None
    previous = st.evidence(outcome.evidence_id)["result"]["previous"]
    code = "summary.renamed" if label else "summary.unnamed"
    return {"identity": body.identity, "label": label, "previous": previous,
            "summary": {"code": code, "values": {"id": body.identity, "label": label or ""}}}

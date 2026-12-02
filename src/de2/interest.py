"""Which identities are "of interest" to the export, and what the export page shows of each (docs/REDESIGN.md 17).

Every identity in an export carries ``of_interest``: the model that learns from the labels decides from it how to
supervise that identity. Two sources, never mixed up:

* **The machine default** (a suggestion, recorded as such - never written as a statement): of interest iff the identity
  has >= ``config.INTEREST_MIN_3D_INSTANTS`` measured 3D instants AND lives >= ``INTEREST_MIN_SPAN_S`` seconds AND has
  >= ``INTEREST_MIN_CLEAR`` clear detections. An identity with no 3D position at all (e.g. only ever seen by one camera)
  defaults to not of interest. ``why`` says in a few words what the default rests on.
* **The human statement** (``State.say_interest``: evidence kind ``interest``, source human, append-only): anchored on
  the detections the publisher saw. It holds for the identity that contains any of its seen detections NOW - so it
  survives merges, renumbering and re-imports exactly like a membership statement's warrant (12.1); a piece split off
  without a seen detection carries no statement and falls back to the default. Among the statements an identity holds
  the latest wins; a retract withdraws one (the one before, or the default, holds again). When the identity holds
  statements of BOTH values that were made about different people (a merge of two people the publisher judged
  differently) the latest still wins and the row says ``disagree`` so the publisher looks again.

Derived values (5a): per identity ``facts`` (summary, cameras, 3D instants, floor cells, image heatmap) are an identity
cache (registry ``interest.facts``, stamped, valid while the identity is not in ``changed_since``); a calibration change
records "everything" and so empties it by construction. The statements are read fresh on every call (a few rows).

API: ``statements(st)``, ``resolve(st)`` -> {identity: statement}, ``default_of(facts)``, ``facts(st, identity)``,
``effective(st)`` -> {identity: {of_interest, source, ...}} for every identity, ``fingerprint(st)`` (changes with every
interest statement and its status), ``listing(st, sort, offset, limit)`` (the page), ``tail(st, offset, limit)``.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from . import config
from .state import OUT, State


# --------------------------------------------------------------------------- statements (human evidence)
def statements(st: State) -> list[dict]:
    """Interest statements in force (status applied), oldest first: {id, ts, author, dets, of_interest, note,
    identity (at the time)}."""
    with st.lock:
        rows = st._conn.execute("SELECT id, ts, author, source, payload, status FROM evidence WHERE kind='interest' "
                                "ORDER BY id").fetchall()
    out = []
    for r in rows:
        if r[5] != "applied" or r[3] not in ("human", "import:human"):
            continue
        p = json.loads(r[4] or "{}")
        out.append({"id": int(r[0]), "ts": r[1], "author": r[2], "dets": [int(d) for d in p.get("dets") or ()],
                    "of_interest": bool(p.get("of_interest")), "note": p.get("note"), "identity": p.get("identity")})
    return out


def fingerprint(st: State) -> str:
    """Changes with every interest statement and every status change of one (a draft built before is stale)."""
    with st.lock:
        rows = st._conn.execute("SELECT id, status FROM evidence WHERE kind='interest' ORDER BY id").fetchall()
    h = hashlib.sha1()
    for i, s in rows:
        h.update(f"{i}:{s};".encode())
    return h.hexdigest()


def membership(eff: dict) -> str:
    """A fingerprint of WHO is of interest (statements and machine defaults alike, ``effective``): with
    ``config.PUBLISH_ONLY_OF_INTEREST`` it decides who is exported, so a draft is stale once it moves - also when only a
    default's outcome changed (e.g. new answers changed a person's span)."""
    h = hashlib.sha1()
    for i in sorted(i for i, e in eff.items() if e["of_interest"]):
        h.update(f"{i};".encode())
    return h.hexdigest()


def _identity_of_det(st: State, d: int) -> int | None:
    if not 0 <= d < st.n_det:
        return None
    t = int(st.tracklet_of[d])
    if t < 0 or st.flags[d] & OUT:
        return None
    return st.identity_of(t)


def resolve(st: State, rows: list[dict] | None = None) -> dict:
    """{identity: {of_interest, evidence, author, ts, note, disagree}}: per identity the latest statement whose seen
    detections it contains now. ``disagree``: it holds statements of both values made about different people."""
    rows = statements(st) if rows is None else rows
    held: dict[int, list] = {}
    with st.lock:
        for r in rows:
            for i in {_identity_of_det(st, d) for d in r["dets"]} - {None}:
                held.setdefault(int(i), []).append(r)
    out = {}
    for i, rs in held.items():
        last = rs[-1]
        latest_per_person: dict = {}
        for r in rs:
            latest_per_person[r["identity"]] = r["of_interest"]
        out[i] = {"of_interest": last["of_interest"], "evidence": last["id"], "author": last["author"],
                  "ts": last["ts"], "note": last["note"], "disagree": len(set(latest_per_person.values())) > 1}
    return out


# --------------------------------------------------------------------------- facts per identity (derived, kept)
def _cameras(st: State, identity: int) -> list[str]:
    return sorted({st.tracklet_summary(t)["camera"] for t in st.tracklets_of(identity)})


def facts(st: State, identity: int, geometry=None) -> dict:
    """What the default and the page need of one identity: n, n_clear, t0, t1, cameras, tracklets, instants (sync
    instants with a member detection), measured (instants with a measured 3D root), floor cells {(ix, iy): count} of
    the measured roots (``INTEREST_FLOOR_CELL_M`` grid at the world origin), and for an identity without 3D the image
    heatmap of its main camera. Kept per identity (registry ``interest.facts``)."""
    identity = int(identity)
    cache = st.derived.identity_cache("interest.facts", config.INTEREST_FACTS_KEPT)
    held = cache.get(identity)
    if held is not None:
        return held
    with st.lock:
        epoch = st.epoch()
        s = st.identity_summary(identity)
        cams = _cameras(st, identity)
    out = {"identity": identity, "label": s["label"], "cls": s["cls"], "n": int(s["n"]), "n_clear": int(s["n_clear"]),
           "t0": int(s["t0"]), "t1": int(s["t1"]), "cameras": cams, "tracklets": int(s["n_tracklets"]),
           "instants": 0, "measured": 0, "joints_only": 0, "floor": {}, "image": None, "placement": None}
    if len(cams) >= 2:
        g = geometry
        if g is None:
            from .geometry3d import Geometry
            with st.lock:
                g = Geometry.maybe(st)
        if g is not None:
            with st.lock:
                p = g.positions(identity)
            if len(p):
                m = p.measured  # the ROOT measured: where the person is placed (the floor map, the default)
                joints = np.isfinite(p.joints).all(axis=2).any(axis=1)
                out["instants"], out["measured"] = int(len(p)), int(m.sum())
                out["joints_only"] = int((joints & ~m).sum())  # exported too (xyz null), but never placed
                if m.any():
                    xy = np.floor(p.root[m, :2] / config.INTEREST_FLOOR_CELL_M).astype(np.int64)
                    cells, counts = np.unique(xy, axis=0, return_counts=True)
                    out["floor"] = {(int(a), int(b)): int(c) for (a, b), c in zip(cells, counts)}
                    out["placement"] = placement(g, p)
    if not out["measured"]:
        out["image"] = _image_heatmap(st, identity)
    cache.put(identity, out, epoch)
    return out


def placement(g, p) -> dict:
    """Are the identity's detections at instants WITHOUT a measured 3D position consistent with where it was measured?
    For each such detection within ``PLACE_WINDOW_S`` of a measured instant: the reference X = the measured root
    (interpolated in time between the measured instants on both sides when both are within the window, else the
    nearest); the detection's body-joint rays (Geometry's rays, the triangulation's own) must pass within
    ``PLACE_RAY_M + PLACE_SPEED_MPS x dt`` of X (median over its usable joints; dt = seconds to the nearest measured
    instant), and its apparent torso (the angle between its mean shoulder and mean hip rays x the distance from the
    camera to X) must be ``PLACE_TORSO_M`` long - a far-away or incidental detection on the same line of sight looks
    too small. Returns {checked, consistent, share, far (beyond the window)}."""
    from .geometry3d import BODY, INCH
    m = p.measured
    mt, mroot = p.t[m].astype(np.int64), p.root[m].astype(np.float64)
    rows = np.flatnonzero(~m & (p.dets >= 0).any(axis=1))
    out = {"checked": 0, "consistent": 0, "share": None, "far": 0}
    if not len(rows) or not len(mt):
        return out
    window = config.PLACE_WINDOW_S * config.SYNC_HZ
    t = p.t[rows].astype(np.int64)
    j = np.searchsorted(mt, t)
    prev, nxt = np.clip(j - 1, 0, len(mt) - 1), np.clip(j, 0, len(mt) - 1)
    dp, dn = np.abs(t - mt[prev]), np.abs(mt[nxt] - t)
    dt = np.minimum(dp, dn)
    near = dt <= window
    out["far"] = int((~near).sum())
    rows, t, prev, nxt, dp, dn, dt = (x[near] for x in (rows, t, prev, nxt, dp, dn, dt))
    if not len(rows):
        return out
    both = (dp <= window) & (dn <= window) & (mt[nxt] > mt[prev])
    w = np.where(both, (t - mt[prev]) / np.maximum(mt[nxt] - mt[prev], 1), np.where(dp <= dn, 0.0, 1.0))
    X = ((1 - w)[:, None] * mroot[prev] + w[:, None] * mroot[nxt]) / INCH  # inches, the cameras' unit
    tol = (config.PLACE_RAY_M + config.PLACE_SPEED_MPS * dt / config.SYNC_HZ) / INCH
    sh, hp = [list(BODY).index(k) for k in (5, 6)], [list(BODY).index(k) for k in (11, 12)]
    checked = consistent = 0
    for c in range(p.dets.shape[1]):
        sel = np.flatnonzero(p.dets[rows, c] >= 0)
        if not len(sel) or g.cams[c] is None:
            continue
        rays, ok = g.body_rays_of(c, p.dets[rows[sel], c])
        o = np.asarray(g.cams[c].center, np.float64)
        v = X[sel] - o  # (n, 3)
        along = np.einsum("nk,njk->nj", v, rays)
        miss = np.linalg.norm(v[:, None, :] - along[..., None] * rays, axis=2)
        miss = np.where(ok, miss, np.nan)
        usable = ok.sum(axis=1) >= 3
        med = np.full(len(sel), np.inf)
        med[usable] = np.nanmedian(miss[usable], axis=1)
        s_ok, h_ok = ok[:, sh].all(axis=1), ok[:, hp].all(axis=1)
        rs, rh = rays[:, sh].mean(axis=1), rays[:, hp].mean(axis=1)
        cos = np.einsum("nk,nk->n", rs, rh) / np.maximum(np.linalg.norm(rs, axis=1) * np.linalg.norm(rh, axis=1), 1e-9)
        torso = np.arccos(np.clip(cos, -1, 1)) * np.linalg.norm(v, axis=1) * INCH  # metres
        lo, hi = config.PLACE_TORSO_M
        size_ok = ~(s_ok & h_ok) | ((torso >= lo) & (torso <= hi))  # unmeasurable size: the rays decide
        good = usable & (med <= tol[sel]) & size_ok
        checked += int(usable.sum())
        consistent += int(good.sum())
    out.update(checked=checked, consistent=consistent, share=round(consistent / checked, 4) if checked else None)
    return out


def _image_heatmap(st: State, identity: int) -> dict | None:
    """The identity's main camera (most detections), a frame of it (the middle detection's), and the counts of its
    boxes' foot points (bottom centre) on an ``INTEREST_IMAGE_BINS`` grid over the image."""
    from .detstore import DetStore
    with st.lock:
        dets = np.concatenate([st.dets_of(t) for t in st.tracklets_of(identity)] or [np.zeros(0, np.int64)])
        dets = dets[(st.flags[dets] & OUT) == 0] if len(dets) else dets
    if not len(dets):
        return None
    cam = st.det["cam"][dets]
    main = int(np.bincount(cam).argmax())
    d = np.sort(dets[cam == main])
    if len(d) > config.INTEREST_IMAGE_MAX_DETS:
        d = d[np.linspace(0, len(d) - 1, config.INTEREST_IMAGE_MAX_DETS).astype(np.int64)]
    camera = st.cameras[main]
    try:
        size = _image_size(st, camera)
        boxes, _ = DetStore.of(st.ws, st).observations(d)
    except (KeyError, OSError, ValueError, FileNotFoundError):
        return None
    if size is None:
        return None
    w, h = size
    bx, by = config.INTEREST_IMAGE_BINS
    fx = np.clip(((boxes[:, 0] + boxes[:, 2]) / 2.0) / w, 0, 0.9999)
    fy = np.clip(boxes[:, 3] / h, 0, 0.9999)
    ok = np.isfinite(fx) & np.isfinite(fy)
    ix, iy = (fx[ok] * bx).astype(np.int64), (fy[ok] * by).astype(np.int64)
    cells, counts = np.unique(np.stack([ix, iy], 1), axis=0, return_counts=True) if ok.any() else ([], [])
    mid = int(d[len(d) // 2])
    return {"camera": camera, "frame": int(st.det["frame"][mid]), "width": int(w), "height": int(h),
            "bins": [bx, by], "cells": [[int(a), int(b), int(c)] for (a, b), c in zip(cells, counts)]}


def _image_size(st: State, camera: str):
    cache = st.derived.content_cache("interest.image_size", 64)
    src = st.ws.source().get("dataset_json") or {}
    key = (camera, src.get("sha256"), src.get("path"))
    held = cache.get(key)
    if held is None:
        try:
            from data_engine.dataset import Dataset
            info = Dataset.load(src["path"]).cameras.get(camera)
            held = (int(info.width), int(info.height)) if info is not None else (0, 0)
        except (OSError, KeyError, ValueError, TypeError, AttributeError):
            held = (0, 0)
        cache.put(key, held)
    return held if held[0] > 0 else None


# --------------------------------------------------------------------------- the default (a machine suggestion)
def default_of(f: dict) -> dict:
    """{of_interest, why: {code, values}}: the machine's suggestion for an identity from its facts."""
    span_s = round((f["t1"] - f["t0"] + 1) / config.SYNC_HZ, 1) if f["t0"] >= 0 else 0.0
    seconds_3d = round(f["measured"] / config.SYNC_HZ, 1)
    if not f["measured"]:  # (measured = instants with a measured ROOT; joints alone never place a person)
        if len(f["cameras"]) <= 1:
            return {"of_interest": False, "why": {"code": "interest.why.one_camera", "values": {}}}
        if f.get("joints_only"):
            return {"of_interest": False, "why": {"code": "interest.why.joints_only", "values": {
                "seconds": round(f["joints_only"] / config.SYNC_HZ, 1)}}}
        return {"of_interest": False, "why": {"code": "interest.why.no_3d", "values": {}}}
    if span_s < config.INTEREST_MIN_SPAN_S:
        return {"of_interest": False, "why": {"code": "interest.why.short", "values": {"seconds": span_s}}}
    if f["n_clear"] < config.INTEREST_MIN_CLEAR:
        return {"of_interest": False, "why": {"code": "interest.why.few_clear", "values": {"clear": f["n_clear"]}}}
    pl = f.get("placement") or {}
    share_3d = f["measured"] / f["instants"] if f["instants"] else 0.0
    pct = round(100 * (pl.get("share") or 0.0))
    if share_3d >= 0.5 and f["measured"] >= config.INTEREST_MIN_3D_INSTANTS:
        return {"of_interest": True, "why": {"code": "interest.why.long_3d", "values": {"seconds": seconds_3d,
                                                                                        "span": span_s}}}
    if f["measured"] >= config.PLACE_MIN_3D and (pl.get("checked") or 0) >= config.PLACE_MIN_CHECKED:
        if pl["share"] >= config.PLACE_MIN_SHARE:
            return {"of_interest": True, "why": {"code": "interest.why.placed", "values": {
                "seconds": seconds_3d, "span": span_s, "agree": pl["consistent"], "checked": pl["checked"],
                "share": pct}}}
        return {"of_interest": False, "why": {"code": "interest.why.not_placed", "values": {
            "seconds": seconds_3d, "agree": pl["consistent"], "checked": pl["checked"], "share": pct}}}
    if f["measured"] >= config.INTEREST_MIN_3D_INSTANTS:  # little single-view 2D to check: its 3D places it
        return {"of_interest": True, "why": {"code": "interest.why.long_3d", "values": {"seconds": seconds_3d,
                                                                                        "span": span_s}}}
    return {"of_interest": False, "why": {"code": "interest.why.little_3d", "values": {"seconds": seconds_3d}}}


def _lite(st: State, r: dict) -> dict:
    """Facts without geometry for an identity seen by one camera (it can have no 3D position): no cache needed."""
    return {"identity": int(r["id"]), "label": r["label"], "cls": r["cls"], "n": int(r["n"]), "n_clear": int(r["n_clear"]),
            "t0": int(r["t0"]), "t1": int(r["t1"]), "tracklets": int(r["n_tracklets"]), "instants": 0, "measured": 0,
            "floor": {}, "image": None}


def _rows_with_cameras(st: State) -> list[tuple[dict, list]]:
    with st.lock:
        rows = st.identities()
        return [(r, _cameras(st, int(r["id"]))) for r in rows]


def effective(st: State, geometry=None) -> dict:
    """{identity: {of_interest, source: 'human'|'machine', default, why, statement}} for EVERY identity."""
    said = resolve(st)
    out = {}
    for r, cams in _rows_with_cameras(st):
        i = int(r["id"])
        f = facts(st, i, geometry) if len(cams) >= 2 else dict(_lite(st, r), cameras=cams)
        d = default_of(f)
        s = said.get(i)
        out[i] = {"of_interest": s["of_interest"] if s else d["of_interest"], "source": "human" if s else "machine",
                  "default": d["of_interest"], "why": d["why"], "statement": s}
    return out


# --------------------------------------------------------------------------- the page
def _floor_extent(fs: list[dict]) -> dict | None:
    """The floor every row's heatmap is drawn on: where 98% of these identities' measured positions are (weighted by
    count; a few far-off triangulations do not shrink everyone's map), plus a margin of 2 cells. Cells outside are not
    drawn. ``listing`` passes the people of interest (one extent for every row)."""
    cells = [(a, b, n) for f in fs for (a, b), n in f["floor"].items()]
    if not cells:
        return None
    a = np.array(cells, np.float64)

    def span(col):
        order = np.argsort(a[:, col])
        cw = np.cumsum(a[order, 2]) / a[:, 2].sum()
        lo = a[order[np.searchsorted(cw, 0.01)], col]
        hi = a[order[min(np.searchsorted(cw, 0.99), len(order) - 1)], col]
        return int(lo) - 2, int(hi) + 2
    x0, x1 = span(0)
    y0, y1 = span(1)
    return {"cell_m": config.INTEREST_FLOOR_CELL_M, "x0": x0, "y0": y0, "nx": x1 - x0 + 1, "ny": y1 - y0 + 1}


def _in_tail(f: dict, d: dict, s) -> bool:
    return (s is None and not d["of_interest"] and not f["measured"] and len(f["cameras"]) <= 1
            and f["n_clear"] < config.INTEREST_MIN_CLEAR)


SORTS = ("interest", "detections", "span", "share_3d", "status")


def _row(st: State, f: dict, d: dict, s, status: dict | None, ext: dict | None) -> dict:
    span = (f["t1"] - f["t0"] + 1) if f["t0"] >= 0 else 0
    floor = None
    if f["floor"] and ext:
        floor = [[a - ext["x0"], b - ext["y0"], c] for (a, b), c in sorted(f["floor"].items())
                 if 0 <= a - ext["x0"] < ext["nx"] and 0 <= b - ext["y0"] < ext["ny"]]
    return {"identity": f["identity"], "label": f["label"], "cls": f["cls"], "n": f["n"], "n_clear": f["n_clear"],
            "from_s": round(f["t0"] / config.SYNC_HZ, 1) if f["t0"] >= 0 else None,
            "to_s": round((f["t1"] + 1) / config.SYNC_HZ, 1) if f["t1"] >= 0 else None,
            "span_s": round(span / config.SYNC_HZ, 1), "cameras": f["cameras"], "tracklets": f["tracklets"],
            "share_3d": round(f["measured"] / f["instants"], 4) if f["instants"] else 0.0,
            "seconds_3d": round(f["measured"] / config.SYNC_HZ, 1),
            "of_interest": s["of_interest"] if s else d["of_interest"], "source": "human" if s else "machine",
            "default": d["of_interest"], "why": d["why"],
            "statement": ({k: s[k] for k in ("author", "ts", "note", "disagree", "evidence")} if s else None),
            "status": status, "floor": floor, "image": f["image"]}


def listing(st: State, sort: str = "interest", offset: int = 0, limit: int | None = None, status_of=None) -> dict:
    """The export page's list: every identity outside the long tail as a row (sorted; of interest first by default),
    the tail as one group with its counts, the common floor extent of every row's heatmap. ``status_of(identity)``
    gives the done-check status of a row on this page (de2.done.of_identity(wait=False) in the web layer)."""
    limit = config.INTEREST_PAGE_ROWS if limit is None else int(limit)
    said = resolve(st)
    rows, tail_n, tail_clear, tail_dets = [], 0, 0, 0
    for r, cams in _rows_with_cameras(st):
        i = int(r["id"])
        if len(cams) >= 2:
            f = facts(st, i)
        else:
            f = dict(_lite(st, r), cameras=cams)
        d = default_of(f)
        s = said.get(i)
        if _in_tail(f, d, s):
            tail_n += 1
            tail_clear += f["n_clear"]
            tail_dets += f["n"]
            continue
        if f["image"] is None and not f["measured"]:
            f = facts(st, i)  # a listed row without 3D shows its image heatmap (kept per identity)
        rows.append((f, d, s))
    # one extent for every row (comparable), cropped to where the people OF INTEREST were measured (else everyone)
    chosen = [f for f, d, s in rows if (s["of_interest"] if s else d["of_interest"])]
    ext = _floor_extent(chosen) or _floor_extent([f for f, _, _ in rows])

    def key(x):
        f, d, s = x
        oi = s["of_interest"] if s else d["of_interest"]
        if sort == "detections":
            return (-f["n"], f["identity"])
        if sort == "span":
            return (-(f["t1"] - f["t0"]), f["identity"])
        if sort == "share_3d":
            return (-(f["measured"] / f["instants"] if f["instants"] else 0.0), f["identity"])
        return (not oi, -f["n_clear"], f["identity"])
    rows.sort(key=key)
    page = rows[offset:offset + limit]
    out = [_row(st, f, d, s, status_of(f["identity"]) if status_of else None, ext) for f, d, s in page]
    if sort == "status":  # sorted within the page only: the status is computed for the page's rows
        order = {"open": 0, "settled_in_span": 1, "done": 2}
        out.sort(key=lambda x: (order.get((x["status"] or {}).get("status"), 3), not x["of_interest"]))
    n_of_interest = sum(1 for f, d, s in rows if (s["of_interest"] if s else d["of_interest"]))
    return {"rows": out, "total": len(rows), "offset": offset, "limit": limit, "sort": sort, "floor": ext,
            "of_interest": n_of_interest, "human_statements": len(said),
            "scope": "of_interest_only" if config.PUBLISH_ONLY_OF_INTEREST else "all",
            "tail": {"identities": tail_n, "clear": tail_clear, "detections": tail_dets},
            "thresholds": {"min_3d_instants": config.INTEREST_MIN_3D_INSTANTS, "min_span_s": config.INTEREST_MIN_SPAN_S,
                           "min_clear": config.INTEREST_MIN_CLEAR}}


def tail(st: State, offset: int = 0, limit: int | None = None) -> dict:
    """The long tail's rows, largest first, a page at a time (no geometry: one camera each)."""
    limit = config.INTEREST_PAGE_ROWS if limit is None else int(limit)
    said = resolve(st)
    rows = []
    for r, cams in _rows_with_cameras(st):
        if len(cams) >= 2:
            continue
        f = dict(_lite(st, r), cameras=cams)
        d = default_of(f)
        if _in_tail(f, d, said.get(int(r["id"]))):
            rows.append((f, d))
    rows.sort(key=lambda x: (-x[0]["n_clear"], -x[0]["n"], x[0]["identity"]))
    page = []
    for f, d in rows[offset:offset + limit]:
        f = facts(st, f["identity"])  # its image heatmap, kept per identity
        page.append(_row(st, f, d, None, None, None))
    return {"rows": page, "total": len(rows), "offset": offset, "limit": limit}

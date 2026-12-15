"""Marking the detections outside the site's approved valid area (README "Valid area"; the design:
initiatives/valid-area/designs/de2-valid-area-design.md; owner's decision 2026-12-13: "Let's just hide outside
detections entirely and not expose that messiness to the labeler").

What it is. One machine statement per application: a ``reject`` with reason ``outside`` and source
``machine:valid_area`` (``State.reject``), whose detections get the flag ``state.OUTSIDE``. That flag is in ``OUT``
(the detection is in no identity, no 3D, no publication) and is ``state.HIDDEN``: the detection is absent for every
reader of the state (``State.dets_of``, tracklet statistics, the room view's other boxes). Nothing is deleted:
retracting the statement (``undo``) puts every flag, tracklet statistic and identity back.

Who decides. data_management owns the area and ALL geometry (``dm_adapter``: ``enforced_valid_area``, ``enforces``,
``classify_detections``). Every recording is held to its site's area (owner, 2026-12-14: "Do both and auto-apply
everything") when the area is approved there and the recording's calibration is in its world frame, unless the site
setting ``valid_area_exempt`` names it (``config``). de2's part is the evidence rule (``decide``) and the bookkeeping.

Kept up to date by ``refresh`` (``enforcement`` says whether the recording is held to an area): nothing when the mark in
force pins what a fresh plan would pin (``pins``: the area version and sha256, the calibration, data_management's
geometry version, the thresholds and ``RULE_VERSION``, the detections and their instants), else undo, plan, apply as
``AUTOMATIC``; an exempt or unenforceable recording loses a mark in force. It runs at the end of the pipeline (the warm
stage, before the recording is READY) and at the end of every operation that changes what the mark was decided on: a
re-detection, a recalibration and a pipeline change ``lift`` the mark inside their recording lock, do their work and
``settle`` (refresh) before they let go; one that fails midway leaves the recording unmarked and says so.

What may mark a detection outside (``decide``; the first that applies gives the reason):

1. ``ray_outside``: data_management's ray class of the box is ``outside`` (outside at every plausible depth).
2. ``rule_r`` (the depth study's rule): the ray is ``depth_dependent`` with ``outside_possible`` through an opening the
   box FITS (vertical aperture test; ``unknown`` never passes); both ankles found and not cut off, legs seen; the
   ankles' floor point more than ``AREA_ANKLE_MARGIN_M`` outside and still ``AREA_ROBUST_MARGIN_M`` outside with the
   ankles moved nearer; the tracklet's 2 s vote at least ``AREA_VOTE_MARGIN_M`` outside.

Both read only the detection itself and its own tracklet: no machine link. A measured 3D position (the 3D of the
detection's identity, which a machine grouping made) never marks a detection outside; it only KEEPS one (below). On
felix 12-23 a pairing of the detection with every other camera's detections at that instant, triangulated without any
identity, put 4,050 of the 4,800 detections such a position would have marked inside by some agreeing pairing: the
position outside was the grouping's choice, not a measurement (initiatives/valid-area/designs/de2_1223_plan).

What keeps a detection that qualifies (counted in the plan under ``kept``):

* ``human``: a person's statement names it (any human evidence row, whatever its status); only when
  ``config.AREA_KEEP_NAMED`` is on (off since 2026-12-14: a named detection is marked like any other).
* ``restored``: an admin restored it (``restore``).
* ``inside_nearby``: its tracklet has a measured INSIDE position within ``AREA_GUARD_S`` (its own included), unless
  the detection is far outside (an outside ray, or its own floor estimate more than ``AREA_FAR_M`` outside).
* ``window_conflict``: the ray leaves through a window and its tracklet has inside evidence (a measured inside
  position, or a detection whose ray class is ``inside``).
* ``short_run``: fewer than ``AREA_MIN_RUN`` consecutive qualifying detections of a tracklet, next to kept ones,
  unless far outside (as above): a few rows of pose noise must not take an inside tracklet out.

Everything else is an ordinary detection: ``boundary``, ``behind_wall``, a ray that cannot be outside, a box that does
not fit the opening, a position that is not ``checked``, and whatever no evidence settles.

Commands (``python -m de2 valid-area DATASET ...``): ``--refresh`` (``refresh``; ``--all`` for every recording of the
data root), ``--plan`` (writes ``<workspace>/valid_area/plan_<id>.npz`` and ``.json``; changes no state), ``--apply PLAN``
(backup ``<data root>/_backups/<recording>.before_valid_area-<time>``, then the one statement), ``--undo``, ``--list``
(what is marked outside, per tracklet), ``--restore`` (detections or whole tracklets come back and are never marked
outside again), ``--sheets DIR`` (contact sheets of a plan). The writing commands ask a serving process to let go of the
recording first (the pipeline's marker, ``released``), so a server never serves a state it did not see change.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from . import config, dm_adapter
from .state import HIDDEN, HUMAN_SOURCES, OUT, RETIRED, State, statement_dets

SOURCE = "machine:valid_area"
REASON = "outside"
AUTOMATIC = "valid-area (automatic)"  # the author of what refresh, the pipeline and the locked operations state
# The version of the rule (``decide``) and of what ``gather`` measures: raise it with any change to either, so that
# every recording is planned again at its next refresh (thresholds are pinned by value).
RULE_VERSION = 1
# the state's meta row: {"applied": {...} | None, "restored": [det ids], "history": [...], "checked": {pins, plan, at}
# | None (a refresh whose plan marked nothing: what it was made with)}
META = "valid_area"
NONE, RAY_OUTSIDE, RULE_R, FLOOR, STRETCH = 0, 1, 3, 4, 5  # (2 is not used: it was the measured position)
EVIDENCE = {RAY_OUTSIDE: "ray_outside", RULE_R: "rule_r", FLOOR: "floor_estimate", STRETCH: "stretch_vote"}
K_HUMAN, K_RESTORED, K_INSIDE_NEARBY, K_WINDOW, K_SHORT_RUN = 1, 2, 3, 4, 5
KEPT = {K_HUMAN: "human", K_RESTORED: "restored", K_INSIDE_NEARBY: "inside_nearby", K_WINDOW: "window_conflict",
        K_SHORT_RUN: "short_run"}
THRESHOLDS = ("AREA_ANKLE_CONF", "AREA_KNEE_CONF", "AREA_ANKLE_EDGE_PX", "AREA_ANKLE_HEIGHT_M", "AREA_LEGS_HIP_ANKLE",
              "AREA_ANKLE_MARGIN_M", "AREA_ROBUST_SHIFT", "AREA_ROBUST_SHIFT_MIN_PX", "AREA_ROBUST_MARGIN_M",
              "AREA_VOTE_ROWS", "AREA_VOTE_MIN", "AREA_VOTE_MARGIN_M", "AREA_GUARD_S", "AREA_MIN_RUN",
              "AREA_HIP_HEIGHT_M", "AREA_FLOOR_MARGIN_M", "AREA_FLOOR_SINGLE_MARGIN_M", "AREA_STRETCH_MARGIN_M",
              "AREA_FAR_M", "AREA_KEEP_NAMED")


class Refused(Exception):
    """Nothing was changed; ``code`` says why (``not_enforced``, ``exempt``, ``applied``, ``not_applied``,
    ``stale_plan``, ``busy``, ``unknown_plan``)."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code, self.detail = code, detail


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def thresholds() -> dict:
    return {k: getattr(config, k) for k in THRESHOLDS}


def folder(ws) -> Path:
    return Path(ws.root) / "valid_area"


def meta(st: State) -> dict:
    raw = st.meta_get(META)
    m = json.loads(raw) if raw else {}
    return {"applied": m.get("applied"), "restored": list(m.get("restored") or ()), "history": list(m.get("history") or ()),
            "checked": m.get("checked")}


def in_force(state_or_ws) -> dict | None:
    """The application in force (``meta(...)["applied"]``), else None. Read without a State (the recording lock's
    check, ``reconcile.hold``): a read-only look at the state's meta row."""
    if isinstance(state_or_ws, State):
        return meta(state_or_ws)["applied"]
    import sqlite3
    db = Path(state_or_ws.db)
    if not db.is_file():
        return None
    try:
        conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True, timeout=1.0)
        try:
            row = conn.execute("SELECT value FROM meta WHERE key=?", (META,)).fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return None
    return (json.loads(row[0]).get("applied") if row and row[0] else None)


def _meta_set(st: State, m: dict) -> None:
    st.meta_set(META, json.dumps(m, sort_keys=True))


def named_by_people(st: State) -> np.ndarray:
    """(n_det,) bool: the detections a person's statement names (any human evidence row, whatever became of it:
    answers, verdicts, cuts, labels, undone ones too). Kept from the mark only when ``config.AREA_KEEP_NAMED``."""
    named = np.zeros(st.n_det, bool)

    def walk(x):
        if isinstance(x, dict):
            if x.get("dets_z"):
                d = statement_dets(x)
                named[d[(d >= 0) & (d < st.n_det)]] = True
            for k, v in x.items():
                if k in ("dets", "seen", "except", "at", "others_seen", "person_seen") and isinstance(v, list):
                    for d in v:
                        if isinstance(d, int) and not isinstance(d, bool) and 0 <= d < st.n_det:
                            named[d] = True
                elif k in ("det", "a", "b", "at", "anchor", "first", "last") and isinstance(v, int) \
                        and not isinstance(v, bool):
                    if 0 <= v < st.n_det:
                        named[v] = True
                    continue
                if k != "context":
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    for row in st.statements(sources=HUMAN_SOURCES, statuses=None, exclude_kinds=()):
        walk(row.get("payload") or {})
    return named


# --------------------------------------------------------------------------- the area and the evidence
def resolve_area(st: State, store=None, data_root: Path | None = None) -> dict:
    """The area this recording may be held to: data_management's ``enforced_valid_area`` for the recording's
    calibration, as a verified local copy. ``Refused('not_enforced')`` with data_management's reason when nothing
    may be enforced (no site, a draft, another world frame)."""
    store = store if store is not None else dm_adapter.reader()
    cal = st.ws.source().get("calibration") or {}
    dataset = dm_adapter.dataset_id(st.ws.dataset)
    area = store.enforced_valid_area(dataset, cal.get("version"), base_version=cal.get("base_version"))
    if not dm_adapter.enforces(area):
        raise Refused("not_enforced", str(area.get("reason") or (area.get("frame_check") or {}).get("result")
                                          or area.get("status") or "no approved valid area"))
    desc = dm_adapter.materialize_valid_area(area, data_root if data_root is not None else Path(st.ws.root).parent)
    dm_adapter.valid_area_file(desc, store=store)
    return desc


def _ankles(kps: np.ndarray, boxes: np.ndarray, width: np.ndarray, height: np.ndarray) -> tuple:
    """de2's gates on the 2D pose (no geometry): (both ankles usable, legs seen, the robust shift in pixels)."""
    e = config.AREA_ANKLE_EDGE_PX
    bh = np.maximum(1.0, boxes[:, 3] - boxes[:, 1])
    ok = np.ones(len(kps), bool)
    for j in (15, 16):
        ok &= (kps[:, j, 2] >= config.AREA_ANKLE_CONF) & (kps[:, j, 0] > e) & (kps[:, j, 0] < width - e) \
            & (kps[:, j, 1] < height - e)
    legs = (kps[:, 15, 1] > kps[:, 13, 1]) & (kps[:, 16, 1] > kps[:, 14, 1]) \
        & (kps[:, 13, 2] >= config.AREA_KNEE_CONF) & (kps[:, 14, 2] >= config.AREA_KNEE_CONF) \
        & (np.minimum(kps[:, 15, 1], kps[:, 16, 1]) - kps[:, [11, 12], 1].mean(1) > config.AREA_LEGS_HIP_ANKLE * bh)
    shift = np.maximum(float(config.AREA_ROBUST_SHIFT_MIN_PX), config.AREA_ROBUST_SHIFT * bh)
    return ok, legs, shift


def gather(st: State, desc: dict, store=None, progress=None) -> dict:
    """The evidence of every live detection (not retired), as arrays of length ``st.n_det``: the state's own columns,
    de2's pose gates, the measured positions (``Geometry``), and data_management's classification of all three.
    Changes nothing. Slow on a large recording (minutes): ``plan`` keeps the result in the workspace's cache."""
    from data_engine.dataset import Dataset

    from .detstore import DetStore
    from .geometry3d import Geometry, calibration_path
    say = progress or (lambda *_: None)
    store = store if store is not None else dm_adapter.reader()
    ws, n = st.ws, st.n_det
    src = ws.source()
    flags, tl = np.asarray(st.flags).copy(), np.asarray(st.tracklet_of).copy()
    det = st.det
    cam, t = np.asarray(det["cam"]).astype(np.int64), np.asarray(det["t"]).astype(np.int64)
    live = np.flatnonzero((flags & RETIRED) == 0)
    dataset = Dataset.load(Path(src["dataset_json"]["path"]))
    names = list(det["cameras"])
    cams = [dataset.cameras[c] for c in names]
    if any(c.calibration_id is None for c in cams):
        raise Refused("not_enforced", "a camera of the recording has no calibration")
    ds = DetStore.of(ws, st)
    boxes, kps = np.zeros((len(live), 4), np.float32), np.zeros((len(live), 17, 3), np.float32)
    for lo in range(0, len(live), 200_000):
        b, k = ds.observations(live[lo:lo + 200_000])
        boxes[lo:lo + 200_000], kps[lo:lo + 200_000] = b[:, :4], k
    say(f"read {len(live)} detections")
    w = np.array([float(c.width) for c in cams])[cam[live]]
    h = np.array([float(c.height) for c in cams])[cam[live]]
    ankle_ok, legs, shift = _ankles(kps, boxes, w, h)
    # measured positions (for the inside guard only): the 3D of the identity at the instants this very detection is
    # one of its views
    g = Geometry.of(st)
    pos_of = np.full(n, -1, np.int64)
    joints, roots, views = [], [], []
    count = 0
    for r in st.identities():
        p = g.positions(r["id"])
        if not len(p):
            continue
        ok = p.measured
        for c in range(p.dets.shape[1]):
            d = p.dets[:, c]
            m = ok & (d >= 0)
            if not m.any():
                continue
            pos_of[d[m]] = count + np.arange(int(m.sum()))
            joints.append(p.joints[m])
            roots.append(p.root[m])
            views.append(p.n_views[m])
            count += int(m.sum())
    g.flush()
    say(f"measured positions for {count} detections")
    pos_index = np.flatnonzero(pos_of[live] >= 0)
    order = pos_of[live][pos_index]
    pj = np.concatenate(joints)[order] if count else np.zeros((0, 17, 3), np.float32)
    pr = np.concatenate(roots)[order] if count else np.zeros((0, 3), np.float32)
    pv = np.concatenate(views)[order] if count else np.zeros(0, np.int8)
    # the hips' floor estimate (identity-free): each live detection's mid-hip ray met at AREA_HIP_HEIGHT_M, as a
    # "position" classified with the identity positions and split off again below
    hip = hip_points(g, cam[live], live)
    hip_index = np.flatnonzero(np.isfinite(hip).all(axis=1))
    n_pos = len(pos_index)
    out = store.classify_detections(
        dm_adapter.valid_area_file(desc, store=store), desc["sha256"],
        calibration_path(src, Path(ws.root).parent),
        {"camera_ids": np.array([str(c.calibration_id) for c in cams]),
         "image_sizes": np.array([[int(c.width), int(c.height)] for c in cams]),
         "cam": cam[live].astype(np.int32), "boxes": boxes, "kps": kps, "ankle_ok": ankle_ok,
         "ankle_shift": shift.astype(np.float32), "ankle_height_m": np.float64(config.AREA_ANKLE_HEIGHT_M),
         "pos_index": np.r_[pos_index, hip_index].astype(np.int64),
         "pos_joints": np.concatenate([pj, np.full((len(hip_index), 17, 3), np.nan)]).astype(np.float32),
         "pos_root": np.concatenate([pr.reshape(-1, 3), hip[hip_index]]).astype(np.float32)}, ws.cache / "valid_area")
    say("classified by data_management")
    out = dict(out)
    hip_code, hip_sd = np.full(len(live), 3, np.int8), np.full(len(live), np.nan)
    hip_code[hip_index] = np.asarray(out["pos_code"])[n_pos:]
    hip_sd[hip_index] = np.asarray(out["pos_sd"])[n_pos:]
    for k in ("pos_code", "pos_sd", "pos_source"):
        out[k] = np.asarray(out[k])[:n_pos]
    return assemble(n, live, cam, t, tl, flags, ankle_ok, legs, pos_index, pv, out, boxes=boxes,
                    hip=(hip_code, hip_sd))


def hip_points(g, cam: np.ndarray, dets: np.ndarray) -> np.ndarray:
    """(n, 3) metres: where each detection's mid-hip ray (its own camera's, both hips seen; else one hip) reaches
    AREA_HIP_HEIGHT_M above the floor; NaN without a hip or for a ray that does not come down to that height."""
    from .geometry3d import BODY, INCH
    out = np.full((len(dets), 3), np.nan)
    hips = [int(np.flatnonzero(BODY == j)[0]) for j in (11, 12)]
    height = config.AREA_HIP_HEIGHT_M / INCH  # the calibration's units (inches)
    for c in np.unique(cam).tolist():
        sel = np.flatnonzero(cam == c)
        centre = np.asarray(g.cams[c].center, np.float64)
        for lo in range(0, len(sel), 100_000):
            s = sel[lo:lo + 100_000]
            rays, ok = g.body_rays_of(int(c), dets[s])
            r = sum(np.where(ok[:, k, None], rays[:, k].astype(np.float64), 0.0) for k in hips)
            m = ok[:, hips].sum(1) > 0
            r /= np.maximum(np.linalg.norm(r, axis=1), 1e-12)[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                depth = (height - centre[2]) / r[:, 2]
            m &= np.isfinite(depth) & (depth > 0)
            p = centre + depth[:, None] * r
            out[s[m]] = p[m] * INCH
    return out


def assemble(n, live, cam, t, tl, flags, ankle_ok, legs, pos_index, pos_views, out, boxes=None, hip=None) -> dict:
    """Evidence arrays of length ``n`` from the live rows' inputs and data_management's answer (``gather``; tests
    build the answer by hand)."""
    def full(v, fill, dtype=None):
        a = np.full((n,) + np.asarray(v).shape[1:], fill, dtype or np.asarray(v).dtype)
        a[live] = v
        return a

    ev = {"n": int(n), "live": full(np.ones(len(live), bool), False), "cam": np.asarray(cam), "t": np.asarray(t),
          "tl": np.asarray(tl), "flags": np.asarray(flags), "ankle_ok": full(ankle_ok, False),
          "legs": full(legs, False)}
    for k, fill in (("code", 3), ("outside_possible", False), ("exit_edge", -1), ("exit_edge_kind", -1),
                    ("aperture_fit", -1), ("aperture_fit_vertical", -1), ("aperture_fit_lateral", -1),
                    ("ankle_sd", np.nan), ("ankle_sd_near", np.nan), ("ankle_code", 3), ("ankle_code_near", 3),
                    ("ankle_resolved", 3)):
        ev[k] = full(out[k], fill)
    has = np.zeros(len(live), bool)
    has[pos_index] = True
    ev["has_pos"] = full(has, False)
    for k, fill in (("pos_code", 3), ("pos_sd", np.nan), ("pos_source", 0)):
        v = np.full(len(live), fill, np.asarray(out[k]).dtype)
        v[pos_index] = out[k]
        ev[k] = full(v, fill)
    v = np.zeros(len(live), np.int8)
    v[pos_index] = pos_views
    ev["pos_views"] = full(v, 0)
    ev["hip_code"] = full(hip[0] if hip is not None else np.full(len(live), 3, np.int8), 3)
    ev["hip_sd"] = full(hip[1] if hip is not None else np.full(len(live), np.nan), np.nan)
    if boxes is not None:
        ev["boxes"] = full(np.asarray(boxes, np.float32), 0)
    for k in ("geometry_version", "area_sha256", "units", "visibility"):
        ev[k] = str(out[k])
    ev["boundary_tolerance_m"] = float(out["boundary_tolerance_m"])
    ev["edge_kind"] = [str(x) for x in out["edge_kind"]]
    ev["edge_glazed"] = [int(x) for x in out["edge_glazed"]]
    ev["classes"] = {str(k): int(v) for k, v in zip(out["class_names"], out["class_codes"])}
    ev["apertures"] = {str(k): int(v) for k, v in zip(out["aperture_names"], out["aperture_codes"])}
    return ev


# --------------------------------------------------------------------------- the rule (pure)
def _rolling(order, starts_of, values, half: int, fn):
    """``fn`` over the rows within ``half`` places of each row in its tracklet (``order``: rows sorted by tracklet and
    time; ``starts_of``: per sorted row, its tracklet's first and last sorted position). ``values`` in sorted order."""
    m = len(order)
    cols = []
    pos = np.arange(m)
    for k in range(-half, half + 1):
        j = pos + k
        ok = (j >= starts_of[0]) & (j <= starts_of[1])
        cols.append(np.where(ok, values[np.clip(j, 0, m - 1)], np.nan))
    return fn(np.stack(cols, axis=1))


def decide(ev: dict, named: np.ndarray | None = None, restored=()) -> dict:
    """The detections to mark outside, from evidence arrays alone (no state, no geometry). Returns ``aside`` (n,) bool,
    ``evidence`` (n,) int8 (``EVIDENCE``; what qualified, also for the kept), ``kept`` (n,) int8 (``KEPT``; why a
    qualifying detection stays), ``vote`` and ``inside_nearby``."""
    n = ev["n"]
    C, A = ev["classes"], ev["apertures"]
    live, tl, t = ev["live"], ev["tl"], ev["t"]
    code = ev["code"]
    through = live & (code == C["depth_dependent"]) & ev["outside_possible"]
    pos_in = ev["has_pos"] & (ev["pos_code"] == C["inside"])
    # per-tracklet windows: the vote and the nearby inside position, over the tracklets that have a candidate
    vote = np.full(n, np.nan)
    near = np.zeros(n, bool)
    tls = np.unique(tl[through & (tl >= 0)])
    rows = np.flatnonzero(live & np.isin(tl, tls)) if len(tls) else np.zeros(0, np.int64)
    if len(rows):
        o = rows[np.lexsort((t[rows], tl[rows]))]
        key = tl[o]
        first = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1]
        last = np.r_[first[1:] - 1, len(o) - 1]
        seg = np.searchsorted(first, np.arange(len(o)), "right") - 1
        bounds = (first[seg], last[seg])
        half = int(config.AREA_VOTE_ROWS) // 2
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                med = _rolling(o, bounds, ev["ankle_sd"][o], half,
                               lambda x: np.where(np.isfinite(x).sum(1) >= config.AREA_VOTE_MIN,
                                                  np.nanmedian(x, axis=1), np.nan))
        vote[o] = med
        g = int(round(config.AREA_GUARD_S * config.SYNC_HZ))
        tt = t[o].astype(np.float64)
        inside_t = np.where(pos_in[o], tt, np.nan)

        def nearby(x):  # an inside position within the guard, by time
            return (np.abs(x - tt[:, None]) <= g).any(axis=1)
        near[o] = _rolling(o, bounds, inside_t, g, nearby)
    ray = live & (code == C["outside"])
    fit_v = ev["aperture_fit_vertical"]
    with np.errstate(invalid="ignore"):
        rule_r = through & (fit_v == A["fits"]) & ev["ankle_ok"] & ev["legs"] \
            & (ev["ankle_code"] == C["outside"]) & (ev["ankle_sd"] < -config.AREA_ANKLE_MARGIN_M) \
            & (ev["ankle_resolved"] == C["outside"]) \
            & (ev["ankle_code_near"] == C["outside"]) & (ev["ankle_sd_near"] < -config.AREA_ROBUST_MARGIN_M) \
            & np.isfinite(vote) & (vote < -config.AREA_VOTE_MARGIN_M)
        rule_r_unknown_fit = through & (fit_v == A["unknown"]) & ev["ankle_ok"] & ev["legs"] \
            & (ev["ankle_code"] == C["outside"]) & (ev["ankle_sd"] < -config.AREA_ANKLE_MARGIN_M) \
            & (ev["ankle_resolved"] == C["outside"]) \
            & (ev["ankle_code_near"] == C["outside"]) & (ev["ankle_sd_near"] < -config.AREA_ROBUST_MARGIN_M) \
            & np.isfinite(vote) & (vote < -config.AREA_VOTE_MARGIN_M)
    # the floor estimate: the detection's own cues (ankles' floor point when both ankles are seen, hips met at a
    # standing hip height), identity-free; an opening the box cannot pass through never carries it
    may = through & (fit_v != A["does_not_fit"])
    with np.errstate(invalid="ignore"):
        a = np.where(ev["ankle_ok"] & np.isin(ev["ankle_code"], (C["inside"], C["outside"], C["boundary"])),
                     ev["ankle_sd"], np.nan)
        hp = ev.get("hip_code")
        hs = ev.get("hip_sd")
        h = np.full(n, np.nan) if hp is None else \
            np.where(np.isin(hp, (C["inside"], C["outside"], C["boundary"])), hs, np.nan)
        fa, fh = np.isfinite(a), np.isfinite(h)
        est = np.where(fa & fh, np.fmax(a, h), np.where(fa, a, h))  # the more inside of the cues there are
        m1, m2 = config.AREA_FLOOR_MARGIN_M, config.AREA_FLOOR_SINGLE_MARGIN_M
        floor = may & np.where(fa & fh, (a < -m1) & (h < -m1), (fa | fh) & (est < -m2))
    # the stretch vote: the tracklet's estimates around the detection (inside rays far inside, outside rays far out)
    stretch_vote = np.full(n, np.nan)
    tls2 = np.unique(tl[may & (tl >= 0)])
    rows2 = np.flatnonzero(live & np.isin(tl, tls2)) if len(tls2) else np.zeros(0, np.int64)
    if len(rows2):
        o = rows2[np.lexsort((t[rows2], tl[rows2]))]
        key = tl[o]
        first = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1]
        last = np.r_[first[1:] - 1, len(o) - 1]
        seg = np.searchsorted(first, np.arange(len(o)), "right") - 1
        x = np.where(code[o] == C["inside"], 3.0, np.where(code[o] == C["outside"], -3.0, est[o]))
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                stretch_vote[o] = _rolling(o, (first[seg], last[seg]), x, int(config.AREA_VOTE_ROWS) // 2,
                                           lambda w: np.where(np.isfinite(w).sum(1) >= config.AREA_VOTE_MIN,
                                                              np.nanmedian(w, axis=1), np.nan))
    with np.errstate(invalid="ignore"):
        ms = config.AREA_STRETCH_MARGIN_M
        stretch = may & (stretch_vote < -ms) & ~(est > ms)
    evidence = np.zeros(n, np.int8)
    evidence[stretch] = STRETCH
    evidence[floor] = FLOOR
    evidence[rule_r] = RULE_R
    evidence[ray] = RAY_OUTSIDE
    q = evidence > 0
    kept = np.zeros(n, np.int8)
    # the keeping guards, weakest first so that the strongest reason is the one recorded
    aside = q.copy()
    window = np.array([k == "window" for k in ev["edge_kind"]] + [False])[ev["exit_edge"]]
    inside_tl = np.zeros(int(tl.max(initial=-1)) + 2, bool)
    has_in = live & (tl >= 0) & (pos_in | (code == C["inside"]))
    inside_tl[tl[has_in]] = True
    w = q & window & (tl >= 0) & inside_tl[np.maximum(tl, 0)]
    with np.errstate(invalid="ignore"):
        far = (evidence == RAY_OUTSIDE) | (est < -config.AREA_FAR_M)  # own evidence far outside: no guard but a person's
    nb = q & near & ~far
    kept[w] = K_WINDOW
    kept[nb] = K_INSIDE_NEARBY
    if restored is not None and len(restored):
        r = np.zeros(n, bool)
        r[np.asarray(list(restored), np.int64)] = True
        kept[q & r] = K_RESTORED
    if named is not None:
        kept[q & named] = K_HUMAN
    aside &= kept == 0
    # short runs: consecutive outside detections of a tracklet (in its time order), next to a kept one
    rows = np.flatnonzero(live & (tl >= 0) & np.isin(tl, np.unique(tl[aside & (tl >= 0)])))
    if len(rows):
        o = rows[np.lexsort((t[rows], tl[rows]))]
        a, key = aside[o], tl[o]
        cut = np.r_[True, (key[1:] != key[:-1]) | (a[1:] != a[:-1])]
        run = np.cumsum(cut) - 1
        length = np.bincount(run)
        tstart = np.r_[True, key[1:] != key[:-1]]
        tid = np.cumsum(tstart) - 1
        tlen = np.bincount(tid)
        short = a & (length[run] < config.AREA_MIN_RUN) & (length[run] < tlen[tid]) & ~far[o]
        kept[o[short]] = K_SHORT_RUN
        aside[o[short]] = False
    return {"aside": aside, "evidence": evidence, "kept": kept, "vote": vote, "inside_nearby": near,
            "rule_r_unknown_fit": rule_r_unknown_fit & ~q, "estimate": est, "stretch_vote": stretch_vote}


def summarize(st: State, ev: dict, dec: dict, named: np.ndarray) -> dict:
    """The plan's counts (what a person reads before applying)."""
    aside, evidence, kept, tl, cam = dec["aside"], dec["evidence"], dec["kept"], ev["tl"], ev["cam"]
    cams = list(st.det["cameras"])
    usable = ev["live"] & ((ev["flags"] & OUT) == 0)
    C = ev["classes"]

    def by_evidence(m):
        return {name: int((m & (evidence == k)).sum()) for k, name in EVIDENCE.items()}

    s = {"detections": int(st.n_det), "live": int(ev["live"].sum()), "usable": int(usable.sum()),
         "marked_outside": int(aside.sum()), "marked_outside_usable": int((aside & usable).sum()),
         "share_of_usable": round(float((aside & usable).sum() / max(1, usable.sum())), 5),
         "by_evidence": by_evidence(aside),
         "by_camera": {cams[c]: {"marked_outside": int((aside & (cam == c)).sum()), **by_evidence(aside & (cam == c))}
                       for c in range(len(cams))},
         "ray_classes": {k: int((ev["live"] & (ev["code"] == v)).sum()) for k, v in C.items()},
         "depth_dependent_outside_possible": int((ev["live"] & (ev["code"] == C["depth_dependent"])
                                                  & ev["outside_possible"]).sum()),
         "visibility": ev["visibility"]}
    openings = {}
    for e in np.unique(ev["exit_edge"][aside]).tolist():
        m = aside & (ev["exit_edge"] == e)
        label = "none" if e < 0 else f"edge {e} ({ev['edge_kind'][e]}" + \
            (", glazed" if ev["edge_glazed"][e] == 1 else "") + ")"
        openings[label] = {"marked_outside": int(m.sum()), **by_evidence(m),
                           "by_camera": {cams[c]: int((m & (cam == c)).sum()) for c in range(len(cams))
                                         if (m & (cam == c)).any()}}
    s["by_opening"] = openings
    q = evidence > 0
    s["kept"] = {name: {"detections": int((q & (kept == k)).sum()), **by_evidence(q & (kept == k))}
                 for k, name in KEPT.items()}
    s["human_named"] = {"detections": int(named.sum()), "would_have_qualified": int((q & named).sum()),
                        **{f"qualified_{k}": v for k, v in by_evidence(q & named).items()}}
    s["rule_r_but_fit_unknown_kept"] = int(dec["rule_r_unknown_fit"].sum())
    s["not_in_a_tracklet"] = int((aside & (tl < 0)).sum())
    # tracklets and identities
    in_tl = aside & (tl >= 0)
    hit = np.unique(tl[in_tl])
    vis = ev["live"] & (tl >= 0) & ((ev["flags"] & HIDDEN) == 0)
    size = np.bincount(tl[vis], minlength=int(tl.max(initial=0)) + 1)
    gone = np.bincount(tl[in_tl], minlength=len(size))
    wholly = hit[gone[hit] == size[hit]]
    partly = hit[gone[hit] < size[hit]]
    s["tracklets"] = {"touched": int(len(hit)), "wholly": int(len(wholly)),
                      "wholly_detections": int(gone[wholly].sum()), "partly": int(len(partly)),
                      "partly_outside": int(gone[partly].sum()),
                      "partly_kept": int((size[partly] - gone[partly]).sum())}
    ok_now = np.bincount(tl[usable & (tl >= 0)], minlength=len(size))
    ok_gone = np.bincount(tl[in_tl & usable], minlength=len(size))
    disappear, lose, big_lose, big_lost = 0, 0, 0, 0
    floor = config.PEOPLE_MIN_CLEAR
    largest = []
    for r in st.identities():
        ts = np.asarray(st.tracklets_of(r["id"]), np.int64)
        ts = ts[ts < len(size)]
        g = int(ok_gone[ts].sum())
        if not g:
            continue
        left = int(ok_now[ts].sum()) - g
        lose += 1
        disappear += left == 0
        if r["n_clear"] >= floor:
            big_lose += 1
            big_lost += g
        largest.append({"identity": int(r["id"]), "label": r.get("label"), "detections": int(ok_now[ts].sum()),
                        "marked_outside": g, "disappears": left == 0, "people_page": r["n_clear"] >= floor})
    largest.sort(key=lambda x: -x["marked_outside"])
    s["identities"] = {"total": len(st.identities()), "lose_detections": lose, "disappear": int(disappear),
                       "people_page": {"min_clear": floor, "lose_detections": big_lose, "detections_lost": big_lost},
                       "largest": largest[:30]}
    s["largest_tracklets"] = [{"tracklet": int(x), "camera": cams[int(cam[np.flatnonzero(in_tl & (tl == x))[0]])],
                               "marked_outside": int(gone[x]), "of": int(size[x])}
                              for x in hit[np.argsort(-gone[hit], kind="stable")][:30].tolist()]
    return s


# --------------------------------------------------------------------------- plan / apply / undo
def _det_digest(st: State) -> str:
    h = hashlib.sha256()
    for k in ("cam", "frame", "idx", "gen", "store"):
        h.update(np.ascontiguousarray(st.det[k]).tobytes())
    return h.hexdigest()


def _evidence_cache(st: State, desc: dict, store, progress) -> dict:
    src = st.ws.source()
    key = hashlib.sha256(json.dumps({
        "area": desc["sha256"], "calibration": (src.get("calibration") or {}).get("sha256"),
        "dets": _det_digest(st), "t": hashlib.sha256(np.ascontiguousarray(st.det["t"]).tobytes()).hexdigest(),
        "tl": hashlib.sha256(np.ascontiguousarray(st.tracklet_of).tobytes()).hexdigest(),
        "flags": hashlib.sha256(np.ascontiguousarray(st.flags).tobytes()).hexdigest(),
        "edges": st.version(), "pose": {k: getattr(config, k) for k in THRESHOLDS[:9]},
        "hip_height": config.AREA_HIP_HEIGHT_M, "format": 2,
    }, sort_keys=True).encode()).hexdigest()[:20]
    path = st.ws.cache / "valid_area" / f"evidence_{key}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as z:
            ev = {k: z[k] for k in z.files if k != "scalars"}
            ev.update(json.loads(str(z["scalars"])))
        (progress or (lambda *_: None))(f"evidence from the cache ({path.name})")
        return ev
    ev = gather(st, desc, store=store, progress=progress)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v for k, v in ev.items() if isinstance(v, np.ndarray)}
    scalars = {k: v for k, v in ev.items() if not isinstance(v, np.ndarray)}
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, scalars=json.dumps(scalars), **arrays)
    os.replace(tmp, path)
    return ev


def plan(st: State, store=None, progress=None) -> dict:
    """What an application would mark outside now. Writes ``<workspace>/valid_area/plan_<id>.npz`` (the detections, their
    evidence, what was kept and why) and ``plan_<id>.json`` (the pins and the counts); changes no state. Refused while
    an application is in force (undo it first) or when nothing may be enforced."""
    m = meta(st)
    if m["applied"]:
        raise Refused("applied", f"an application is in force (statement {m['applied']['evidence']}): undo it first")
    desc = resolve_area(st, store=store)
    ev = _evidence_cache(st, desc, store, progress)
    named = named_by_people(st)
    dec = decide(ev, named if config.AREA_KEEP_NAMED else None, m["restored"])
    src = st.ws.source()
    pinned = {"area": {k: desc.get(k) for k in ("site", "version", "sha256", "status", "approval", "units",
                                               "boundary_tolerance")},
              "calibration": {k: (src.get("calibration") or {}).get(k) for k in ("version", "sha256", "base_version")},
              "geometry_version": ev["geometry_version"], "thresholds": thresholds(), "det_digest": _det_digest(st)}
    dets = np.flatnonzero(dec["aside"]).astype(np.int64)
    ident = hashlib.sha256(json.dumps(pinned, sort_keys=True, default=str).encode() + dets.tobytes()).hexdigest()[:12]
    out = {"plan": ident, "recording": st.ws.dataset, "made_at": _now(), **pinned, "pins": pins(st, desc),
           "summary": summarize(st, ev, dec, named)}
    d = folder(st.ws)
    d.mkdir(parents=True, exist_ok=True)
    q = np.flatnonzero(dec["evidence"] > 0)
    extra = {"boxes": ev["boxes"][q]} if "boxes" in ev else {}
    np.savez(d / f"plan_{ident}.npz", dets=dets, qualified=q, evidence=dec["evidence"][q], kept=dec["kept"][q],
             exit_edge=ev["exit_edge"][q], cam=ev["cam"][q], t=ev["t"][q], tl=ev["tl"][q],
             ankle_sd=ev["ankle_sd"][q], pos_sd=ev["pos_sd"][q], vote=dec["vote"][q], **extra)
    (d / f"plan_{ident}.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out


def load_plan(ws, ident: str) -> tuple[dict, dict]:
    d = folder(ws)
    if not (d / f"plan_{ident}.json").is_file() or not (d / f"plan_{ident}.npz").is_file():
        raise Refused("unknown_plan", f"no plan {ident} in {d}")
    with np.load(d / f"plan_{ident}.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return json.loads((d / f"plan_{ident}.json").read_text(encoding="utf-8")), arrays


@contextlib.contextmanager
def released(ws, by: str, what: str):
    """Ask a serving process to let go of the recording while its state is written from here, with the pipeline's
    marker (pipeline README: ``pipeline/rebuild.json`` -> the server closes the recording, writes
    ``released.json`` and answers 409 ``recording.preparing`` until the marker goes). The server then opens the
    state again from the files: it never serves a state it did not see change. ``Refused('busy')`` when a pipeline
    run, a reset or another marker holds the recording."""
    from .pipeline import core
    pdir = Path(ws.root) / "pipeline"
    if (pdir / core.REBUILD).exists() or (pdir / "run.lock").exists():
        raise Refused("busy", "a pipeline run, a reset or another writer holds the recording")
    made = not pdir.is_dir()
    pdir.mkdir(parents=True, exist_ok=True)
    asked = core.now()
    core.write_json(pdir / core.REBUILD, {"since": asked, "pid": os.getpid(), "stage": what, "by": by})
    try:
        answered = None
        wait = time.time() + 3 * float(config.PIPELINE_RELEASE_CHECK_S)
        while time.time() < wait:
            rel = core.read_json(pdir / core.RELEASED) or {}
            if rel.get("at", "") >= asked:
                answered = rel
                break
            time.sleep(0.2)
        yield answered
    finally:
        (pdir / core.REBUILD).unlink(missing_ok=True)
        (pdir / core.RELEASED).unlink(missing_ok=True)
        if made:
            with contextlib.suppress(OSError):
                pdir.rmdir()


def _reject(st: State, dets: np.ndarray, author: str, context: dict):
    return st.reject(dets=dets, reason=REASON, author=author, source=SOURCE, context=context)


def apply(st: State, ident: str, author: str, backup_root: Path | None = None, backup: bool = True,
          store=None, holding: str | None = None) -> dict:
    """Mark the detections of plan ``ident``: a backup (``backup``), then ONE machine statement. Restored detections
    (and, with ``AREA_KEEP_NAMED``, those a person named since the plan) are left out (never a refusal: people keep
    working). Refused when the site setting exempts the recording, unless the area is still the approved one the plan
    pins and the detections and calibration are the plan's, and while an application is in force or another operation
    holds the recording (``holding``: the id of this process's own ``reconcile.hold`` the caller is inside)."""
    from . import reconcile
    if st.ws.dataset in config.valid_area_exempt():
        raise Refused("exempt", f"the site setting valid_area_exempt names {st.ws.dataset}")
    m = meta(st)
    if m["applied"]:
        raise Refused("applied", f"an application is in force (statement {m['applied']['evidence']})")
    p, arrays = load_plan(st.ws, ident)
    if p["det_digest"] != _det_digest(st):
        raise Refused("stale_plan", "the recording's detections changed since the plan")
    src = st.ws.source()
    if (src.get("calibration") or {}).get("sha256") != p["calibration"]["sha256"]:
        raise Refused("stale_plan", "the recording's calibration changed since the plan")
    desc = resolve_area(st, store=store)  # still approved, the calibration still in its frame (else not_enforced)
    if (desc.get("version"), desc.get("sha256")) != (p["area"]["version"], p["area"]["sha256"]):
        raise Refused("stale_plan", f"the enforced area is {desc.get('version')} now; the plan was made with "
                                    f"{p['area']['version']}")
    marker = reconcile.is_locked(st)
    if marker is not None and not (holding and marker.get("id") == holding and marker.get("pid") == os.getpid()):
        raise Refused("busy", f"locked by {marker.get('what', 'an operation')}")
    dets = arrays["dets"].astype(np.int64)
    flags = np.asarray(st.flags)
    drop = np.isin(dets, np.asarray(m["restored"], np.int64)) | ((flags[dets] & RETIRED) != 0)
    if config.AREA_KEEP_NAMED:
        drop |= named_by_people(st)[dets]
    left_out, dets = int(drop.sum()), dets[~drop]
    if not len(dets):
        raise Refused("stale_plan", "nothing of the plan is left to mark")
    saved = None
    if backup:
        root = Path(backup_root) if backup_root else Path(st.ws.root).parent / "_backups"
        target = root / f"{Path(st.ws.root).name}.before_valid_area-{time.strftime('%Y%m%d-%H%M%S')}"
        copy, _fp, _rows = reconcile.snapshot(st, target)
        shutil.rmtree(copy.cache, ignore_errors=True)
        saved = str(copy.root)
    before = {"identities": len(st.identities())}
    context = {"valid_area": {"plan": ident, "area": p["area"], "calibration": p["calibration"],
                              "geometry_version": p["geometry_version"], "thresholds": p["thresholds"],
                              "by_evidence": p["summary"]["by_evidence"], "left_out_since_plan": left_out}}
    outcome = _reject(st, dets, author, context)
    eid = int(outcome.evidence_id)
    applied = {"evidence": eid, "plan": ident, "at": _now(), "by": author, "detections": int(len(dets)),
               "left_out_since_plan": left_out, "backup": saved, "area": p["area"], "calibration": p["calibration"],
               "geometry_version": p["geometry_version"], "pins": pins(st, desc)}
    m["applied"], m["checked"] = applied, None
    m["history"].append({"what": "apply", **{k: applied[k] for k in ("evidence", "plan", "at", "by", "detections")}})
    _meta_set(st, m)
    return {**applied, "status": outcome.status, "identities_before": before["identities"],
            "identities_after": len(st.identities())}


def undo(st: State, author: str, why: str | None = None) -> dict:
    """Retract the application in force: every flag, tracklet statistic and identity is as before it. ``why`` (an
    automatic undo: what it was undone for) goes into the statement's context and the history."""
    m = meta(st)
    if not m["applied"]:
        raise Refused("not_applied", "no application is in force")
    eid = int(m["applied"]["evidence"])
    ctx = {"undo": eid, **({"why": why} if why else {})}
    outcome = st.retract(eid, author, source=SOURCE, context={"valid_area": ctx})
    left = int(len(st.hidden_dets()))
    m["history"].append({"what": "undo", "evidence": eid, "at": _now(), "by": author, **({"why": why} if why else {})})
    m["applied"], m["checked"] = None, None
    _meta_set(st, m)
    return {"retracted": eid, "status": outcome.status, "still_outside": left,
            "identities_after": len(st.identities())}


def listing(st: State) -> dict:
    """What is marked outside now: the application, and per tracklet the hidden and the shown detections."""
    m = meta(st)
    hidden = st.hidden_dets()
    tl, cam, t = np.asarray(st.tracklet_of), np.asarray(st.det["cam"]), np.asarray(st.det["t"])
    cams = list(st.det["cameras"])
    rows = []
    for x in np.unique(tl[hidden]).tolist():
        d = hidden[tl[hidden] == x]
        rows.append({"tracklet": int(x) if x >= 0 else None, "camera": cams[int(cam[d[0]])], "marked_outside": int(len(d)),
                     "shown": int(len(st.dets_of(x))) if x >= 0 else 0,
                     "t0": int(t[d].min()), "t1": int(t[d].max()), "first": int(d[0])})
    rows.sort(key=lambda r: -r["marked_outside"])
    return {"applied": m["applied"], "restored": len(m["restored"]), "marked_outside": int(len(hidden)),
            "by_camera": {cams[c]: int((cam[hidden] == c).sum()) for c in range(len(cams))}, "tracklets": rows,
            "history": m["history"]}


def restore(st: State, author: str, dets=(), tracklets=()) -> dict:
    """Detections (or every outside detection of whole tracklets) come back and are never marked outside again: the
    application is retracted and stated again without them (two machine statements; the plan's pins are kept)."""
    m = meta(st)
    if not m["applied"]:
        raise Refused("not_applied", "no application is in force")
    hidden = st.hidden_dets()
    tl = np.asarray(st.tracklet_of)
    back = set(int(d) for d in dets) | set(hidden[np.isin(tl[hidden], np.asarray(list(tracklets), np.int64))].tolist())
    back &= set(hidden.tolist())
    if not back:
        return {"restored": 0, "marked_outside": int(len(hidden))}
    old = m["applied"]
    keep = np.asarray(sorted(set(hidden.tolist()) - back), np.int64)
    st.retract(int(old["evidence"]), author, source=SOURCE, context={"valid_area": {"restore": sorted(back)[:50]}})
    m["restored"] = sorted(set(m["restored"]) | back)
    m["history"].append({"what": "restore", "detections": len(back), "at": _now(), "by": author})
    m["applied"] = None
    if len(keep):
        ctx = {"valid_area": {"plan": old["plan"], "area": old["area"], "calibration": old["calibration"],
                              "geometry_version": old["geometry_version"], "after_restore_of": old["evidence"]}}
        outcome = _reject(st, keep, author, ctx)
        m["applied"] = {**old, "evidence": int(outcome.evidence_id), "detections": int(len(keep)), "at": _now(),
                        "by": author}
    _meta_set(st, m)
    return {"restored": len(back), "marked_outside": int(len(st.hidden_dets())),
            "statement": (m["applied"] or {}).get("evidence")}


# --------------------------------------------------------------------------- refresh: default on, kept up to date
def enforcement(st: State, store=None) -> tuple[dict | None, str | None]:
    """(the area this recording is held to, None) or (None, why it is held to none): exempt by the site setting
    ``valid_area_exempt``, or data_management enforces nothing for it (no site, a draft, another world frame). An
    unreachable data_management raises ``dm_adapter.StoreError`` (never read as "no area")."""
    if st.ws.dataset in config.valid_area_exempt():
        return None, "exempt (the site setting valid_area_exempt names it)"
    try:
        return resolve_area(st, store=store), None
    except Refused as exc:
        return None, f"not enforced: {exc.detail}"


def _t_digest(st: State) -> str:
    return hashlib.sha256(np.ascontiguousarray(st.det["t"]).tobytes()).hexdigest()


def pins(st: State, desc: dict) -> dict:
    """What a plan made now would be made with, read without making it: the area (version, sha256), the calibration
    (sha256), data_management's geometry version, the thresholds, ``RULE_VERSION``, the detections (``_det_digest``)
    and their instants. A mark in force made with the same pins is up to date."""
    cal = st.ws.source().get("calibration") or {}
    return {"area": {"version": desc.get("version"), "sha256": desc.get("sha256")}, "calibration": cal.get("sha256"),
            "geometry_version": str(desc.get("geometry_version")), "thresholds": thresholds(), "rule": RULE_VERSION,
            "det_digest": _det_digest(st), "instants": _t_digest(st)}


def last_pins(st: State, m: dict | None = None) -> dict | None:
    """The pins of the application in force, else of the last refresh whose plan marked nothing; None when there is
    neither. An application made before pins were recorded is read from its plan file (instants unknown: not
    compared)."""
    m = meta(st) if m is None else m
    a = m["applied"]
    if a is None:
        return (m.get("checked") or {}).get("pins")
    if a.get("pins"):
        return a["pins"]
    try:
        p, _ = load_plan(st.ws, a["plan"])
    except Refused:
        return None
    return {"area": {"version": (a.get("area") or {}).get("version"), "sha256": (a.get("area") or {}).get("sha256")},
            "calibration": (a.get("calibration") or {}).get("sha256"), "geometry_version": str(a.get("geometry_version")),
            "thresholds": p.get("thresholds"), "rule": 1, "det_digest": p.get("det_digest"), "instants": None}


def stale_pins(last: dict | None, fresh: dict) -> list:
    """The pins that differ (all of them when there is nothing to compare with)."""
    if last is None:
        return sorted(fresh)
    return sorted(k for k in fresh if not (k == "instants" and last.get(k) is None) and last.get(k) != fresh[k])


def refresh(st: State, by: str = AUTOMATIC, store=None, backup: bool = False, backup_root: Path | None = None,
            before_write=None, holding: str | None = None, progress=None, why: str = "refresh",
            previous: dict | None = None) -> dict:
    """Bring the recording's mark up to date (module docstring): nothing when it is; else undo the mark in force,
    plan, apply (``by`` is the author, ``backup`` as ``apply``). An exempt or unenforceable recording loses a mark in
    force. ``before_write()`` is called once before the first write (a caller's release of a serving process).
    Never raises for what can go wrong on the way: the answer's ``action`` is ``none``, ``undone``, ``applied``,
    ``nothing_to_mark`` or ``failed`` (``error``; ``unmarked`` says whether a mark was undone and not stated again).
    ``stale`` names the pins that moved, against ``previous`` (a lifted mark's) when nothing is in force."""
    out: dict = {"recording": st.ws.dataset}
    write = before_write or (lambda: None)
    try:
        desc, reason = enforcement(st, store)
    except Exception as exc:  # data_management unreachable: nothing is known, nothing is changed
        return {**out, "action": "failed", "error": f"{type(exc).__name__}: {exc}"[:500], "unmarked": False,
                "in_force": meta(st)["applied"]}
    m = meta(st)
    applied = m["applied"]
    if desc is None:
        out.update(enforced=False, reason=reason)
        if not applied:
            return {**out, "action": "none", "in_force": None}
        try:
            write()
            return {**out, "action": "undone", "undone": undo(st, by, why=f"{why}: {reason}"), "in_force": None}
        except Exception as exc:
            now_in_force = meta(st)["applied"]
            return {**out, "action": "failed", "error": f"{type(exc).__name__}: {exc}"[:500],
                    "unmarked": now_in_force is None, "in_force": now_in_force}
    fresh = pins(st, desc)
    last = last_pins(st, m)
    stale = stale_pins(last, fresh)
    out.update(enforced=True, area=f"{desc.get('site')}/{desc.get('version')}")
    if not stale:
        return {**out, "action": "none", "up_to_date": True, "in_force": applied}
    out["stale"] = stale_pins(previous, fresh) if last is None and previous else stale
    undone = None
    try:
        write()
        if applied:
            undone = undo(st, by, why=f"{why}: {', '.join(stale)} changed")
        p = plan(st, store=store, progress=progress)
        out["plan"] = p["plan"]
        if not p["summary"]["marked_outside"]:
            m = meta(st)
            m["checked"] = {"pins": fresh, "plan": p["plan"], "at": _now()}
            _meta_set(st, m)
            return {**out, "action": "nothing_to_mark", "undone": undone, "in_force": None}
        a = apply(st, p["plan"], by, backup=backup, backup_root=backup_root, store=store, holding=holding)
        return {**out, "action": "applied", "undone": undone, "detections": a["detections"],
                "identities_before": a["identities_before"], "identities_after": a["identities_after"],
                "backup": a.get("backup"), "in_force": meta(st)["applied"]}
    except Exception as exc:
        now_in_force = meta(st)["applied"]
        return {**out, "action": "failed", "error": f"{type(exc).__name__}: {exc}"[:500], "undone": undone,
                "unmarked": now_in_force is None, "in_force": now_in_force}


def lift(st: State, by: str, what: str) -> dict | None:
    """Inside the recording lock of an operation that changes what the mark was decided on (re-detection,
    recalibration, a pipeline change), before it changes anything: undo the mark in force (``AUTOMATIC``). Returns
    the undo (None when nothing was in force). ``settle`` states it again at the end."""
    applied = meta(st)["applied"]
    if not applied:
        return None
    return {**undo(st, AUTOMATIC, why=f"lifted for {what} by {by}"), "pins": last_pins(st, {"applied": applied})}


class lifting:
    """``with valid_area.lifting(st, by, what) as va:`` around an operation that changes what the mark was decided on:
    ``va.lift()`` inside its lock before it changes anything, ``va.settle(hold_id)`` at its end, still inside the lock.
    When the operation fails after the lift, the recording is left unmarked (its own rollback keeps it consistent):
    the exception says so (a note) and the log too; ``refresh`` states the mark again."""

    def __init__(self, st: State, by: str, what: str):
        self.st, self.by, self.what, self.lifted = st, by, what, None

    def __enter__(self):
        return self

    def lift(self) -> dict | None:
        self.lifted = lift(self.st, self.by, self.what)
        return self.lifted

    def settle(self, holding: str | None) -> dict:
        return settle(self.st, self.by, self.what, holding, self.lifted)

    def __exit__(self, kind, exc, tb):
        if exc is not None and self.lifted is not None:
            try:
                unmarked = meta(self.st)["applied"] is None
            except Exception:
                unmarked = True
            if unmarked:
                import logging
                text = (f"the valid area's mark of {self.st.ws.dataset} was undone for this {self.what} and is not "
                        f"stated again: the recording is unmarked; `de2 valid-area {self.st.ws.dataset} --refresh` "
                        f"states it again")
                if hasattr(exc, "add_note"):
                    exc.add_note(text)
                logging.getLogger(__name__).warning(text)
        return False


def settle(st: State, by: str, what: str, holding: str | None = None, lifted: dict | None = None) -> dict:
    """At the end of such an operation, still inside its lock (``holding``: its ``reconcile.hold`` id): ``refresh``.
    Never raises: a failure leaves the recording unmarked (consistent) and is in the answer and the log."""
    import logging
    r = refresh(st, AUTOMATIC, holding=holding, why=f"after {what} by {by}", previous=(lifted or {}).get("pins"))
    r["lifted"] = (lifted or {}).get("retracted")
    if r["action"] == "failed":
        logging.getLogger(__name__).warning("valid area of %s not stated again after %s: %s", st.ws.dataset, what,
                                            r.get("error"))
    return r


# --------------------------------------------------------------------------- contact sheets (for the developer)
def sheets(st: State, ident: str, out_dir: Path, per_group: int = 8, seed: int = 0, read=None, progress=None) -> dict:
    """Contact sheets of a plan, for judging it by eye: per camera and deciding evidence a sample of what would be set
    aside, the cases nearest the area's edge, the largest outside tracklets (four images each), a sample of what
    each guard kept and, per person of the People page who loses images, a sample of them (identity numbers as at the
    plan: make the sheets before applying it). One JPEG per group in ``out_dir`` (each cell: the detection enlarged, and the whole frame with
    its box) and ``index.json``. Frames are read one at a time, in camera and frame order."""
    import cv2

    p, a = load_plan(st.ws, ident)
    say = progress or (lambda *_: None)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cams = list(st.det["cameras"])
    q, evidence, kept, cam, tl = a["qualified"], a["evidence"], a["kept"], a["cam"], a["tl"]
    aside = np.isin(q, a["dets"])
    rng = np.random.default_rng(seed)

    def pick(mask, k):
        i = np.flatnonzero(mask)
        return np.sort(rng.choice(i, size=min(k, len(i)), replace=False)) if len(i) else i

    groups: dict[str, np.ndarray] = {}
    for c, name in enumerate(cams):
        for k, ename in EVIDENCE.items():
            i = pick(aside & (cam == c) & (evidence == k), per_group)
            if len(i):
                groups[f"outside_{name}_{ename}"] = i
    sd = np.where(evidence == RULE_R, a["ankle_sd"], np.nan)
    near = np.flatnonzero(aside & np.isfinite(sd))
    groups["nearest_the_edge"] = near[np.argsort(-sd[near], kind="stable")][:3 * per_group]
    big = [r["tracklet"] for r in p["summary"]["largest_tracklets"][:2 * per_group]]
    rows = []
    for x in big:
        i = np.flatnonzero(aside & (tl == x))
        i = i[np.argsort(a["t"][i], kind="stable")]
        rows.append(i[np.unique(np.linspace(0, len(i) - 1, min(4, len(i))).round().astype(int))])
    if rows:
        groups["largest_tracklets"] = np.concatenate(rows)
    for k, name in KEPT.items():
        i = pick((evidence > 0) & (kept == k), per_group)
        if len(i):
            groups[f"kept_{name}"] = i
    # the People page's people who lose images (identity numbers as at the plan: make the sheets before applying)
    for r in [r for r in p["summary"]["identities"]["largest"] if r.get("people_page")][:per_group]:
        try:
            mine = np.asarray(st.tracklets_of(int(r["identity"])), np.int64)
        except KeyError:
            continue
        i = pick(aside & np.isin(tl, mine), per_group)
        if len(i):
            groups[f"person_{int(r['identity'])}"] = i
    want = np.unique(np.concatenate(list(groups.values()))) if groups else np.zeros(0, np.int64)
    dets = q[want]
    frame = np.asarray(st.det["frame"])[dets]
    if read is None:
        from .web.images import Source
        source = Source(st.ws)
        read = source.image
    boxes = a["boxes"][want] if "boxes" in a else None
    if boxes is None:
        from .detstore import DetStore
        boxes = DetStore.of(st.ws, st).observations(dets)[0][:, :4]
    cells = {}
    order = np.lexsort((frame, cam[want]))
    for n_done, j in enumerate(order.tolist()):
        i = int(want[j])
        try:
            img = read(cams[int(cam[i])], int(frame[j]))
        except Exception as exc:  # a frame that cannot be read is a grey cell, said in the index
            cells[i] = None
            say(f"frame unreadable: {cams[int(cam[i])]} {int(frame[j])} ({exc})")
            continue
        x1, y1, x2, y2 = [float(v) for v in boxes[j]]
        h, w = img.shape[:2]
        side = max(160.0, 2.2 * max(x2 - x1, y2 - y1))
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        ax, ay = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        bx, by = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
        crop = img[ay:by, ax:bx].copy()
        cv2.rectangle(crop, (int(x1 - ax), int(y1 - ay)), (int(x2 - ax), int(y2 - ay)), (0, 255, 255), 1)
        s = 300.0 / max(crop.shape[:2])
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))))
        zoom = np.full((300, 300, 3), 40, np.uint8)
        zoom[:crop.shape[0], :crop.shape[1]] = crop
        whole = cv2.resize(img, (400, 300))
        fx, fy = 400.0 / w, 300.0 / h
        cv2.rectangle(whole, (int(x1 * fx) - 2, int(y1 * fy) - 2), (int(x2 * fx) + 2, int(y2 * fy) + 2),
                      (0, 255, 255), 2)
        cell = np.full((340, 704, 3), 20, np.uint8)
        cell[:300, :300], cell[:300, 302:702] = zoom, whole
        why = EVIDENCE.get(int(evidence[i]), "?") + ("" if aside[i] else f" KEPT {KEPT.get(int(kept[i]), '')}")
        edge = int(a["exit_edge"][i])
        text = f"det {int(q[i])} tl {int(tl[i])} {cams[int(cam[i])]} t {int(a['t'][i]) / config.SYNC_HZ:.1f}s"
        text2 = f"{why} edge {edge}" + (f" sd {sd[i]:.2f} m" if np.isfinite(sd[i]) else "")
        cv2.putText(cell, text, (4, 316), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(cell, text2, (4, 334), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 220, 255), 1, cv2.LINE_AA)
        cells[i] = cell
        if n_done % 25 == 0:
            say(f"frames {n_done + 1}/{len(order)}")
    index = {"plan": ident, "groups": {}}
    for name, idx in groups.items():
        tiles = [cells.get(int(i)) if cells.get(int(i)) is not None else np.full((340, 704, 3), 90, np.uint8)
                 for i in idx.tolist()]
        cols = 2
        while len(tiles) % cols:
            tiles.append(np.full((340, 704, 3), 0, np.uint8))
        sheet = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
        cv2.imwrite(str(out_dir / f"{name}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        index["groups"][name] = {"file": f"{name}.jpg", "detections": [int(x) for x in q[idx]],
                                 "unreadable": [int(q[i]) for i in idx.tolist() if cells.get(int(i)) is None]}
    (out_dir / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    return index

"""Exporting a whole recording's labels to data_management (docs/REDESIGN.md 17): drafts, their check, and the
confirmed publication.

The owner publishes whole recordings only. A draft is built and validated (``build_draft``, ``check_draft``); it is
published only through ``confirm_publish`` - an admin's explicit confirmation naming the sets, on a fresh draft, with
every open of-interest identity acknowledged - into the store given by configuration (``de2.dm_adapter``). Publishing
into data_management's real store also needs the site setting ``publish_real_store_cleared`` and the store reporting that it
takes the export's format. There is no undo: a correction is a newer version.

Formats and rules are the old publish worker's (``data_engine.workers.publish_dm``), reused by import where they are
pure: ``aligned_indices`` / ``build_alignment`` / ``positions_agreement`` (frame_alignment), ``build_camera_tracklets``
(two_d_tracklets, one file per camera), ``build_tracks`` (three_d_tracks), ``write_json`` and the provenance records.
Mapping from the state:

* 2D: every kept detection without a flag of ``state.OUT`` (``not_object`` / ``mixed`` / ``retired`` / ``unusable``:
  an unusable image is still a person but is left out of publication altogether), with its de2 tracklet as the
  camera-local tracklet (dense ids per camera, as the old worker numbers them). ``bad_pose`` detections are published
  and keep their identity; they give no 3D. Recovered detections (``de2.recover``'s store) are published with the
  recover provenance and their own tracklets, as the old worker publishes its recovered poses.
* 2D identity: every detection keeps its identity, also an identity seen by one camera only (no longer published
  without identity). A detection's ``tracklet_provenance`` is ``HUMAN_PROVENANCE`` (kind human) when its assignment is
  human-reviewed (``HUMAN_REVIEWED``), else the state's machine provenance (the file's default).
* identities (fourth set, after three_d_tracks): one row per identity - members (camera, tracklet id, frame range),
  ``track_id`` when it is a 3D track, ``class``, ``of_interest`` (``de2.interest``) and ``interest_note``.
* 3D: one track per identity WITH a measured 3D position (``track_id`` = identity id, ``class`` = ``identities.cls``,
  ``of_interest`` + ``interest_note``); members = the identity's published tracklets (camera, tracklet id, frame
  range); positions = ``geometry3d.positions`` (metres -> inches) at every instant whose root OR at least one joint is
  measured (owner, 2026-12-02; ``xyz`` null when the root is not, unmeasured joints null), ``source`` "measured" and
  ``n_views`` (cameras whose rays measured at least one joint at that instant); plus the instants without a measured
  position filled channel by channel (the root, each joint) by linear interpolation between that channel's measured
  neighbours at most ``config.PUBLISH_INTERPOLATE_MAX`` instants apart (never extrapolated; a measured position is
  never changed), ``source`` "interpolated", ``n_views`` 0 (``interpolate_gaps``). The top-level ``calibration`` names
  the data_management calibration version (``version``, ``sha256``) of the file the Geometry used.

Validation runs exactly as the old worker's ``check_drafts``: in data_management's interpreter (a subprocess, the way
the old stage runs its worker), into a throw-away scratch store under the temp directory - never the real store.

API: ``can_publish(state) -> [{code, values}]`` (what blocks publication); ``build_draft(state, out=None, stride=None,
check=True, store=None) -> summary``; ``preconditions(state, draft_dir, store)``; ``confirm_publish(state, tag,
confirm, author, ...)``; ``compare(new_dir, old_dir)`` -> differences between two drafts (track count, members,
positions within ``config.PUBLISH_COMPARE_TOLERANCE_IN``); ``de2.compare_ref`` compares with a reference set across
clocks.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config
from .state import OUT, State

DRAFTS_DIR = "drafts"
KINDS = ("frame_alignment", "two_d_tracklets", "three_d_tracks", "identities")  # the publication order
PRODUCER = "de2 publish (draft)"


class Refused(RuntimeError):
    """Publishing beyond a draft is refused; ``code`` is the i18n key."""

    def __init__(self, code: str, **values):
        super().__init__(code)
        self.code, self.values = code, values


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- the gate
def _reconcile_in_progress(state: State) -> bool:
    """A reconcile holds the recording (``de2.reconcile.is_locked``)."""
    try:
        from . import reconcile
    except ImportError:
        return False
    fn = getattr(reconcile, "is_locked", None)
    return bool(fn(state)) if callable(fn) else False


def open_of_interest(state: State, eff: dict | None = None, done_result: dict | None = None) -> list[dict]:
    """The identities of interest with something listed as left (``done``'s ``open``, largest first): [{identity,
    n_clear, label}]. Only these hold publication back (an identity not of interest is exported flagged, whatever its state)."""
    from . import done, interest
    eff = interest.effective(state) if eff is None else eff
    wanted = {i for i, e in eff.items() if e["of_interest"]}
    a = done_result if done_result is not None else done.assess(state, config.PUBLISH_MIN_CLEAR)
    entries = {i: e for i, e in a["identities"].items() if i in wanted}
    for i in sorted(wanted - set(entries)):  # of interest by a person's statement but small: checked on its own
        try:
            entries[i] = done.of_identity(state, i)
        except KeyError:
            continue
    return [{"identity": int(e["identity"]), "n_clear": int(e["n_clear"]), "label": e.get("label")}
            for e in sorted(entries.values(), key=lambda e: -e["n_clear"]) if e["open"]]


def can_publish(state: State, done_result: dict | None = None, eff: dict | None = None) -> list[dict]:
    """What holds publishing this recording back, from the state alone: [{code, values}]. ``open_of_interest`` lists
    identities a publisher may acknowledge one by one on the confirmation screen; the others must be cleared. The
    store's part (calibration, format, names) is ``preconditions``. Nothing here asks for, assumes or triggers a
    reconcile: a reconcile IN PROGRESS (the recording locked) holds it back only while it runs."""
    blocks = []
    if _reconcile_in_progress(state):
        blocks.append({"code": "publish.blocked.reconcile", "values": {}})
    open_ = open_of_interest(state, eff, done_result)
    if open_:
        blocks.append({"code": "publish.blocked.open_of_interest",
                       "values": {"count": len(open_), "identities": [e["identity"] for e in open_]}})
    try:
        state.verify()
    except AssertionError as exc:
        blocks.append({"code": "publish.blocked.verify", "values": {"problems": str(exc).count("\n") + 1}})
    return blocks


def publish(state: State, *args, **kwargs):
    """Publishing goes through ``confirm_publish`` only (the confirmation names the sets); this entry is refused."""
    raise Refused("publish.needs_confirmation")


def _write_back(state: State, store) -> dict | None:
    """After publication: a pipeline workspace's confirmed alignment generation goes back to data_management through
    the store it was published into (``de2.pipeline.writeback``; the calibration went with the publication itself)."""
    from .pipeline.core import Pipeline
    from .pipeline.writeback import write_back
    p = Pipeline(state.ws.dataset, state.ws.root.parent)
    return write_back(p, store, real=True) if p.exists() else None


# --------------------------------------------------------------------------- inputs from source.json
def _inputs(state: State) -> dict:
    src = state.ws.source()
    if src.get("pipeline"):
        return _pipeline_inputs(state, src)
    old = Path(src["old_workspace"])
    with np.load(src["sync_table"]["path"]) as z:
        cameras = [str(c) for c in z["cameras"]]
        native, aligned_time = z["native"].astype(np.int64), z["aligned_time"].astype(np.float64)
    if cameras != list(state.cameras):
        raise ValueError("the sync table lists other cameras than the workspace")
    alignment = json.loads((old / "alignment" / "alignment.json").read_text(encoding="utf-8"))
    prov = old / "alignment" / "provenance.json"
    # the calibration is source.json's (what the Geometry reads; a recalibration changes it), never the old
    # workspace's file: one source of truth (build_draft asserts the Geometry used the same file); its verified file
    from .geometry3d import calibration_path
    calibration = calibration_path(src, state.ws.root.parent) if src.get("calibration") else None
    return {"src": src, "old": old, "cameras": cameras, "native": native, "aligned_time": aligned_time,
            "alignment": alignment, "alignment_provenance": json.loads(prov.read_text(encoding="utf-8"))
            if prov.is_file() else None, "calibration_path": calibration,
            "dataset_json": Path(src["dataset_json"]["path"])}


def calibration_identity(src: dict) -> dict:
    """Which calibration made the labels, from source.json's descriptor (what the Geometry read): ``version`` (the
    data_management version id; None for a de2 candidate or a file recorded before the boundary), ``sha256`` (the
    version's), ``match`` (``sha256``: the recording's file IS the version; ``content``: the recording's file is the
    version plus de2's decision note - ``file_sha256`` then names the recording's own file), ``base_version`` (a
    candidate's), ``file`` (the local file's name), ``label`` / ``standard_calibration`` (the version id; for an older
    descriptor without a version: the standard its old-stage note names, else the file's stem)."""
    desc = src.get("calibration") or {}
    if not desc.get("path") and not desc.get("version"):
        return {}
    path = Path(desc["path"]) if desc.get("path") else None
    out = {"file": path.name if path else None, "sha256": desc.get("sha256"), "version": desc.get("version"),
           "match": desc.get("match") or ("sha256" if desc.get("version") else None),
           "file_sha256": desc.get("file_sha256") or desc.get("sha256"), "base_version": desc.get("base_version"),
           "candidate": bool(desc.get("candidate")), "label": desc.get("version")}
    if desc.get("version"):
        out["standard_calibration"] = desc["version"]
        return out
    try:
        note = (json.loads(path.read_text(encoding="utf-8")).get("data_engine") or {})
    except (OSError, ValueError, AttributeError):
        note = {}
    std = note.get("source_version") or (Path(str(note["source"]).replace("\\", "/")).stem if note.get("source") else None)
    out["standard_calibration"] = desc.get("base_version") or std or (path.stem if path else None)
    return out


def _check_calibration(inputs: dict, geometry) -> None:
    """The calibration the draft describes is the one the positions were triangulated with: source.json's descriptor,
    the file's bytes now, and the Geometry's own descriptor must name the same sha256 (ValueError
    ``publish.calibration_mismatch`` otherwise - e.g. the file was edited, or a Geometry of another calibration)."""
    src = inputs["src"]
    if not src.get("calibration"):
        return
    want = src["calibration"].get("sha256")
    path = inputs["calibration_path"]
    have = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    used = (getattr(geometry, "calibration", None) or {}).get("sha256")
    if not (want == have == used):
        raise ValueError(f"publish.calibration_mismatch: source.json {str(want)[:12]}, file {have[:12]}, "
                         f"geometry {str(used)[:12]}")


def _pipeline_inputs(state: State, src: dict) -> dict:
    """A pipeline workspace's draft carries its CONFIRMED alignment generation (its engine-format alignment.json and
    provenance, ``de2.pipeline.alignment.activate``) and its calibration DECISION (the decided calibration file)."""
    gen = src.get("alignment_generation")
    if not gen or (src.get("pending") or {}):
        raise ValueError("publish.no_confirmed_generation: the state's alignment generation is missing or pending")
    with np.load(src["sync_table"]["path"]) as z:
        cameras = [str(c) for c in z["cameras"]]
        native, aligned_time = z["native"].astype(np.int64), z["aligned_time"].astype(np.float64)
    if cameras != list(state.cameras):
        raise ValueError("the sync table lists other cameras than the workspace")
    root = Path(src["detections_from"]) if src.get("detections_from") else state.ws.root / "inputs"
    return {"src": src, "old": root, "cameras": cameras, "native": native, "aligned_time": aligned_time,
            "alignment": json.loads(Path(gen["alignment_json"]).read_text(encoding="utf-8")),
            "alignment_provenance": json.loads(Path(gen["provenance_json"]).read_text(encoding="utf-8")),
            "calibration_path": Path(src["calibration"]["path"]), "dataset_json": Path(src["dataset_json"]["path"]),
            "generations": {"alignment": {k: gen.get(k) for k in ("generation", "made_by", "confirmations",
                                                                  "confirmed_by", "library")},
                            "calibration": src.get("calibration_decision")}}


MEASURED, INTERPOLATED = 0, 1  # positions' ``source`` codes (written as "measured" / "interpolated")


def observed(root: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """Instants that are a MEASURED position: the root or at least one joint measured (owner, 2026-12-02: "include the
    joints that are measured even without the root")."""
    return np.isfinite(root).all(axis=1) | np.isfinite(joints).all(axis=2).any(axis=1)


def interpolate_gaps(t: np.ndarray, root: np.ndarray, joints: np.ndarray, max_gap: int, allowed=None):
    """Positions for the instants of ONE identity that have no measured position, filled channel by channel.
    `t` sorted instants of its measured positions; `root` (n, 3) and `joints` (n, 17, 3) with NaN where unmeasured
    (a measured position may lack its root: joints only). Each channel (the root, each joint) on its own: between two
    consecutive instants where that channel is measured, at most `max_gap` instants apart in between (a = before,
    b = after), an instant a + k WITHOUT a measured position gets (1 - w) value_a + w value_b, w = k / (b - a). A
    measured position is never changed (a root-less measured position keeps its null root and is still a measured
    neighbour for the joints it has); nothing before the first or after the last measured value of a channel (no
    extrapolation); a channel's longer gap stays unfilled. An instant is returned when at least one channel was filled.
    ``allowed(t) -> bool array``: only these instants (the published ones). Returns (t, root, joints) of the filled
    instants only."""
    t = np.asarray(t, np.int64)
    empty = (np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((0, 17, 3)))
    if len(t) < 2:
        return empty
    have = set(t.tolist())
    cand = np.array([x for x in range(int(t[0]) + 1, int(t[-1])) if x not in have], np.int64)
    if allowed is not None and len(cand):
        cand = cand[allowed(cand)]
    if not len(cand):
        return empty
    slot = {int(x): i for i, x in enumerate(cand.tolist())}
    fr = np.full((len(cand), 3), np.nan)
    fj = np.full((len(cand), 17, 3), np.nan)

    def fill(values: np.ndarray, out: np.ndarray, col):
        ok = np.isfinite(values).all(axis=1)
        mt, mv = t[ok], values[ok]
        for g in np.flatnonzero((np.diff(mt) > 1) & (np.diff(mt) - 1 <= max_gap)).tolist():
            a, b = int(mt[g]), int(mt[g + 1])
            for x in range(a + 1, b):
                i = slot.get(x)
                if i is not None:
                    w = (x - a) / (b - a)
                    out[(i,) + col] = (1 - w) * mv[g] + w * mv[g + 1]
    fill(root, fr, ())
    for j in range(17):
        fill(joints[:, j], fj, (j,))
    keep = observed(fr, fj)
    return cand[keep], fr[keep], fj[keep]


def _positions(state: State, geometry, published: np.ndarray | None = None) -> dict:
    """Per identity its positions as the old tracks table: t, identity, root (in; NaN when unmeasured), xyz (in),
    used (camera bits), ``source`` (MEASURED / INTERPOLATED) and ``n_views``: every MEASURED position (the root or at
    least one joint measured, ``observed``) and the short gaps filled by ``interpolate_gaps`` (published instants
    only)."""
    from .geometry3d import INCH
    t, ident, root, xyz, used, src, nv = [], [], [], [], [], [], []
    allowed = (lambda x: published[x]) if published is not None else None
    for r in state.identities():
        with state.lock:
            p = geometry.positions(int(r["id"]))
        if not len(p):
            continue
        m = observed(p.root, p.joints)
        if not m.any():
            continue
        n = int(m.sum())
        mt = p.t[m].astype(np.int64)
        mr, mj = p.root[m].astype(np.float64) / INCH, p.joints[m].astype(np.float64) / INCH
        bits = np.zeros(n, np.uint8)  # the cameras with a member detection (positions_agreement)
        for c in range(p.dets.shape[1]):
            bits |= ((p.dets[m, c] >= 0).astype(np.uint8) << c)
        ft, fr, fj = interpolate_gaps(mt, mr, mj, config.PUBLISH_INTERPOLATE_MAX, allowed)
        k = len(ft)
        t += [mt, ft]
        ident.append(np.full(n + k, int(r["id"]), np.int64))
        root += [mr, fr]
        xyz += [mj, fj]
        used += [np.repeat(bits[:, None], 17, axis=1), np.zeros((k, 17), np.uint8)]
        src += [np.full(n, MEASURED, np.int8), np.full(k, INTERPOLATED, np.int8)]
        nv += [p.n_views[m].astype(np.int64), np.zeros(k, np.int64)]
    if not t:
        return {"t": np.zeros(0, np.int64), "identity": np.zeros(0, np.int64), "root": np.zeros((0, 3)),
                "xyz": np.zeros((0, 17, 3)), "used": np.zeros((0, 17), np.uint8), "source": np.zeros(0, np.int8),
                "n_views": np.zeros(0, np.int64)}
    return {"t": np.concatenate(t), "identity": np.concatenate(ident), "root": np.concatenate(root),
            "xyz": np.concatenate(xyz), "used": np.concatenate(used), "source": np.concatenate(src),
            "n_views": np.concatenate(nv)}


def track_positions(tracks: dict, aligned: np.ndarray, published: np.ndarray) -> dict:
    """identity -> its positions as written (aligned index order): aligned_index, xyz (null when the root is not
    measured or interpolated), keypoints (null joints), source, n_views. Published instants only."""
    out: dict[int, list] = {}
    order = np.lexsort((tracks["t"], tracks["identity"]))
    for row in order.tolist():
        t = int(tracks["t"][row])
        if not published[t]:
            continue
        r, j = tracks["root"][row], tracks["xyz"][row]
        p = {"aligned_index": int(aligned[t]),
             "xyz": [round(float(v), 2) for v in r] if np.isfinite(r).all() else None}
        joints = [None if not np.isfinite(x).all() else [round(float(v), 2) for v in x] for x in j]
        if any(x is not None for x in joints):
            p["keypoints"] = joints
        if p["xyz"] is None and "keypoints" not in p:
            continue  # (never: a position is the root or a measured joint)
        p["source"] = "interpolated" if tracks["source"][row] == INTERPOLATED else "measured"
        p["n_views"] = int(tracks["n_views"][row])
        out.setdefault(int(tracks["identity"][row]), []).append(p)
    for ps in out.values():
        ps.sort(key=lambda p: p["aligned_index"])
    return out


HUMAN_PROVENANCE = "human_review.labeling_engine.tracklets.v1"
HUMAN_REVIEWED = ("A detection's identity assignment is human-reviewed when its tracklet is an endpoint of an active "
                  "human 'same' statement inside its current identity: a person said, on a detection of this tracklet "
                  "that they saw, that it is the same object as another part of this identity (answers imported from "
                  "the earlier engine count as human).")


def human_tracklets(state: State) -> set:
    """Tracklets whose identity assignment is human-reviewed (``HUMAN_REVIEWED``)."""
    out = set()
    with state.lock:
        for e in state._edges.values():
            if e.kind != "same" or not e.active or e.source != "human" or e.ta < 0 or e.tb < 0 or e.ta == e.tb:
                continue
            ia, ib = state.identity_of(int(e.ta)), state.identity_of(int(e.tb))
            if ia is not None and ia == ib:
                out.update((int(e.ta), int(e.tb)))
    return out


def _provenance_human() -> dict:
    return {"name": HUMAN_PROVENANCE, "kind": "human",
            "description": ("Identity assignments of 2D detections reviewed by a person in the labeling engine (de2). "
                            + HUMAN_REVIEWED),
            "reproduction": {"steps": ["the labeling engine's evidence log (state.sqlite3, evidence table)"],
                             "config": {"definition": HUMAN_REVIEWED}}}


def _row_tables(state: State, d: np.ndarray):
    """Per row of one camera's detections (det ids ``d``, in row order): published?, tracklet (-1), identity (-1)."""
    n_rows = len(d)
    kept = state.det["kept"][d] & ((state.flags[d] & OUT) == 0)  # unusable ones are left out altogether (12.1)
    atom = state.tracklet_of[d].astype(np.int64)
    ident_of_tl = {}
    ident = np.full(n_rows, -1, np.int64)
    ok = (atom >= 0) & ((state.flags[d] & OUT) == 0)
    for tl in np.unique(atom[ok]).tolist():
        ident_of_tl[tl] = state.identity_of(int(tl))
    if ident_of_tl:
        keys = np.array(sorted(ident_of_tl), np.int64)
        vals = np.array([-1 if ident_of_tl[k] is None else ident_of_tl[k] for k in keys.tolist()], np.int64)
        pos = np.searchsorted(keys, atom[ok])
        ident[ok] = vals[pos]
    atom = np.where(kept, atom, -1)
    return kept, atom, ident


def _camera_detections(state: State, src: dict, camera: str, ids: np.ndarray, frame_count: int, load_camera):
    """One camera's detections as the draft's rows: det ids ``ids`` in (frame, idx) order.

    Usually the current detection store holds exactly these rows (read as is, so a detection's ``source_id`` names
    its raw store row).  A redetected workspace (``de2.redetect``) keeps older generations' detections next to the new
    ones, in other stores and after them in the table: then each row is read from its own generation's store
    (``source.json`` ``detection_stores[gen]``) at (frame, idx), and ``source_id``'s index counts the workspace's
    detections of that frame instead of a raw store row (a de2 workspace's ids are not raw store rows anyway)."""
    from data_engine.store import CameraDetections

    from . import detstore
    det = state.det
    frame = det["frame"][ids].astype(np.int64)
    idx = det["idx"][ids].astype(np.int64)
    gen = det["gen"][ids].astype(np.int64)
    stores = detstore.stores(state.ws)
    current = Path(src["detection_store"]["path"])
    current_gens = [g for g, p in stores.items() if Path(p) == current]
    if set(np.unique(gen).tolist()) <= set(current_gens):
        dets = load_camera(current, camera, frame_count)
        if len(dets.boxes) == len(ids) and np.array_equal(dets.frame_of_row, frame) \
                and np.array_equal(np.arange(len(ids)) - dets.start[frame], idx):
            return dets          # the current store holds exactly the workspace's rows
    boxes = np.zeros((len(ids), 5), np.float32)
    keypoints = np.zeros((len(ids), 17, 3), np.float32)
    covered = np.zeros(frame_count, bool)
    for g in np.unique(gen).tolist():
        if g not in stores:
            raise ValueError(f"{camera}: detections of generation {g} but source.json names no store for it")
        store = load_camera(Path(stores[g]), camera, frame_count)
        covered |= store.covered
        sel = np.flatnonzero(gen == g)
        f = frame[sel]
        if np.any(idx[sel] >= store.start[f + 1] - store.start[f]):
            raise ValueError(f"{camera}: the generation {g} store lacks some of the workspace's detections")
        rows = store.start[f] + idx[sel]
        boxes[sel], keypoints[sel] = store.boxes[rows], store.keypoints[rows]
    start = np.concatenate(([0], np.cumsum(np.bincount(frame, minlength=frame_count)[:frame_count])))
    return CameraDetections(camera, frame_count, start, boxes, keypoints, covered)


def _human_identities(state: State) -> set:
    out = set()
    for r in state.identities():
        if any(e["source"] == "human" for e in state.edges_between(r["id"], r["id"], "same")):
            out.add(int(r["id"]))
    return out


def _provenance_state(state: State, code: dict, inputs: dict, counts: dict, scope: str = "all") -> dict:
    from data_engine.workers import publish_dm
    body = {"kind": "machine",
            "description": ("Data Engine (de2) state of the recording: detections partitioned into single-camera "
                            "tracklets, identities = connected components of tracklets over the active 'same' "
                            f"statements ({counts['human']} human statement(s) applied, {counts['machine']} machine "
                            "rule commits), 3D positions triangulated per identity and sync instant from its member "
                            "detections with the old engine's gates (source 'measured' wherever the root or at least "
                            "one joint is measured, xyz null when the root is not; n_views = cameras whose rays "
                            "measured at least one joint at that instant); instants without a measured position are "
                            "filled channel by channel (the root, each joint) by linear interpolation between that "
                            "channel's measured neighbours when they are at most "
                            f"{config.PUBLISH_INTERPOLATE_MAX} sync instants apart in between (never extrapolated; a "
                            "measured position is never changed; source 'interpolated', n_views 0). Identities are provisional unless a person confirmed them; 'of_interest' is a "
                            "person's statement where one was made, else the machine default (3D for >= "
                            f"{config.INTEREST_MIN_3D_INSTANTS} instants, >= {config.INTEREST_MIN_SPAN_S:g} s, >= "
                            f"{config.INTEREST_MIN_CLEAR} clear detections). " + HUMAN_REVIEWED + " " + SCOPE_TEXT[scope]),
            "reproduction": {"steps": [f"python -m de2 import {state.ws.dataset}",
                                       f"python -m de2 publish {state.ws.dataset} --draft"],
                             "code": code,
                             "config": {"scope": scope, "evidence_last_id": counts["last_evidence"], "imported_round":
                                        (inputs["src"].get("round") or {}).get("number"),
                                        "geometry": {"joint_peak": config.JOINT_PEAK,
                                                     "min_ray_angle_deg": config.MIN_RAY_ANGLE_DEG,
                                                     "max_reprojection_px": config.MAX_REPROJECTION_PX},
                                        "sources": {k: inputs["src"].get(k) for k in
                                                    ("detection_store", "calibration", "sync_table", "dataset_json")}}}}
    return publish_dm.finish_provenance("de2.state", body)


def _provenance_recover(store_info: dict, code: dict) -> dict:
    from data_engine.workers import publish_dm
    body = {"kind": "machine",
            "description": ("2D poses read by the de2 recovery where an identity's projected 3D pose falls inside a "
                            "camera that has no detection of it; ViTPose (the workspace's pinned model) reads a pose "
                            "inside the projected box, and a pose is kept only if it triangulates with the identity's "
                            "other views under the engine's gates (3+ cameras, or 2 with strong image evidence). The "
                            "projection only places the box; nothing is interpolated. 'score' is the mean heatmap peak "
                            "of the 12 body joints."),
            "reproduction": {"steps": ["python -m de2 recover-plan <dataset>", "gpuq run ... python -m de2 recover-run",
                                       "python -m de2 recover-apply <dataset>"],
                             "code": code, "config": {"tiers": config.RECOVER_TIERS, "store": store_info}}}
    return publish_dm.finish_provenance("de2.recover", body)


def short_name(dataset: str) -> str:
    """The recording's short name in a tag: the scene of its dataset id (``golden_2025..`` -> ``golden``)."""
    import re
    return re.sub(r"[^A-Za-z0-9]+", "", str(dataset).split("_", 1)[0]) or "rec"


def next_tag(dataset: str, existing_sets: list) -> str:
    """``de2_<short>_v<N>``: N = 1 + the highest version of a de2 tag among the store's sets of the dataset (any kind),
    so a version is never reused, even one whose sets were deleted only in part."""
    import re
    short = short_name(dataset)
    pat = re.compile(rf"^{re.escape(dataset)}\.[a-z_]+\.de2_{re.escape(short)}_v(\d+)$")
    n = max([int(m.group(1)) for s in existing_sets for m in [pat.match(s["name"] if isinstance(s, dict) else s)] if m]
            or [0])
    return f"de2_{short}_v{n + 1}"


def calibration_version(src: dict, versions: list) -> str | None:
    """The data_management version id of the recording's calibration: the version source.json names; for a de2
    candidate (a decision that changed a camera) the id it will be registered under, ``<base version>.<dataset>.
    <sha12>`` (data_management's own naming of a derived version); for an older descriptor without a version: the
    store's version with the same sha256, else None (the draft then names no version and cannot be published until the
    recording is migrated: ``python -m de2 dm-migrate``)."""
    desc = src.get("calibration") or {}
    if desc.get("version"):
        return desc["version"]
    sha = desc.get("sha256")
    if not sha:
        return None
    if desc.get("candidate") and desc.get("base_version"):
        return f"{desc['base_version']}.{desc.get('dataset') or ''}.{sha[:12]}"
    return next((v["version"] for v in versions if v.get("sha256") == sha), None)


SCOPE_TEXT = {
    "all": "Scope: every identity of the recording is labeled (of_interest marks the people worth full supervision).",
    "of_interest_only": ("Scope: of_interest_only - only the identities of interest are labeled (their detections, "
                         "tracklets and tracks); the images also show people who are NOT labeled in this set (short "
                         "fragments, incidental people): a missing label is not evidence of absence, and an unlabeled "
                         "person in a frame is not a negative."),
}


def _previous_scope(state: State, tag: str) -> dict | None:
    """The scope of the newest earlier PUBLISHED de2 draft of this workspace: {tag, kind} or None."""
    root = state.ws.root / DRAFTS_DIR
    best = None
    for d in root.glob("de2_*_v*") if root.is_dir() else []:
        rec = _read_json(d / PUBLISH_RECORD)
        if d.name == tag or not rec or rec.get("status") != "published":
            continue
        spec = _read_json(d / "draft.json") or {}
        if best is None or (rec.get("at") or "") > best[0]:
            best = (rec.get("at") or "", {"tag": d.name, "kind": (spec.get("scope") or {}).get("kind", "all")})
    return best[1] if best else None


# --------------------------------------------------------------------------- building
def build_draft(state: State, out: Path | None = None, stride: int | None = None, check: bool = True,
                geometry=None, interpreter: Path | None = None, progress=None, store=None) -> dict:
    """Build the four sets of the whole recording into ``out`` (default ``<workspace>/drafts/<tag>``), validate them
    (``check``) and return the summary (also written as ``summary.json`` next to them). ``progress(stage, done,
    total)`` is called as it goes. ``store`` (de2.dm_adapter; read only here) names the tag (the next de2 version of
    the dataset) and the calibration version id; without one the tag is ``de2_<short>_v1`` and the store's part is
    checked at confirmation. The draft's ``basis`` (evidence id, calibration sha256, of-interest statements) is what
    a confirmation compares with the state: a draft whose basis moved is stale."""
    step = progress or (lambda *a: None)
    from data_engine.dataset import Dataset
    from data_engine.provenance import code_identity
    from data_engine.store import load_camera
    from data_engine.workers import publish_dm

    from . import dm_adapter, done, interest, recover
    from .geometry3d import Geometry

    started = time.time()
    stride = int(stride or config.PUBLISH_STRIDE)
    inputs = _inputs(state)
    cameras, native = inputs["cameras"], inputs["native"]
    ds = Dataset.load(inputs["dataset_json"])
    dataset = dm_adapter.dataset_id(state.ws.dataset)
    existing, versions, store_note = [], [], {"reachable": store is not None}
    if store is not None:
        try:
            existing = store.sets(dataset)
            versions = store.calibration_versions(dataset)
        except dm_adapter.StoreError as exc:
            store_note = {"reachable": False, "error": exc.code}
    tag = next_tag(dataset, existing)
    final = Path(out) if out is not None else state.ws.root / DRAFTS_DIR / tag
    work = final.with_name(final.name + ".tmp")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    g = geometry if geometry is not None else Geometry.of(state)
    _check_calibration(inputs, g)
    code = code_identity()

    with state.lock:
        log_last = state.log(limit=1)
        human = state._conn.execute("SELECT COUNT(*) FROM evidence WHERE source IN ('human','import:human') "
                                    "AND status IN ('applied','noop')").fetchone()[0]
        machine = state._conn.execute("SELECT COUNT(*) FROM evidence WHERE source LIKE 'machine:%' "
                                      "AND status IN ('applied','noop')").fetchone()[0]
    counts = {"human": human, "machine": machine, "last_evidence": int(log_last[0]["id"]) if log_last else 0}
    eff = interest.effective(state, g)
    basis = {"evidence_last_id": counts["last_evidence"],
             "calibration_sha256": (inputs["src"].get("calibration") or {}).get("sha256"),
             "interest": interest.fingerprint(state), "of_interest_set": interest.membership(eff)}
    human_tl = human_tracklets(state)
    only = bool(config.PUBLISH_ONLY_OF_INTEREST)  # the scope (owner, 2026-12-02): only the people of interest
    exported = sorted(i for i, e in eff.items() if e["of_interest"]) if only else None
    if only and not exported:  # nobody to export: no draft (empty sets would say nothing, and the store refuses them)
        shutil.rmtree(work, ignore_errors=True)
        raise Refused("publish.nobody_of_interest")
    ex_arr = np.array(exported if only else [], np.int64)
    scope = {"kind": "of_interest_only" if only else "all", "identities": exported}

    aligned, shift = publish_dm.aligned_indices(inputs["aligned_time"], native, cameras, inputs["alignment"])
    published = (aligned % stride == 0) if stride > 1 else np.ones(len(aligned), bool)
    names = {kind: f"{dataset}.{kind}.{tag}" for kind in KINDS}
    solved = publish_dm.Solved(inputs["old"], counts["last_evidence"], state.ws.root, cameras, native,
                               inputs["aligned_time"], {}, {}, {}, {}, {}, inputs["alignment"],
                               inputs["alignment_provenance"], inputs["calibration_path"])
    calibration = publish_dm.calibration_descriptor(solved, state.ws.dataset)
    cal_version = calibration_version(inputs["src"], versions)
    if calibration is not None:
        calibration.update(calibration_identity(inputs["src"]))
        if cal_version:
            calibration["version"] = cal_version
    align_prov = publish_dm.alignment_provenance_record(solved, code)
    if align_prov is None:
        raise FileNotFoundError("alignment/provenance.json of the old workspace is missing")
    detect = publish_dm.detect_provenance(inputs["old"], code)
    solve = _provenance_state(state, code, inputs, counts, scope["kind"])
    human_prov = _provenance_human()
    provenances = {p["name"]: p for p in (align_prov, detect, solve, human_prov)}

    step("positions", 0, 1)
    tracks = _positions(state, g, published)
    if only:  # the positions of the identities exported only
        keep = np.isin(tracks["identity"], ex_arr)
        tracks = {k: v[keep] for k, v in tracks.items()}
    solved.tracks = tracks
    has_3d = set(np.unique(tracks["identity"]).tolist())
    alignment_payload, agreement = publish_dm.build_alignment(
        inputs["alignment"], dataset, aligned, native, published, cameras, config.PUBLISH_ALIGNMENT, shift,
        {"workspace": state.ws.dataset, "de2_evidence": counts["last_evidence"], "stride": stride})
    cam_of = state.det["cam"]
    measured_rows = tracks["source"] == MEASURED
    agreement["positions"] = publish_dm.positions_agreement(publish_dm.AlignmentLookup(alignment_payload, cameras),
                                                            aligned, native, tracks["t"][measured_rows],
                                                            tracks["used"][measured_rows], None, published)
    sizes = {"frame_alignment/alignment.json": publish_dm.write_json(work / "frame_alignment" / "alignment.json",
                                                                     alignment_payload)}

    store_rec = recover.RecoveredStore(state.ws)
    rec = store_rec.arrays()
    recover_prov = None
    if len(rec["det"]):
        recover_prov = _provenance_recover(store_rec.info(), code)
        provenances[recover_prov["name"]] = recover_prov
    n_shared = store_rec.shared_count(state.n_det)
    shared_cam = cam_of[:n_shared]
    classes = {int(r["id"]): r["cls"] for r in state.identities()}
    plain = all(c == "person" for c in classes.values()) and config.DEFAULT_CLS == "person"
    dense, frame_of_row, linked_of, per_camera, rec_members = {}, {}, {}, {}, {}
    total = in_3d = human_rows = kept_total = left_dets = 0
    left_ids: set = set()
    for c, camera in enumerate(cameras):
        ids = np.flatnonzero(shared_cam == c)
        ids = ids[np.lexsort((state.det["idx"][ids], state.det["frame"][ids]))]   # row order: (frame, idx)
        dets = _camera_detections(state, inputs["src"], camera, ids, ds.cameras[camera].frame_count, load_camera)
        frame_of_row[camera] = dets.frame_of_row.astype(np.int64)
        step("cameras", c, len(cameras))
        with state.lock:
            kept, atom, ident = _row_tables(state, ids)
        left = np.zeros(len(kept), bool)
        if only:  # every other identity's detections (and those of no identity) are left out of the publication
            mine = np.isin(ident, ex_arr)
            left = kept & ~mine
            left_ids |= set(np.unique(ident[left & (ident >= 0)]).tolist())
            kept = kept & mine
            atom = np.where(kept, atom, -1)
            ident = np.where(mine, ident, -1)
        linked_of[camera] = ident  # every exported identity keeps its identity in 2D, 3D or not
        mask = publish_dm.published_frame_mask(dets.frame_count, native, c, published, stride)
        extra = recover.published_rows(state, store_rec, rec, c, mask, published)
        if only and extra is not None:
            keep = np.isin(extra["identity"], ex_arr)
            extra = {k: (v[keep] if k in ("frame", "box", "keypoints", "score", "identity") else v)
                     for k, v in extra.items()} if keep.any() else None
        info = ds.cameras[camera]
        payload, dense[camera], stats = publish_dm.build_camera_tracklets(
            camera, dataset, dets, kept, atom, ident, mask, (info.width, info.height), detect["name"], solve["name"],
            recovered=extra, recovered_provenance=recover_prov["name"] if recover_prov else None)
        rec_members[camera] = stats.pop("recovered_members")
        if payload is not None and not plain:
            _set_classes(payload, dense[camera], ident, classes, extra)
        rows = dense[camera] >= 0
        reviewed = rows & (ident >= 0) & np.isin(atom, np.fromiter(human_tl, np.int64, len(human_tl)))
        if payload is not None and reviewed.any():
            _mark_human(payload, dets, reviewed)
        n_pub = int(rows.sum()) + stats["recovered_detections"]
        total += n_pub
        in_3d += int((rows & np.isin(ident, list(has_3d))).sum()) + stats["recovered_detections"]
        human_rows += int(reviewed.sum())
        stats["human_reviewed"] = int(reviewed.sum())
        kept_total += int(kept.sum())
        stats["left_out"] = int(left.sum())
        left_dets += int(left.sum())
        per_camera[camera] = stats
        if payload is not None:
            sizes[f"two_d_tracklets/cameras/{camera}.json"] = publish_dm.write_json(
                work / "two_d_tracklets" / "cameras" / f"{camera}.json", payload)
        del payload

    step("tracks", 0, 1)
    tracked = {cam: (np.where(np.isin(v, list(has_3d)), v, -1) if config.PUBLISH_REQUIRE_3D else v)
               for cam, v in linked_of.items()}
    solved.linked_track = tracked  # build_tracks reads it as the default of linked_track_of
    # build_tracks makes the tracks and their members; the positions are de2's own (track_positions): a measured
    # position may lack its root (xyz null), which build_tracks would drop
    solved.tracks = {k: v[:0] for k, v in tracks.items()}
    tracks_payload, track_stats = publish_dm.build_tracks(dataset, solved, dense, frame_of_row, aligned, published,
                                                          solve["name"], calibration,
                                                          {cam: [m for m in ms if not config.PUBLISH_REQUIRE_3D
                                                                 or m[0] in has_3d] for cam, ms in rec_members.items()},
                                                          tracked)
    solved.tracks = tracks
    written = track_positions(tracks, aligned, published)
    interpolated = root_less = joints_measured = 0
    for tr in tracks_payload["tracks"]:
        i = int(tr["track_id"])
        tr["class"] = classes.get(i, config.DEFAULT_CLS)
        tr["of_interest"], note = _interest_fields(eff.get(i))
        if note:
            tr["interest_note"] = note
        ps = written.get(i, [])
        if ps:
            tr["positions"] = ps
        for p in ps:
            interpolated += p["source"] == "interpolated"
            root_less += p["xyz"] is None
            joints_measured += p["source"] == "measured" and sum(k is not None for k in p.get("keypoints") or [])
    track_stats = {k: v for k, v in track_stats.items() if k not in ("rows_with_joints_but_no_root_omitted",
                                                                     "rows_without_any_measurement",
                                                                     "duplicate_identity_t_rows")}
    track_stats["positions"] = sum(len(tr.get("positions", [])) for tr in tracks_payload["tracks"])
    track_stats["without_root"] = root_less
    track_stats["measured_joints"] = int(joints_measured)
    if calibration is not None and not cal_version:
        tracks_payload["calibration"].pop("version", None)
    sizes["three_d_tracks/tracks.json"] = publish_dm.write_json(work / "three_d_tracks" / "tracks.json", tracks_payload)

    step("identities", 0, 1)
    in_tracks = {int(tr["track_id"]) for tr in tracks_payload["tracks"]}
    identities_payload, id_stats = _identities_payload(dataset, linked_of, dense, frame_of_row, rec_members, classes,
                                                       eff, in_tracks, solve["name"])
    sizes["identities/identities.json"] = publish_dm.write_json(work / "identities" / "identities.json",
                                                                identities_payload)

    with state.lock:
        a = done.assess(state, config.PUBLISH_MIN_CLEAR)
    blocks = can_publish(state, a, eff)
    scope.update(left_out={"identities": len(left_ids), "detections": left_dets},
                 exported={"identities": id_stats["identities"], "detections": total},
                 previous=_previous_scope(state, final.name))
    notes = _notes(state, counts, total, in_3d, human_rows, stride, a["summary"], len(rec["det"]), interpolated,
                   scope, _cant_tell(state, exported))
    dependencies = {"frame_alignment": [], "two_d_tracklets": [names["frame_alignment"]],
                    "three_d_tracks": [names["two_d_tracklets"], names["frame_alignment"]],
                    "identities": [names["two_d_tracklets"], names["three_d_tracks"], names["frame_alignment"]]}
    for name, record in provenances.items():
        publish_dm.write_json(work / "provenance" / f"{name}.json", record)
    spec = {"dataset": dataset, "tag": tag, "names": names, "provenances": provenances, "dependencies": dependencies,
            "notes": notes, "generations": inputs.get("generations"), "basis": basis,
            "calibration": {"version": cal_version, "sha256": basis["calibration_sha256"],
                            "file": calibration_identity(inputs["src"]).get("file"),
                            "match": calibration_identity(inputs["src"]).get("match"),
                            "file_sha256": calibration_identity(inputs["src"]).get("file_sha256"),
                            "candidate": bool((inputs["src"].get("calibration") or {}).get("candidate")),
                            "base_version": (inputs["src"].get("calibration") or {}).get("base_version"),
                            "path": str(inputs["calibration_path"]) if inputs["calibration_path"] else None},
            "supersedes": _supersedes(dataset, existing), "scope": scope}
    publish_dm.write_json(work / "draft.json", spec)
    positions_total = int(track_stats["positions"])
    summary = {"dataset": dataset, "workspace": state.ws.dataset, "tag": tag, "stride": stride, "shift": shift,
               "sets": names, "order": list(KINDS), "evidence_last_id": counts["last_evidence"], "basis": basis,
               "generations": inputs.get("generations"),  # pipeline workspaces: confirmed alignment + calibration
               "sync_indices": int(len(aligned)), "published_sync_indices": int(published.sum()),
               "detections": {"kept_total": kept_total, "published": total, "in_3d_tracks": in_3d,
                              "recovered_published": int(sum(s["recovered_detections"] for s in per_camera.values())),
                              "share_in_3d_tracks": round(in_3d / total, 4) if total else 0.0,
                              "human_reviewed": human_rows,
                              "share_human_reviewed": round(human_rows / total, 4) if total else 0.0,
                              "per_camera": per_camera},
               "tracks": dict(track_stats, interpolated=interpolated, measured=positions_total - interpolated,
                              share_interpolated=round(interpolated / positions_total, 4) if positions_total else 0.0),
               "identities": id_stats, "alignment": agreement,
               "calibration": spec["calibration"] | {"identity": calibration_identity(inputs["src"])},
               "store": store_note, "supersedes": spec["supersedes"],
               "scope": {k: v for k, v in scope.items() if k != "identities"} | {
                   "differs_from_previous": bool(scope["previous"] and scope["previous"]["kind"] != scope["kind"])},
               "done": a["summary"], "blocked_by": blocks,
               "provenance": {"names": list(provenances), "code": code,
                              "commit_problem": publish_dm.commit_problem(code)},
               "bytes": sizes, "bytes_total": sum(sizes.values()), "produced_at": _now(),
               "seconds_to_build": round(time.time() - started, 1), "check": None}
    publish_dm.write_json(work / "summary.json", summary)
    shutil.rmtree(final, ignore_errors=True)
    os.replace(work, final)
    summary["draft_dir"] = str(final)
    if check:
        step("validate", 0, 1)
        summary["check"] = check_draft(final, interpreter)
    summary["digest"] = draft_digest(final)
    step("finished", 1, 1)
    publish_dm.write_json(final / "summary.json", summary)
    return summary


def _interest_fields(e: dict | None) -> tuple[bool, str | None]:
    """(of_interest, interest_note): the note says where the mark comes from (only on of_interest true: the store
    warns about a note on a false one)."""
    if not e:
        return False, None
    if not e["of_interest"]:
        return False, None
    s = e.get("statement")
    if e["source"] == "human" and s:
        note = f"set by {s['author']} on {str(s['ts'])[:10]}" + (f": {s['note']}" if s.get("note") else "")
    else:
        v = e["why"]["values"]
        note = (f"machine default: measured in 3D for {v.get('seconds')} s over a span of {v.get('span')} s"
                if e["why"]["code"] == "interest.why.long_3d" else "machine default")
    return True, note[:500]


def _mark_human(payload: dict, dets, reviewed: np.ndarray) -> None:
    """Per-detection ``tracklet_provenance`` = HUMAN_PROVENANCE for the rows whose assignment is human-reviewed (the
    file's default stays the machine provenance). Rows are found by their source id ``camera/frame/row-in-frame``."""
    start = dets.start
    for frame in payload["frames"]:
        f = int(frame["frame"])
        for d in frame["detections"]:
            sid = d["source_id"].rsplit("/", 1)[-1]
            if sid.startswith("R"):
                continue
            row = int(start[f]) + int(sid)
            if reviewed[row] and "tracklet_provenance" not in d:
                d["tracklet_provenance"] = HUMAN_PROVENANCE


def _identities_payload(dataset, linked_of, dense, frame_of_row, rec_members, classes, eff, in_tracks, provenance):
    """identities.json: one row per identity with a published member (camera, tracklet id, frame range)."""
    from data_engine.workers import publish_dm
    members: dict[int, list] = {}
    for camera in linked_of:
        for who, tls in publish_dm._members(linked_of[camera], dense[camera], frame_of_row[camera]).items():
            for tl, low, high in tls:
                members.setdefault(int(who), []).append({"camera": camera, "tracklet_id": int(tl),
                                                         "frame_range": [int(low), int(high)]})
        for who, tl, low, high in rec_members.get(camera, []):
            members.setdefault(int(who), []).append({"camera": camera, "tracklet_id": int(tl),
                                                     "frame_range": [int(low), int(high)]})
    rows, n_interest = [], 0
    for i in sorted(members):
        oi, note = _interest_fields(eff.get(i))
        n_interest += oi
        row = {"identity_id": i, "members": sorted(members[i], key=lambda m: (m["frame_range"][0], m["camera"],
                                                                               m["tracklet_id"])),
               "track_id": i if i in in_tracks else None, "of_interest": oi,
               "class": classes.get(i, config.DEFAULT_CLS), "provenance": provenance}
        if note:
            row["interest_note"] = note
        rows.append(row)
    stats = {"identities": len(rows), "of_interest": n_interest, "with_3d_track": sum(r["track_id"] is not None
                                                                                       for r in rows),
             "statements": sum(1 for i in members if (eff.get(i) or {}).get("source") == "human")}
    return {"schema_version": 1, "dataset": dataset, "identities": rows}, stats


def _supersedes(dataset: str, existing: list) -> list[str]:
    """The sets of the newest earlier de2 version of this dataset (never anything else: never cvat_identity)."""
    import re
    pat = re.compile(rf"^{re.escape(dataset)}\.([a-z_]+)\.de2_[A-Za-z0-9]+_v(\d+)$")
    found = [(int(m.group(2)), s["name"]) for s in existing for m in [pat.match(s["name"])] if m]
    if not found:
        return []
    top = max(v for v, _ in found)
    return sorted(n for v, n in found if v == top)


def draft_digest(draft_dir: Path) -> str:
    """sha256 over the draft's set files (relative path and content), the same draft gives the same digest."""
    h = hashlib.sha256()
    d = Path(draft_dir)
    for kind in KINDS:
        for p in sorted((d / kind).rglob("*")):
            if p.is_file():
                h.update(p.relative_to(d).as_posix().encode() + b"\0")
                h.update(hashlib.sha256(p.read_bytes()).digest())
    h.update(json.dumps(json.loads((d / "draft.json").read_text(encoding="utf-8")), sort_keys=True).encode())
    return h.hexdigest()


def _set_classes(payload: dict, dense: np.ndarray, ident: np.ndarray, classes: dict, extra: dict | None) -> None:
    """Detections take the class of their identity (unassigned: config.DEFAULT_CLS)."""
    rows = np.flatnonzero(dense >= 0)
    cls_of_tid = {}
    for row in rows.tolist():
        i = int(ident[row])
        cls_of_tid[int(dense[row])] = classes.get(i, config.DEFAULT_CLS) if i >= 0 else config.DEFAULT_CLS
    for frame in payload["frames"]:
        for d in frame["detections"]:
            d["class"] = cls_of_tid.get(int(d["tracklet_id"]), config.DEFAULT_CLS)
    if extra is not None and len(extra["frame"]):  # recovered detections: their identity's class
        by_key = {}
        for f, who in zip(extra["frame"].tolist(), extra["identity"].tolist()):
            by_key.setdefault(int(f), []).append(classes.get(int(who), config.DEFAULT_CLS))
        for frame in payload["frames"]:
            mine = [d for d in frame["detections"] if "/R" in d["source_id"]]
            for d, cls in zip(mine, by_key.get(int(frame["frame"]), [])):
                d["class"] = cls


def _cant_tell(state, exported) -> list[tuple[int, int]]:
    """The pairs of exported identities a manager marked "can't tell" (de2.aside): said in the identities' notes."""
    from . import aside
    from .questions import Engine
    keep = set(exported) if exported is not None else None
    return sorted({(min(a, b), max(a, b)) for a, b in aside.cant_tell_pairs(Engine.of(state))
                   if keep is None or (a in keep and b in keep)})


def _notes(state, counts, total, in_3d, human_rows, stride, done_summary, recovered, interpolated=0,
           scope: dict | None = None, cant_tell=()) -> dict:
    sample = "every sync instant (10 Hz)" if stride == 1 else f"every {stride}th sync instant"
    scope = scope or {"kind": "all"}
    lead = " " + SCOPE_TEXT[scope["kind"]] + ((f" Left out: {scope['left_out']['identities']} identities, "
                                                f"{scope['left_out']['detections']} detections.")
                                               if scope["kind"] == "of_interest_only" else "")
    common = lead + (f" DRAFT built by de2 from workspace {state.ws.dataset} at evidence {counts['last_evidence']}: "
              f"{counts['human']} human statement(s) applied. Published detections: {total}, of which {in_3d} belong to "
              f"an identity's 3D track; {human_rows} have a human-reviewed identity assignment. Identities with open items listed (possible matches, "
              f"possible switches inside, gaps over {done_summary['gap_s']:g} s): {done_summary['open']} of "
              f"{done_summary['assessed']} with >= {done_summary['min_clear']} clear detections. 3D positions: source measured, or interpolated over gaps of at most "
              f"{config.PUBLISH_INTERPOLATE_MAX} instants ({interpolated} positions); joints null where unmeasured; "
              f"a measured position may have xyz null (root unmeasured) with its measured joints. Recovered "
              f"detections: {recovered}. Sampling: "
              f"{sample}.")
    return {"frame_alignment": "Time alignment of the cameras on the common 10 Hz timeline, as aligned indices." + common,
            "two_d_tracklets": "Per-camera detections (boxes, COCO17 keypoints) with camera-local tracklet ids (de2 "
                               "tracklets)." + common,
            "three_d_tracks": "One 3D track per de2 identity: cross-camera tracklet membership plus world positions "
                              "(inches, z up) and 17-joint skeletons, per position its source and n_views, per track of_interest."
                              + common,
            "identities": "Every de2 identity (also those seen by one camera only) as its 2D tracklets, with "
                          "of_interest (a person's statement, else the machine default) and its 3D track if any."
                          + common + (f" Pairs nobody could tell apart (kept as two identities): {len(cant_tell)}, de2 "
                                      "identities " + "; ".join(f"{a} and {b}" for a, b in cant_tell) + "."
                                      if cant_tell else "")}


# --------------------------------------------------------------------------- validation (data_management, scratch)
# One step of the check, run in data_management's interpreter: argv = src, draft dir, scratch store, step[, camera].
# The store's own LabelStore.publish validates every set it is given (schema, semantics, provenance, dependencies,
# member existence); nothing here checks anything itself. The steps let the per-camera two_d files be validated side
# by side: each camera's file is published as its own two_d set (every two_d check is per file), and the three_d set
# then depends on all of them, so its member check sees every camera's tracklets.
_CHECK_STEP = r"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from data_engine.workers import publish_dm
from data_management.label_sets import LabelSetDraft, LabelStore, Provenance
draft, scratch, step = Path(sys.argv[2]), Path(sys.argv[3]).resolve(), sys.argv[4]
real = publish_dm.real_store_root().resolve()
assert scratch != real and real not in scratch.parents and scratch not in real.parents, "scratch is the real store"
spec = json.loads((draft / "draft.json").read_text(encoding="utf-8"))
store = LabelStore(scratch)
names, deps = spec["names"], spec["dependencies"]
started = time.time()
def publish(name, kind, dependencies, source):
    store.publish(LabelSetDraft(name=name, label_type=kind, dataset=spec["dataset"], production_notes=spec["notes"][kind],
                                producer=publish_dm.PRODUCER, dependencies=dependencies, source_dir=source))
try:
    if step == "setup":
        store.init()
        for record in spec["provenances"].values():
            record = publish_dm._placeholder(record, "SCRATCH CHECK ONLY - placeholder commit")
            store.register_provenance(Provenance(name=record["name"], kind=record["kind"],
                                                 description=record["description"],
                                                 reproduction=record["reproduction"]))
        publish(names["frame_alignment"], "frame_alignment", [], draft / "frame_alignment")
    elif step == "camera":
        camera = sys.argv[5]
        part = scratch.parent / (scratch.name + "_part_" + camera)
        (part / "cameras").mkdir(parents=True)
        src = draft / "two_d_tracklets" / "cameras" / (camera + ".json")
        try:
            (part / "cameras" / src.name).hardlink_to(src)
        except OSError:
            import shutil
            shutil.copyfile(src, part / "cameras" / src.name)
        publish(names["two_d_tracklets"] + "." + camera.replace("_", "-"), "two_d_tracklets",
                deps["two_d_tracklets"], part)
    elif step == "tracks":
        parts = [n for n in sorted(store.sets()) if n.startswith(names["two_d_tracklets"] + ".")]
        publish(names["three_d_tracks"], "three_d_tracks", parts + [names["frame_alignment"]], draft / "three_d_tracks")
    elif step == "identities":
        parts = [n for n in sorted(store.sets()) if n.startswith(names["two_d_tracklets"] + ".")]
        publish(names["identities"], "identities", parts + [names["three_d_tracks"], names["frame_alignment"]],
                draft / "identities")
    print(json.dumps({"ok": True, "seconds": round(time.time() - started, 1)}))
except Exception as exc:  # LabelStoreError carries the validator's messages
    print(json.dumps({"ok": False, "error": str(exc)[:6000], "seconds": round(time.time() - started, 1)}))
"""


def _interpreter() -> Path:
    from data_engine.config import load_site
    return load_site().interpreter("data_management")


def check_draft(draft_dir: Path, interpreter: Path | None = None) -> dict:
    """Validate a draft as the label store would, in data_management's interpreter, into a throw-away scratch store
    in the temp directory: its sets are published there with ``LabelStore.publish`` (which validates each), the
    per-camera two_d files side by side (one process each, ``config.PUBLISH_CHECK_PROCESSES`` at a time), then the
    three_d set against all of them. Returns ``{ok, error_count, errors, seconds: {step: s}}`` (also ``check.json``)."""
    import tempfile
    draft_dir = Path(draft_dir)
    python = str(Path(interpreter) if interpreter is not None else _interpreter())
    src = str(Path(__file__).resolve().parents[1])
    (draft_dir / "check.json").unlink(missing_ok=True)
    base = Path(tempfile.mkdtemp(prefix="de2_check_"))
    scratch = base / "store"
    report = {"ok": True, "error_count": 0, "errors": [], "seconds": {}}
    started = time.time()

    def run(args):
        return subprocess.Popen([python, "-c", _CHECK_STEP, src, str(draft_dir), str(scratch), *args],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def finish(name, proc) -> bool:
        try:
            out, err = proc.communicate(timeout=config.PUBLISH_CHECK_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = "", "timed out"
        try:
            r = json.loads(out.strip().splitlines()[-1])
        except (ValueError, IndexError):
            r = {"ok": False, "error": "validator failed: " + " | ".join((err or "").strip().splitlines()[-3:])}
        report["seconds"][name] = r.get("seconds")
        if not r.get("ok"):
            report.update(ok=False, error_count=report["error_count"] + 1)
            report["errors"].append(f"{name}: {r.get('error')}")
        return bool(r.get("ok"))

    try:
        if finish("setup", run(["setup"])):
            cameras = sorted(p.stem for p in (draft_dir / "two_d_tracklets" / "cameras").glob("*.json"))
            pending = list(cameras)
            running: list = []
            while pending or running:
                while pending and len(running) < config.PUBLISH_CHECK_PROCESSES:
                    c = pending.pop(0)
                    running.append((c, run(["camera", c])))
                c, proc = running.pop(0)
                finish(f"two_d:{c}", proc)
            if report["ok"] and finish("three_d", run(["tracks"])) and (draft_dir / "identities").is_dir():
                finish("identities", run(["identities"]))
    finally:
        shutil.rmtree(base, ignore_errors=True)
    report["seconds"]["total"] = round(time.time() - started, 1)
    tmp = draft_dir / "check.json.tmp"
    tmp.write_text(json.dumps(report, indent=1), encoding="utf-8")
    os.replace(tmp, draft_dir / "check.json")
    return report


def drafts(state: State) -> list[dict]:
    """The drafts of this workspace, newest first: [{tag, produced_at, ok, tracks, detections}] (no paths)."""
    root = state.ws.root / DRAFTS_DIR
    out = []
    for d in sorted(root.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True) if root.is_dir() else []:
        if d.name.endswith(".tmp") or not (d / "summary.json").is_file():
            continue
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        rec = _read_json(d / PUBLISH_RECORD)
        out.append({"tag": s["tag"], "produced_at": s["produced_at"], "check": s.get("check"),
                    "tracks": s["tracks"]["tracks"], "positions": s["tracks"]["positions"],
                    "interpolated": s["tracks"].get("interpolated", 0),
                    "share_interpolated": s["tracks"].get("share_interpolated", 0.0),
                    "detections": s["detections"]["published"], "blocked_by": s.get("blocked_by", []),
                    "share_in_3d": s["detections"].get("share_in_3d_tracks"),
                    "human_reviewed": s["detections"].get("human_reviewed"),
                    "identities": s.get("identities"), "sets": s.get("sets"), "order": s.get("order"),
                    "calibration": {k: (s.get("calibration") or {}).get(k) for k in ("version", "sha256", "file")},
                    "supersedes": s.get("supersedes") or [], "digest": s.get("digest"),
                    "scope": s.get("scope") or {"kind": "all"},
                    "seconds_to_build": s.get("seconds_to_build"),
                    "published": ({k: rec.get(k) for k in ("status", "by", "at", "sets", "error")} if rec else None)})
    return out


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------------- confirmation and publication
PUBLISH_RECORD = "publish.json"
_PUBLISHING: dict = {}
_PUBLISHING_LOCK = __import__("threading").Lock()


def draft_dir(state: State, tag: str) -> Path:
    import re
    if not re.fullmatch(r"de2_[A-Za-z0-9]+_v\d+", str(tag)):
        raise Refused("publish.no_draft")
    d = state.ws.root / DRAFTS_DIR / tag
    if not (d / "summary.json").is_file() or not (d / "draft.json").is_file():
        raise Refused("publish.no_draft")
    return d


def basis_now(state: State, eff: dict | None = None) -> dict:
    """What a draft's ``basis`` is compared with: the state's last evidence id, the calibration in use, the
    of-interest statements, and WHO is of interest now (statements and machine defaults: ``interest.membership``)."""
    from . import interest
    log = state.log(limit=1)
    eff = interest.effective(state) if eff is None else eff
    return {"evidence_last_id": int(log[0]["id"]) if log else 0,
            "calibration_sha256": (state.ws.source().get("calibration") or {}).get("sha256"),
            "interest": interest.fingerprint(state), "of_interest_set": interest.membership(eff)}


def preconditions(state: State, tag: str, store, calibration_choice: str | None = None, eff=None,
                  done_result=None) -> dict:
    """Everything the confirmation screen shows and checks, for the draft ``tag`` against the state now and the store:
    {blocked: [{code, values}], acknowledge: [{identity, n_clear, label}], calibration: {recording, active, differs,
    choice}, sets, order, supersedes, format, real}. ``blocked`` empty and every listed identity acknowledged = the
    publication may go ahead. Stale (``publish.stale_draft``): the evidence, the calibration or the of-interest
    statements moved since the draft was built, its files changed, or its set names are no longer the next version."""
    from . import dm_adapter
    d = draft_dir(state, tag)
    summary, spec = _read_json(d / "summary.json"), _read_json(d / "draft.json")
    from . import interest
    blocked = []
    eff = interest.effective(state) if eff is None else eff
    state_blocks = can_publish(state, done_result, eff)
    acknowledge = []
    for b in state_blocks:
        if b["code"] == "publish.blocked.open_of_interest":
            acknowledge = open_of_interest(state, eff, done_result)
        else:
            blocked.append(b)
    now, then = basis_now(state, eff), spec.get("basis") or {}
    moved = [k for k in ("evidence_last_id", "calibration_sha256", "interest", "of_interest_set")
             if now.get(k) != then.get(k)]
    if summary.get("digest") != draft_digest(d):
        moved.append("files")
    if moved:
        blocked.append({"code": "publish.stale_draft", "values": {"what": moved}})
    check = summary.get("check") or {}
    if not check.get("ok"):
        blocked.append({"code": "publish.blocked.check", "values": {"errors": check.get("error_count", 0)}})
    fmt = {"ok": False, "missing": []}
    cal = {"recording": {"version": (spec.get("calibration") or {}).get("version"),
                         "sha256": (spec.get("calibration") or {}).get("sha256"),
                         "file": (spec.get("calibration") or {}).get("file")},
           "active": None, "differs": False, "choice": calibration_choice}
    try:
        fmt = store.format()
        if not fmt["ok"]:
            blocked.append({"code": "publish.blocked.format", "values": {"missing": fmt["missing"]}})
        if store.real and not config.publish_real_store_cleared():
            blocked.append({"code": "publish.blocked.real_store_not_cleared", "values": {}})
        existing = store.sets(spec["dataset"])
        taken = sorted(set(spec["names"].values()) & {s["name"] for s in existing})
        if taken or next_tag(spec["dataset"], existing) != tag:
            blocked.append({"code": "publish.stale_draft", "values": {"what": ["version"], "taken": taken}})
        if cal["recording"]["sha256"] and not cal["recording"]["version"]:
            blocked.append({"code": "publish.blocked.calibration_unregistered",
                            "values": {"sha256": cal["recording"]["sha256"][:12]}})
        if cal["recording"]["sha256"]:
            active = store.calibration(spec["dataset"])
            cal["active"] = active and {k: active.get(k) for k in ("version", "sha256")}
            cal["differs"] = not active or active.get("sha256") != cal["recording"]["sha256"]
            if cal["differs"] and calibration_choice != "recording":
                blocked.append({"code": "publish.blocked.calibration", "values": {
                    "recording": cal["recording"]["version"], "active": (active or {}).get("version")}})
            known = {v["version"]: v["sha256"] for v in store.calibration_versions(spec["dataset"])}
            if cal["recording"]["version"] in known and known[cal["recording"]["version"]] != cal["recording"]["sha256"]:
                blocked.append({"code": "publish.stale_draft", "values": {"what": ["calibration_version"]}})
    except dm_adapter.StoreError as exc:
        blocked.append({"code": "publish.blocked.store", "values": {"error": exc.code}})
    return {"tag": tag, "blocked": blocked, "acknowledge": acknowledge, "calibration": cal,
            "sets": spec["names"], "order": list(KINDS), "supersedes": spec.get("supersedes") or [],
            "format": fmt, "real": bool(getattr(store, "real", False)), "digest": summary.get("digest"),
            "scope": summary.get("scope") or {"kind": "all"}}


def confirm_publish(state: State, tag: str, author: str, typed: str, acknowledged=(), calibration_choice=None,
                    store=None, check=None, progress=None) -> dict:
    """Publish the draft ``tag`` - the admin's confirmation: ``typed`` must be the tag (the screen names the four
    sets it makes), every open of-interest identity must be in ``acknowledged``, nothing else may block
    (``preconditions``). Then: a fresh ``check_draft`` (``check``), the calibration version registered (if new), the
    provenances registered, the sets published in ``KINDS`` order with replace=False - on a failure the sets just made
    are deleted in reverse order and nothing is activated - the store's validate (a failure rolls back the same way),
    the calibration activated for the dataset when the publisher chose the recording's own; then the confirmation is
    recorded as human evidence (kind ``publish``) and as ``publish.json`` next to the draft. No undo: a correction is
    a newer version."""
    from . import dm_adapter
    step = progress or (lambda *a: None)
    store = store if store is not None else dm_adapter.open_store(real_ok=True)
    if str(typed).strip() != tag:
        raise Refused("publish.confirm_mismatch", tag=tag)
    pre = preconditions(state, tag, store, calibration_choice)
    if pre["blocked"]:
        b = pre["blocked"][0]
        raise Refused(b["code"], **b["values"])
    acks = {int(i) for i in acknowledged or ()}
    missing = [e["identity"] for e in pre["acknowledge"] if e["identity"] not in acks]
    if missing:
        raise Refused("publish.needs_acknowledgement", identities=missing)
    d = draft_dir(state, tag)
    spec = _read_json(d / "draft.json")
    step("check", 0, 1)
    report = (check or check_draft)(d)
    if not report.get("ok"):
        raise Refused("publish.blocked.check", errors=report.get("error_count", 1))
    record = {"tag": tag, "status": "publishing", "by": author, "at": _now(), "dataset": spec["dataset"],
              "workspace": state.ws.dataset, "digest": pre["digest"], "sets": spec["names"], "order": list(KINDS),
              "supersedes": spec.get("supersedes") or [], "acknowledged": sorted(acks & {e["identity"] for e in
                                                                                       pre["acknowledge"]}),
              "calibration": pre["calibration"], "basis": spec.get("basis"), "real": pre["real"]}
    _write_record(d, record)
    try:
        _publish_sets(store, d, spec, author, pre["calibration"], step)
    except Exception as exc:
        record.update(status="failed", error=getattr(exc, "code", type(exc).__name__),
                      detail=str(getattr(exc, "detail", exc))[:2000], finished=_now())
        _write_record(d, record)
        if isinstance(exc, Refused):
            raise
        if isinstance(exc, dm_adapter.StoreError):
            raise Refused(exc.code) from exc
        raise Refused("publish.failed", error=record["error"]) from exc
    if isinstance(store, dm_adapter.DMStore):
        try:
            record["write_back"] = bool(_write_back(state, store))
        except Exception as exc:  # the sets are published; the write-back's failure is reported, not hidden
            record["write_back_error"] = str(exc)[:500]
    record.update(status="published", finished=_now())
    out = state.say_published({k: record[k] for k in ("tag", "dataset", "digest", "sets", "acknowledged",
                                                      "calibration", "supersedes", "real")}, author)
    record["evidence"] = out.evidence_id
    _write_record(d, record)
    return record


def _write_record(d: Path, record: dict) -> None:
    tmp = d / (PUBLISH_RECORD + ".tmp")
    tmp.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, d / PUBLISH_RECORD)


def _publish_sets(store, d: Path, spec: dict, author: str, cal: dict, step) -> list[str]:
    """Register, publish in order, validate; roll back what this call made on any failure (sets in reverse order).
    Returns the set names made."""
    dataset = spec["dataset"]
    version = (cal.get("recording") or {}).get("version")
    if version and spec.get("calibration", {}).get("candidate"):
        # only a de2 candidate is new to data_management; a version it already holds is never registered again
        step("calibration", 0, 1)
        known = {v["version"] for v in store.calibration_versions(dataset)}
        if version not in known:
            store.register_calibration(dataset, spec["calibration"]["path"], version,
                                       {"by": author, "from": "de2 calibration decision, published with the labels",
                                        "workspace_tag": spec["tag"], "accepted_by": author},
                                       base_version=spec["calibration"].get("base_version"))
    for record in spec["provenances"].values():
        store.register_provenance(record)
    made: list[str] = []
    try:
        for n, kind in enumerate(KINDS):
            step("sets", n, len(KINDS))
            store.publish_set(spec["names"][kind], kind, dataset, spec["notes"][kind], "de2 publish",
                              spec["dependencies"][kind], d / kind,
                [s for s in spec.get("supersedes") or [] if f".{kind}." in s])
            made.append(spec["names"][kind])
        step("validate", 0, 1)
        v = store.validate()
        if not v["ok"]:
            from .dm_adapter import StoreError
            raise StoreError("publish.store_invalid", "; ".join(v["errors"][:5]))
    except Exception:
        for name in reversed(made):
            try:
                store.delete_set(name)
            except Exception:  # pragma: no cover - reported by the store's validate on the next attempt
                log_ = __import__("logging").getLogger("de2.publish")
                log_.exception("could not delete %s while rolling back", name)
        raise
    if version and cal.get("differs") and cal.get("choice") == "recording":
        step("activate", 0, 1)
        store.activate_calibration(dataset, version, author, f"published with the labels {spec['tag']}")
    return made


def start_publish(state: State, tag: str, author: str, typed: str, acknowledged=(), calibration_choice=None,
                  store=None, check=None) -> dict:
    """``confirm_publish`` in a background thread (one per workspace; ``publish.busy`` while one runs); its state is
    ``publish_status``. The refusals that need no work (typed tag, preconditions) are raised at once."""
    import threading
    from . import dm_adapter
    store = store if store is not None else dm_adapter.open_store(real_ok=True)
    if str(typed).strip() != tag:
        raise Refused("publish.confirm_mismatch", tag=tag)
    key = str(Path(state.ws.root).resolve())
    with _PUBLISHING_LOCK:
        job = _PUBLISHING.get(key)
        if job is not None and job["thread"].is_alive():
            raise Refused("publish.busy")
        pre = preconditions(state, tag, store, calibration_choice)
        if pre["blocked"]:
            b = pre["blocked"][0]
            raise Refused(b["code"], **b["values"])
        missing = [e["identity"] for e in pre["acknowledge"] if e["identity"] not in {int(i) for i in acknowledged}]
        if missing:
            raise Refused("publish.needs_acknowledgement", identities=missing)
        job = {"tag": tag, "stage": "starting", "done": 0, "total": 0, "result": None, "error": None}

        def progress(stage, done_, total):
            job.update(stage=stage, done=done_, total=total)

        def run():
            try:
                job["result"] = confirm_publish(state, tag, author, typed, acknowledged, calibration_choice, store,
                                                check, progress)
                job["stage"] = "published"
            except Refused as exc:
                job.update(stage="failed", error={"code": exc.code, "values": exc.values})
            except Exception as exc:  # reported, not raised in a thread
                job.update(stage="failed", error={"code": "publish.failed", "values": {"error": type(exc).__name__}})
        job["thread"] = threading.Thread(target=run, name=f"de2-publish-{tag}", daemon=True)
        _PUBLISHING[key] = job
        job["thread"].start()
    return publish_status(state)


def publish_status(state: State) -> dict:
    key = str(Path(state.ws.root).resolve())
    with _PUBLISHING_LOCK:
        job = _PUBLISHING.get(key)
    if job is None:
        return {"running": False}
    out = {k: job[k] for k in ("tag", "stage", "done", "total", "error")}
    out["running"] = job["thread"].is_alive()
    if job["result"]:
        out["result"] = {k: job["result"].get(k) for k in ("status", "by", "at", "sets", "evidence", "acknowledged")}
    return out


# --------------------------------------------------------------------------- comparing two drafts
def _load_tracks(draft: Path) -> list[dict]:
    return json.loads((Path(draft) / "three_d_tracks" / "tracks.json").read_text(encoding="utf-8"))["tracks"]


def _det_count(draft: Path) -> dict:
    out = {}
    for p in sorted((Path(draft) / "two_d_tracklets" / "cameras").glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        out[p.stem] = sum(len(f["detections"]) for f in data["frames"])
    return out


def compare(new_dir: Path, old_dir: Path, tolerance_in: float | None = None) -> dict:
    """Differences between two drafts of one recording. Tracks are paired by their members (camera, frame range):
    the pair with the most shared members first. Per pair the positions at common aligned indices are compared."""
    tol = config.PUBLISH_COMPARE_TOLERANCE_IN if tolerance_in is None else float(tolerance_in)
    a, b = _load_tracks(new_dir), _load_tracks(old_dir)

    def keys(tr):
        return {(m["camera"], tuple(m["frame_range"])) for m in tr["members"]}
    ka, kb = [keys(x) for x in a], [keys(x) for x in b]
    owner = {}
    for j, ks in enumerate(kb):
        for k in ks:
            owner[k] = j
    pairs, used_b = [], set()
    candidates = []
    for i, ks in enumerate(ka):
        shared: dict[int, int] = {}
        for k in ks:
            j = owner.get(k)
            if j is not None:
                shared[j] = shared.get(j, 0) + 1
        for j, n in shared.items():
            candidates.append((-n, i, j))
    used_a = set()
    for n, i, j in sorted(candidates):
        if i in used_a or j in used_b:
            continue
        used_a.add(i), used_b.add(j)
        pairs.append((i, j, -n))
    same_members = sum(1 for i, j, n in pairs if ka[i] == kb[j])
    dist, compared, missing_new, missing_old = [], 0, 0, 0
    for i, j, _ in pairs:
        # roots only: a position without a root (xyz null, joints only) is not compared
        pa = {p["aligned_index"]: p["xyz"] for p in a[i].get("positions", []) if p.get("xyz") is not None}
        pb = {p["aligned_index"]: p["xyz"] for p in b[j].get("positions", []) if p.get("xyz") is not None}
        common = sorted(set(pa) & set(pb))
        compared += len(common)
        missing_new += len(set(pb) - set(pa))
        missing_old += len(set(pa) - set(pb))
        if common:
            dist.append(np.linalg.norm(np.array([pa[k] for k in common]) - np.array([pb[k] for k in common]), axis=1))
    d = np.concatenate(dist) if dist else np.zeros(0)
    members_a, members_b = sum(len(x) for x in ka), sum(len(x) for x in kb)
    return {"tracks": {"new": len(a), "old": len(b), "paired": len(pairs), "same_members": same_members,
                       "only_new": len(a) - len(pairs), "only_old": len(b) - len(pairs)},
            "members": {"new": members_a, "old": members_b, "shared": len(set().union(*ka) & set().union(*kb))
                        if ka and kb else 0},
            "positions": {"new": sum(len(x.get("positions", [])) for x in a),
                          "old": sum(len(x.get("positions", [])) for x in b), "compared": compared,
                          "within_tolerance": int((d <= tol).sum()), "tolerance_in": tol,
                          "median_in": round(float(np.median(d)), 3) if len(d) else None,
                          "max_in": round(float(d.max()), 3) if len(d) else None,
                          "only_in_old_tracks": missing_new, "only_in_new_tracks": missing_old},
            "detections": {"new": _det_count(new_dir), "old": _det_count(old_dir)}}


def main_draft(dataset: str, data_root=None, out=None, stride=None, check=True, progress_file=None) -> dict:
    """``python -m de2 publish DATASET --draft [--progress FILE]``."""
    from .workspace import Workspace
    st = State.open(Workspace.of(dataset, data_root))
    started = time.time()

    def progress(stage, done_, total):
        if progress_file:
            _write_progress(Path(progress_file), {"stage": stage, "done": done_, "total": total,
                                                  "seconds": round(time.time() - started, 1)})
    from . import dm_adapter
    try:
        store = dm_adapter.open_store(read_only=True)  # names the next version and the calibration version
    except dm_adapter.StoreError:
        store = None
    try:
        s = build_draft(st, out=Path(out) if out else None, stride=stride, check=check, progress=progress,
                        store=store)
    except Exception as exc:
        if progress_file:
            _write_progress(Path(progress_file), {"stage": "failed", "error": getattr(exc, "code", type(exc).__name__),
                                                  "seconds": round(time.time() - started, 1)})
        raise
    if progress_file:
        _write_progress(Path(progress_file), {"stage": "finished", "tag": s["tag"], "check_ok": (s["check"] or {}).get(
            "ok"), "seconds": round(time.time() - started, 1)})
    print(json.dumps({"draft": s["draft_dir"], "tag": s["tag"], "tracks": s["tracks"]["tracks"],
                      "positions": s["tracks"]["positions"], "members": s["tracks"]["members"],
                      "detections": s["detections"]["published"], "identities": s["identities"],
                      "interpolated": s["tracks"]["interpolated"],
                      "check": s["check"], "blocked_by": s["blocked_by"], "seconds": s["seconds_to_build"]},
                     indent=1, default=str))
    return s


# --------------------------------------------------------------------------- the draft as a background job
_JOBS: dict[str, subprocess.Popen] = {}
_JOBS_LOCK = __import__("threading").Lock()


def _write_progress(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({**value, "updated": _now()}), encoding="utf-8")
    os.replace(tmp, path)


def _job_dir(ws) -> Path:
    return Path(ws.root) / DRAFTS_DIR


def start_job(ws, data_root=None, check: bool = True) -> dict:
    """Build (and validate) a draft of the whole recording in its own process; never inside a request. Refused while
    one runs (``publish.busy``). Its progress is ``job_status``; ``cancel_job`` stops it."""
    key = str(Path(ws.root).resolve())
    with _JOBS_LOCK:
        proc = _JOBS.get(key)
        if proc is not None and proc.poll() is None:
            raise Refused("publish.busy")
        d = _job_dir(ws)
        d.mkdir(parents=True, exist_ok=True)
        progress = d / "job.progress.json"
        _write_progress(progress, {"stage": "starting", "seconds": 0.0})
        cmd = [sys.executable, "-m", "de2", "publish", ws.dataset, "--draft", "--progress", str(progress)]
        if data_root is not None:
            cmd += ["--data-root", str(data_root)]
        if not check:
            cmd.append("--no-check")
        log = open(d / "job.log", "w", encoding="utf-8")
        flags = 0x00000200 if os.name == "nt" else 0  # CREATE_NEW_PROCESS_GROUP
        _JOBS[key] = subprocess.Popen(cmd, cwd=str(Path(__file__).resolve().parents[1]), stdout=log,
                                      stderr=subprocess.STDOUT, creationflags=flags,
                                      start_new_session=(os.name != "nt"))
        log.close()
    return job_status(ws)


def job_status(ws) -> dict:
    """{running, stage, done, total, seconds, ...} of this workspace's draft job (no paths)."""
    key = str(Path(ws.root).resolve())
    with _JOBS_LOCK:
        proc = _JOBS.get(key)
    running = proc is not None and proc.poll() is None
    path = _job_dir(ws) / "job.progress.json"
    try:
        p = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        p = {}
    if not running and p.get("stage") not in (None, "finished", "failed", "cancelled"):
        p["stage"] = "failed" if proc is not None else "interrupted"  # the process ended without saying how
    return {"running": running, **{k: v for k, v in p.items() if k in ("stage", "done", "total", "seconds", "tag",
                                                                         "check_ok", "error", "updated")}}


def cancel_job(ws) -> bool:
    """Stop the running draft job (and its validator) and drop its half-written draft. False when none runs."""
    key = str(Path(ws.root).resolve())
    with _JOBS_LOCK:
        proc = _JOBS.get(key)
        if proc is None or proc.poll() is not None:
            return False
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        else:
            import signal
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
    for tmp in _job_dir(ws).glob("*.tmp"):
        shutil.rmtree(tmp, ignore_errors=True)
    _write_progress(_job_dir(ws) / "job.progress.json", {"stage": "cancelled"})
    return True


if __name__ == "__main__":  # pragma: no cover
    sys.exit("use: python -m de2 publish DATASET --draft")

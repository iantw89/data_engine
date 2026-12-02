"""Label-set DRAFTS of a whole recording from the de2 state, in the formats the old engine publishes.

The owner publishes whole recordings only. This milestone builds and validates drafts; anything beyond a draft is
refused in code (``publish`` raises ``Refused('publish.drafts_only')``): publishing into the real label store needs an
explicit human confirmation flow that has not been designed yet.

Formats and rules are the old publish worker's (``data_engine.workers.publish_dm``), reused by import where they are
pure: ``aligned_indices`` / ``build_alignment`` / ``positions_agreement`` (frame_alignment), ``build_camera_tracklets``
(two_d_tracklets, one file per camera), ``build_tracks`` (three_d_tracks), ``write_json`` and the provenance records.
Mapping from the state:

* 2D: every kept detection without a flag of ``state.OUT`` (``not_object`` / ``mixed`` / ``retired`` / ``unusable``:
  an unusable image is still a person but is left out of publication altogether), with its de2 tracklet as the
  camera-local tracklet (dense ids per camera, as the old worker numbers them). ``bad_pose`` detections are published
  and keep their identity; they give no 3D. Recovered detections (``de2.recover``'s store) are published with the
  recover provenance and their own tracklets, as the old worker publishes its recovered poses.
* 3D: one track per identity (``track_id`` = identity id, ``class`` = ``identities.cls``); members = the identity's
  published tracklets (camera, tracklet id, frame range); positions = ``geometry3d.positions`` (metres -> inches; a
  position whose root is unmeasured is omitted, unmeasured joints are null).

Validation runs exactly as the old worker's ``check_drafts``: in data_management's interpreter (a subprocess, the way
the old stage runs its worker), into a throw-away scratch store under the temp directory - never the real store.

API: ``can_publish(state) -> [{code, values}]`` (what blocks publication); ``build_draft(state, out=None, stride=None,
check=True) -> summary``; ``publish(state, ...)`` -> always ``Refused``; ``compare(new_dir, old_dir)`` -> differences
between two drafts (track count, members, positions within ``config.PUBLISH_COMPARE_TOLERANCE_IN``).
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
KINDS = ("frame_alignment", "two_d_tracklets", "three_d_tracks")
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


def can_publish(state: State, done_result: dict | None = None) -> list[dict]:
    """What blocks publishing this recording: [{code, values}] (empty: nothing blocks, but a draft is still all that
    is made in this milestone)."""
    from . import done
    blocks = []
    if _reconcile_in_progress(state):
        blocks.append({"code": "publish.blocked.reconcile", "values": {}})
    a = done_result if done_result is not None else done.assess(state, config.PUBLISH_MIN_CLEAR)
    open_ = sorted((e for e in a["identities"].values() if e["n_clear"] >= config.PUBLISH_MIN_CLEAR
                    and e["status"] == "open"), key=lambda e: -e["n_clear"])
    if open_:
        blocks.append({"code": "publish.blocked.not_done",
                       "values": {"count": len(open_), "min_clear": config.PUBLISH_MIN_CLEAR,
                                  "identities": [e["identity"] for e in open_[:10]]}})
    try:
        state.verify()
    except AssertionError as exc:
        blocks.append({"code": "publish.blocked.verify", "values": {"problems": str(exc).count("\n") + 1}})
    return blocks


PUBLISH_ENABLED = False  # publication needs an explicit human confirmation flow that has not been designed yet


def publish(state: State, *args, labels_store=None, calibration_store=None, **kwargs):
    """Publishing into a label store: refused in this milestone (see the module docstring). Once enabled, a pipeline
    workspace's confirmed alignment generation and calibration decision are written back to data_management after
    the sets are published (``de2.pipeline.writeback.write_back``)."""
    if not PUBLISH_ENABLED:
        raise Refused("publish.drafts_only")
    _publish_sets(state, labels_store)  # pragma: no cover - not designed yet
    _write_back(state, labels_store, calibration_store)  # pragma: no cover


def _publish_sets(state: State, labels_store) -> None:  # pragma: no cover
    raise NotImplementedError("publication into the label store needs its confirmation flow first")


def _write_back(state: State, labels_store, calibration_store) -> dict | None:
    """After publication: a pipeline workspace's confirmed alignment generation and calibration decision go back to
    data_management (``de2.pipeline.writeback``)."""
    from .pipeline.core import Pipeline
    from .pipeline.writeback import write_back
    p = Pipeline(state.ws.dataset, state.ws.root.parent)
    return write_back(p, labels_store, calibration_store, real=True) if p.exists() else None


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
    # workspace's file: one source of truth (build_draft asserts the Geometry used the same file)
    calibration = Path(src["calibration"]["path"]) if src.get("calibration") else None
    return {"src": src, "old": old, "cameras": cameras, "native": native, "aligned_time": aligned_time,
            "alignment": alignment, "alignment_provenance": json.loads(prov.read_text(encoding="utf-8"))
            if prov.is_file() else None, "calibration_path": calibration,
            "dataset_json": Path(src["dataset_json"]["path"])}


def calibration_identity(src: dict) -> dict:
    """Which calibration made the labels, from source.json's descriptor (the file the Geometry read): ``file`` (its
    name), ``sha256``, ``label`` (the provenance sidecar ``<stem>.provenance.json`` beside it: its ``label``, else its
    ``file``, used only when the sidecar's sha256 is this file's), and ``standard_calibration``: the standard the file
    derives from when it carries the old stage's ``data_engine`` note, else the file's own name (a v12 file has no note:
    it read "unknown" before)."""
    desc = src.get("calibration") or {}
    if not desc.get("path"):
        return {}
    path = Path(desc["path"])
    out = {"file": path.name, "sha256": desc.get("sha256"), "label": None}
    side = path.with_name(path.stem + ".provenance.json")
    try:
        note = (json.loads(path.read_text(encoding="utf-8")).get("data_engine") or {}).get("source")
    except (OSError, ValueError):
        note = None
    try:
        meta = json.loads(side.read_text(encoding="utf-8")) if side.is_file() else {}
    except (OSError, ValueError):
        meta = {}
    if meta and meta.get("sha256") in (None, desc.get("sha256")):
        out["label"] = meta.get("label") or meta.get("file")
    out["standard_calibration"] = Path(str(note).replace("\\", "/")).stem if note else path.stem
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


def _positions(state: State, geometry) -> dict:
    """Per identity the measured positions as the old tracks table: t, identity, root (in), xyz (in)."""
    from .geometry3d import INCH
    t, ident, root, xyz, used = [], [], [], [], []
    for r in state.identities():
        with state.lock:
            p = geometry.positions(int(r["id"]))
        if not len(p):
            continue
        m = p.measured
        if not m.any():
            continue
        t.append(p.t[m].astype(np.int64))
        ident.append(np.full(int(m.sum()), int(r["id"]), np.int64))
        root.append(p.root[m].astype(np.float64) / INCH)
        xyz.append(p.joints[m].astype(np.float64) / INCH)
        bits = np.zeros(int(m.sum()), np.uint8)  # the cameras with a member detection (positions_agreement)
        for c in range(p.dets.shape[1]):
            bits |= ((p.dets[m, c] >= 0).astype(np.uint8) << c)
        used.append(np.repeat(bits[:, None], 17, axis=1))
    if not t:
        return {"t": np.zeros(0, np.int64), "identity": np.zeros(0, np.int64), "root": np.zeros((0, 3)),
                "xyz": np.zeros((0, 17, 3)), "used": np.zeros((0, 17), np.uint8)}
    return {"t": np.concatenate(t), "identity": np.concatenate(ident), "root": np.concatenate(root),
            "xyz": np.concatenate(xyz), "used": np.concatenate(used)}


def _row_tables(state: State, c: int, n_rows: int, lo: int):
    """Per store row of camera c (det ids lo..lo+n_rows-1): published?, tracklet (-1), identity (-1)."""
    d = np.arange(lo, lo + n_rows)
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


def _human_identities(state: State) -> set:
    out = set()
    for r in state.identities():
        if any(e["source"] == "human" for e in state.edges_between(r["id"], r["id"], "same")):
            out.add(int(r["id"]))
    return out


def _provenance_state(state: State, code: dict, inputs: dict, counts: dict) -> dict:
    from data_engine.workers import publish_dm
    body = {"kind": "machine",
            "description": ("Data Engine (de2) state of the recording: detections partitioned into single-camera "
                            "tracklets, identities = connected components of tracklets over the active 'same' "
                            f"statements ({counts['human']} human statement(s) applied, {counts['machine']} machine "
                            "rule commits), 3D positions triangulated per identity and sync instant from its member "
                            "detections with the old engine's gates; nothing interpolated. Identities are provisional "
                            "unless a person confirmed them."),
            "reproduction": {"steps": [f"python -m de2 import {state.ws.dataset}",
                                       f"python -m de2 publish {state.ws.dataset} --draft"],
                             "code": code,
                             "config": {"evidence_last_id": counts["last_evidence"], "imported_round":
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


def _tag(state: State) -> str:
    from data_engine.workers import publish_dm
    _, slice_name = publish_dm.split_workspace_id(state.ws.dataset)
    log = state.log(limit=1)
    last = int(log[0]["id"]) if log else 0
    return publish_dm.TAG_CHARS.sub("_", f"de2_{slice_name}_e{last}" if slice_name else f"de2_e{last}")


# --------------------------------------------------------------------------- building
def build_draft(state: State, out: Path | None = None, stride: int | None = None, check: bool = True,
                geometry=None, interpreter: Path | None = None, progress=None) -> dict:
    """Build the three drafts of the whole recording into ``out`` (default ``<workspace>/drafts/<tag>``), validate
    them (``check``) and return the summary (also written as ``summary.json`` next to them). ``progress(stage, done,
    total)`` is called as it goes. With ``config.PUBLISH_REQUIRE_3D`` only identities with 3D positions become 3D
    tracks; the detections of the others are published in 2D without an identity and counted in
    ``summary['not_published']``."""
    step = progress or (lambda *a: None)
    from data_engine.dataset import Dataset
    from data_engine.provenance import code_identity
    from data_engine.store import load_camera
    from data_engine.workers import publish_dm

    from . import done, recover
    from .geometry3d import Geometry

    started = time.time()
    stride = int(stride or config.PUBLISH_STRIDE)
    inputs = _inputs(state)
    cameras, native = inputs["cameras"], inputs["native"]
    ds = Dataset.load(inputs["dataset_json"])
    dataset, _ = publish_dm.split_workspace_id(state.ws.dataset)
    tag = _tag(state)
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

    aligned, shift = publish_dm.aligned_indices(inputs["aligned_time"], native, cameras, inputs["alignment"])
    published = (aligned % stride == 0) if stride > 1 else np.ones(len(aligned), bool)
    names = {kind: f"{dataset}.{kind}.{tag}" for kind in KINDS}
    solved = publish_dm.Solved(inputs["old"], counts["last_evidence"], state.ws.root, cameras, native,
                               inputs["aligned_time"], {}, {}, {}, {}, {}, inputs["alignment"],
                               inputs["alignment_provenance"], inputs["calibration_path"])
    calibration = publish_dm.calibration_descriptor(solved, state.ws.dataset)
    if calibration is not None:
        calibration.update(calibration_identity(inputs["src"]))
    align_prov = publish_dm.alignment_provenance_record(solved, code)
    if align_prov is None:
        raise FileNotFoundError("alignment/provenance.json of the old workspace is missing")
    detect = publish_dm.detect_provenance(inputs["old"], code)
    solve = _provenance_state(state, code, inputs, counts)
    provenances = {p["name"]: p for p in (align_prov, detect, solve)}

    step("positions", 0, 1)
    tracks = _positions(state, g)
    solved.tracks = tracks
    has_3d = set(np.unique(tracks["identity"]).tolist())
    alignment_payload, agreement = publish_dm.build_alignment(
        inputs["alignment"], dataset, aligned, native, published, cameras, config.PUBLISH_ALIGNMENT, shift,
        {"workspace": state.ws.dataset, "de2_evidence": counts["last_evidence"], "stride": stride})
    cam_of = state.det["cam"]
    agreement["positions"] = publish_dm.positions_agreement(publish_dm.AlignmentLookup(alignment_payload, cameras),
                                                            aligned, native, tracks["t"], tracks["used"], None,
                                                            published)
    sizes = {"frame_alignment/alignment.json": publish_dm.write_json(work / "frame_alignment" / "alignment.json",
                                                                     alignment_payload)}

    store = recover.RecoveredStore(state.ws)
    rec = store.arrays()
    recover_prov = None
    if len(rec["det"]):
        recover_prov = _provenance_recover(store.info(), code)
        provenances[recover_prov["name"]] = recover_prov
    n_shared = store.shared_count(state.n_det)
    shared_cam = cam_of[:n_shared]
    classes = {int(r["id"]): r["cls"] for r in state.identities()}
    plain = all(c == "person" for c in classes.values()) and config.DEFAULT_CLS == "person"
    human_ids = _human_identities(state)
    dense, frame_of_row, linked_of, per_camera, rec_members = {}, {}, {}, {}, {}
    total = in_3d = human_rows = kept_total = 0
    not_3d: set = set()
    for c, camera in enumerate(cameras):
        lo, hi = (int(x) for x in np.searchsorted(shared_cam, [c, c + 1]))
        dets = load_camera(Path(inputs["src"]["detection_store"]["path"]), camera, ds.cameras[camera].frame_count)
        if len(dets.boxes) != hi - lo or not np.array_equal(dets.frame_of_row, state.det["frame"][lo:hi]):
            raise ValueError(f"{camera}: the detection store does not match the workspace's detections")
        frame_of_row[camera] = dets.frame_of_row.astype(np.int64)
        step("cameras", c, len(cameras))
        with state.lock:
            kept, atom, ident = _row_tables(state, c, hi - lo, lo)
        if config.PUBLISH_REQUIRE_3D:  # an identity without 3D positions is no 3D track: its rows have none
            single = (ident >= 0) & ~np.isin(ident, list(has_3d))
            not_3d |= set(np.unique(ident[single]).tolist())
            ident = np.where(single, -1, ident)
        linked_of[camera] = ident
        mask = publish_dm.published_frame_mask(dets.frame_count, native, c, published, stride)
        extra = recover.published_rows(state, store, rec, c, mask, published)
        if extra is not None and config.PUBLISH_REQUIRE_3D:
            keep = np.isin(extra["identity"], list(has_3d))
            extra = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) and k not in
                         ("adopted_rows", "adopted_identity") else v) for k, v in extra.items()} if keep.any() else None
        info = ds.cameras[camera]
        payload, dense[camera], stats = publish_dm.build_camera_tracklets(
            camera, dataset, dets, kept, atom, ident, mask, (info.width, info.height), detect["name"], solve["name"],
            recovered=extra, recovered_provenance=recover_prov["name"] if recover_prov else None)
        rec_members[camera] = stats.pop("recovered_members")
        if payload is not None and not plain:
            _set_classes(payload, dense[camera], ident, classes, extra)
        rows = dense[camera] >= 0
        n_pub = int(rows.sum()) + stats["recovered_detections"]
        total += n_pub
        in_3d += int((rows & (ident >= 0)).sum()) + stats["recovered_detections"]
        human_rows += int((rows & np.isin(ident, list(human_ids))).sum()) if human_ids else 0
        kept_total += int(kept.sum())
        per_camera[camera] = stats
        if payload is not None:
            sizes[f"two_d_tracklets/cameras/{camera}.json"] = publish_dm.write_json(
                work / "two_d_tracklets" / "cameras" / f"{camera}.json", payload)
        del payload

    step("tracks", 0, 1)
    solved.linked_track = linked_of  # build_tracks reads it as the default of linked_track_of
    tracks_payload, track_stats = publish_dm.build_tracks(dataset, solved, dense, frame_of_row, aligned, published,
                                                          solve["name"], calibration, rec_members, linked_of)
    for tr in tracks_payload["tracks"]:
        tr["class"] = classes.get(int(tr["track_id"]), config.DEFAULT_CLS)
    sizes["three_d_tracks/tracks.json"] = publish_dm.write_json(work / "three_d_tracks" / "tracks.json", tracks_payload)

    with state.lock:
        a = done.assess(state, config.PUBLISH_MIN_CLEAR)
        blocks = can_publish(state, a)
    notes = _notes(state, counts, total, in_3d, human_rows, stride, a["summary"], len(rec["det"]))
    dependencies = {"frame_alignment": [], "two_d_tracklets": [names["frame_alignment"]],
                    "three_d_tracks": [names["two_d_tracklets"], names["frame_alignment"]]}
    for name, record in provenances.items():
        publish_dm.write_json(work / "provenance" / f"{name}.json", record)
    spec = {"dataset": dataset, "tag": tag, "names": names, "provenances": provenances, "dependencies": dependencies,
            "notes": notes, "generations": inputs.get("generations")}
    publish_dm.write_json(work / "draft.json", spec)
    summary = {"dataset": dataset, "workspace": state.ws.dataset, "tag": tag, "stride": stride, "shift": shift,
               "sets": names, "evidence_last_id": counts["last_evidence"],
               "generations": inputs.get("generations"),  # pipeline workspaces: confirmed alignment + calibration
               "sync_indices": int(len(aligned)), "published_sync_indices": int(published.sum()),
               "detections": {"kept_total": kept_total, "published": total, "in_3d_tracks": in_3d,
                              "recovered_published": int(sum(s["recovered_detections"] for s in per_camera.values())),
                              "share_in_3d_tracks": round(in_3d / total, 4) if total else 0.0,
                              "human_confirmed_identities": human_rows, "per_camera": per_camera},
               "tracks": track_stats, "alignment": agreement,
               "not_published": {"require_3d": config.PUBLISH_REQUIRE_3D, "single_camera_identities": len(not_3d)}, "done": a["summary"], "blocked_by": blocks,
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
    step("finished", 1, 1)
    publish_dm.write_json(final / "summary.json", summary)
    return summary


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


def _notes(state, counts, total, in_3d, human_rows, stride, done_summary, recovered) -> dict:
    sample = "every sync instant (10 Hz)" if stride == 1 else f"every {stride}th sync instant"
    common = (f" DRAFT built by de2 from workspace {state.ws.dataset} at evidence {counts['last_evidence']}: "
              f"{counts['human']} human statement(s) applied. Published detections: {total}, of which {in_3d} belong to "
              f"an identity's 3D track; {human_rows} are in identities a person joined. Identities done: "
              f"{done_summary['done']} of {done_summary['assessed']} with >= {done_summary['min_clear']} clear "
              f"detections ({done_summary['settled_in_span']} settled within their time only). 3D keypoints are measured joints only (null where unmeasured, nothing interpolated); "
              f"positions whose root is unmeasured are omitted. Recovered detections: {recovered}. Sampling: "
              f"{sample}.")
    return {"frame_alignment": "Time alignment of the cameras on the common 10 Hz timeline, as aligned indices." + common,
            "two_d_tracklets": "Per-camera detections (boxes, COCO17 keypoints) with camera-local tracklet ids (de2 "
                               "tracklets)." + common,
            "three_d_tracks": "One 3D track per de2 identity: cross-camera tracklet membership plus world positions "
                              "(inches, z up) and 17-joint skeletons." + common}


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
            if report["ok"]:
                finish("three_d", run(["tracks"]))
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
        out.append({"tag": s["tag"], "produced_at": s["produced_at"], "check": s.get("check"),
                    "tracks": s["tracks"]["tracks"], "positions": s["tracks"]["positions"],
                    "detections": s["detections"]["published"], "blocked_by": s.get("blocked_by", []),
                    "not_published": s.get("not_published") or {}})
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
        pa = {p["aligned_index"]: p["xyz"] for p in a[i].get("positions", [])}
        pb = {p["aligned_index"]: p["xyz"] for p in b[j].get("positions", [])}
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
    try:
        s = build_draft(st, out=Path(out) if out else None, stride=stride, check=check, progress=progress)
    except Exception as exc:
        if progress_file:
            _write_progress(Path(progress_file), {"stage": "failed", "error": type(exc).__name__,
                                                  "seconds": round(time.time() - started, 1)})
        raise
    if progress_file:
        _write_progress(Path(progress_file), {"stage": "finished", "tag": s["tag"], "check_ok": (s["check"] or {}).get(
            "ok"), "seconds": round(time.time() - started, 1)})
    print(json.dumps({"draft": s["draft_dir"], "tag": s["tag"], "tracks": s["tracks"]["tracks"],
                      "positions": s["tracks"]["positions"], "members": s["tracks"]["members"],
                      "detections": s["detections"]["published"], "not_published": s["not_published"],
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

"""Alignment generations: proposed by data_management's shared library, validated by a person, then used.

Owner (2026-11-28): "use the shared alignment implementation in data_engine directly and make alignment generations be
generated and confirmed upon ingestion to the data engine, then written back to data_management when we publish the
label set. If there are improvements we need to make to the alignment algorithm, make them in the shared place."

A generation ``inputs/alignment/gen_<N>/`` holds what ``workers/align_worker.py`` wrote in data_management's interpreter
(``proposal.json``: the model per camera and segment and the windows; ``verification.json``: per camera / segment /
5-minute block the cost-versus-shift curve, best shift, sub-frame residual, contrast, person-instants, and the drift
fit; ``sync_table.npz`` in the engines' format; ``segments.json``; ``settings.json``; ``library.json``: the library's
commit) and ``status.json`` (this module: the inputs it was made from, the gate per segment, per segment its state
``proposed | confirmed | rejected`` with the statement that set it, ``made_by`` propose | correction, ``parent``).

The GATE (``gate``): a segment passes when its status is ``resolved``, its pooled best shift is 0 and every block with
>= ``config.ALIGN_GATE_MIN_INSTANTS`` person-instants is within ``config.ALIGN_GATE_FRAMES``. With
``config.ALIGN_AUTO_CONFIRM`` (default False) a generation whose every segment passes is confirmed by the gate (logged
as such); otherwise every segment waits for the admin.

Statements (``inputs/alignment/statements.jsonl``, append-only): ``confirm`` (who, when, which generation, camera and
segment, and what evidence was shown: the gate, the blocks' residuals, the visual check's moment and shifts seen),
``reject`` (with a reason), ``correct`` (a whole-frame offset for a segment: the model with that offset is verified
again by the library and stored as a NEW generation whose unchanged segments carry their confirmations over; the
corrected segment is proposed again for confirmation with its new evidence), ``auto_confirm`` (the gate, only with
``ALIGN_AUTO_CONFIRM``). Only a fully confirmed generation made from the current inputs feeds later stages
(``confirmed(p)``); ``activate`` puts its sync table where the old workers read it (``inputs/alignment/``), writes the
engine-format ``alignment.json`` / ``provenance.json`` a draft carries, and names it in ``source.json``.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from .. import config
from .core import (WORKERS, Pipeline, child_env, digest, file_sha256, now, read_json, run_process, write_json)

ROOT = "alignment"


class AlignmentError(ValueError):
    """``code`` is the i18n key of the refusal."""

    def __init__(self, code: str, **values):
        super().__init__(code)
        self.code, self.values = code, values


# --------------------------------------------------------------------------- places
def root(p: Pipeline) -> Path:
    return p.inputs / ROOT


def gen_dir(p: Pipeline, n: int) -> Path:
    return root(p) / f"gen_{int(n):03d}"


def statements_path(p: Pipeline) -> Path:
    return root(p) / "statements.jsonl"


def generations(p: Pipeline) -> list[dict]:
    """Every generation's status.json, oldest first."""
    out = []
    for d in sorted(root(p).glob("gen_[0-9][0-9][0-9]")) if root(p).is_dir() else []:
        s = read_json(d / "status.json")
        if s is not None:
            out.append(s)
    return out


def generation(p: Pipeline, n: int) -> dict:
    s = read_json(gen_dir(p, n) / "status.json")
    if s is None:
        raise AlignmentError("alignment.unknown_generation", gen=int(n))
    return s


def inputs_of(p: Pipeline) -> dict:
    """What a generation is made from: the detection store, the decided calibration, the dataset's layout."""
    return {"detect": (p.output("detect") or {}), "calibration": (p.output("calibration") or {}).get("calibration"),
            "dataset_json": (p.output("ingest") or {}).get("dataset_json")}


def inputs_key(p: Pipeline) -> str:
    return digest(inputs_of(p))


def current(p: Pipeline) -> dict | None:
    """The newest generation made from the current inputs (None: none yet)."""
    key = inputs_key(p)
    mine = [g for g in generations(p) if g["inputs_key"] == key and g["state"] != "superseded"]
    return mine[-1] if mine else None


def confirmed(p: Pipeline) -> dict | None:
    g = current(p)
    return g if g is not None and g["state"] == "confirmed" else None


def _state_of(segments: dict) -> str:
    states = [s["state"] for cam in segments.values() for s in cam.values()]
    if states and all(x == "confirmed" for x in states):
        return "confirmed"
    if any(x == "rejected" for x in states):
        return "needs_correction"
    return "proposed"


def _save(p: Pipeline, status: dict) -> dict:
    status["state"] = _state_of(status["segments"]) if status["state"] != "superseded" else "superseded"
    status["updated"] = now()
    write_json(gen_dir(p, status["gen"]) / "status.json", status)
    return status


_lock = threading.RLock()


def _statement(p: Pipeline, **row) -> dict:
    with _lock:
        path = statements_path(p)
        path.parent.mkdir(parents=True, exist_ok=True)
        n = sum(1 for _ in open(path, encoding="utf-8")) if path.is_file() else 0
        row = {"id": n + 1, "ts": now(), **row}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
    return row


def statements(p: Pipeline) -> list[dict]:
    path = statements_path(p)
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# --------------------------------------------------------------------------- the library (a worker process)
def _worker(p: Pipeline, mode: str, out: Path, model: Path | None = None) -> None:
    from data_engine.config import load_site
    site = load_site()
    src = p.source()
    cmd = [site.interpreter("data_management"), WORKERS / "align_worker.py", mode,
           "--dataset-json", p.dataset_json, "--store", src["detection_store"]["path"],
           "--calibration", p.inputs / "calibration" / "calibration.json",
           "--index-dir", p.dir / "cache" / "dm_frame_index", "--out", out]
    if model is not None:
        cmd += ["--model", model]
    env = child_env()
    env.pop("PYTHONPATH", None)  # data_management's own environment; the worker adds the worktree's src itself
    timeout = config.PIPELINE_TIMEOUT_S["align"] if mode == "propose" else config.PIPELINE_VERIFY_TIMEOUT_S
    code, last = run_process(cmd, p.log_path("align"), timeout, env=env)
    if code != 0 or not (out / "verification.json").is_file():
        raise RuntimeError(f"alignment worker ({mode}) exited with code {code}: {last}")


def _new_dir(p: Pipeline) -> tuple[int, Path]:
    gens = sorted(root(p).glob("gen_[0-9][0-9][0-9]")) if root(p).is_dir() else []
    n = int(gens[-1].name[4:]) + 1 if gens else 1
    for stale in root(p).glob("gen_*.tmp") if root(p).is_dir() else []:
        shutil.rmtree(stale, ignore_errors=True)
    return n, root(p) / f"gen_{n:03d}.tmp"


def propose(p: Pipeline) -> dict:
    """A new generation from the current inputs (worker ``propose``), its gate, and - only with
    ``config.ALIGN_AUTO_CONFIRM`` - its confirmation by the gate."""
    n, tmp = _new_dir(p)
    _worker(p, "propose", tmp)
    os.replace(tmp, gen_dir(p, n))
    status = _make_status(p, n, "propose", parent=None)
    return _maybe_auto_confirm(p, status)


def _make_status(p: Pipeline, n: int, made_by: str, parent: int | None, carried: dict | None = None,
                 note: dict | None = None) -> dict:
    d = gen_dir(p, n)
    proposal, verification = read_json(d / "proposal.json"), read_json(d / "verification.json")
    gates = gate(proposal, verification)
    segments = {}
    for c, rows in proposal["model"]["cameras"].items():
        segments[c] = {}
        for r in rows:
            k = str(r["segment"])
            held = (carried or {}).get(c, {}).get(k)
            segments[c][k] = held or {"state": "proposed"}
    status = {"gen": n, "made_by": made_by, "parent": parent, "created": now(), "inputs_key": inputs_key(p),
              "inputs": inputs_of(p), "gate": gates, "gate_settings": {"frames": config.ALIGN_GATE_FRAMES,
                                                                       "min_instants": config.ALIGN_GATE_MIN_INSTANTS},
              "segments": segments, "state": "proposed", "sync_table_sha256": file_sha256(d / "sync_table.npz"),
              "library": read_json(d / "library.json"), "note": note}
    return _save(p, status)


def _maybe_auto_confirm(p: Pipeline, status: dict) -> dict:
    if not config.ALIGN_AUTO_CONFIRM:
        return status
    if not all(g["passes"] for cam in status["gate"].values() for g in cam.values()):
        return status
    row = _statement(p, by="gate", action="auto_confirm", gen=status["gen"],
                     shown={"gate": status["gate"], "settings": status["gate_settings"]})
    for cam in status["segments"].values():
        for k in cam:
            cam[k] = {"state": "confirmed", "by": "gate", "at": row["ts"], "statement": row["id"]}
    return _save(p, status)


# --------------------------------------------------------------------------- the gate
def gate(proposal: dict, verification: dict) -> dict:
    """Per camera, per segment: {passes, reasons: [code...], worst_block, pooled_shift, status}."""
    out = {}
    tol, need = float(config.ALIGN_GATE_FRAMES), int(config.ALIGN_GATE_MIN_INSTANTS)
    cams = (verification or {}).get("cameras") or {}
    for c, rows in proposal["model"]["cameras"].items():
        out[c] = {}
        v = cams.get(c) or {}
        pooled = {int(s["segment"]): s for s in v.get("segments", [])}
        blocks = v.get("blocks", [])
        for r in rows:
            s = int(r["segment"])
            reasons = []
            if r["status"] != "resolved":
                reasons.append(f"status_{r['status']}")
            pool = pooled.get(s) or {}
            if pool.get("best_shift") not in (0, None):
                reasons.append("pooled_shift")
            if pool.get("best_shift") is None:
                reasons.append("not_measured")
            mine = [b for b in blocks if int(b["segment"]) == s and b.get("subframe") is not None and b["n"] >= need]
            worst = max((abs(float(b["subframe"])) for b in mine), default=None)
            if worst is not None and worst > tol:
                reasons.append("block_residual")
            out[c][str(s)] = {"passes": not reasons, "reasons": reasons,
                              "worst_block": None if worst is None else round(worst, 3),
                              "pooled_shift": pool.get("best_shift"), "pooled_subframe": pool.get("subframe"),
                              "blocks_measured": len(mine), "status": r["status"]}
    return out


# --------------------------------------------------------------------------- the admin's statements
def _segment(status: dict, camera: str, segment) -> dict:
    try:
        return status["segments"][str(camera)][str(int(segment))]
    except (KeyError, ValueError, TypeError):
        raise AlignmentError("alignment.unknown_segment", camera=str(camera)[:60], segment=str(segment)[:8]) from None


def _usable(p: Pipeline, n: int) -> dict:
    status = generation(p, n)
    if status["state"] == "superseded":
        raise AlignmentError("alignment.superseded", gen=int(n))
    if status["inputs_key"] != inputs_key(p):
        raise AlignmentError("alignment.stale_generation", gen=int(n))
    return status


def confirm(p: Pipeline, n: int, items: list, by: str, shown: dict | None = None) -> dict:
    """The admin confirms segments of generation ``n``: ``items`` = [{camera, segment}] (None: every proposed one)."""
    with _lock:
        status = _usable(p, n)
        if items is None:
            items = [{"camera": c, "segment": int(k)} for c, cam in status["segments"].items()
                     for k, v in cam.items() if v["state"] == "proposed"]
        for it in items:
            seg = _segment(status, it["camera"], it["segment"])
            if seg["state"] == "rejected":
                raise AlignmentError("alignment.rejected_segment", camera=it["camera"], segment=int(it["segment"]))
        for it in items:
            row = _statement(p, by=by, action="confirm", gen=int(n), camera=it["camera"], segment=int(it["segment"]),
                             shown=_shown(status, it["camera"], it["segment"], shown))
            status["segments"][it["camera"]][str(int(it["segment"]))] = {"state": "confirmed", "by": by,
                                                                          "at": row["ts"], "statement": row["id"]}
        return _save(p, status)


def reject(p: Pipeline, n: int, camera: str, segment: int, by: str, reason: str = "", shown: dict | None = None) -> dict:
    with _lock:
        status = _usable(p, n)
        _segment(status, camera, segment)
        row = _statement(p, by=by, action="reject", gen=int(n), camera=camera, segment=int(segment),
                         reason=str(reason)[:500], shown=_shown(status, camera, segment, shown))
        status["segments"][camera][str(int(segment))] = {"state": "rejected", "by": by, "at": row["ts"],
                                                         "statement": row["id"], "reason": str(reason)[:500]}
        return _save(p, status)


def correct(p: Pipeline, n: int, camera: str, segment: int, offset_frames: int, by: str,
            shown: dict | None = None) -> dict:
    """A whole-frame offset for one segment: the model with it is verified again by the library and stored as a new
    generation (the parent becomes ``superseded``). Takes as long as one verification (about half a minute an hour)."""
    with _lock:
        status = _usable(p, n)
        _segment(status, camera, segment)
        d = gen_dir(p, n)
        model = read_json(d / "proposal.json")["model"]
        fps = float(model["sample_fps"])
        rows = model["cameras"][camera]
        old = rows[int(segment)]["offset_seconds"]
        new = round(int(offset_frames) / fps, 6)
        rows[int(segment)] = {**rows[int(segment)], "offset_seconds": new,
                              "notes": list(rows[int(segment)].get("notes") or []) +
                              [f"offset set to {int(offset_frames)} frames by {by} (was "
                               f"{'none' if old is None else round(old * fps)} frames) in generation {n}"]}
        m, tmp = _new_dir(p)
        tmp.mkdir(parents=True)
        model_path = tmp / "model_in.json"
        write_json(model_path, model)
    _worker(p, "verify", tmp, model_path)  # outside the lock: the page stays responsive
    with _lock:
        status = generation(p, n)
        os.replace(tmp, gen_dir(p, m))
        row = _statement(p, by=by, action="correct", gen=int(n), camera=camera, segment=int(segment),
                         offset_frames=int(offset_frames), was_seconds=old, new_gen=m,
                         shown=_shown(status, camera, segment, shown))
        carried = {}
        parent_model = read_json(d / "proposal.json")["model"]["cameras"]
        for c, cam in status["segments"].items():
            for k, v in cam.items():
                same = parent_model[c][int(k)]["offset_seconds"] == model["cameras"][c][int(k)]["offset_seconds"]
                if v["state"] == "confirmed" and same:
                    carried.setdefault(c, {})[k] = {**v, "carried_from": int(n)}
        status["state"] = "superseded"
        status["superseded_by"] = m
        write_json(gen_dir(p, n) / "status.json", status)
        new_status = _make_status(p, m, "correction", parent=int(n), carried=carried,
                                  note={"camera": camera, "segment": int(segment), "offset_frames": int(offset_frames),
                                        "by": by, "statement": row["id"]})
        return new_status


def _shown(status: dict, camera: str, segment, shown: dict | None) -> dict:
    """What the admin had in front of them: the gate's verdict and numbers for the segment, plus what the page
    reports (the visual check's moment and the shifts looked at)."""
    g = (status.get("gate") or {}).get(str(camera), {}).get(str(int(segment)))
    page = {k: v for k, v in (shown or {}).items() if k in ("moment", "shifts", "reference", "center", "page", "note")}
    if "note" in page:
        page["note"] = str(page["note"])[:500]
    return {"gate": g, **page}


# --------------------------------------------------------------------------- use
def activate(p: Pipeline, status: dict) -> dict:
    """Make a confirmed generation the one later stages read; returns the source.json entries it set."""
    if status["state"] != "confirmed":
        raise AlignmentError("alignment.not_confirmed", gen=int(status["gen"]))
    d = gen_dir(p, status["gen"])
    target = root(p)
    shutil.copyfile(d / "sync_table.npz", target / "sync_table.tmp.npz")
    os.replace(target / "sync_table.tmp.npz", target / "sync_table.npz")
    payload, provenance = engine_payload(p, status)
    write_json(target / "alignment.json", payload)
    write_json(target / "provenance.json", provenance)
    # source.json names the generation's own (immutable) table: the copy in inputs/alignment is the old workers'
    entry = {"path": str(d / "sync_table.npz"), "sha256": file_sha256(d / "sync_table.npz"),
             "generation": int(status["gen"])}
    confirmations = sorted({v["statement"] for cam in status["segments"].values() for v in cam.values()
                            if v.get("statement")})
    gen_entry = {"generation": int(status["gen"]), "dir": str(d), "made_by": status["made_by"],
                 "confirmations": confirmations, "confirmed_by": sorted({v.get("by") for cam in
                                                                         status["segments"].values()
                                                                         for v in cam.values() if v.get("by")}),
                 "library": status.get("library"), "alignment_json": str(target / "alignment.json"),
                 "provenance_json": str(target / "provenance.json")}
    p.use_source(sync_table=entry, alignment_generation=gen_entry)
    return entry


def engine_payload(p: Pipeline, status: dict) -> tuple[dict, dict]:
    """The generation as the engines' ``alignment.json`` (what ``data_engine.workers.publish_dm`` reads: nominal_fps,
    offsets in native frames, checkpoints) and its provenance record. Per-segment offsets become checkpoints at each
    segment's first instant; ``publish_dm.build_alignment`` publishes the dense form when they do not reproduce the
    sync table exactly."""
    d = gen_dir(p, status["gen"])
    proposal = read_json(d / "proposal.json")
    model = proposal["model"]
    fps = float(model["sample_fps"])
    with np.load(d / "sync_table.npz") as z:
        cameras = [str(c) for c in z["cameras"]]
        native = z["native"].astype(np.int64)
        aligned = z["aligned_time"].astype(np.float64)
    base = np.rint(aligned * fps).astype(np.int64)
    offsets, checkpoints = {}, {}
    for i, c in enumerate(cameras):
        ok = native[:, i] >= 0
        if not ok.any():
            continue
        diff = native[ok, i] - base[ok]
        vals, counts = np.unique(diff, return_counts=True)
        offsets[c] = int(vals[np.argmax(counts)])
        change = np.flatnonzero(np.diff(diff) != 0) + 1
        for k in [0, *change.tolist()]:
            idx = int(base[ok][k])
            checkpoints.setdefault(idx, {})[c] = int(diff[k])
    code = read_json(d / "library.json") or {}
    name = f"de2.alignment.{p.source_dataset}.gen{int(status['gen']):03d}.{(status.get('sync_table_sha256') or '')[:10]}"
    payload = {"schema_version": 1, "dataset": p.source_dataset, "nominal_fps": fps, "offsets": offsets,
               "offsets_seconds": {c: rows[0]["offset_seconds"] for c, rows in model["cameras"].items()},
               "segments": model["cameras"], "cameras": cameras, "provenance": name,
               "checkpoints": [{"aligned_index": k, "offsets": v} for k, v in sorted(checkpoints.items())],
               "source": {"de2_generation": int(status["gen"]), "made_by": status["made_by"]}}
    provenance = {"schema_version": 1, "name": name, "kind": "machine",
                  "description": ("Frame alignment proposed by data_management's shared alignment library "
                                  "(alignment_propose.propose_alignment, verified by alignment_verify) on the "
                                  "recording's dense 2D poses, per camera and file segment, and confirmed segment by "
                                  "segment by a person in the Data Engine (de2 alignment generation "
                                  f"{int(status['gen'])})."),
                  "registered_at": now(),
                  "reproduction": {"steps": ["python -m de2 new <dataset> --until align",
                                             "admin page: Admin -> Alignment, confirm each segment"],
                                   "code": code, "config": read_json(d / "settings.json"),
                                   "confirmations": [s for s in statements(p) if s.get("gen") == status["gen"]]}}
    return payload, provenance


# --------------------------------------------------------------------------- what the page shows
def view(p: Pipeline, n: int | None = None) -> dict:
    """The page's data for generation ``n`` (default: the current one): per camera and segment the offset, status,
    confidence, gate, state and confirmation; per block the residual and the cost-versus-shift curve; drift."""
    gens = generations(p)
    status = generation(p, n) if n is not None else current(p)
    if status is None:
        return {"generations": [_brief(g) for g in gens], "generation": None}
    d = gen_dir(p, status["gen"])
    proposal, verification = read_json(d / "proposal.json"), read_json(d / "verification.json") or {}
    segs = read_json(d / "segments.json") or {}
    fps = float(proposal["model"]["sample_fps"])
    cameras = []
    for c, rows in proposal["model"]["cameras"].items():
        v = (verification.get("cameras") or {}).get(c) or {}
        pooled = {int(s["segment"]): s for s in v.get("segments", [])}
        out_rows = []
        for r in rows:
            s = int(r["segment"])
            blocks = [{"block": b["block"], "t": b["t"], "n": b["n"], "best_shift": b.get("best_shift"),
                       "subframe": b.get("subframe"), "contrast": b.get("contrast"), "lags": b.get("lags"),
                       "curve": b.get("curve"), "references": b.get("references")}
                      for b in v.get("blocks", []) if int(b["segment"]) == s]
            info = (segs.get(c) or [{}] * (s + 1))[s] if segs.get(c) else {}
            out_rows.append({"segment": s, "begins": r["begins"], "begin_note": r.get("begin_note"),
                             "first_frame": info.get("first_index", r["first_frame"]),
                             "last_frame": info.get("last_index", r["last_frame"]),
                             "start_time": r["start_time"], "end_time": r["end_time"],
                             "offset_seconds": r["offset_seconds"], "offset_frames": r.get("offset_frames"),
                             "status": r["status"], "confidence": r["confidence"], "windows": r.get("windows"),
                             "notes": r.get("notes") or [], "gate": status["gate"].get(c, {}).get(str(s)),
                             "state": status["segments"][c][str(s)], "pooled": {
                                 k: (pooled.get(s) or {}).get(k) for k in ("best_shift", "subframe", "contrast", "n",
                                                                         "lags", "curve")},
                             "blocks": blocks, "stored_shift": stored_shift(p, status["gen"], c, s)})
        cameras.append({"camera": c, "segments": out_rows,
                        "drift": {k: v.get(k) for k in ("drift_frames_per_hour", "drift_ci90",
                                                        "drift_frames_over_recording", "drift")},
                        "max_abs_block_subframe": v.get("max_abs_block_subframe")})
    return {"generations": [_brief(g) for g in gens], "generation": _brief(status), "fps": fps,
            "anchor": proposal["model"]["anchor"], "notes": proposal.get("notes") or [],
            "seconds": proposal.get("seconds"), "cameras": cameras, "auto_confirm": config.ALIGN_AUTO_CONFIRM,
            "gate_settings": status.get("gate_settings"), "library": status.get("library"),
            "statements": [s for s in statements(p) if s.get("gen") in (status["gen"], status.get("parent"))][-50:],
            "current": (current(p) or {}).get("gen")}


def _brief(g: dict) -> dict:
    return {k: g.get(k) for k in ("gen", "state", "made_by", "parent", "created", "updated", "note", "superseded_by")}


# --------------------------------------------------------------------------- the stored (old engine's) alignment
def stored_shift(p: Pipeline, n: int, camera: str, segment: int) -> int | None:
    """With ``--detections-from``: how many frames LATER the old workspace's stored alignment shows this camera
    than generation ``n`` over this segment (median; relative to the anchor camera), read-only. None without one."""
    old = p.options().get("detections_from")
    if not old:
        return None
    key = (str(old), int(n))
    cached = _STORED.get(key)
    if cached is None:
        path = Path(old) / "alignment" / "sync_table.npz"
        if not path.is_file():
            return None
        d = gen_dir(p, n)
        with np.load(path) as z:
            oc, on, ot = [str(c) for c in z["cameras"]], z["native"].astype(np.int64), z["aligned_time"].astype(float)
        with np.load(d / "sync_table.npz") as z:
            nc, nn, nt = [str(c) for c in z["cameras"]], z["native"].astype(np.int64), z["aligned_time"].astype(float)
        j = np.clip(np.searchsorted(ot, nt), 0, len(ot) - 1)
        near = np.abs(ot[j] - nt) < 0.05
        cached = _STORED[key] = (oc, on, nc, nn, j, near, read_json(d / "segments.json") or {})
    oc, on, nc, nn, j, near, segs = cached
    if camera not in oc or camera not in nc:
        return None

    def diff(c, rows):
        a, b = on[j, oc.index(c)], nn[:, nc.index(c)]
        ok = near & (a >= 0) & (b >= 0) & rows
        return float(np.median(a[ok] - b[ok])) if ok.sum() >= 50 else None
    info = (segs.get(camera) or [])
    if segment >= len(info):
        return None
    col = nn[:, nc.index(camera)]
    rows = (col >= info[segment]["first_index"]) & (col <= info[segment]["last_index"])
    mine = diff(camera, rows)
    anchor = diff(nc[0], np.ones(len(nn), bool))
    if mine is None or anchor is None:
        return None
    return int(round(mine - anchor))


_STORED: dict = {}


# --------------------------------------------------------------------------- the visual check
_CHECKS: dict = {}
JOINTS = (5, 6, 9, 10, 15, 16)  # shoulders, wrists, ankles: drawn as epipolar curves


def check(p: Pipeline, n: int, camera: str, segment: int, center: int = 0) -> dict:
    """Moments with sharp motion in ``camera`` during the segment, seen by another camera: per moment the reference
    camera's frame and person, and the segment camera's frames at shifts ``center - ALIGN_CHECK_SHIFT ..
    center + ALIGN_CHECK_SHIFT`` with its detections, and the epipolar curves of the reference person's joints drawn
    into the segment camera (a wrong offset shows as joints off their curves). Cached in the generation's folder."""
    d = gen_dir(p, n)
    cache = d / "check" / f"{camera}_{int(segment)}.json"
    moments = read_json(cache)
    if moments is None:
        moments = _find_moments(p, n, camera, int(segment))
        write_json(cache, moments)
    shifts = list(range(int(center) - config.ALIGN_CHECK_SHIFT, int(center) + config.ALIGN_CHECK_SHIFT + 1))
    store = _Store.of(p)
    out = []
    for m in moments["moments"]:
        frames = []
        for k in shifts:
            f = int(m["frame"]) + k
            boxes, kps = store.frame(camera, f)
            person = _match(np.asarray(m["box"], float), boxes[:, :4]) if len(boxes) else None
            frames.append({"shift": k, "frame": f, "person": person, "detections": [
                {"box": [round(float(x), 1) for x in b[:4]],
                 "kp": [[round(float(x), 1), round(float(y), 1)] if c >= 0.3 else None for x, y, c in kp]}
                for b, kp in zip(boxes, kps)]})
        out.append({**m, "frames": frames})
    sizes = {name: [int(c.width), int(c.height)] for name, c in store.dataset.cameras.items()}
    return {"camera": camera, "segment": int(segment), "gen": int(n), "center": int(center), "shifts": shifts,
            "stored_shift": stored_shift(p, n, camera, int(segment)), "moments": out, "joints": list(JOINTS),
            "reason": moments.get("reason"), "sizes": sizes}


class _Store:
    """The workspace's detection store and calibration, loaded once per process."""
    _held: dict = {}

    def __init__(self, p: Pipeline):
        from data_engine.dataset import Dataset
        from data_engine.geometry import load_calibration
        self.dataset = Dataset.load(p.dataset_json)
        self.store = Path(p.source()["detection_store"]["path"])
        widths = {c.calibration_id: float(c.width) for c in self.dataset.cameras.values() if c.calibration_id}
        calib = load_calibration(p.inputs / "calibration" / "calibration.json", widths)
        self.cams = {name: calib.get(c.calibration_id) for name, c in self.dataset.cameras.items()}
        self.loaded: dict = {}
        self.lock = threading.Lock()

    @classmethod
    def of(cls, p: Pipeline) -> "_Store":
        key = str(p.root)
        s = cls._held.get(key)
        if s is None:
            s = cls._held[key] = cls(p)
        return s

    def camera(self, name: str):
        from data_engine.store import load_camera
        with self.lock:
            if name not in self.loaded:
                self.loaded[name] = load_camera(self.store, name, self.dataset.cameras[name].frame_count)
            return self.loaded[name]

    def frame(self, name: str, f: int):
        det = self.camera(name)
        if not 0 <= f < len(det.covered):
            return np.zeros((0, 5)), np.zeros((0, 17, 3))
        rows = det.rows(int(f))
        return det.boxes[rows], det.keypoints[rows]


def epipolar(cam_ref, cam_to, points: np.ndarray) -> list:
    """Per point (native pixels in ``cam_ref``) the curve its viewing ray traces in ``cam_to`` (native pixels,
    distortion included): the ray sampled at ALIGN_CHECK_DEPTHS depths, projected; points that do not project left
    out."""
    lo, hi = config.ALIGN_CHECK_DEPTH_IN
    depths = np.geomspace(lo, hi, config.ALIGN_CHECK_DEPTHS)
    rays = cam_ref.rays(np.asarray(points, float).reshape(-1, 2))
    out = []
    for ray in rays:
        if not np.isfinite(ray).all():
            out.append([])
            continue
        world = cam_ref.center[None, :] + depths[:, None] * ray[None, :]
        uv = cam_to.project(world)
        out.append([[round(float(x), 1), round(float(y), 1)] for x, y in uv if np.isfinite(x) and np.isfinite(y)])
    return out


def _curve_distance(curve: list, point) -> float:
    if len(curve) < 2:
        return float("inf")
    c = np.asarray(curve, float)
    a, b = c[:-1], c[1:]
    ab = b - a
    t = np.clip(((point - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    return float(np.min(np.linalg.norm(a + t[:, None] * ab - point, axis=1)))


def _find_moments(p: Pipeline, n: int, camera: str, segment: int) -> dict:
    d = gen_dir(p, n)
    segs = read_json(d / "segments.json") or {}
    info = (segs.get(camera) or [])[segment]
    with np.load(d / "sync_table.npz") as z:
        names = [str(c) for c in z["cameras"]]
        native = z["native"].astype(np.int64)
    store = _Store.of(p)
    cam_c = store.cams.get(camera)
    if cam_c is None:
        return {"moments": [], "reason": "no_calibration"}
    ci = names.index(camera)
    col = native[:, ci]
    instants = np.flatnonzero((col >= info["first_index"] + 1) & (col <= info["last_index"] - 1))
    det_c = store.camera(camera)
    peak = 0.5
    cand = []
    for t in instants[::5].tolist():
        f = int(col[t])
        b0, k0 = store.frame(camera, f - 1)
        b1, k1 = store.frame(camera, f)
        b2, k2 = store.frame(camera, f + 1)
        if not len(b1) or not len(b0) or not len(b2):
            continue
        for i in range(len(b1)):
            h = float(b1[i, 3] - b1[i, 1])
            if h < 150 or (k1[i, :, 2] >= peak).sum() < 13:
                continue
            prev = _match(b1[i], b0)
            nxt = _match(b1[i], b2)
            if prev is None or nxt is None:
                continue
            limbs = [9, 10, 15, 16]
            ok = (k0[prev, limbs, 2] >= peak) & (k2[nxt, limbs, 2] >= peak)
            if not ok.any():
                continue
            speed = np.linalg.norm(k2[nxt, limbs, :2] - k0[prev, limbs, :2], axis=1)[ok].max() / 2 / h
            if speed >= config.ALIGN_CHECK_MIN_SPEED:
                cand.append((float(speed), t, f, i))
    cand.sort(reverse=True)
    del det_c
    moments, used_t = [], []
    for speed, t, f, i in cand[:200]:
        if any(abs(t - u) < 300 for u in used_t):  # 30 s apart
            continue
        b1, k1 = store.frame(camera, f)
        best = None
        for oi, other in enumerate(names):
            if other == camera or native[t, oi] < 0 or store.cams.get(other) is None:
                continue
            fo = int(native[t, oi])
            bo, ko = store.frame(other, fo)
            for j in range(len(bo)):
                torso = [x for x in (5, 6, 11, 12) if ko[j, x, 2] >= peak and k1[i, x, 2] >= peak]
                if len(torso) < 3 or (ko[j, :, 2] >= peak).sum() < 11:
                    continue
                curves = epipolar(store.cams[other], cam_c, ko[j, torso, :2])
                dist = np.median([_curve_distance(cv, k1[i, x, :2]) for cv, x in zip(curves, torso)])
                if dist <= config.ALIGN_CHECK_MATCH_PX and (best is None or dist < best[0]):
                    best = (float(dist), other, fo, j)
        if best is None:
            continue
        dist, other, fo, j = best
        bo, ko = store.frame(other, fo)
        joints = [x for x in JOINTS if ko[j, x, 2] >= peak]
        curves = epipolar(store.cams[other], cam_c, ko[j, joints, :2])
        moments.append({"instant": int(t), "frame": int(f), "speed": round(speed, 3), "person": int(i),
                        "reference": {"camera": other, "frame": fo, "box": [round(float(x), 1) for x in bo[j, :4]],
                                      "kp": [[round(float(x), 1), round(float(y), 1)] if c >= 0.3 else None
                                             for x, y, c in ko[j]]},
                        "torso_px": round(dist, 1), "curves": {str(x): cv for x, cv in zip(joints, curves)},
                        "box": [round(float(x), 1) for x in b1[i, :4]]})
        used_t.append(t)
        if len(moments) >= config.ALIGN_CHECK_MOMENTS:
            break
    return {"moments": moments, "reason": None if moments else "no_moment"}


def _match(box, boxes) -> int | None:
    if not len(boxes):
        return None
    w = np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0])
    h = np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1])
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter
    iou = inter / np.maximum(area, 1e-9)
    k = int(np.argmax(iou))
    return k if iou[k] >= 0.3 else None

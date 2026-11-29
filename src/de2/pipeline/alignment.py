"""Alignment generations: proposed by data_management's shared alignment, validated by a person, then used.

Owner (2026-11-28): "use the shared alignment implementation in data_engine directly and make alignment generations be
generated and confirmed upon ingestion to the data engine, then written back to data_management when we publish the
label set. If there are improvements we need to make to the alignment algorithm, make them in the shared place."

The library (``data_management.alignment``, its contract in data_management/docs/ALIGNMENT.md) gives, per camera and
per WINDOW of time (30 s; a file join or dropout starts a new one), a whole-frame ``offset`` with ``status`` solved /
carried / unresolved and the objective's curve around it (``lags`` / ``profile``, ``depth``, ``subframe``,
``position``, ``mass``). A generation ``inputs/alignment/gen_<N>/`` holds what ``workers/align_worker.py`` wrote
(``alignment.json`` = ``Alignment.to_dict()``, ``sync_table.npz`` in the engines' format, ``timeline.npz``,
``settings.json``, ``library.json``, ``run.json``) and ``status.json`` (this module).

What a person looks at are STRETCHES (``stretches``): the library's runs of equal offset per camera, where a camera
whose true offset sits near a half frame alternates between two neighbouring integers window by window - such runs
are ONE stretch "between o and o+1" with its sub-frame position. A stretch is FLAGGED (the gate: the solver's own
evidence, no second verifier) when it holds unresolved windows, carried windows over more than
``config.ALIGN_CARRY_MAX_S`` in a row, a weak objective (median ``depth`` of its solved windows below
``config.ALIGN_WEAK_DEPTH_PX``, or fewer than ``config.ALIGN_MIN_SOLVED_SHARE`` of its windows solved), or when it
begins with a step that is not at a file join or dropout. Each stretch's state is ``proposed | confirmed | rejected``
with the statement that set it; the generation is confirmed when every stretch is. One "confirm the whole
generation" confirms every unflagged stretch; a flagged one is confirmed (or corrected) on its own.

A correction (``correct``) sets a stretch's windows to one offset (``Alignment.with_offset``), re-checked by the
library's ``check_alignment`` (the same objective, no search), and is stored as a NEW generation; unchanged stretches
carry their confirmations over. Statements (``statements.jsonl``, append-only): confirm, reject, correct,
auto_confirm (only with ``config.ALIGN_AUTO_CONFIRM``), each with who, when, the generation, the stretch and what was
shown. Only a fully confirmed generation of the current inputs feeds later stages (``confirmed``); ``activate`` puts
its sync table where the old workers read it and names it in source.json.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path

import numpy as np

from .. import config
from .core import WORKERS, Pipeline, child_env, digest, file_sha256, now, read_json, run_process, write_json

ROOT = "alignment"
SOLVED, CARRIED, UNRESOLVED = "solved", "carried", "unresolved"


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


def alignment_dict(p: Pipeline, n: int) -> dict:
    return read_json(gen_dir(p, n) / "alignment.json")


def inputs_of(p: Pipeline) -> dict:
    return {"detect": (p.output("detect") or {}), "calibration": (p.output("calibration") or {}).get("calibration"),
            "dataset_json": (p.output("ingest") or {}).get("dataset_json")}


def inputs_key(p: Pipeline) -> str:
    return digest(inputs_of(p))


def current(p: Pipeline) -> dict | None:
    key = inputs_key(p)
    mine = [g for g in generations(p) if g["inputs_key"] == key and g["state"] != "superseded"]
    return mine[-1] if mine else None


def confirmed(p: Pipeline) -> dict | None:
    g = current(p)
    return g if g is not None and g["state"] == "confirmed" else None


def _state_of(stretches: dict) -> str:
    states = [s["state"] for s in stretches.values()]
    if states and all(x == "confirmed" for x in states):
        return "confirmed"
    if any(x == "rejected" for x in states):
        return "needs_correction"
    return "proposed"


def _save(p: Pipeline, status: dict) -> dict:
    if status["state"] != "superseded":
        status["state"] = _state_of(status["stretches"])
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


# --------------------------------------------------------------------------- stretches (what a person looks at)
def _breaks_at(d: dict, camera: str) -> list[float]:
    """Common times at which the camera's clock breaks (camera time - the offset in force; approximately)."""
    return [float(b[0]) for b in (d.get("breaks") or {}).get(camera, [])]


def stretches(d: dict) -> list[dict]:
    """Per camera the stretches of an ``Alignment.to_dict()`` (see the module docstring), in time order, each with
    its key ``<camera>:<first window>-<last window>``, offsets, kind (constant / alternating / unresolved), window
    counts per status, sub-frame position, depth, carried run, the step it begins with and whether that step is at a
    break, and its flags."""
    rate = float(d["settings"]["rate_hz"])
    # slivers: the library starts a window at every camera's clock break, so breaks of several cameras a fraction of a
    # second apart make windows too short to hold evidence; they are left out of the stretches (not of the alignment)
    windows = [w for w in d["windows"] if w["span"][1] - w["span"][0] >= config.ALIGN_SLIVER_S]
    out = []
    for c in d["cameras"]:
        runs = []
        for w in windows:
            cw = w["cameras"].get(c) or {"offset": None, "status": UNRESOLVED}
            if runs and runs[-1]["offset"] == cw["offset"]:
                runs[-1]["windows"].append(w)
            else:
                runs.append({"offset": cw["offset"], "windows": [w]})
        brk = _breaks_at(d, c)
        # a kept window begins "at a break" when one of the camera's clock breaks falls between the end of the kept
        # window before it and its own start (the slivers between them included), within ALIGN_BREAK_TOLERANCE_S
        starts_at_break, prev_end = {}, None
        for w in windows:
            off = (w["cameras"].get(c) or {}).get("offset") or 0
            lo = (prev_end if prev_end is not None else w["span"][0]) - config.ALIGN_BREAK_TOLERANCE_S
            hi = w["span"][0] + config.ALIGN_BREAK_TOLERANCE_S
            starts_at_break[w["index"]] = any(lo <= b - off / rate <= hi for b in brk)
            prev_end = w["span"][1]

        def at_break(index) -> bool:
            return bool(starts_at_break.get(index))

        groups: list[list[dict]] = []
        for r in runs:  # alternating neighbours (two consecutive integers, no break between) form one group
            g = groups[-1] if groups else None
            if (g is not None and r["offset"] is not None and all(x["offset"] is not None for x in g)
                    and max(x["offset"] for x in g + [r]) - min(x["offset"] for x in g + [r]) <= 1
                    and not at_break(r["windows"][0]["index"])):
                g.append(r)
            else:
                groups.append([r])
        merged: list[list[dict]] = []
        for g in groups:  # a single step (two runs) is a step, not an alternation
            if len(g) >= 3:
                merged.append(g)
            else:
                merged += [[r] for r in g]
        previous = None
        for g in merged:
            ws = [w for r in g for w in r["windows"]]
            cws = [w["cameras"].get(c) or {"offset": None, "status": UNRESOLVED} for w in ws]
            counts = {s: sum(1 for x in cws if x["status"] == s) for s in (SOLVED, CARRIED, UNRESOLVED)}
            offsets = sorted({x["offset"] for x in cws if x["offset"] is not None})
            solved = [x for x in cws if x["status"] == SOLVED]
            depths = [x["depth"] for x in solved if x.get("depth") is not None]
            positions = [x["position"] if x.get("position") is not None else
                         (x["offset"] + (x.get("subframe") or 0.)) for x in solved if x["offset"] is not None]
            carried_s, run_s = 0., 0.
            for w, x in zip(ws, cws):
                if x["status"] == CARRIED:
                    run_s += w["span"][1] - w["span"][0]
                    carried_s = max(carried_s, run_s)
                else:
                    run_s = 0.
            kind = "unresolved" if not offsets else ("alternating" if len(offsets) == 2 and len(g) >= 3 else "constant")
            start, end = ws[0]["span"][0], ws[-1]["span"][1]
            step = None
            if previous is not None and previous["offsets"] and offsets:
                step = (min(offsets) - min(previous["offsets"])) if kind == previous["kind"] == "constant" else \
                    round((float(np.median(positions)) if positions else offsets[0]) -
                          (previous["position"] if previous["position"] is not None else previous["offsets"][0]), 2)
            step_at_break = at_break(ws[0]["index"])
            flags = []
            if counts[UNRESOLVED]:
                flags.append("unresolved")
            if carried_s > config.ALIGN_CARRY_MAX_S:
                flags.append("long_carried")
            if (depths and float(np.median(depths)) < config.ALIGN_WEAK_DEPTH_PX) or \
                    (len(cws) and counts[SOLVED] / len(cws) < config.ALIGN_MIN_SOLVED_SHARE and counts[UNRESOLVED] == 0):
                flags.append("weak")
            if step is not None and abs(step) >= 1 and not step_at_break:
                flags.append("step_not_at_break")
            item = {"key": f"{c}:{ws[0]['index']}-{ws[-1]['index']}", "camera": c, "first_window": ws[0]["index"],
                    "last_window": ws[-1]["index"], "start": round(start, 2), "end": round(end, 2),
                    "windows": len(ws), "offsets": offsets, "kind": kind, "counts": counts,
                    "position": round(float(np.median(positions)), 2) if positions else None,
                    "depth": round(float(np.median(depths)), 2) if depths else None,
                    "min_depth": round(float(min(depths)), 2) if depths else None,
                    "mass": round(float(np.sum([x.get("mass") or 0. for x in cws])), 1),
                    "carried_s": round(carried_s, 1), "step": step, "step_at_break": step_at_break,
                    "flags": flags}
            out.append(item)
            previous = item
    return out


def gate(d: dict) -> dict:
    """{key: {passes, flags}} for every stretch: the solver's own evidence is the gate."""
    return {s["key"]: {"passes": not s["flags"], "flags": s["flags"]} for s in stretches(d)}


# --------------------------------------------------------------------------- the library (a worker process)
def _worker(p: Pipeline, mode: str, out: Path, **kw) -> None:
    from data_engine.config import load_site
    site = load_site()
    src = p.source()
    cmd = [site.interpreter("data_management"), WORKERS / "align_worker.py", mode,
           "--dataset-json", p.dataset_json, "--store", src["detection_store"]["path"],
           "--calibration", p.inputs / "calibration" / "calibration.json",
           "--index-dir", p.dir / "cache" / "dm_frame_index", "--out", out]
    for k, v in kw.items():
        cmd += [f"--{k}", v]
    env = child_env()
    env.pop("PYTHONPATH", None)  # data_management's own environment; the worker adds the worktree's src itself
    timeout = config.PIPELINE_TIMEOUT_S["align"] if mode == "propose" else config.PIPELINE_VERIFY_TIMEOUT_S
    code, last = run_process(cmd, p.log_path("align"), timeout, env=env)
    if code != 0 or not (out / "alignment.json").is_file():
        raise RuntimeError(f"alignment worker ({mode}) exited with code {code}: {last}")


def _new_dir(p: Pipeline) -> tuple[int, Path]:
    gens = sorted(root(p).glob("gen_[0-9][0-9][0-9]")) if root(p).is_dir() else []
    n = int(gens[-1].name[4:]) + 1 if gens else 1
    for stale in root(p).glob("gen_*.tmp") if root(p).is_dir() else []:
        shutil.rmtree(stale, ignore_errors=True)
    return n, root(p) / f"gen_{n:03d}.tmp"


def propose(p: Pipeline) -> dict:
    """A new generation from the current inputs (``solve_recording``), its gate, and - only with
    ``config.ALIGN_AUTO_CONFIRM`` - its confirmation by the gate."""
    n, tmp = _new_dir(p)
    _worker(p, "propose", tmp)
    os.replace(tmp, gen_dir(p, n))
    return _maybe_auto_confirm(p, _make_status(p, n, "propose", parent=None))


def _signature(s: dict) -> tuple:
    return (s["camera"], s["first_window"], s["last_window"], tuple(s["offsets"]))


def _make_status(p: Pipeline, n: int, made_by: str, parent: int | None, carried: dict | None = None,
                 note: dict | None = None) -> dict:
    d = gen_dir(p, n)
    a = read_json(d / "alignment.json")
    items = stretches(a)
    st = {}
    for s in items:
        held = (carried or {}).get(_signature(s))
        st[s["key"]] = held or {"state": "proposed"}
    summary = {}
    for c in a["cameras"]:
        statuses = [w["cameras"].get(c, {}).get("status", UNRESOLVED) for w in a["windows"]]
        k = max(len(statuses), 1)
        summary[c] = {x: round(statuses.count(x) / k, 3) for x in (SOLVED, CARRIED, UNRESOLVED)}
    status = {"gen": n, "made_by": made_by, "parent": parent, "created": now(), "inputs_key": inputs_key(p),
              "inputs": inputs_of(p), "gate": {s["key"]: {"passes": not s["flags"], "flags": s["flags"]} for s in items},
              "gate_settings": {"carry_max_s": config.ALIGN_CARRY_MAX_S, "weak_depth_px": config.ALIGN_WEAK_DEPTH_PX,
                                "min_solved_share": config.ALIGN_MIN_SOLVED_SHARE},
              "stretches": st, "windows": len(a["windows"]), "summary": summary, "state": "proposed",
              "sync_table_sha256": file_sha256(d / "sync_table.npz"), "library": read_json(d / "library.json"),
              "note": note}
    return _save(p, status)


def _maybe_auto_confirm(p: Pipeline, status: dict) -> dict:
    if not config.ALIGN_AUTO_CONFIRM or not all(g["passes"] for g in status["gate"].values()):
        return status
    row = _statement(p, by="gate", action="auto_confirm", gen=status["gen"],
                     shown={"gate": status["gate"], "settings": status["gate_settings"]})
    for k in status["stretches"]:
        status["stretches"][k] = {"state": "confirmed", "by": "gate", "at": row["ts"], "statement": row["id"]}
    return _save(p, status)


# --------------------------------------------------------------------------- the admin's statements
def _usable(p: Pipeline, n: int) -> dict:
    status = generation(p, n)
    if status["state"] == "superseded":
        raise AlignmentError("alignment.superseded", gen=int(n))
    if status["inputs_key"] != inputs_key(p):
        raise AlignmentError("alignment.stale_generation", gen=int(n))
    return status


def _stretch(p: Pipeline, n: int, key: str) -> dict:
    for s in stretches(alignment_dict(p, n)):
        if s["key"] == key:
            return s
    raise AlignmentError("alignment.unknown_stretch", stretch=str(key)[:80])


def _shown(status: dict, key: str, shown: dict | None) -> dict:
    page = {k: v for k, v in (shown or {}).items() if k in ("moment", "shifts", "reference", "center", "page", "note")}
    if "note" in page:
        page["note"] = str(page["note"])[:500]
    return {"gate": (status.get("gate") or {}).get(key), **page}


def confirm(p: Pipeline, n: int, keys: list | None, by: str, shown: dict | None = None) -> dict:
    """The admin confirms stretches of generation ``n``; ``keys`` None: every stretch that is proposed and NOT
    flagged ("confirm the whole generation" when nothing is flagged). A flagged stretch is confirmed by its key."""
    with _lock:
        status = _usable(p, n)
        if keys is None:
            keys = [k for k, v in status["stretches"].items()
                    if v["state"] == "proposed" and status["gate"].get(k, {}).get("passes")]
        for k in keys:
            if k not in status["stretches"]:
                raise AlignmentError("alignment.unknown_stretch", stretch=str(k)[:80])
            if status["stretches"][k]["state"] == "rejected":
                raise AlignmentError("alignment.rejected_stretch", stretch=k)
        for k in keys:
            row = _statement(p, by=by, action="confirm", gen=int(n), stretch=k, shown=_shown(status, k, shown))
            status["stretches"][k] = {"state": "confirmed", "by": by, "at": row["ts"], "statement": row["id"]}
        return _save(p, status)


def reject(p: Pipeline, n: int, key: str, by: str, reason: str = "", shown: dict | None = None) -> dict:
    with _lock:
        status = _usable(p, n)
        if key not in status["stretches"]:
            raise AlignmentError("alignment.unknown_stretch", stretch=str(key)[:80])
        row = _statement(p, by=by, action="reject", gen=int(n), stretch=key, reason=str(reason)[:500],
                         shown=_shown(status, key, shown))
        status["stretches"][key] = {"state": "rejected", "by": by, "at": row["ts"], "statement": row["id"],
                                    "reason": str(reason)[:500]}
        return _save(p, status)


def correct(p: Pipeline, n: int, key: str, offset: int | None, by: str, shown: dict | None = None) -> dict:
    """One offset over a stretch's windows (``with_offset``), re-checked by ``check_alignment``, stored as a new
    generation (the parent becomes ``superseded``). Takes about one check of the recording."""
    with _lock:
        status = _usable(p, n)
        s = _stretch(p, n, key)
        m, tmp = _new_dir(p)
        tmp.mkdir(parents=True)
    note = f"set to {'unresolved' if offset is None else str(int(offset)) + ' frames'} by {by} in generation {n}"
    _worker(p, "correct", tmp, alignment=gen_dir(p, n) / "alignment.json", camera=s["camera"],
            first=s["first_window"], last=s["last_window"], offset="none" if offset is None else int(offset),
            note=note)
    with _lock:
        status = generation(p, n)
        os.replace(tmp, gen_dir(p, m))
        row = _statement(p, by=by, action="correct", gen=int(n), stretch=key,
                         offset_frames=None if offset is None else int(offset), was=s["offsets"], new_gen=m,
                         shown=_shown(status, key, shown))
        parent = {_signature(x): x["key"] for x in stretches(alignment_dict(p, n))}
        carried = {}
        for sig, k in parent.items():
            v = status["stretches"].get(k) or {}
            if v.get("state") == "confirmed" and sig[0] != s["camera"]:
                carried[sig] = {**v, "carried_from": int(n)}
            elif v.get("state") == "confirmed" and (sig[2] < s["first_window"] or sig[1] > s["last_window"]):
                carried[sig] = {**v, "carried_from": int(n)}
        status["state"] = "superseded"
        status["superseded_by"] = m
        write_json(gen_dir(p, n) / "status.json", status)
        return _make_status(p, m, "correction", parent=int(n), carried=carried,
                            note={"stretch": key, "camera": s["camera"], "offset_frames": offset, "by": by,
                                  "statement": row["id"]})


# --------------------------------------------------------------------------- use
def activate(p: Pipeline, status: dict) -> dict:
    """Make a confirmed generation the one later stages read; returns the source.json entry it set."""
    if status["state"] != "confirmed":
        raise AlignmentError("alignment.not_confirmed", gen=int(status["gen"]))
    d = gen_dir(p, status["gen"])
    target = root(p)
    shutil.copyfile(d / "sync_table.npz", target / "sync_table.tmp.npz")
    os.replace(target / "sync_table.tmp.npz", target / "sync_table.npz")
    payload, provenance = engine_payload(p, status)
    write_json(target / "alignment.json", payload)
    write_json(target / "provenance.json", provenance)
    entry = {"path": str(d / "sync_table.npz"), "sha256": file_sha256(d / "sync_table.npz"),
             "generation": int(status["gen"])}
    confirmations = sorted({v["statement"] for v in status["stretches"].values() if v.get("statement")})
    gen_entry = {"generation": int(status["gen"]), "dir": str(d), "made_by": status["made_by"],
                 "confirmations": confirmations,
                 "confirmed_by": sorted({v.get("by") for v in status["stretches"].values() if v.get("by")}),
                 "library": status.get("library"), "alignment_json": str(target / "alignment.json"),
                 "provenance_json": str(target / "provenance.json"), "windowed": True}
    p.use_source(sync_table=entry, alignment_generation=gen_entry)
    return entry


def engine_payload(p: Pipeline, status: dict) -> tuple[dict, dict]:
    """The generation as the engines' ``alignment.json`` (what ``data_engine.workers.publish_dm`` reads: nominal_fps,
    offsets in native frames, a checkpoint wherever a camera's offset changes) and its provenance record."""
    d = gen_dir(p, status["gen"])
    a = read_json(d / "alignment.json")
    fps = float(a["settings"]["rate_hz"])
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
            checkpoints.setdefault(int(base[ok][k]), {})[c] = int(diff[k])
    code = read_json(d / "library.json") or {}
    name = f"de2.alignment.{p.source_dataset}.gen{int(status['gen']):03d}.{(status.get('sync_table_sha256') or '')[:10]}"
    payload = {"schema_version": 1, "dataset": p.source_dataset, "nominal_fps": fps, "offsets": offsets,
               "cameras": cameras, "provenance": name,
               "checkpoints": [{"aligned_index": k, "offsets": v} for k, v in sorted(checkpoints.items())],
               "windows": a["summary"], "source": {"de2_generation": int(status["gen"]), "made_by": status["made_by"]}}
    provenance = {"schema_version": 1, "name": name, "kind": "machine",
                  "description": ("Frame alignment from data_management's shared alignment (data_management.alignment."
                                  "solve_recording: one objective, windows of 30 s) on the recording's dense 2D poses, "
                                  "confirmed stretch by stretch by a person in the Data Engine (de2 alignment "
                                  f"generation {int(status['gen'])})."),
                  "registered_at": now(),
                  "reproduction": {"steps": ["python -m de2 new <dataset> --until align",
                                             "admin page: Admin -> Alignment, confirm the generation"],
                                   "code": code, "config": read_json(d / "settings.json"),
                                   "confirmations": [s for s in statements(p) if s.get("gen") == status["gen"]]}}
    return payload, provenance


# --------------------------------------------------------------------------- what the page shows
def view(p: Pipeline, n: int | None = None) -> dict:
    """The page's data for generation ``n`` (default: the current one): per camera the windows (time, offset, status,
    sub-frame position, depth) for the timeline, the breaks, and the stretches with gate and state; attention first."""
    gens = generations(p)
    status = generation(p, n) if n is not None else current(p)
    if status is None:
        return {"generations": [_brief(g) for g in gens], "generation": None}
    a = alignment_dict(p, status["gen"])
    rate = float(a["settings"]["rate_hz"])
    items = stretches(a)
    cams = []
    for c in a["cameras"]:
        ws = []
        for w in a["windows"]:
            cw = w["cameras"].get(c) or {}
            ws.append([round(w["span"][0], 1), round(w["span"][1], 1), cw.get("offset"),
                       {SOLVED: 0, CARRIED: 1}.get(cw.get("status"), 2),
                       cw.get("position"), cw.get("depth")])
        mine = []
        for s in items:
            if s["camera"] != c:
                continue
            mine.append({**s, "gate": status["gate"].get(s["key"]), "state": status["stretches"].get(s["key"]),
                         "stored_shift": stored_shift(p, status["gen"], c, s["start"], s["end"])})
        cams.append({"camera": c, "windows": ws, "breaks": [[round(b[0], 1), bool(b[1]), b[2]]
                                                            for b in (a.get("breaks") or {}).get(c, [])],
                     "summary": status["summary"].get(c), "stretches": mine})
    attention = sorted([s for cam in cams for s in cam["stretches"] if s["flags"]],
                       key=lambda s: (-len(s["flags"]), "unresolved" not in s["flags"], -abs(s["step"] or 0)))
    # not flagged, but worth the visual check: the largest steps (e.g. after a file join)
    attention += sorted([s for cam in cams for s in cam["stretches"] if not s["flags"] and s["step"] is not None
                         and abs(s["step"]) >= config.ALIGN_LOOK_STEP], key=lambda s: -abs(s["step"]))
    return {"generations": [_brief(g) for g in gens], "generation": _brief(status), "rate": rate,
            "seconds": (read_json(gen_dir(p, status["gen"]) / "run.json") or {}).get("seconds"),
            "cameras": cams, "attention": [s["key"] for s in attention],
            "flagged": sum(1 for s in attention if s["flags"]), "auto_confirm": config.ALIGN_AUTO_CONFIRM,
            "gate_settings": status.get("gate_settings"), "library": status.get("library"),
            "statements": [s for s in statements(p) if s.get("gen") in (status["gen"], status.get("parent"))][-50:],
            "current": (current(p) or {}).get("gen")}


def _brief(g: dict) -> dict:
    return {k: g.get(k) for k in ("gen", "state", "made_by", "parent", "created", "updated", "note", "superseded_by")}


# --------------------------------------------------------------------------- another alignment, compared
def shift_against(other_table: Path, own_table: Path, camera: str, t0: float | None = None,
                  t1: float | None = None) -> float | None:
    """How many frames LATER ``other_table`` shows ``camera`` than ``own_table`` over common time [t0, t1) of
    ``own_table`` (median), free of either table's gauge: rows are matched through each other camera's frame (the
    other table's row showing the same frame of that camera), and the median over those cameras is taken."""
    key = (str(other_table), str(own_table))
    held = _TABLES.get(key)
    if held is None:
        with np.load(other_table) as z:
            oc, on = [str(c) for c in z["cameras"]], z["native"].astype(np.int64)
        with np.load(own_table) as z:
            nc, nn, nt = [str(c) for c in z["cameras"]], z["native"].astype(np.int64), z["aligned_time"].astype(float)
        held = _TABLES[key] = (oc, on, nc, nn, nt)
    oc, on, nc, nn, nt = held
    if camera not in oc or camera not in nc:
        return None
    rows = np.ones(len(nt), bool)
    if t0 is not None:
        rows &= nt >= t0
    if t1 is not None:
        rows &= nt < t1
    per_ref = []
    for ref in nc:
        if ref == camera or ref not in oc:
            continue
        o_ref, o_c = on[:, oc.index(ref)], on[:, oc.index(camera)]
        order = np.argsort(o_ref, kind="stable")
        target = nn[:, nc.index(ref)]
        j = np.clip(np.searchsorted(o_ref[order], target), 0, len(order) - 1)
        hit = (o_ref[order][j] == target) & (target >= 0) & rows
        a, b = o_c[order][j], nn[:, nc.index(camera)]
        ok = hit & (a >= 0) & (b >= 0)
        if ok.sum() >= 20:
            per_ref.append(float(np.median(a[ok] - b[ok])))
    return round(float(np.median(per_ref)), 2) if per_ref else None


_TABLES: dict = {}


def stored_shift(p: Pipeline, n: int, camera: str, t0: float, t1: float) -> int | None:
    """With ``--detections-from``: how many frames later the old workspace's stored alignment shows the camera than
    generation ``n`` over [t0, t1) (read-only). None without one."""
    old = p.options().get("detections_from")
    path = Path(old) / "alignment" / "sync_table.npz" if old else None
    if path is None or not path.is_file():
        return None
    v = shift_against(path, gen_dir(p, n) / "sync_table.npz", camera, t0, t1)
    return None if v is None else int(round(v))


# --------------------------------------------------------------------------- the visual check
JOINTS = (5, 6, 9, 10, 15, 16)  # shoulders, wrists, ankles: drawn as epipolar curves


def check(p: Pipeline, n: int, key: str, center: int = 0) -> dict:
    """Moments with sharp motion in the stretch's camera during the stretch, seen by another camera: per moment the
    reference camera's frame and person, and this camera's frames at shifts ``center - ALIGN_CHECK_SHIFT ..
    center + ALIGN_CHECK_SHIFT`` with its detections and the epipolar curves of the reference person's joints (a wrong
    offset shows as joints off their curves). Cached in the generation's folder."""
    s = _stretch(p, n, key)
    camera = s["camera"]
    d = gen_dir(p, n)
    cache = d / "check" / f"{key.replace(':', '_')}.json"
    moments = read_json(cache)
    if moments is None:
        with np.load(d / "sync_table.npz") as z:
            t = z["aligned_time"].astype(float)
        rows = np.flatnonzero((t >= s["start"]) & (t < s["end"]))
        moments = _find_moments(p, n, camera, rows)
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
    return {"stretch": key, "camera": camera, "gen": int(n), "center": int(center), "shifts": shifts,
            "stored_shift": stored_shift(p, n, camera, s["start"], s["end"]), "moments": out, "joints": list(JOINTS),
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


def _find_moments(p: Pipeline, n: int, camera: str, rows: np.ndarray) -> dict:
    """Moments with sharp motion among the sync-table rows ``rows`` (instants of a stretch) of ``camera``."""
    d = gen_dir(p, n)
    with np.load(d / "sync_table.npz") as z:
        names = [str(c) for c in z["cameras"]]
        native = z["native"].astype(np.int64)
    store = _Store.of(p)
    cam_c = store.cams.get(camera)
    if cam_c is None:
        return {"moments": [], "reason": "no_calibration"}
    ci = names.index(camera)
    col = native[:, ci]
    instants = np.asarray(rows, np.int64)
    instants = instants[col[instants] >= 1]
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


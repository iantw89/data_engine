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

What a person looks at are the library's STRETCHES (``Alignment.stretches``, written by the worker as
``stretches.json``): runs of equal offset per camera, a camera alternating between two neighbouring integers near a
half frame being ONE stretch "between o and o+1" with its sub-frame position, each with the library's flags
(``unresolved``, ``manual``, ``long_carried``, ``weak``, ``step_not_at_break``). A flagged stretch fails the GATE
(the solver's own evidence; no second verifier). Each stretch's state is ``proposed | confirmed | rejected``
with the statement that set it; the generation is confirmed when every stretch is. One "confirm the whole
generation" confirms every unflagged stretch; a flagged one is confirmed (or corrected) on its own.

A correction (``correct``) sets a stretch's windows to one offset (``Alignment.with_offset``), checked by the
library's ``check_correction`` against the solver's own alignment (only the changed entries are re-evaluated; they
become ``manual`` with ``vs_solver``), and is stored as a NEW generation; unchanged stretches carry their
confirmations over. Statements (``statements.jsonl``, append-only): confirm, reject, correct,
auto_confirm (only with ``config.ALIGN_AUTO_CONFIRM``), each with who, when, the generation, the stretch and what was
shown. Only a fully confirmed generation of the current inputs feeds later stages (``confirmed``); ``activate`` puts
its sync table where the old workers read it and names it in source.json.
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
from .core import WORKERS, Pipeline, child_env, digest, file_sha256, now, read_json, run_process, write_json

ROOT = "alignment"
SOLVED, CARRIED, UNRESOLVED, MANUAL = "solved", "carried", "unresolved", "manual"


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
    mine = [g for g in generations(p) if "stretches" in g and g["inputs_key"] == key and g["state"] != "superseded"]
    return mine[-1] if mine else None


def readable(p: Pipeline) -> bool:
    """Every generation folder is one this code reads (the current library's: a status with stretches and the
    library's stretches file)."""
    for d in sorted(root(p).glob("gen_[0-9][0-9][0-9]")) if root(p).is_dir() else []:
        s = read_json(d / "status.json")
        if s is None or "stretches" not in s or not (d / "stretches.json").is_file():
            return False
    return True


def set_aside(p: Pipeline) -> Path | None:
    """Generations this code cannot read (an earlier aligner's) are moved aside wholesale - the whole
    ``inputs/alignment`` folder, statements included - into ``pipeline/replaced/<time>/alignment``; the next one is
    generation 1. Returns where they went (None: nothing to set aside)."""
    if readable(p):
        return None
    target = p.dir / "replaced" / time.strftime("%Y%m%d_%H%M%S") / "alignment"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(root(p)), str(target))
    src = p.source()  # what the State was made with now lives there
    for key in ("sync_table", "alignment_generation"):
        if src.get(key):
            src[key] = json.loads(json.dumps(src[key]).replace(json.dumps(str(root(p)))[1:-1],
                                                               json.dumps(str(target))[1:-1]))
    p.update_source(**{k: src[k] for k in ("sync_table", "alignment_generation") if src.get(k)})
    p.log("align", f"set aside the generations this aligner cannot read: {target}")
    return target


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
        n = max((json.loads(x).get("id", 0) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()),
                default=0) if path.is_file() else 0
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
def stretches(d: Path) -> list[dict]:
    """The library's stretches of generation folder ``d`` (``Alignment.stretches``, written by the worker as
    ``stretches.json``), each with its key ``<camera>:<first window>-<last window>`` and, for a hand correction,
    ``vs_solver`` (median over its manual windows of the library's objective there minus at the solver's offset;
    negative = better than the machine). Presentation only: offsets, label and flags are the library's."""
    d = Path(d)
    raw = read_json(d / "stretches.json") or {}
    a = read_json(d / "alignment.json") or {"windows": []}
    out = []
    for c, items in raw.items():
        for s in items:
            manual = [w["cameras"][c].get("vs_solver") for w in a["windows"]
                      if s["first_window"] <= w["index"] <= s["last_window"] and c in w["cameras"]
                      and w["cameras"][c].get("status") == MANUAL and w["cameras"][c].get("vs_solver") is not None]
            out.append({**s, "key": f"{c}:{s['first_window']}-{s['last_window']}", "camera": c,
                        "kind": "unresolved" if not s["offsets"] else ("alternating" if len(s["offsets"]) == 2
                                                                       else "constant"),
                        "vs_solver": round(float(np.median(manual)), 3) if manual else None})
    return out

# --------------------------------------------------------------------------- the library (a worker process)
def _dataset_json_here(p: Pipeline) -> Path:
    """dataset.json as this machine opens the videos it names. The library reads the file itself, so where stored
    paths are another machine's (``DE2_PATH_MAP``: the container) it gets a translated copy; with no map, the file."""
    from data_engine.site_paths import localize, mapping
    if not mapping():
        return Path(p.dataset_json)
    here = p.dir / "cache" / "align_dataset.local.json"
    here.parent.mkdir(parents=True, exist_ok=True)
    tmp = here.with_name(here.name + ".tmp")
    tmp.write_text(json.dumps(localize(json.loads(Path(p.dataset_json).read_text(encoding="utf-8"))), indent=1),
                   encoding="utf-8")
    os.replace(tmp, here)
    return here


def _worker(p: Pipeline, mode: str, out: Path, **kw) -> None:
    from .. import dm_adapter
    from .calibration import worker_args
    src = p.source()
    cmd = [dm_adapter.interpreter(), WORKERS / "align_worker.py", mode,
           "--dataset-json", _dataset_json_here(p), "--store", src["detection_store"]["path"], *worker_args(p),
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
    items = stretches(d)
    st = {}
    for s in items:
        held = (carried or {}).get(_signature(s))
        st[s["key"]] = held or {"state": "proposed"}
    summary = {}
    for c in a["cameras"]:
        statuses = [w["cameras"].get(c, {}).get("status", UNRESOLVED) for w in a["windows"]]
        k = max(len(statuses), 1)
        summary[c] = {x: round(statuses.count(x) / k, 3) for x in (SOLVED, CARRIED, UNRESOLVED, MANUAL)}
    status = {"gen": n, "made_by": made_by, "parent": parent, "created": now(), "inputs_key": inputs_key(p),
              "inputs": inputs_of(p), "gate": {s["key"]: {"passes": not s["flags"], "flags": s["flags"]} for s in items},
              "gate_settings": {"flags": "data_management.alignment.Alignment.stretches"},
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
    for s in stretches(gen_dir(p, n)):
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
    """One offset over a stretch's windows (``with_offset``), checked by ``check_correction``, stored as a new
    generation (the parent becomes ``superseded``). Takes about one check of the recording."""
    with _lock:
        status = _usable(p, n)
        s = _stretch(p, n, key)
        m, tmp = _new_dir(p)
        tmp.mkdir(parents=True)
    note = f"set to {'unresolved' if offset is None else str(int(offset)) + ' frames'} by {by} in generation {n}"
    root_gen = n
    while (generation(p, root_gen).get("parent")) is not None:
        root_gen = generation(p, root_gen)["parent"]
    _worker(p, "correct", tmp, alignment=gen_dir(p, n) / "alignment.json",
            solved=gen_dir(p, root_gen) / "alignment.json", camera=s["camera"],
            first=s["first_window"], last=s["last_window"], offset="none" if offset is None else int(offset),
            note=note)
    with _lock:
        status = generation(p, n)
        os.replace(tmp, gen_dir(p, m))
        row = _statement(p, by=by, action="correct", gen=int(n), stretch=key,
                         offset_frames=None if offset is None else int(offset), was=s["offsets"], new_gen=m,
                         shown=_shown(status, key, shown))
        parent = {_signature(x): x["key"] for x in stretches(gen_dir(p, n))}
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
    in_use = (p.source().get("alignment_generation") or {}).get("generation")
    if status is None:
        return {"generations": [_brief(g) for g in gens], "generation": None, "in_use": in_use}
    a = alignment_dict(p, status["gen"])
    rate = float(a["settings"]["rate_hz"])
    items = stretches(gen_dir(p, status["gen"]))
    cams = []
    for c in a["cameras"]:
        ws = []
        for w in a["windows"]:
            cw = w["cameras"].get(c) or {}
            ws.append([round(w["span"][0], 1), round(w["span"][1], 1), cw.get("offset"),
                       {SOLVED: 0, CARRIED: 1, UNRESOLVED: 2, MANUAL: 3}.get(cw.get("status"), 2),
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
    for cam in cams:  # the step each stretch begins with (presentation: where to look first)
        prev = None
        for s in cam["stretches"]:
            here = s["position"] if s["position"] is not None else (float(np.mean(s["offsets"])) if s["offsets"] else None)
            s["step"] = None if prev is None or here is None else round(here - prev, 2)
            prev = here if here is not None else prev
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
            "current": (current(p) or {}).get("gen"), "in_use": in_use}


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
CHECK_VERSION = 2  # of a stretch's cached moments (check/<stretch>.json): a cache of another version is recomputed


def check(p: Pipeline, n: int, key: str, center: int = 0) -> dict:
    """Moments in the stretch's camera during the stretch, seen by another camera: per moment the reference camera's
    frame and person, and this camera's frames at shifts ``center - ALIGN_CHECK_SHIFT .. center + ALIGN_CHECK_SHIFT``
    with its detections and the epipolar curves of the reference person's joints (a wrong offset shows as joints off
    their curves). Which moments, and what a moment without a person holds: ``_find_moments``. Cached in the
    generation's folder, keyed by CHECK_VERSION."""
    s = _stretch(p, n, key)
    camera = s["camera"]
    d = gen_dir(p, n)
    cache = d / "check" / f"{key.replace(':', '_')}.json"
    moments = read_json(cache)
    if moments is None or moments.get("version") != CHECK_VERSION:
        with np.load(d / "sync_table.npz") as z:
            t = z["aligned_time"].astype(float)
        rows = np.flatnonzero((t >= s["start"]) & (t < s["end"]))
        moments = _find_moments(p, n, camera, rows)
        write_json(cache, moments)
    shifts = list(range(int(center) - config.ALIGN_CHECK_SHIFT, int(center) + config.ALIGN_CHECK_SHIFT + 1))
    store = _Store.of(p)

    def detections(name: str, f: int) -> tuple[np.ndarray, list]:
        boxes, kps = store.frame(name, f)
        return boxes, [{"box": [round(float(x), 1) for x in b[:4]],
                        "kp": [[round(float(x), 1), round(float(y), 1)] if c >= 0.3 else None for x, y, c in kp]}
                       for b, kp in zip(boxes, kps)]

    out = []
    for m in moments["moments"]:
        frames = []
        for k in shifts:
            f = int(m["frame"]) + k
            boxes, found = detections(camera, f)
            person = _match(np.asarray(m["box"], float), boxes[:, :4]) if len(boxes) and m["box"] else None
            frames.append({"shift": k, "frame": f, "person": person, "detections": found})
        m = {**m, "frames": frames}
        if m["reference"]["box"] is None:  # a plain moment: no matched person, so everyone the reference frame shows
            m["reference"] = {**m["reference"],
                              "detections": detections(m["reference"]["camera"], int(m["reference"]["frame"]))[1]}
        out.append(m)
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
        from .calibration import local_file
        calib = load_calibration(local_file(p), widths)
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
    """The moments to show for the sync-table rows ``rows`` (instants of a stretch) of ``camera``, each with its
    ``kind``. The first kind that gives any is used:

    - ``fast``: a person whose wrist or ankle moves at least ALIGN_CHECK_MIN_SPEED, matched in another camera.
    - ``slow``: no such movement in the stretch: the fastest-moving people that another camera matches. Slow movement
      tells neighbouring shifts apart poorly; the page says so.
    - ``plain``: no person of this camera is matched in another camera (nobody in view, or too few joints): the whole
      frames of this camera and of the other camera that sees the most people, at instants spread over the stretch,
      with detections and no curves.

    No moment at all: ``reason`` ``no_video`` (the camera has no frame in the stretch), ``no_calibration``, or
    ``no_moment`` (no other camera has a frame at those instants)."""
    d = gen_dir(p, n)
    with np.load(d / "sync_table.npz") as z:
        names = [str(c) for c in z["cameras"]]
        native = z["native"].astype(np.int64)
    store = _Store.of(p)
    cam_c = store.cams.get(camera)
    if cam_c is None:
        return {"moments": [], "reason": "no_calibration", "version": CHECK_VERSION}
    ci = names.index(camera)
    col = native[:, ci]
    instants = np.asarray(rows, np.int64)
    instants = instants[col[instants] >= 1]
    if not len(instants):
        return {"moments": [], "reason": "no_video", "version": CHECK_VERSION}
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
            cand.append((float(speed), t, f, i))
    cand.sort(reverse=True)
    del det_c
    fast = [c for c in cand if c[0] >= config.ALIGN_CHECK_MIN_SPEED]
    moments = _matched_moments(store, names, native, camera, fast, "fast")
    if not moments:
        moments = _matched_moments(store, names, native, camera, cand[len(fast):], "slow")
    if not moments:
        moments = _plain_moments(store, names, native, camera, instants)
    return {"moments": moments, "reason": None if moments else "no_moment", "version": CHECK_VERSION}


def _matched_moments(store: "_Store", names: list, native: np.ndarray, camera: str, cand: list, kind: str) -> list:
    """Of the candidates (speed, instant, frame, person of ``camera``), fastest first: the first
    ALIGN_CHECK_MOMENTS, 30 s apart, whose person another camera sees (torso within ALIGN_CHECK_MATCH_PX of the
    epipolar curves), with that camera's person and the curves of its joints."""
    cam_c = store.cams[camera]
    peak = 0.5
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
                        "box": [round(float(x), 1) for x in b1[i, :4]], "kind": kind})
        used_t.append(t)
        if len(moments) >= config.ALIGN_CHECK_MOMENTS:
            break
    return moments


def _plain_moments(store: "_Store", names: list, native: np.ndarray, camera: str, instants: np.ndarray) -> list:
    """Moments without a matched person: up to ALIGN_CHECK_MOMENTS instants of ``instants`` (where ``camera`` has a
    frame), 30 s apart, those with the most detections in ``camera`` first, each against the other camera that has
    the most detections at that instant. No person, no box, no curves: the page shows the whole frames."""
    ci = names.index(camera)
    rows = []
    for t in instants[::5].tolist():
        best = None
        for oi, other in enumerate(names):
            if other == camera or native[t, oi] < 0:
                continue
            seen = len(store.frame(other, int(native[t, oi]))[0])
            if best is None or seen > best[0]:
                best = (seen, other, int(native[t, oi]))
        if best is not None:
            rows.append((len(store.frame(camera, int(native[t, ci]))[0]), best[0], -t, best[1], best[2]))
    rows.sort(reverse=True)
    moments, used_t = [], []
    for _, _, neg_t, other, fo in rows:
        t = -neg_t
        if any(abs(t - u) < 300 for u in used_t):
            continue
        moments.append({"instant": int(t), "frame": int(native[t, ci]), "speed": 0.0, "person": None,
                        "reference": {"camera": other, "frame": fo, "box": None, "kp": None},
                        "torso_px": None, "curves": {}, "box": None, "kind": "plain"})
        used_t.append(t)
        if len(moments) >= config.ALIGN_CHECK_MOMENTS:
            break
    return sorted(moments, key=lambda m: m["instant"])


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


"""The pipeline's machinery: workspace paths, manifests, staleness, progress, the stage runner (docs/REDESIGN.md 2).

A stage is ``Stage(name, requires, optional)`` with two functions in ``stages.py``: ``fingerprint_<name>(p) -> dict``
(what its result depends on: the upstream stages' output digests, its settings, its code version, the human
decisions it reads) and ``run_<name>(p) -> Result``. A stage is DONE when its manifest exists and the manifest's
``inputs`` equal the fingerprint computed now: a changed upstream output (a new digest in the upstream manifest), a
changed setting or decision makes it STALE and the runner reruns it. A manifest is written (atomically) only when the
stage completed; a killed stage leaves the previous manifest, which no longer matches, so a rerun redoes it.

Every stage runs in a child process (``python -m de2.pipeline.child``) with a wall-clock limit
(``config.PIPELINE_TIMEOUT_S``): on timeout the child and every worker it started are killed and the stage is
``failed`` with that message - never a hang. Workers in other interpreters are grandchildren and die with it.

Progress (``pipeline/progress/<stage>.json``: status running | done | failed | needs_admin | waiting_gpu, message,
done / total, times) is written as a stage goes; the web reads it (``status(p)``).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from data_engine.site_paths import canonicalize, localize

from .. import config
from ..workspace import DATA_ROOT, Workspace

SRC = Path(__file__).resolve().parents[2]  # the worktree's src: de2 and the frozen data_engine
WORKERS = Path(__file__).resolve().parent / "workers"
OLD_WORKERS = SRC / "data_engine" / "workers"


@dataclass(frozen=True)
class Stage:
    name: str
    requires: tuple = ()
    optional: bool = False  # skipped with --no-reid; never blocks a later stage
    gpu: bool = False       # submitted to the owner's queue by the orchestrator, never run here
    version: str = "1"      # bump when the stage's result changes for the same inputs


STAGES = [
    Stage("ingest"),
    Stage("detect", ("ingest",), gpu=True),
    Stage("calibration", ("ingest",)),
    Stage("align", ("detect", "calibration")),
    Stage("tracklets", ("detect",)),
    Stage("autofit", ("tracklets", "align", "calibration")),
    Stage("group", ("tracklets", "autofit", "align", "calibration", "detect")),
    Stage("reid", ("group",), optional=True, gpu=True),
    # the join decision with every kind of evidence: after re-id when its vectors exist (its fingerprint names them, so
    # new or retrained vectors make it run again - "decide again"); without them geometry alone decided at group
    Stage("decide", ("group",)),
    Stage("warm", ("decide",)),
]
BY_NAME = {s.name: s for s in STAGES}
ORDER = [s.name for s in STAGES]
FINAL = ("done", "failed", "needs_admin", "waiting_gpu")


@dataclass
class Result:
    status: str = "done"            # done | failed | needs_admin | waiting_gpu
    message: str = ""
    outputs: dict = field(default_factory=dict)   # name -> digest (what later stages depend on)
    metrics: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)  # what the admin needs to decide (needs_admin)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, value, indent: int | None = 1) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(canonicalize(value), indent=indent, default=_plain), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    try:
        return localize(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return default


def _plain(x):
    import numpy as np
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    return str(x)


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=_plain).encode()).hexdigest()[:20]


def file_sha256(path: Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tree_digest(directory: Path, pattern: str = "**/*") -> str | None:
    """Digest of every file's relative path, size and modification time under ``directory`` (a large store: its
    files are never rewritten in place, so this changes when its content does)."""
    directory = Path(directory)
    if not directory.is_dir():
        return None
    h = hashlib.sha256()
    n = 0
    for f in sorted(p for p in directory.glob(pattern) if p.is_file() and not p.name.endswith(".tmp.npz")):
        s = f.stat()
        h.update(f"{f.relative_to(directory).as_posix()}:{s.st_size}:{s.st_mtime_ns};".encode())
        n += 1
    return f"{n}:{h.hexdigest()[:24]}"


# --------------------------------------------------------------------------- the workspace of a pipeline
class Pipeline:
    """A de2 workspace made by the pipeline (layout: docs/REDESIGN.md section 2)."""

    def __init__(self, dataset: str, data_root: Path | None = None):
        self.dataset = dataset
        self.source_dataset = dataset.split("@", 1)[0]
        self.data_root = Path(data_root or DATA_ROOT)
        self.ws = Workspace.of(dataset, self.data_root)
        self.root = self.ws.root
        self.inputs = self.root / "inputs"
        self.dir = self.root / "pipeline"

    # paths
    def manifest_path(self, stage: str) -> Path:
        return self.dir / "manifests" / f"{stage}.json"

    def progress_path(self, stage: str) -> Path:
        return self.dir / "progress" / f"{stage}.json"

    def log_path(self, stage: str) -> Path:
        return self.dir / "logs" / f"{stage}.log"

    @property
    def options_path(self) -> Path:
        return self.dir / "options.json"

    @property
    def ready_path(self) -> Path:
        return self.dir / "ready.json"

    @property
    def discard_path(self) -> Path:
        """``new --discard-statements``: who said so and why; read once by the group stage."""
        return self.dir / "discard_statements.json"

    @property
    def rebuild_path(self) -> Path:
        return self.dir / REBUILD

    @property
    def released_path(self) -> Path:
        return self.dir / RELEASED

    @property
    def lock_path(self) -> Path:
        return self.dir / "run.lock"

    @property
    def dataset_json(self) -> Path:
        return self.inputs / "dataset.json"

    @property
    def frame_index(self) -> Path:
        return self.inputs / "frame_index"

    def exists(self) -> bool:
        return self.options_path.is_file()

    # options given to `new` (kept: a rerun uses the same)
    def options(self) -> dict:
        return read_json(self.options_path, {}) or {}

    def set_options(self, **values) -> dict:
        opts = {**self.options(), **{k: v for k, v in values.items() if v is not None}}
        opts.setdefault("created", now())
        write_json(self.options_path, opts)
        return opts

    # manifests
    def manifest(self, stage: str) -> dict | None:
        return read_json(self.manifest_path(stage))

    def output(self, stage: str) -> dict | None:
        m = self.manifest(stage)
        return None if m is None else m.get("outputs")

    def write_manifest(self, stage: str, inputs: dict, result: Result, started: float, code: dict) -> dict:
        m = {"stage": stage, "dataset": self.dataset, "status": "done", "inputs": inputs,
             "outputs": result.outputs, "output_digest": digest(result.outputs), "metrics": result.metrics,
             "message": result.message, "settings": inputs.get("settings"), "code": code,
             "started": datetime.fromtimestamp(started, timezone.utc).isoformat(timespec="seconds"),
             "finished": now(), "seconds": round(time.time() - started, 1)}
        write_json(self.manifest_path(stage), m)
        return m

    def drop_manifest(self, stage: str) -> None:
        self.manifest_path(stage).unlink(missing_ok=True)

    # progress (the web reads it)
    def progress(self, stage: str, status: str, message: str = "", done=None, total=None, **extra) -> None:
        held = read_json(self.progress_path(stage), {}) or {}
        if status == "running":
            started = held.get("started") if held.get("status") == "running" else now()
        else:
            started = held.get("started") or now()
        value = {"stage": stage, "status": status, "message": str(message)[:4000], "done": done, "total": total,
                 "started": started, "updated": now(), "pid": os.getpid(), **extra}
        write_json(self.progress_path(stage), value)

    def read_progress(self, stage: str) -> dict | None:
        return read_json(self.progress_path(stage))

    # the source.json other modules read (keys they use: dataset_json, calibration, sync_table, detection_store,
    # autofit, videos, frame_index; de2.workspace / detstore / geometry3d / images / publish)
    def update_source(self, **values) -> dict:
        src = read_json(self.ws.source_json, {}) or {}
        src.update(values)
        src["pipeline"] = {"version": 1, "updated": now()}
        src["origin"] = "pipeline"
        write_json(self.ws.source_json, src, indent=2)
        return src

    def source(self) -> dict:
        return read_json(self.ws.source_json, {}) or {}

    def human_statements(self) -> int:
        if not self.ws.db.is_file():
            return 0
        from ..state import State
        return len(State.open(self.ws).statements())

    def use_source(self, **entries) -> dict:
        """Name a new input (sync table, calibration) in source.json - or, while the State holds human statements,
        keep it under ``pending`` for the generation-change path (``change.py``): the State's detections were timed
        with the old one."""
        if self.human_statements():
            pend = {**(self.source().get("pending") or {}), **entries}
            return self.update_source(pending=pend)
        return self.update_source(**entries)

    def log(self, stage: str, message: str) -> None:
        if os.environ.get("DE2_PIPELINE_CHILD"):  # a stage's child process: its output IS the stage log
            print(f"[{stage}] {message}", flush=True)
            return
        path = self.log_path(stage)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")
        print(f"[{stage}] {message}", flush=True)


# Rebuilding a recording that a server may have open (the group stage replaces state.sqlite3 and arrays): the pipeline
# writes REBUILD; a server that sees it closes everything it holds open on the recording's files, writes RELEASED and
# answers "being prepared" until the recording is READY again (de2.web.app). No call between the two processes.
REBUILD, RELEASED = "rebuild.json", "released.json"


def rebuilding(root: Path) -> bool:
    return (Path(root) / "pipeline" / REBUILD).is_file()


def is_ready(root: Path) -> bool:
    """A workspace labelers may see: not being rebuilt or reset (the marker: a server has let go of it and must not
    open it), and either not made by the pipeline or the pipeline's warm stage has finished."""
    root = Path(root)
    if rebuilding(root):
        return False
    if not (root / "pipeline" / "options.json").is_file():
        return True
    return (root / "pipeline" / "ready.json").is_file()


# --------------------------------------------------------------------------- staleness
def code_identity() -> dict:
    try:
        from data_engine.provenance import code_identity as ident
        return ident()
    except Exception as exc:  # provenance is information, never a reason to fail a stage
        return {"error": f"{type(exc).__name__}: {exc}"}


def fingerprint(p: Pipeline, stage: str, upstream_as_is: bool = False) -> dict | None:
    """What the stage's result depends on now; None when an upstream stage is not done (``upstream_as_is``: an upstream
    stage that has a manifest counts as it is, ``new --from``)."""
    from . import stages
    s = BY_NAME[stage]
    for up in s.requires:
        if state_of(p, up)["state"] != "done" and not (upstream_as_is and p.manifest(up) is not None):
            return None
    fp = getattr(stages, f"fingerprint_{stage}")(p)
    fp["version"] = s.version
    fp["upstream"] = {up: (p.manifest(up) or {}).get("output_digest") for up in s.requires}
    return fp


def state_of(p: Pipeline, stage: str, _memo: dict | None = None) -> dict:
    """{state: done | stale | pending | blocked, manifest?}. Memoised per call chain through ``_memo``."""
    memo = _memo if _memo is not None else {}
    if stage in memo:
        return memo[stage]
    s = BY_NAME[stage]
    m = p.manifest(stage)
    ups = [state_of(p, up, memo)["state"] for up in s.requires]
    if any(u != "done" for u in ups):
        out = {"state": "blocked" if m is None else "stale"}
    else:
        from . import stages
        fp = getattr(stages, f"fingerprint_{stage}")(p)
        fp["version"] = s.version
        fp["upstream"] = {up: (p.manifest(up) or {}).get("output_digest") for up in s.requires}
        if m is None:
            out = {"state": "pending", "fingerprint": fp}
        elif m.get("inputs") == json.loads(json.dumps(fp, default=_plain)):
            out = {"state": "done", "fingerprint": fp}
        else:
            out = {"state": "stale", "fingerprint": fp}
    memo[stage] = out
    return out


def status(p: Pipeline) -> dict:
    """Per stage: state, progress, timings; and the recording's overall state (the web's and ``pipeline`` CLI's)."""
    memo: dict = {}
    opts = p.options()
    rows = []
    for s in STAGES:
        if s.optional and opts.get("no_reid"):
            rows.append({"stage": s.name, "state": "skipped"})
            continue
        st = state_of(p, s.name, memo)
        prog = p.read_progress(s.name) or {}
        m = p.manifest(s.name) or {}
        row = {"stage": s.name, "state": st["state"], "progress": {k: prog.get(k) for k in (
            "status", "message", "done", "total", "started", "updated")} if prog else None,
            "seconds": m.get("seconds"), "finished": m.get("finished"), "message": m.get("message"),
            "metrics": m.get("metrics")}
        if prog.get("status") == "running" and not _alive(prog.get("pid")):
            row["progress"]["status"] = "interrupted"
        if s.gpu:
            row["queue"] = read_json(p.dir / "gpu" / f"{s.name}.json")
        rows.append(row)
    ready = p.ready_path.is_file()
    current = next((r for r in rows if r["state"] not in ("done", "skipped") and not
                    (BY_NAME[r["stage"]].optional)), None)
    gen = (p.source().get("alignment_generation") or {}).get("generation")
    pending = [r["stage"] for r in rows if r["state"] not in ("done", "skipped") and not BY_NAME[r["stage"]].optional]
    return {"dataset": p.dataset, "ready": ready, "stages": rows, "options": opts, "in_use_generation": gen,
            "pending": pending, "current": current["stage"] if current else None,
            "running": _alive((read_json(p.lock_path, {}) or {}).get("pid"))}


# --------------------------------------------------------------------------- processes
def _alive(pid) -> bool:
    if not pid:
        return False
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=60)
    else:
        import signal
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        pass


def child_env(**extra) -> dict:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": ""}
    env.update(extra)
    return env


def run_process(command: list, log_path: Path, timeout: float, *, cwd: Path | None = None, env: dict | None = None,
                ) -> tuple[int, str]:
    """Run a command with a wall-clock limit, output appended to ``log_path``; (exit code, tail of the log). A
    timeout kills the process tree and returns code 124."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    flags = 0x00000200 if os.name == "nt" else 0  # CREATE_NEW_PROCESS_GROUP
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(str(c) for c in command)}\n")
        log.flush()
        proc = subprocess.Popen([str(c) for c in command], stdout=log, stderr=subprocess.STDOUT,
                                cwd=str(cwd) if cwd else None, env=env or child_env(), creationflags=flags,
                                start_new_session=(os.name != "nt"))
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_tree(proc)
            code = 124
            log.write(f"=== killed after {timeout} s (timeout)\n")
        log.write(f"=== exit code {code}\n")
    return int(code), tail(log_path)


def tail(path: Path, lines: int = 8) -> str:
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return " | ".join([x for x in text if x.strip() and not x.startswith("===")][-lines:])


# --------------------------------------------------------------------------- the runner
class Busy(RuntimeError):
    pass


class _Lock:
    def __init__(self, p: Pipeline):
        self.p = p

    def __enter__(self):
        held = read_json(self.p.lock_path)
        if held and _alive(held.get("pid")) and int(held["pid"]) != os.getpid():
            raise Busy(f"pipeline.busy: another run (pid {held['pid']}, since {held.get('since')}) is working on "
                       f"{self.p.dataset}")
        write_json(self.p.lock_path, {"pid": os.getpid(), "since": now()})
        return self

    def __exit__(self, *exc):
        held = read_json(self.p.lock_path)
        if held and int(held.get("pid", -1)) == os.getpid():
            self.p.lock_path.unlink(missing_ok=True)


def run_stage_here(p: Pipeline, stage: str, upstream_as_is: bool = False) -> Result:
    """Run one stage in this process and write its manifest when done (the child process's body; tests call it)."""
    from . import stages
    fp = fingerprint(p, stage, upstream_as_is)
    if fp is None:
        return Result("failed", f"pipeline.blocked: an earlier stage of {stage} is not done")
    started = time.time()
    p.progress(stage, "running", "started")
    try:
        result = getattr(stages, f"run_{stage}")(p)
    except Exception as exc:  # the failure state carries the message; the traceback is in the log
        import traceback
        p.log(stage, traceback.format_exc())
        result = Result("failed", f"{type(exc).__name__}: {exc}")
    if result.status == "done":
        fp = fingerprint(p, stage, upstream_as_is) or fp  # a stage may record a decision it made (e.g. automatic confirmation)
        p.write_manifest(stage, json.loads(json.dumps(fp, default=_plain)), result, started, code_identity())
    p.progress(stage, result.status, result.message, evidence=result.evidence or None)
    return result


def run_stage_child(p: Pipeline, stage: str, upstream_as_is: bool = False) -> Result:
    """Run one stage in a child process with its wall-clock limit (config.PIPELINE_TIMEOUT_S)."""
    out = p.dir / "results" / f"{stage}.json"
    out.unlink(missing_ok=True)
    cmd = [sys.executable, "-m", "de2.pipeline.child", p.dataset, stage, "--data-root", str(p.data_root)] + (
        ["--upstream-as-is"] if upstream_as_is else [])
    env = child_env(PYTHONPATH=os.pathsep.join(x for x in (str(SRC), os.environ.get("PYTHONPATH", "")) if x),
                    DE2_PIPELINE_CHILD="1")
    timeout = float(config.PIPELINE_TIMEOUT_S.get(stage, 3600))
    code, last = run_process(cmd, p.log_path(stage), timeout, cwd=SRC.parent, env=env)
    held = read_json(out)
    if code == 124:
        msg = f"pipeline.timeout: {stage} did not finish within {int(timeout)} s and was stopped ({last})"
        p.progress(stage, "failed", msg)
        return Result("failed", msg)
    if held is None:
        msg = f"pipeline.child_failed: {stage} exited with code {code} without a result ({last})"
        p.progress(stage, "failed", msg)
        return Result("failed", msg)
    return Result(**held)


def run(dataset: str, data_root=None, until: str | None = None, from_: str | None = None, in_process: bool = False,
        log=print, **options) -> dict:
    """``python -m de2 new DATASET [--until S] [--from S]``: every stage that is not done, in order, until one stops
    (failed / needs the admin / waits for a GPU job) or ``until`` is done. ``from_`` reruns that stage and every later
    one up to ``until`` (the manifests of later stages are kept); the stages before it are taken as they are, even when
    they read stale (e.g. a fingerprint that changed form), and are not run. Returns ``status(p)`` plus ``stopped``."""
    p = Pipeline(dataset, data_root)
    p.dir.mkdir(parents=True, exist_ok=True)
    p.set_options(**options)
    for name in (until, from_):
        if name is not None and name not in BY_NAME:
            raise ValueError(f"unknown stage {name!r}; stages: {', '.join(ORDER)}")
    stopped = None
    with _Lock(p):
        if from_ is not None:  # with --until: only the stages from .. until run again (later ones go stale by digest)
            last = ORDER.index(until) if until is not None else len(ORDER) - 1
            for name in ORDER[ORDER.index(from_):last + 1]:
                p.drop_manifest(name)
        opts = p.options()
        rerun = set(ORDER[ORDER.index(from_):]) if from_ is not None else set()
        held: set = set()  # stages that did not finish in this run: what needs them waits, the others go on
        for s in STAGES:
            if until is not None and ORDER.index(s.name) > ORDER.index(until):
                break
            if s.optional and opts.get("no_reid"):
                continue
            if from_ is not None and s.name not in rerun:
                log(f"{s.name}: kept as it is (--from {from_})")
                continue
            st = state_of(p, s.name)["state"]
            as_is = s.name in rerun and st in ("blocked", "stale") and p.manifest(s.name) is None and all(
                (up not in rerun and p.manifest(up) is not None) or state_of(p, up)["state"] == "done"
                for up in s.requires)
            if as_is:
                st = "pending"  # its own inputs are there; what reads stale is upstream of --from, taken as it is
            if st == "done":
                log(f"{s.name}: done")
                continue
            if st == "blocked" or any(up in held for up in s.requires):
                held.add(s.name)
                log(f"{s.name}: waits for {', '.join(up for up in s.requires if up in held) or 'an earlier stage'}")
                continue
            log(f"{s.name}: {st} -> running")
            result = run_stage_here(p, s.name, as_is) if in_process else run_stage_child(p, s.name, as_is)
            log(f"{s.name}: {result.status} {result.message}")
            if result.status != "done":
                held.add(s.name)
                if s.optional and result.status == "waiting_gpu":
                    continue  # the recording is usable without it; its vectors are picked up when they appear
                stopped = stopped or {"stage": s.name, "status": result.status, "message": result.message,
                                      "evidence": result.evidence or None}
                if result.status == "failed":
                    break
    out = status(p)
    out["stopped"] = stopped
    return out

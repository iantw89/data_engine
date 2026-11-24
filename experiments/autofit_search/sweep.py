"""Run and score many Autofit configurations on golden (experiments/autofit_search).

    python experiments/autofit_search/sweep.py run BATCH [--jobs 8] [--passes dev_f,dev_b]
    python experiments/autofit_search/sweep.py score [BATCH]
    python experiments/autofit_search/sweep.py table BATCH [--window dev] [--sort time_recall]

A BATCH is a function of ``configs.py`` that returns {name: spec}. A spec:
    {"tracker": "native" | "python", "config": {...}, "constants": {...}, "fusion": {...} | None, "alpha": x | None,
     "vectors": None | "general_blank" | "g0_blank", "cluster_features": True}
Runs are cached by the hash of the spec under ``runs/<hash>/<pass>/`` (``labels.npz``), so a configuration that is in
several batches is tracked once and a stopped sweep resumes. Passes: ``dev_f`` / ``dev_b`` (sync t < 3054 forward /
backward), ``test_f`` / ``test_b`` (t >= 3054), ``all_f`` / ``all_b``.

Engine interpreter for this script; the workers run with Autofit's interpreter from the Autofit repository root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reid_tracking"))

OUT = Path("C:/data_engine_data/_scratch/autofit_search")
RUNS = OUT / "runs"
AUTOFIT = Path("C:/Users/iantw/git/Autofit")
PYTHON = AUTOFIT / ".venv" / "Scripts" / "python.exe"
WEIGHTS = Path("C:/data_engine_data/_models/autofit/camera_ray_net.afw")
EMB = Path("C:/data_engine_data/_scratch/reid_tracking/emb")
HALF = 3054
PASSES = {"dev_f": ["--t-end", str(HALF)], "dev_b": ["--t-end", str(HALF), "--reverse"],
          "test_f": ["--t-start", str(HALF)], "test_b": ["--t-start", str(HALF), "--reverse"],
          "all_f": [], "all_b": ["--reverse"]}
# Memory rules (coordinator, 2026-11-23): the machine's commit is nearly full and running out of it kills other
# people's jobs (os error 1455). A worker starts only while FLOOR_GB of commit stays free AFTER it has started; at
# most TIGHT[tracker] workers of a kind at once unless ROOMY_GB is free. The runner waits; it never fails for memory.
FLOOR_GB = 8.0
ROOMY_GB = 40.0
TIGHT = {"native": 4, "python": 3}
FOOTPRINT_GB = {"native": 0.2, "python": 1.3}  # commit of one worker; measured, see RESULTS.md (footprint command)


def free_commit_gb() -> float:
    """Commit the system can still give out (commit limit - committed), in GB."""
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total_phys", ctypes.c_ulonglong),
                    ("avail_phys", ctypes.c_ulonglong), ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong), ("extended", ctypes.c_ulonglong)]

    status = Status()
    status.length = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.avail_page / 2 ** 30


def die_with_me() -> None:
    """Put this process in a job that kills every child when it ends: a stopped sweep leaves no worker behind."""
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

    class Counters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in ("a", "b", "c", "d", "e", "f")]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("Io", Counters), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    info = Extended()
    info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    ok = kernel.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) and         kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())
    if not ok:
        raise OSError(f"could not create the job that ends the workers with the sweep (error {ctypes.get_last_error()})")
    globals()["_JOB"] = job  # the handle lives as long as this process


DEFAULT = {"tracker": "native", "config": {}, "constants": {}, "fusion": None, "alpha": None, "vectors": None,
           "memory": "frozen"}


def normal(spec: dict) -> dict:
    full = {**DEFAULT, **spec}
    if full["fusion"] is not None:
        full["fusion"] = {k: v for k, v in full["fusion"].items() if k != "stats"}
    return full


def key_of(spec: dict) -> str:
    return hashlib.sha1(json.dumps(normal(spec), sort_keys=True).encode()).hexdigest()[:12]


def golden():
    return "C:/data_engine_data/golden_20250505071549_20250505080000@first600s"


def camera_order() -> str:
    cached = OUT / "camera_order.txt"
    if not cached.is_file():
        import common
        _, scene = common.open_golden()
        cached.write_text(",".join(camera.camera for camera in scene.cameras), encoding="utf-8")
    return cached.read_text(encoding="utf-8").strip()


def run_one(spec: dict, name: str, threads: int, workspace: str | None = None, root: Path = RUNS, extra: list | None = None,
            emb: Path = EMB) -> tuple[str, int, float]:
    spec = normal(spec)
    target = root / key_of(spec) / name
    if (target / "labels.npz").is_file():
        return name, 0, 0.0
    target.mkdir(parents=True, exist_ok=True)
    (target.parent / "spec.json").write_text(json.dumps(spec, indent=1, sort_keys=True), encoding="utf-8")
    overrides = target / "overrides_in.json"
    stats = bool(spec["fusion"] and spec.get("stats"))
    overrides.write_text(json.dumps({"config": spec["config"], "constants": spec["constants"],
                                     "fusion": ({**spec["fusion"], "stats": True} if spec["fusion"] is not None else None)
                                     if (spec["fusion"] is not None or stats) else None,
                                     "alpha": spec["alpha"], "memory": spec["memory"]}), encoding="utf-8")
    ws = workspace or golden()
    common_args = ["--workspace", ws, "--calibration", f"{ws}/calibration/calibration.json", "--variant", "kept",
                   "--out", str(target), "--overrides", str(overrides), *(extra if extra is not None else PASSES[name])]
    if spec["tracker"] == "native":
        assert spec["fusion"] is None and spec["vectors"] is None and spec["alpha"] is None and spec["memory"] == "frozen"
        command = [str(PYTHON), str(HERE / "af_native.py"), *common_args, "--weights", str(WEIGHTS), "--threads", str(threads)]
    else:
        command = [str(PYTHON), str(HERE / "af_worker.py"), *common_args, "--no-merger"]
        if spec["vectors"]:
            command += ["--embeddings", str(emb / f"{spec['vectors']}.npy"), "--picked", str(emb / "picked.npy"),
                        "--camera-order", camera_order()]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8", "AUTOFIT_THREADS": str(threads),
           "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads), "PYTHONUNBUFFERED": "1"}
    env.pop("PYTHONPATH", None)
    started = time.time()
    with open(target / "worker.log", "w", encoding="utf-8") as log:
        code = subprocess.run(command, cwd=str(AUTOFIT), stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    if code != 0 and (target / "labels.npz").is_file():
        (target / "labels.npz").unlink()
    return name, code, time.time() - started


def batch(name: str) -> dict[str, dict]:
    import configs
    return getattr(configs, name)()


def run(name: str, jobs: int, passes: list[str], threads: int) -> None:
    specs = batch(name)
    todo = [(label, spec, p) for label, spec in specs.items() for p in passes
            if not (RUNS / key_of(spec) / p / "labels.npz").is_file()]
    # python-tracker runs are long: start them first
    # the batch's own order is the order of interest; ``jobs`` threads take the runs in that order
    print(f"{name}: {len(specs)} configurations, {len(todo)} runs to do, {jobs} at a time", flush=True)
    started = time.time()
    done = 0
    import threading

    gate, active = threading.Lock(), {"n": 0, "reserved": 0.0, "native": 0, "python": 0, "said": 0.0}

    def work(item):
        label, spec, p = item
        kind = normal(spec)["tracker"]
        need = FOOTPRINT_GB[kind]
        while True:  # wait for room: never start a worker that would take the free commit below the floor
            with gate:
                free = free_commit_gb() - active["reserved"]
                roomy = free >= ROOMY_GB
                allowed = jobs if roomy else min(jobs, TIGHT[kind])
                if (active[kind] < allowed and (roomy or active["n"] < max(TIGHT.values()))) and free - need >= FLOOR_GB:
                    active["n"] += 1
                    active[kind] += 1
                    active["reserved"] += need
                    break
                if active["n"] == 0 and time.time() - active["said"] > 600:
                    print(f"waiting for memory: {free:.1f} GB of commit free, nothing running", flush=True)
                    active["said"] = time.time()
            time.sleep(15)
        timer = threading.Timer(60, lambda: active.__setitem__("reserved", max(0.0, active["reserved"] - need)))
        timer.daemon = True
        timer.start()  # after a minute the worker's memory shows in the system's own number
        try:
            _, code, seconds = run_one(spec, p, threads)
        finally:
            with gate:
                active["n"] -= 1
                active[kind] -= 1
            if timer.is_alive():
                timer.cancel()
                active["reserved"] = max(0.0, active["reserved"] - need)
        return label, p, code, seconds

    with ThreadPoolExecutor(jobs) as pool:
        for label, p, code, seconds in pool.map(work, todo):
            done += 1
            print(f"[{done}/{len(todo)} {time.time() - started:.0f}s] {label} {p}: exit {code} in {seconds:.0f} s", flush=True)
    score(name)


def score(name: str | None) -> None:
    from score import Golden

    keys = sorted({key_of(spec) for spec in batch(name).values()}) if name else sorted(p.name for p in RUNS.iterdir() if p.is_dir())
    g = None
    for key in keys:
        root = RUNS / key
        out = root / "scores.json"
        have = sorted(p.name for p in root.iterdir() if (p / "labels.npz").is_file()) if root.is_dir() else []
        if not have:
            continue
        old = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        if old.get("_passes") == have:
            continue
        while g is None and free_commit_gb() < FLOOR_GB + 3:  # the scorer holds golden's scene: about 2 GB
            time.sleep(15)
        g = g or Golden()
        result = {"_passes": have}
        for window in ("dev", "test", "all"):
            f, b = root / f"{window}_f" / "labels.npz", root / f"{window}_b" / "labels.npz"
            if f.is_file():
                result[window] = g.score(f, b, window)
                if window == "all":  # a whole-recording run is also scored on the two halves
                    for half in ("dev", "test"):
                        result[f"all@{half}"] = g.score(f, b, half)
        out.write_text(json.dumps(result), encoding="utf-8")
    print("scored", len(keys), flush=True)


COLUMNS = ("time_recall", "time_precision", "impure", "mixed", "fragments", "ids", "coverage", "both_time_recall", "both_impure",
           "links_right", "links_wrong", "pieces", "mixed_pieces", "impure_pieces")


def rows_of(name: str, window: str) -> list[dict]:
    rows = []
    for label, spec in batch(name).items():
        path = RUNS / key_of(spec) / "scores.json"
        if not path.is_file():
            continue
        found = json.loads(path.read_text(encoding="utf-8")).get(window)
        if found:
            rows.append({"name": label, "key": key_of(spec), **{k: found.get(k) for k in COLUMNS}})
    return rows


def table(name: str, window: str, sort: str | None) -> None:
    rows = rows_of(name, window)
    if sort:
        rows.sort(key=lambda r: (r[sort] is None, -(r[sort] or 0)))
    print(f"\n{name}, window {window}")
    print("| configuration | " + " | ".join(COLUMNS) + " |")
    print("|---|" + "---|" * len(COLUMNS))
    for r in rows:
        print(f"| {r['name']} | " + " | ".join("-" if r[c] is None else str(r[c]) for c in COLUMNS) + " |")


def footprint() -> None:
    """Commit (GB) of the workers that are running now, by kind: run it once while a batch is going."""
    script = ("Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*af_native.py*' -or "
              "$_.CommandLine -like '*af_worker.py*' } | ForEach-Object { ($(if ($_.CommandLine -like '*af_native*') "
              "{'native'} else {'python'})) + ' ' + $_.ProcessId + ' ' + [math]::Round($_.PageFileUsage / 1MB, 2) }")
    print(subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True).stdout)
    print(f"free commit now: {free_commit_gb():.1f} GB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "score", "table", "footprint"])
    parser.add_argument("batch", nargs="?")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--passes", default="dev_f,dev_b")
    parser.add_argument("--window", default="dev")
    parser.add_argument("--sort")
    args = parser.parse_args()
    if args.command == "run":
        die_with_me()
        run(args.batch, args.jobs, args.passes.split(","), args.threads)
    elif args.command == "score":
        score(args.batch)
    elif args.command == "footprint":
        footprint()
    else:
        table(args.batch, args.window, args.sort)

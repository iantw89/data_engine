"""Recovery on a scratch copy of golden: the stage as it is, timed, and its result kept for comparison.

    python experiments/throughput/bench_recover.py copy
    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\throughput\\site.json
    python experiments/throughput/bench_recover.py stage NAME      (resets the copy's recovery, runs the stage)
    python experiments/throughput/bench_recover.py compare A B

The live workspace is only read (database through a read-only connection). The copy has its own data root and
site file, so the hold on recovery of the live site (``engine.local.json``) is neither read nor changed.
``stage`` keeps ``tracks3d_recovered.npz``, ``recover_rejected.npz``, ``recover.json``, the log and the pose
cache under ``results/NAME``. ``--keep-cache``: do not delete the pose cache first (a warm run).
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SCRATCH = Path("C:/data_engine_data/_scratch/throughput")
SITE = SCRATCH / "site.json"
SITE_GPU = SCRATCH / "site_gpu.json"
GIT = Path("C:/Users/iantw/git")
GOLDEN = "golden_20250505071549_20250505080000@first600s"
OUTPUTS = ("tracks3d_recovered.npz", "recover_rejected.npz", "recover.json")


def copy(dataset: str = GOLDEN, light: str = "") -> None:
    """``light``: only what reading the scene and the solution needs (no evidence, no association state) - enough
    for ``profile_cpu.py``, not for running stages."""
    source, target = Path("C:/data_engine_data") / dataset, SCRATCH / "data_root" / dataset
    target.mkdir(parents=True, exist_ok=True)
    names = ("frame_index", "detections", "tracklets", "manifests", "calibration", "alignment") +         (() if light else ("evidence", "solve_state"))
    for name in names:
        if (source / name).is_dir() and not (target / name).exists():
            shutil.copytree(source / name, target / name)
    latest = sorted(path.parent for path in (source / "rounds").glob("*/tracks3d.npz"))[-1]
    (target / "rounds" / latest.name).mkdir(parents=True, exist_ok=True)
    for path in latest.iterdir():
        if path.is_file() and path.name not in OUTPUTS and not (target / "rounds" / latest.name / path.name).exists():
            shutil.copy2(path, target / "rounds" / latest.name / path.name)
    shutil.copy2(source / "dataset.json", target / "dataset.json")
    (target / "logs").mkdir(exist_ok=True)
    database = target / "engine.sqlite3"
    if not database.is_file():
        live = sqlite3.connect(f"file:{source / 'engine.sqlite3'}?mode=ro", uri=True)
        mine = sqlite3.connect(str(database))
        live.backup(mine)
        live.close(), mine.close()
    venv = lambda repo: str(GIT / repo / ".venv" / "Scripts" / "python.exe")  # noqa: E731
    site = {"data_root": str(SCRATCH / "data_root"), "hold_stages": [], "auto_rounds": False,
            "repos": {"data_management": str(GIT / "data_management"), "cvat_labeling": str(GIT / "cvat_labeling"),
                      "autofit": str(GIT / "Autofit"), "fast_reid": str(GIT / "fast-reid")},
            "interpreters": {"engine": venv("data_engine"), "data_management": venv("data_management"), "autofit": venv("Autofit")},
            # a worktree is not next to the sibling repositories: name the models (the site defaults are relative)
            "models": {"yolo_onnx": str(GIT / "data_management" / "models" / "yolov8x-pose-p6-curated-v6-1280.onnx"),
                       "vitpose_onnx": str(GIT / "data_management" / "models" / "vitpose-curated-v6.onnx"),
                       "vitpose_onnx_legacy": str(GIT / "data_management" / "models" / "vitpose-curated-v6.onnx"),
                       "reid_fastreid": str(GIT / "fast-reid" / "pretrained_download" / "msmt_sbs_R50.pth")}}
    SITE.write_text(json.dumps(site, indent=1), encoding="utf-8")
    # the same site with frames decoded on the GPU (NVDEC), for `stage` runs under DATA_ENGINE_CONFIG=site_gpu.json
    SITE_GPU.write_text(json.dumps({**site, "throughput": {"decode": "gpu"}}, indent=1), encoding="utf-8")
    print(f"copy in {target} (solution {latest.name}); site file {SITE}")


def workspace_root(dataset: str) -> Path:
    return SCRATCH / "data_root" / dataset


def stage(name: str, dataset: str = GOLDEN, keep_cache: bool = False) -> None:
    given = os.environ.get("DATA_ENGINE_CONFIG", "").replace(chr(92), "/").lower()
    assert given in (str(SITE).replace(chr(92), "/").lower(), str(SITE_GPU).replace(chr(92), "/").lower()), \
        f"set DATA_ENGINE_CONFIG={SITE} (or {SITE_GPU}: frames decoded on the GPU)"
    root = workspace_root(dataset)
    for path in root.glob("rounds/*/*"):
        if path.name in OUTPUTS:
            path.unlink()
    if not keep_cache:
        shutil.rmtree(root / "recovered", ignore_errors=True)
    log = root / "logs" / "recover.log"
    log.unlink(missing_ok=True)
    started = time.time()
    # anything already on PYTHONPATH stays behind the repository (e.g. a package the worker's interpreter lacks)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8",
           "PYTHONPATH": os.pathsep.join(p for p in (str(REPO / "src"), os.environ.get("PYTHONPATH", "")) if p)}
    done = subprocess.run([sys.executable, "-m", "data_engine.cli", "run", dataset, "--force", "recover", "--until", "recover"],
                          env=env, cwd=str(REPO), capture_output=True, text=True)
    seconds = time.time() - started
    out = SCRATCH / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "stdout.txt").write_text(done.stdout + "\n--- stderr\n" + done.stderr, encoding="utf-8")
    directory = sorted(path.parent for path in root.glob("rounds/*/tracks3d.npz"))[-1]
    for item in OUTPUTS:
        if (directory / item).is_file():
            shutil.copy2(directory / item, out / item)
    if log.is_file():
        shutil.copy2(log, out / "recover.log")
    if (root / "recovered" / "poses_cache.npz").is_file():
        shutil.copy2(root / "recovered" / "poses_cache.npz", out / "poses_cache.npz")
    summary = json.loads((out / "recover.json").read_text(encoding="utf-8")) if (out / "recover.json").is_file() else {}
    report = {"name": name, "exit": done.returncode, "wall_seconds": round(seconds, 1),
              "stage_seconds": summary.get("seconds"), "worker_seconds": summary.get("worker_seconds"),
              "crops_read": summary.get("crops_read_now"), "passes": len(summary.get("passes") or []),
              "crops_planned": sum(item["crops"] for item in summary.get("passes") or []), "recovered": summary.get("recovered")}
    (out / "bench.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))
    if done.returncode:
        print(done.stdout[-3000:], done.stderr[-3000:])


def compare(a: str, b: str) -> None:
    for item in ("tracks3d_recovered.npz", "recover_rejected.npz", "poses_cache.npz"):
        pa, pb = SCRATCH / "results" / a / item, SCRATCH / "results" / b / item
        if not (pa.is_file() and pb.is_file()):
            print(item, "missing in", a if not pa.is_file() else b)
            continue
        with np.load(pa, allow_pickle=False) as da, np.load(pb, allow_pickle=False) as db:
            names = sorted(set(da.files) | set(db.files))
            order_a = order_b = None
            if item == "poses_cache.npz":  # the order in which crops were read may differ: compare by key
                order_a, order_b = np.lexsort(da["keys"].T[::-1]), np.lexsort(db["keys"].T[::-1])
            worst, differing = 0.0, []
            for name in names:
                if name not in da.files or name not in db.files:
                    differing.append(f"{name}: only in one")
                    continue
                xa, xb = da[name], db[name]
                if order_a is not None and xa.ndim and len(xa) == len(order_a):
                    xa, xb = xa[order_a], xb[order_b] if len(xb) == len(order_b) else xb
                if xa.shape != xb.shape:
                    differing.append(f"{name}: shape {xa.shape} / {xb.shape}")
                elif xa.dtype.kind in "fc":
                    same = np.array_equal(xa, xb, equal_nan=True)
                    if not same:
                        with np.errstate(invalid="ignore"):
                            diff = np.nanmax(np.abs(xa.astype(np.float64) - xb.astype(np.float64))) if np.isfinite(xa).any() else 0.0
                        nan_differs = int((np.isnan(xa) != np.isnan(xb)).sum())
                        worst = max(worst, float(diff))
                        differing.append(f"{name}: max |difference| {diff:.3g}, NaN pattern differs in {nan_differs}")
                elif not np.array_equal(xa, xb):
                    differing.append(f"{name}: {int((xa != xb).sum()) if xa.shape == xb.shape else '?'} entries differ")
            print(f"{item}: {'IDENTICAL' if not differing else 'DIFFERENT'} ({len(names)} arrays)")
            for line in differing:
                print("   ", line)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "copy":
        copy(*sys.argv[2:4])
    elif command == "stage":
        rest = [value for value in sys.argv[2:] if not value.startswith("--")]
        stage(rest[0], *(rest[1:2]), keep_cache="--keep-cache" in sys.argv)
    elif command == "compare":
        compare(sys.argv[2], sys.argv[3])

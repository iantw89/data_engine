"""Autofit stage: independent detection-level 3D tracking as evidence for the solver.

Autofit (the user's geometry tracker with a learned human prior) associates detections
frame by frame in 3D instead of trusting single-camera tracklets. On the golden set its raw
tracks were purer and more complete than tracklet-level geometry alone, and the errors of
single-camera trackers (sliding onto a neighbour) are exactly what it does not make. The
solver therefore uses Autofit's raw track ids to cut 2D tracklets where Autofit changes
person and to propose cross-camera links, which the solver's own geometry can veto
(see ``solve.pipeline.with_external_units``). Global (merged) Autofit ids are NOT used:
they made wrong links across gaps on the golden set.

Runs ``workers/autofit_tracks.py`` with Autofit's interpreter from the Autofit repository
root, CPU only. Output: ``evidence/autofit/labels.npz`` (``raw_<camera>`` per raw detection
row) and ``meta.json``. If Autofit is not installed the stage completes without output and
the solver falls back to geometry only (with many more questions for humans).

**Native tracker.** Autofit has a C++ port of the tracker (``native/`` in its repository, same
inputs and outputs, about eight times faster: 80 s instead of 11 min for an hour). The Python
tracker stays the reference: when the native module is built and its weights are configured,
both trackers first run the same ``PARITY_FRAMES`` sync frames of this recording; only if every
detection gets the same tracker id there does the native one track the whole recording. Any
difference (stale weights, another Python version, a change on one side) falls back to the
Python tracker with a warning. The check costs about half a minute.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from .. import autofit_refresh
from ..engine import Context, StageResult
from ..workspace import file_sha256, stable_hash
from .ingest import WORKERS, log_tail


def input_signature(context: Context) -> dict:
    workspace = context.workspace
    signature = {
        "sync_table": file_sha256(workspace.path("alignment", "sync_table.npz")),
        "calibration": file_sha256(workspace.path("calibration", "calibration.json")),
        "tracklets": file_sha256(workspace.path("tracklets", "index.npz")),
        "detections": "kept",
    }
    # Poses the recover stage read (autofit_refresh.py): additional detections, valid for this alignment
    # and calibration only. The key exists only when there are some, so older runs stay reusable.
    extra = workspace.path("evidence", "autofit", "extra.npz")
    if len(autofit_refresh.load(extra, signature)["frame"]):
        signature["extra_detections"] = file_sha256(extra)
    return signature


PARITY_FRAMES = 300  # sync frames both trackers run before the native one is trusted with the recording


def native_worker(site) -> tuple[Path, Path] | None:
    """(worker script, ray-net weights) of Autofit's native tracker, or None when it is not usable here."""
    repo = site.repo("autofit")
    tool = repo / "native" / "tools" / "run_native_worker.py"
    module = repo / "native" / "python" / "autofit_native"
    try:
        weights = site.model("autofit_raynet_native")
    except KeyError:
        return None
    built = module.is_dir() and any(module.glob("_core*.pyd")) or any(module.glob("_core*.so"))
    return (tool, weights) if tool.is_file() and built and weights.is_file() else None


def same_assignments(first: Path, second: Path) -> tuple[bool, str]:
    """Do two label files give every detection the same tracker id (and feed it at the same sync index)?"""
    try:
        with np.load(first) as a, np.load(second) as b:
            keys = [key for key in a.files if key.startswith(("raw_", "t_")) or key in ("extra_raw", "extra_t")]
            if not any(key.startswith("raw_") for key in keys):
                return False, "no tracker ids in the reference output"
            compared = differing = 0
            for key in keys:
                if key not in b.files or a[key].shape != b[key].shape:
                    return False, f"{key} is missing or has another shape"
                compared += a[key].size
                differing += int((a[key] != b[key]).sum())
            assigned = sum(int((a[key] >= 0).sum()) for key in keys if key.startswith("raw_"))
    except (OSError, ValueError, KeyError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if assigned == 0:
        return False, "the reference tracker assigned nothing in the window"
    return differing == 0, f"{differing} of {compared} values differ ({assigned} detections assigned)"


def run(context: Context) -> StageResult:
    workspace, site = context.workspace, context.workspace.site
    repo, interpreter = site.repo("autofit"), site.interpreter("autofit")
    if not (repo / "trackers" / "human_bot_sort.py").is_file() or not Path(interpreter).is_file():
        context.log("Autofit repository or interpreter not found; the solver will use geometry only", level="warning")
        return StageResult(metrics={"available": False}, message="Autofit not available: geometry-only solve",
                           output_hash="unavailable")
    out = workspace.path("evidence", "autofit")
    out.mkdir(parents=True, exist_ok=True)
    signature = input_signature(context)
    recorded = out / "inputs.json"
    reused = False
    tracker, parity = "python", None
    if (out / "labels.npz").is_file() and recorded.is_file() \
            and json.loads(recorded.read_text(encoding="utf-8")) == signature:
        context.log("existing Autofit tracks match the current inputs; reusing them")
        reused = True
    else:
        inputs = ["--workspace", str(workspace.root), "--calibration",
                  str(workspace.path("calibration", "calibration.json")), "--variant", "kept"]
        if "extra_detections" in signature:
            inputs += ["--extra", str(out / "extra.npz")]
            context.log("giving Autofit the recovered poses as additional detections")
        python_worker = [str(interpreter), str(WORKERS / "autofit_tracks.py"), *inputs]
        log_path = workspace.path("logs", "autofit.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        env.pop("PYTHONPATH", None)  # Autofit's flat imports must come from its own repository

        def execute(command: list[str]) -> int:
            with open(log_path, "a", encoding="utf-8") as log:
                log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} round {context.round}: {' '.join(command)}\n")
                log.flush()
                return subprocess.run(command, cwd=str(repo), stdout=log, stderr=subprocess.STDOUT, env=env,
                                      check=False).returncode

        started = time.time()
        native = native_worker(site)
        if native is not None:
            # The Python tracker is the reference: the native one must reproduce it on this recording first.
            tool, weights = native
            native_command = [str(interpreter), str(tool), *inputs, "--weights", str(weights)]
            window = ["--t-end", str(PARITY_FRAMES)]
            check = out / "_parity"
            codes = (execute([*python_worker, *window, "--out", str(check / "python")]),
                     execute([*native_command, *window, "--out", str(check / "native")]))
            same, said = (False, f"exit codes {codes}") if any(codes) else same_assignments(
                check / "python" / "labels.npz", check / "native" / "labels.npz")
            parity = {"frames": PARITY_FRAMES, "same": same, "detail": said, "seconds": round(time.time() - started, 1)}
            if same:
                context.log(f"native tracker reproduces the Python tracker on the first {PARITY_FRAMES} sync frames "
                            f"({said}); tracking the recording with it")
                tracker = "native"
                code = execute([*native_command, "--out", str(out)])
            else:
                context.log(f"native tracker does NOT reproduce the Python tracker on the first {PARITY_FRAMES} sync "
                            f"frames ({said}); using the Python tracker. If the ray-net checkpoint changed, export "
                            "its weights again (Autofit: native/tools/export_raynet_weights.py)", level="warning")
        if tracker == "python":
            code = execute([*python_worker, "--out", str(out), "--progress",
                            str(workspace.path("logs", "autofit_progress.json"))])
        if code != 0 or not (out / "labels.npz").is_file():
            return StageResult(status="failed", message=f"Autofit worker exited with code {code}: {log_tail(context)}")
        recorded.write_text(json.dumps({**signature}, indent=1), encoding="utf-8")
        (out / "tracker.json").write_text(json.dumps({"tracker": tracker, "parity": parity}, indent=1), encoding="utf-8")
        context.log(f"Autofit tracking ({tracker} tracker) finished in {(time.time() - started) / 60:.1f} min")
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8")) if (out / "meta.json").is_file() else {}
    used = out / "tracker.json"
    if used.is_file():
        described = json.loads(used.read_text(encoding="utf-8"))
        tracker, parity = described.get("tracker", "python"), described.get("parity")
    metrics = {"available": True, "reused": reused, "tracker": tracker, "native_parity": parity,
               **{key: meta[key] for key in ("frames", "tracking_wall_s", "merger_wall_s", "mean_s_per_frame",
                                             "p95_s_per_frame", "tracker_ids", "detections_fed", "extra_detections",
                                             "extra_assigned") if key in meta}}
    seconds = meta.get("tracking_wall_s")
    message = ("Autofit raw tracks " + ("reused" if reused else "computed")
               + (f" ({seconds / 60:.0f} min of tracking" + (", native tracker)" if tracker == "native" else ")")
                  if seconds else ""))
    return StageResult(metrics=metrics, message=message, output_hash=stable_hash(signature),
                       inputs={**signature, "autofit_repo": str(repo), "worker_sha256": file_sha256(WORKERS / "autofit_tracks.py")},
                       outputs={"labels": "evidence/autofit/labels.npz", "meta": "evidence/autofit/meta.json"})

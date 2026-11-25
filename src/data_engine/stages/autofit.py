"""Autofit stage: independent detection-level 3D tracking as evidence for the solver.

Autofit (the user's geometry tracker with a learned human prior) associates detections
frame by frame in 3D instead of trusting single-camera raw tracklets. On the golden set its raw
tracks were purer and more complete than tracklet-level geometry alone, and the errors of
single-camera trackers (sliding onto a neighbour) are exactly what it does not make. The
solver therefore uses Autofit's raw track ids to cut 2D raw tracklets where Autofit changes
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

**Replay** (``RECIPE["autofit_replay"]``, ``autofit_hints.py``, ``experiments/autofit/REPLAY.md``). The
tracker is not run once and reused for good: what reviewers said is an input. Each run tracks the
recording forward and backward (``evidence/autofit/reverse/labels.npz``), with the answers as hints -
rejected detections left out, and groups of detections that are different people kept out of one track.
The solver takes the two passes together (``autofit_hints.combine``). Autofit's global track merger is
not run: its ids are not used.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from .. import autofit_hints, autofit_refresh, detector
from ..config import RECIPE
from ..engine import Context, StageResult
from ..solve.scene import load_scene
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
# Settings of Autofit's tracker the recipe may replace (RECIPE["autofit_tracker"]): the ones both trackers read from
# configs/trackers/botsort_3d.yaml. Anything else (appearance, the clustering distance of new tracks) is a change
# inside the Autofit repository.
TRACKER_SETTINGS = ("track_high_thresh", "track_low_thresh", "new_track_thresh", "track_buffer", "match_thresh")


def tracker_settings() -> dict:
    """The recipe's tracker settings, checked, with RF-DETR's score thresholds in place of Autofit's YOLO-scale ones
    (detector.py). Empty: Autofit's own configuration."""
    settings = {**(RECIPE.get("autofit_tracker") or {}), **detector.score_settings("autofit_tracker")}
    unknown = sorted(set(settings) - set(TRACKER_SETTINGS))
    if unknown:
        raise ValueError(f"RECIPE['autofit_tracker'] has settings the trackers do not take from outside: {unknown}")
    return {name: float(value) for name, value in settings.items()}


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
    replay = RECIPE["autofit_replay"]
    signature = input_signature(context)
    # What reviewers said, as hints for the tracker (autofit_hints.py). They are an input: new answers mean a
    # new replay.
    hints_path, hints_summary = out / "hints.npz", None
    if replay.get("hints"):
        scene = load_scene(workspace, joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)
        answers = [c for c in context.db.constraints() if c.get("source") == "human"]
        arrays, summary = autofit_hints.build(scene, answers, replay)
        if not autofit_hints.empty(arrays):
            np.savez_compressed(hints_path, **arrays)
            signature["hints"], hints_summary = autofit_hints.digest(arrays), summary
            context.log(f"replaying with reviewer hints: {summary['detections_dropped']} detections left out, "
                        f"{summary['groups']} groups over {summary['detections_in_groups']} detections, "
                        f"{summary['different_pairs']} pairs of groups that are different people")
    if hints_summary is None:
        hints_path.unlink(missing_ok=True)
    # Tracker settings of the recipe (none: Autofit's own). They are an input: other settings, other tracks.
    settings = tracker_settings()
    settings_path = out / "tracker_config.json"
    if settings:
        signature["tracker"] = settings
        settings_path.write_text(json.dumps(settings, indent=1, sort_keys=True), encoding="utf-8")
    else:
        settings_path.unlink(missing_ok=True)
    passes = [("forward", out, [])]
    if replay.get("backward"):
        signature["backward"] = True
        passes.append(("backward", out / "reverse", ["--reverse"]))
    recorded = out / "inputs.json"
    reused = False
    used = {}
    if all((target / "labels.npz").is_file() for _, target, _ in passes) and recorded.is_file() \
            and json.loads(recorded.read_text(encoding="utf-8")) == signature:
        context.log("existing Autofit tracks match the current inputs; reusing them")
        reused = True
    else:
        inputs = ["--workspace", str(workspace.root), "--calibration",
                  str(workspace.path("calibration", "calibration.json")), "--variant", "kept"]
        if "extra_detections" in signature:
            inputs += ["--extra", str(out / "extra.npz")]
            context.log("giving Autofit the recovered poses as additional detections")
        if hints_summary is not None:
            inputs += ["--hints", str(hints_path)]
        if settings:
            inputs += ["--tracker-config", str(settings_path)]  # both workers take the same file
        # Autofit's global track merger is not run: its ids are not used (experiments/autofit/REPLAY.md).
        python_worker = [str(interpreter), str(WORKERS / "autofit_tracks.py"), *inputs, "--no-merger"]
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
        for name, target, direction in passes:
            tracker, parity, tick = "python", None, time.time()
            if native is not None:
                # The Python tracker is the reference: the native one must reproduce it on this recording, with
                # these hints and in this direction, before it tracks all of it.
                tool, weights = native
                native_command = [str(interpreter), str(tool), *inputs, *direction, "--weights", str(weights)]
                window = ["--t-end", str(PARITY_FRAMES)]
                check = out / "_parity" / name
                codes = (execute([*python_worker, *direction, *window, "--out", str(check / "python")]),
                         execute([*native_command, *window, "--out", str(check / "native")]))
                same, said = (False, f"exit codes {codes}") if any(codes) else same_assignments(
                    check / "python" / "labels.npz", check / "native" / "labels.npz")
                parity = {"frames": PARITY_FRAMES, "same": same, "detail": said, "seconds": round(time.time() - tick, 1)}
                if same:
                    context.log(f"{name} pass: the native tracker reproduces the Python tracker on {PARITY_FRAMES} sync "
                                f"frames ({said}); tracking the recording with it")
                    tracker = "native"
                    code = execute([*native_command, "--out", str(target)])
                else:
                    context.log(f"{name} pass: the native tracker does NOT reproduce the Python tracker on "
                                f"{PARITY_FRAMES} sync frames ({said}); using the Python tracker. If the ray-net "
                                "checkpoint changed, export its weights again (Autofit: "
                                "native/tools/export_raynet_weights.py)", level="warning")
            if tracker == "python":
                code = execute([*python_worker, *direction, "--out", str(target), "--progress",
                                str(workspace.path("logs", "autofit_progress.json"))])
            if code != 0 or not (target / "labels.npz").is_file():
                return StageResult(status="failed",
                                   message=f"Autofit worker ({name} pass) exited with code {code}: {log_tail(context)}")
            used[name] = {"tracker": tracker, "parity": parity, "seconds": round(time.time() - tick, 1)}
        recorded.write_text(json.dumps(signature, indent=1), encoding="utf-8")
        (out / "tracker.json").write_text(json.dumps({"passes": used, "hints": hints_summary}, indent=1), encoding="utf-8")
        context.log("Autofit tracking finished in " + f"{(time.time() - started) / 60:.1f} min ("
                    + ", ".join(f"{name}: {item['tracker']} tracker" for name, item in used.items()) + ")")
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8")) if (out / "meta.json").is_file() else {}
    described = out / "tracker.json"
    if described.is_file():
        used = json.loads(described.read_text(encoding="utf-8")).get("passes") or used
    trackers = sorted({item.get("tracker", "python") for item in used.values()}) or ["python"]
    metrics = {"available": True, "reused": reused, "passes": used, "hints": hints_summary,
               **{key: meta[key] for key in ("frames", "tracking_wall_s", "merger_wall_s", "mean_s_per_frame",
                                             "p95_s_per_frame", "tracker_ids", "detections_fed", "extra_detections",
                                             "extra_assigned") if key in meta}}
    seconds = sum(item.get("seconds", 0) for item in used.values()) or meta.get("tracking_wall_s")
    message = ("Autofit raw tracks " + ("reused" if reused else "computed") + ": "
               + " and ".join(name for name, _, _ in passes) + " pass"
               + (", with reviewer hints" if hints_summary is not None else "")
               + (f" ({seconds / 60:.1f} min, {'/'.join(trackers)} tracker)" if seconds else ""))
    return StageResult(metrics=metrics, message=message, output_hash=stable_hash(signature),
                       inputs={**signature, "autofit_repo": str(repo), "worker_sha256": file_sha256(WORKERS / "autofit_tracks.py")},
                       outputs={"labels": "evidence/autofit/labels.npz", "meta": "evidence/autofit/meta.json",
                                **({"labels_backward": "evidence/autofit/reverse/labels.npz"} if len(passes) > 1 else {})})

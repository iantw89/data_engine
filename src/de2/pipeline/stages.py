"""The stages of a new recording (docs/REDESIGN.md section 2). Each has ``fingerprint_<name>(p)`` (what its result
depends on, besides the upstream stages' output digests that ``core`` adds) and ``run_<name>(p) -> Result``.

What is reused from the old engine (``src/data_engine``, frozen; imported, never forked): the ingest worker and
``verify_boundaries``; the detect stage's one-pass worker (``gpu.py``, queue only); the calibration stage's
``resolve_base`` / ``reusable_mount_check`` / ``describe`` and its mount-check worker; the align worker's evidence
helpers (in ``workers/align_worker.py``); the tracklets stage itself (``stages.tracklets.run`` on an ``OldView``);
Autofit's workers with the old stage's command lines and settings (``tracker_settings``, ``native_worker``), started
through ``workers/autofit_shim.py``. Never the old solve.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from .. import config
from . import alignment, calibration, gpu
from .core import (OLD_WORKERS, SRC, WORKERS, Pipeline, Result, child_env, digest, file_sha256, now, read_json,
                   run_process, tree_digest, write_json)
from .oldview import OldContext

STORE_GLOB = "*/[0-9]*.npz"


def _site():
    from data_engine.config import load_site
    return load_site()


# --------------------------------------------------------------------------- a. ingest
def fingerprint_ingest(p: Pipeline) -> dict:
    return {"dataset": p.dataset, "videos": "data_management.dataset_api.time_range",
            "limit_frames": p.options().get("limit_frames"), "worker": file_sha256(OLD_WORKERS / "ingest_dm.py"),
            "verify": file_sha256(SRC / "data_engine" / "stages" / "ingest.py")}


def run_ingest(p: Pipeline) -> Result:
    """Catalog + verified chunk layout + frame index: the old ingest worker (data_management's interpreter), then the
    old ``verify_boundaries`` (pixel check of unverified file joins), then the pilot slice of ``--limit-frames``."""
    from data_engine.dataset import Dataset, Part
    from data_engine.stages import ingest as old

    from .. import dm_adapter
    ctx = OldContext(p, "ingest")
    p.inputs.mkdir(parents=True, exist_ok=True)
    # data_management finds the recording's videos itself (dataset_api.time_range): de2 names only the dataset
    cmd = [dm_adapter.interpreter(), OLD_WORKERS / "ingest_dm.py", "--dataset", p.source_dataset,
           "--out", p.dataset_json]
    code, last = run_process(cmd, p.log_path("ingest"), config.PIPELINE_TIMEOUT_S["ingest"],
                             env=child_env(PYTHONPATH=str(SRC)))
    if code != 0 or not p.dataset_json.is_file():
        return Result("failed", f"ingest worker exited with code {code}: {last}")
    old.verify_boundaries(ctx)
    limit = p.options().get("limit_frames")
    if limit:  # the old ingest stage's pilot slice (stages/ingest.py run): the first N native frames of every camera
        full = Dataset.load(p.dataset_json)
        for camera in full.cameras.values():
            remaining, parts = int(limit), []
            for part in camera.parts:
                if remaining <= 0:
                    break
                parts.append(Part(part.path, part.trim, min(part.count, remaining), part.verified,
                                  min(part.overlap, min(part.count, remaining))))
                remaining -= parts[-1].count
            camera.parts = parts
            camera.notes.append(f"pilot slice: first {limit} frames only")
        full.dataset_id = p.dataset
        full.save(p.dataset_json)
    dataset = Dataset.load(p.dataset_json)
    issues = {c: cam.issues for c, cam in sorted(dataset.cameras.items()) if cam.issues}
    per_camera = {c: {"frames": cam.frame_count, "parts": len(cam.parts), "fps": round(cam.fps, 4),
                      "calibration_id": cam.calibration_id, "notes": list(cam.notes)}
                  for c, cam in sorted(dataset.cameras.items())}
    if issues:
        return Result("failed", "pipeline.stream_layout: unresolved stream layout (an operator decides how the files "
                                f"form one frame sequence, or leaves the camera out): {issues}",
                      metrics={"per_camera": per_camera})
    p.update_source(dataset_json={"path": str(p.dataset_json), "sha256": file_sha256(p.dataset_json)},
                    frame_index={"path": str(p.frame_index)},
                    videos={c: [part.path for part in cam.parts] for c, cam in sorted(dataset.cameras.items())})
    frames = sum(v["frames"] for v in per_camera.values())
    return Result(outputs={"dataset_json": file_sha256(p.dataset_json)},
                  metrics={"cameras": len(per_camera), "frames": frames, "per_camera": per_camera},
                  message=f"{len(per_camera)} cameras, {frames} frames")


# --------------------------------------------------------------------------- b. detect
def store_of(p: Pipeline) -> Path:
    old = p.options().get("detections_from")
    return Path(old) / "detections" / "raw" if old else p.root / "detections" / "raw"


def fingerprint_detect(p: Pipeline) -> dict:
    return {"detections_from": p.options().get("detections_from"), "store": tree_digest(store_of(p), STORE_GLOB),
            "job": (gpu.done(p, "detect") or {}).get("finished")}


def run_detect(p: Pipeline) -> Result:
    """With ``--detections-from OLD``: verify that OLD's store covers this recording frame for frame (same files, same
    layout) and adopt it, read in place. Without: the queue job's lines, then wait for its marker."""
    old = p.options().get("detections_from")
    store = store_of(p)
    if not old and gpu.done(p, "detect") is None:
        lines = gpu.job(p, "detect", config.DETECT_GPU_MEM_GB, gpu.detect_minutes(p),
                        f"de2 detect {p.dataset}", str(p.root))
        return Result("waiting_gpu", "pipeline.waiting_gpu: the detect job runs through the GPU queue (lines in "
                                     "pipeline/gpu/detect.json)", evidence={"queue": lines})
    problems = _store_matches(p, Path(old) if old else None, store)
    if problems:
        return Result("failed", "pipeline.detections_mismatch: " + "; ".join(problems[:10]))
    pin = read_json((Path(old) if old else p.inputs) / "detections" / "pose_model.json")
    tree = tree_digest(store, STORE_GLOB)
    info = {"path": str(store), "adopted_from": old, "sha256_of_sizes_mtimes": tree, "pose_model": pin,
            "checked": now()}
    write_json(p.inputs / "detect.json", info)
    p.update_source(detection_store={"path": str(store), "shards": int(tree.split(":")[0]),
                                     "sha256_of_sizes_mtimes": tree}, detections_from=old, pose_model=pin)
    return Result(outputs={"store": tree, "pose_model": digest(pin)},
                  metrics={"adopted_from": old, "shards": int(tree.split(":")[0])},
                  message=("adopted the detection store of " + old) if old else "detections from the queue job")


def _store_matches(p: Pipeline, old: Path | None, store: Path) -> list:
    """Why the store cannot serve this recording (empty: it can): the camera files and layout must be the old
    workspace's exactly, and every frame of every camera must have been processed."""
    from data_engine.dataset import Dataset
    from data_engine.store import load_camera
    mine = Dataset.load(p.dataset_json)
    problems = []
    if old is not None:
        theirs = Dataset.load(old / "dataset.json")
        if sorted(theirs.cameras) != sorted(mine.cameras):
            return [f"cameras {sorted(mine.cameras)} here, {sorted(theirs.cameras)} there"]
        for c, cam in sorted(mine.cameras.items()):
            a = [(pt.path, pt.trim, pt.count, pt.overlap) for pt in cam.parts]
            b = [(pt.path, pt.trim, pt.count, pt.overlap) for pt in theirs.cameras[c].parts]
            if a != b or (cam.width, cam.height) != (theirs.cameras[c].width, theirs.cameras[c].height):
                problems.append(f"{c}: file layout differs ({a} here, {b} there)")
    if problems:
        return problems
    for c, cam in sorted(mine.cameras.items()):
        det = load_camera(store, c, cam.frame_count)
        covered = int(det.covered.sum())
        if covered != cam.frame_count:
            problems.append(f"{c}: {covered} of {cam.frame_count} frames detected")
    return problems


# --------------------------------------------------------------------------- c. calibration
def fingerprint_calibration(p: Pipeline) -> dict:
    d = calibration.decision(p) or {}
    base = d.get("base") or {}
    return {"samples": config.CALIBRATION_SAMPLES, "worker": file_sha256(OLD_WORKERS / "calibration_dm.py"),
            "base": [p.options().get("calibration_version") or base.get("version"), base.get("sha256")],
            "mount_check": d.get("mount_check_sha256"),
            "choices": {c: v.get("choice") for c, v in sorted((d.get("cameras") or {}).items())
                        if v.get("state") == "confirmed"}}


def run_calibration(p: Pipeline) -> Result:
    checked = calibration.check(p)
    value = calibration.propose(p, checked)
    counts = {}
    for v in value["cameras"].values():
        counts[v["status"]] = counts.get(v["status"], 0) + 1
    if value["state"] != "confirmed":
        waiting = {c: v.get("evidence") for c, v in value["cameras"].items() if v["state"] != "confirmed"}
        return Result("needs_admin", f"pipeline.calibration_needs_admin: {len(waiting)} camera(s) need the admin's "
                                     f"decision ({', '.join(waiting)}): Admin -> Calibration",
                      evidence={"cameras": waiting, "counts": counts})
    path, desc = calibration.write_calibration(p, value)
    p.use_source(calibration=desc,
                    calibration_decision={"path": str(calibration.folder(p) / "decision.json"),
                                          "mount_check_sha256": value["mount_check_sha256"],
                                          "base": value["base"].get("source"),
                                          "base_version": value["base"].get("version"),
                                          "choices": {c: v["choice"] for c, v in value["cameras"].items()},
                                          "decided_by": sorted({v.get("by") for v in value["cameras"].values()})})
    return Result(outputs={"calibration": calibration.geometry_digest(path)},
                  metrics={"counts": counts, "choices": {c: v["choice"] for c, v in value["cameras"].items()},
                           "per_camera": {c: {k: v.get(k) for k in ("status", "median_shift_px", "rotation_deg",
                                                                    "residual_px", "choice", "by")}
                                          for c, v in value["cameras"].items()}},
                  message=", ".join(f"{n} {s}" for s, n in sorted(counts.items())))


# --------------------------------------------------------------------------- d. align
def fingerprint_align(p: Pipeline) -> dict:
    g = alignment.confirmed(p)
    return {"worker": file_sha256(WORKERS / "align_worker.py"),
            "gate": "library stretches", "auto": config.ALIGN_AUTO_CONFIRM,
            "confirmed": None if g is None else [g["gen"], g["sync_table_sha256"]]}


def run_align(p: Pipeline) -> Result:
    """An alignment generation from the current inputs (data_management's solve_recording, gated on its own
    evidence); only a confirmed one is activated and lets the pipeline go on."""
    alignment.set_aside(p)  # generations of an earlier aligner: moved aside wholesale, start at 1
    g = alignment.current(p)
    if g is None:
        p.progress("align", "running", "data_management.alignment.solve_recording")
        g = alignment.propose(p)
    flagged = [k for k, v in g["gate"].items() if not v["passes"]]
    if g["state"] != "confirmed":
        waiting = [k for k, v in g["stretches"].items() if v["state"] != "confirmed"]
        return Result("needs_admin", f"pipeline.alignment_needs_admin: generation {g['gen']} is {g['state']}: "
                                     f"{len(waiting)} stretch(es) wait for the admin, {len(flagged)} flagged: "
                                     "Admin -> Alignment",
                      evidence={"generation": g["gen"], "state": g["state"], "flagged": flagged,
                                "summary": g["summary"], "waiting": len(waiting)})
    entry = alignment.activate(p, g)
    return Result(outputs={"generation": g["gen"], "sync_table": entry["sha256"]},
                  metrics={"generation": g["gen"], "made_by": g["made_by"], "stretches": len(g["stretches"]),
                           "flagged": len(flagged), "windows": g["windows"], "summary": g["summary"]},
                  message=f"generation {g['gen']} confirmed and in use")

# --------------------------------------------------------------------------- e. tracklets
def fingerprint_tracklets(p: Pipeline) -> dict:
    from data_engine.config import RECIPE
    return {"policy": file_sha256(_site().repo("cvat_labeling") / "prelabel_policy.json"),
            "recipe": digest({k: RECIPE.get(k) for k in ("postfilter", "tracklets", "detector_scores")}),
            "code": file_sha256(SRC / "data_engine" / "stages" / "tracklets.py")}


def run_tracklets(p: Pipeline) -> Result:
    """The old tracklets stage itself (post-filter + BoT-SORT per camera, cvat_labeling's adopted policy) on the
    pipeline's inputs and the shared store; writes ``inputs/tracklets``."""
    from data_engine.stages import tracklets as old
    ctx = OldContext(p, "tracklets", store_of(p))
    result = old.run(ctx)
    if result.status != "done":
        return Result("failed", result.message)
    folder = p.inputs / "tracklets"
    outputs = {f.stem: file_sha256(f) for f in sorted(folder.glob("*.npz"))}
    p.update_source(tracklets={"path": str(folder), "index_sha256": outputs.get("index")})
    return Result(outputs=outputs, message=result.message,
                  metrics={k: v for k, v in result.metrics.items() if k != "per_camera"})


# --------------------------------------------------------------------------- f. autofit
def _autofit_setup():
    from data_engine.config import RECIPE
    from data_engine.stages import autofit as old
    site = _site()
    return site, old.tracker_settings(), old.native_worker(site), bool(RECIPE["autofit_replay"].get("backward"))


def autofit_store(p: Pipeline) -> tuple[Path, int]:
    """The detection store Autofit tracks and its generation: the recording's current store (``source.json``
    ``detection_store`` after a replace, ``de2.redetect``), else the store the pipeline detected or adopted
    (generation 0)."""
    cur = p.source().get("detection_store") or {}
    if cur.get("path") and int(cur.get("generation") or 0) > 0:
        return Path(cur["path"]), int(cur["generation"])
    return store_of(p), 0


def identity_settings() -> dict:
    return {"gate": float(config.AUTOFIT_IDENTITY_GATE), "reanchor_after": int(config.AUTOFIT_IDENTITY_REANCHOR_AFTER)}


def lookahead_settings() -> dict:
    return {"frames": int(config.AUTOFIT_LOOKAHEAD_FRAMES), "delta": float(config.AUTOFIT_LOOKAHEAD_DELTA)}


def fingerprint_autofit(p: Pipeline) -> dict:
    """The State's identities are NOT part of it (every answer would make Autofit and the grouping stale): the passes
    are refreshed with them deliberately (``new DATASET --from autofit --until autofit``, then ``pipeline --change``)."""
    site, settings, native, backward = _autofit_setup()
    cal = calibration.in_use(p) or {}
    return {"settings": settings, "native": native is not None, "backward": backward,
            "identities": identity_settings(), "lookahead": lookahead_settings(), "generation": autofit_store(p)[1],
            "calibration": [cal.get("version"), cal.get("sha256")], "shim": file_sha256(WORKERS / "autofit_shim.py"),
            "native_worker": file_sha256(native[0]) if native else None}


def autofit_calibration_args(p: Pipeline) -> list:
    """The calibration as Autofit's callers give it: the dataset and the data_management version id (Autofit resolves
    them through data_management, ``dm_calibration``); a de2 candidate (a decision that changed a camera, not
    registered before publication) as its file."""
    return calibration.worker_args(p)


def autofit_env() -> dict:
    """Autofit's interpreter environment: its own imports (no PYTHONPATH of ours); data_management's interpreter named
    for ``dm_calibration`` (``DATA_MANAGEMENT_PYTHON``) - how to reach data_management, never where its data is."""
    from .. import dm_adapter
    env = child_env(DATA_MANAGEMENT_PYTHON=str(dm_adapter.interpreter()))
    env.pop("PYTHONPATH", None)  # Autofit's flat imports come from its own repository
    return env


def store_row_starts(store: Path, camera: str, frame_count: int) -> np.ndarray:
    """(frame_count + 1,) first store row of each frame of one camera (``data_engine.store.load_camera``'s ``start``),
    from the shards' frame counts only."""
    counts = np.zeros(frame_count, np.int64)
    for path in sorted((Path(store) / camera).glob("[0-9]*.npz")):
        if ".tmp" in path.name:
            continue
        with np.load(path) as shard:
            frames = shard["frames"]
            ok = frames < frame_count
            counts[frames[ok]] = shard["counts"][ok]
    return np.concatenate(([0], np.cumsum(counts)))


def autofit_state_inputs(p: Pipeline, store: Path, generation: int, directory: Path) -> dict | None:
    """What Autofit takes from the State (None without one), per row of ``store`` (generation ``generation``):
    ``rows.npz`` (``det_<camera>``: the detection id of each row, -1 none; how ``grouping._autofit_by_det`` reads the
    passes), ``tracklets/<camera>.npz`` (``kept``: the State's kept mask, given to the worker in place of the tracklets
    stage's, which belongs to the store the recording was imported from) and, while the State holds human statements,
    ``hints.npz`` (identity mode: ``identity_<camera>``, the identity of every usable detection - flags & OUT == 0, in
    a tracklet - else -1; ``identity_gate``, ``identity_reanchor_after``)."""
    if not p.ws.db.is_file():
        return None
    from data_engine.dataset import Dataset

    from ..state import OUT, State
    st = State.open(p.ws)
    with st.lock:
        det = st.det
        cam, frame, idx, gen, kept = (np.asarray(det[k]).copy() for k in ("cam", "frame", "idx", "gen", "kept"))
        tl = np.asarray(st.tracklet_of).copy()
        flags = np.asarray(st.flags).copy()
        ident = dict(st._ident)
    with_identities = bool(len(st.statements()))
    person = np.full(len(cam), -1, np.int64)
    if with_identities:
        uniq = np.unique(tl[tl >= 0])
        of_tl = np.array([-1 if ident.get(int(t)) is None else int(ident[int(t)]) for t in uniq], np.int64)
        lookup = np.full(int(uniq.max()) + 1 if len(uniq) else 0, -1, np.int64)
        lookup[uniq] = of_tl
        usable = (tl >= 0) & ((flags & OUT) == 0)
        person[usable] = lookup[tl[usable]]
    dataset = Dataset.load(p.dataset_json)
    rows, kept_of, hints, labelled = {}, {}, {}, 0
    for c, name in enumerate(st.cameras):
        starts = store_row_starts(store, name, dataset.cameras[name].frame_count)
        mine = np.flatnonzero((cam == c) & (gen == generation))
        f, k = frame[mine], idx[mine]
        counts = np.diff(starts)
        bad = (f >= len(counts)) | (k >= counts[np.minimum(f, len(counts) - 1)])
        if bad.any():
            raise ValueError(f"autofit: {int(bad.sum())} detections of generation {generation} on {name} are not rows "
                             f"of {store}")
        row = starts[f] + k
        n = int(starts[-1])
        if len(np.unique(row)) != len(row):
            raise ValueError(f"autofit: two detections of generation {generation} share a row of {store} ({name})")
        d = np.full(n, -1, np.int64)
        d[row] = mine
        rows[f"det_{name}"] = d
        kk = np.zeros(n, bool)
        kk[row] = kept[mine]
        kept_of[name] = kk
        if with_identities:
            given = np.full(n, -1, np.int64)
            given[row] = person[mine]
            hints[f"identity_{name}"] = given
            labelled += int((given >= 0).sum())
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "tracklets").mkdir(exist_ok=True)
    for name, kk in kept_of.items():
        np.savez(directory / "tracklets" / f"{name}.npz", kept=kk)
    np.savez(directory / "rows.npz", **rows)
    out = {"rows": {"path": str(directory / "rows.npz"), "sha256": file_sha256(directory / "rows.npz")},
           "tracklets": str(directory / "tracklets"), "hints": None}
    if with_identities:
        settings = identity_settings()
        np.savez(directory / "hints.npz", **hints, identity_gate=np.float64(settings["gate"]),
                 identity_reanchor_after=np.int64(settings["reanchor_after"]))
        out["hints"] = {"path": str(directory / "hints.npz"), "sha256": file_sha256(directory / "hints.npz"),
                        "identities": int(len(np.unique(person[person >= 0]))), "detections": labelled, **settings}
    return out


def run_autofit(p: Pipeline) -> Result:
    """Autofit forward + backward with Autofit's native tracker (the Python tracker is retired) on the confirmed
    alignment generation, the decided calibration and the recording's current detection store, through the shim (the
    store is read in place). With a State, the worker takes the State's kept mask and the passes name their
    detections (``autofit_state_inputs``); with human statements also the State's identities, and the new passes
    wait under ``source.json`` ``pending`` for ``pipeline --change`` (the State's machine links were made from the
    passes in use). CPU, Autofit's interpreter, from its repository."""
    site, settings, native, backward = _autofit_setup()
    repo, interpreter = site.repo("autofit"), site.interpreter("autofit")
    if not Path(interpreter).is_file():
        return Result("failed", "pipeline.autofit_unavailable: Autofit's interpreter is not here")
    if native is None:
        return Result("failed", "pipeline.autofit_unavailable: Autofit's native tracker is not built here (or its "
                                "ray-net weights are missing); the Python tracker is retired")
    store, generation = autofit_store(p)
    statements = human_statements(p)
    base = p.inputs / "autofit"
    out = base / f"run-{time.strftime('%Y%m%d-%H%M%S')}" if statements else base  # in use stays in use meanwhile
    out.mkdir(parents=True, exist_ok=True)
    settings_path = out / "tracker_config.json"
    if settings:
        write_json(settings_path, settings)
    state_inputs = autofit_state_inputs(p, store, generation, out)
    inputs = ["--workspace", str(p.inputs), *autofit_calibration_args(p), "--variant", "kept"] + (
        ["--tracker-config", str(settings_path)] if settings else [])
    if state_inputs and state_inputs["hints"]:
        inputs += ["--hints", state_inputs["hints"]["path"]]
    lookahead = lookahead_settings()
    if lookahead["frames"] > 0:
        inputs += ["--lookahead", str(lookahead["frames"]), "--lookahead-delta", str(lookahead["delta"])]
    shim = [str(interpreter), str(WORKERS / "autofit_shim.py"), "--store", str(store)] + (
        ["--tracklets", state_inputs["tracklets"]] if state_inputs else []) + ["--"]
    env = autofit_env()
    tool, weights = native
    passes = [("forward", out / "forward", [])] + ([("backward", out / "reverse", ["--reverse"])] if backward else [])
    used = {}
    for name, target, direction in passes:
        tick = time.time()
        (target / "labels.npz").unlink(missing_ok=True)
        cmd = [*shim, str(tool), *inputs, *direction, "--weights", str(weights), "--out", str(target)]
        p.progress("autofit", "running", f"{name} pass" + (" with identities" if state_inputs and state_inputs["hints"]
                                                           else ""))
        code, last = run_process(cmd, p.log_path("autofit"), config.PIPELINE_TIMEOUT_S["autofit"], cwd=repo, env=env)
        if code != 0 or not (target / "labels.npz").is_file():
            return Result("failed", f"Autofit worker ({name} pass) exited with code {code}: {last}")
        used[name] = {"seconds": round(time.time() - tick, 1)}
    entries = {name: {"path": str(target / "labels.npz"), "sha256": file_sha256(target / "labels.npz")}
               for name, target, _ in passes}
    entry = {"forward": entries["forward"], "backward": entries.get("backward"), "store": str(store),
             "generation": generation, "rows": (state_inputs or {}).get("rows"),
             "hints": (state_inputs or {}).get("hints"), "lookahead": lookahead}
    p.use_source(autofit=entry)
    message = " and ".join(f"{k} {v['seconds']} s" for k, v in used.items())
    if statements:
        message += (f"; with {entry['hints']['identities']} identities; the new passes wait as pending: "
                    f"`python -m de2 pipeline {p.dataset} --change`")
    return Result(outputs={k: v["sha256"] for k, v in entries.items()},
                  metrics={"passes": used, "generation": generation, "hints": entry["hints"]}, message=message)


# --------------------------------------------------------------------------- g. group
def fingerprint_group(p: Pipeline) -> dict:
    from .. import grouping
    code = {f.name: file_sha256(f) for f in sorted((SRC / "de2" / "grouping").glob("*.py"))}
    return {"settings": digest(grouping.settings()), "code": digest(code)}


def human_statements(p: Pipeline) -> int:
    return p.human_statements()


def remove_state(p: Pipeline, discard: bool = False) -> None:
    """A regroup from scratch: the state and what is derived from it move aside (only when no human statement
    exists). A server that has the recording open is asked to let go first (``core.REBUILD``; it closes the State,
    geometry and detection store of the recording and writes ``core.RELEASED``); this waits for the files with a
    limit (``config.PIPELINE_RELEASE_TIMEOUT_S``) instead of failing on a sharing violation."""
    from ..state import State
    p.ready_path.unlink(missing_ok=True)
    asked = now()
    write_json(p.rebuild_path, {"since": asked, "pid": os.getpid(), "stage": "group"})
    if p.ws.db.is_file():
        st = State.open(p.ws)
        if st.statements() and not discard:
            raise RuntimeError("pipeline.regroup_refused: the workspace holds human statements")
        st.close()
    # kept, not deleted: the replaced state goes to pipeline/replaced/<time>/ (cache/appearance and cache/reid stay:
    # they are keyed by detection ids, which a regroup from the same detection store keeps)
    kept = p.dir / "replaced" / time.strftime("%Y%m%d_%H%M%S")
    moves = [(p.root / n, kept / n) for n in ("state.sqlite3", "state.sqlite3-wal", "state.sqlite3-shm", "arrays",
                                              "grouping", "import")]
    moves.append((p.ws.cache / "positions", kept / "cache_positions"))
    deadline = time.time() + float(config.PIPELINE_RELEASE_TIMEOUT_S)
    for src, dst in moves:
        while src.exists():
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, dst)
            except PermissionError:
                if time.time() > deadline:
                    released = read_json(p.released_path) or {}
                    who = (f"a de2 server (pid {released.get('pid')}) released it at {released.get('at')} but the file "
                           "is still open" if released.get("at", "") >= asked else
                           "a process keeps it open and no de2 server released the recording: a server started "
                           "before this release mechanism existed must be restarted once, or another program holds it")
                    raise RuntimeError(f"pipeline.files_held: {src.name} stayed open for "
                                       f"{int(config.PIPELINE_RELEASE_TIMEOUT_S)} s: {who}") from None
                time.sleep(0.5)


def run_group(p: Pipeline) -> Result:
    """``de2.grouping`` from the pipeline's own tracklets and Autofit passes; creates the State. A workspace with
    human statements is never regrouped (the generation-change path, ``change.py``, keeps them)."""
    from .. import grouping
    from ..grouping.inputs import from_pipeline
    n = human_statements(p)
    discard = read_json(p.discard_path)
    if n and not discard:
        return Result("failed", f"pipeline.regroup_refused: the workspace holds {n} human statement(s); its inputs "
                                f"changed: `python -m de2 pipeline {p.dataset} --change` recomputes positions and "
                                "machine links with the statements fixed, or `python -m de2 new "
                                f"{p.dataset} --from group --discard-statements --by NAME --note TEXT` rebuilds "
                                "from scratch without them")
    if n:
        p.log("group", f"discarding {n} human statement(s) on the instruction of {discard['by']} "
                       f"({discard['at']}): {discard['note']}; the old state is kept in pipeline/replaced/")
    remove_state(p, discard=bool(n))
    p.discard_path.unlink(missing_ok=True)  # one rebuild only
    inputs = from_pipeline(p)
    report = grouping.group(inputs, p.ws, log=lambda m: p.log("group", m))
    verdict = alignment_agreement(p, report.get("alignment") or {})
    p.update_source(grouping={"report": str(p.root / "grouping" / "grouping.json")})
    metrics = {"result": report["result"], "partition": report["partition"],
               "committed": {k: v["committed"] for k, v in report["rules"].items()},
               "alignment_check": verdict, "timings_total_s": report["timings"]["total_s"]}
    if verdict["disagree"]:
        return Result("failed", "pipeline.alignment_disagrees: the grouping's alignment self-check finds blocks the "
                                "confirmed generation does not explain: " + json.dumps(verdict["disagree"][:6]),
                      metrics=metrics)
    return Result(outputs={"state": digest(report["result"]), "created": now()}, metrics=metrics,
                  message=f"{report['result']['identities']} identities ({report['result']['identities_2plus_tracklets']}"
                          f" with 2+ tracklets), {report['result']['tracklets']} tracklets")


def alignment_agreement(p: Pipeline, check: dict) -> dict:
    """The grouping's per-camera self-check against the confirmed (window-wise) generation, block by block: a block
    the self-check flags (shifting the camera by s instants agrees clearly better than 0) disagrees with the
    generation when, over that block, the generation holds the camera at ONE offset in solved (or manual: set by the
    admin) windows - unless
    |s| = 1 and the camera alternates between two neighbouring offsets there (a half-frame camera). "There" is the
    library's STRETCH the block's windows belong to (``alignment.stretches``: a camera alternating between two
    neighbouring integers is ONE stretch), not only the windows inside the block: a recording's last block can hold a
    single window (golden's first 6100 frames: 10 s after 600 s, one window at 4 of a camera between 3 and 4), which
    alone looks constant. A block with a step, carried or unresolved windows is reported but not held against the
    generation (the admin saw it)."""
    g = alignment.confirmed(p)
    if g is None:  # nothing confirmed: nothing to compare against
        return {"per_camera": {}, "disagree": [], "generation": None}
    a = alignment.alignment_dict(p, g["gen"])
    with np.load(alignment.gen_dir(p, g["gen"]) / "sync_table.npz") as z:
        aligned = z["aligned_time"].astype(float)
    half_frame = {}  # (camera, window index) -> its stretch alternates between two neighbouring offsets
    for st in alignment.stretches(alignment.gen_dir(p, g["gen"])):
        o = [x for x in st["offsets"] if x is not None]
        if len(o) == 2 and abs(o[0] - o[1]) == 1:
            for i in range(int(st["first_window"]), int(st["last_window"]) + 1):
                half_frame[(st["camera"], i)] = True
    per_camera, disagree = {}, []
    for c, blocks in check.items():
        flagged = [b for b in blocks if b.get("flag")]
        rows = []
        for b in flagged:
            t0 = float(aligned[min(int(b["t0"]), len(aligned) - 1)])
            t1 = t0 + config.GROUP_ALIGN_BLOCK_S
            ws = [w for w in a["windows"] if w["span"][0] < t1 and w["span"][1] > t0]
            cws = [w["cameras"].get(c) or {} for w in ws]
            offsets = {x.get("offset") for x in cws}
            statuses = {x.get("status") for x in cws}
            constant = len(offsets) == 1 and None not in offsets and statuses <= {"solved", "manual"}
            alternating = len(offsets) == 2 and None not in offsets and max(offsets) - min(offsets) == 1
            in_half_frame = bool(ws) and all(half_frame.get((c, w["index"])) for w in ws)
            if in_half_frame or alternating:  # a half-frame camera: either neighbour is right, nothing further is
                explained = abs(b["best_shift"]) <= 1
            else:
                explained = not constant
            rows.append({"t0_s": round(t0, 1), "shift": b["best_shift"], "offsets": sorted(o for o in offsets if
                                                                                          o is not None),
                         "statuses": sorted(s for s in statuses if s), "explained": explained})
            if not explained:
                disagree.append({"camera": c, "t0_s": round(t0, 1), "shift": b["best_shift"]})
        per_camera[c] = {"blocks": len(blocks), "flagged": len(flagged), "flags": rows}
    return {"per_camera": per_camera, "disagree": disagree, "generation": (g or {}).get("gen")}

# --------------------------------------------------------------------------- h. reid (optional, GPU)
def fingerprint_reid(p: Pipeline) -> dict:
    return {"jobs": {n: (gpu.done(p, n) or {}).get("finished") for n in ("reid-finetune", "embed")}}


def run_reid(p: Pipeline) -> Result:
    """CPU prepare (the sample; its crops unless the model is already there), then the fine-tune and the dense
    embedding (both models) as queue jobs in that order; done when both markers are there. The recording is usable
    without it: warm picks the vectors up when they appear (warm depends on this stage's output once it is done).

    The data root's media store (``de2.media``) is asked first, on the CPU: a model trained from exactly this
    sample, crops and recipe, and vectors of exactly this plan and model weights, are referenced instead of made
    again. The job's marker is then written here with ``reused_from`` (``gpu.reuse_marker``) and no queue line: a
    second recording on the same media whose first grouping gives the same sample needs no GPU job. Markers that
    exist are never touched (an existing recording is not made stale)."""
    from .. import embed, media, reid_train
    from ..state import State
    names = ("reid-finetune", "embed")
    done = {n: gpu.done(p, n) for n in names}
    log = lambda m: p.log("reid", m)  # noqa: E731
    if done["embed"]:  # a finished pass the detections changed under (re-detection) is void: embed again
        share = embed.current_share(p.ws)
        if share is not None and share < config.EMBED_MIN_CURRENT_SHARE:
            log(f"reid: only {share:.1%} of the views have a current vector; the pass is embedded again")
            embed.set_aside(p.ws, log=log)
            gpu.marker(p, "embed").unlink(missing_ok=True)
            done["embed"] = None
    if not all(done.values()):
        try:
            if not done["reid-finetune"]:
                p.progress("reid", "running", "preparing the sample and crops (CPU)")
                r = reid_train.run(p.ws, State.open(p.ws), prepare_only=True, log=log)
                if r.get("from_store"):  # the model is in the store: another recording's, or this one's own
                    done["reid-finetune"] = gpu.reuse_marker(p, "reid-finetune", r.get("reused_from") or {
                        "model": r["media"]["model"], "made_by": p.dataset,
                        "note": "trained for this recording; its job ended before it wrote its marker"}, r)
            if done["reid-finetune"] and not done["embed"]:
                p.progress("reid", "running", "looking for this recording's vectors in the media store (CPU)")
                refs = embed.reuse(p.ws, log=log)
                if all(refs.values()):
                    done["embed"] = gpu.reuse_marker(p, "embed", {m: v for m, v in refs.items()},
                                                     {"models": list(refs), "media": refs})
        except FileNotFoundError as exc:  # e.g. the base weights are not readable here: the queue jobs decide
            log(f"reid: the media store could not be asked here ({exc}); the queue jobs will look again")
    if all(done.values()):
        refs = media.references(p.ws)
        if refs and (p.source().get("media") or {}) != refs:
            p.update_source(media=refs)  # what this recording uses from the store (backups carry source.json)
        return Result(outputs={n: v["finished"] for n, v in done.items()}, message="re-id model and vectors ready",
                      metrics={"reused": [n for n, v in done.items() if v.get("reused_from")]})
    lines = {}
    if not done["reid-finetune"]:
        lines["reid-finetune"] = gpu.job(p, "reid-finetune", config.REID_FINETUNE_GPU_MEM_GB,
                                         config.REID_FINETUNE_MINUTES, f"de2 reid-finetune {p.dataset}",
                                         str(p.ws.cache / "reid"))
    lines["embed"] = gpu.job(p, "embed", config.EMBED_GPU_MEM_GB, 60, f"de2 embed {p.dataset} (after reid-finetune)",
                             str(p.ws.cache / "appearance"))
    return Result("waiting_gpu", "pipeline.waiting_gpu: " + ", then ".join(lines) + " run through the GPU queue",
                  evidence={"queue": lines, "done": {n: bool(v) for n, v in done.items()}})


# --------------------------------------------------------------------------- i. decide
def fingerprint_decide(p: Pipeline) -> dict:
    """The re-id stage's output (its vectors; None while they do not exist or with --no-reid) and the decision's code
    and settings: new or retrained vectors make the decision run again."""
    from .. import grouping
    reid = None if p.options().get("no_reid") else (p.manifest("reid") or {}).get("output_digest")
    return {"reid": reid, "code": file_sha256(SRC / "de2" / "grouping" / "decide.py"),
            "settings": digest({k: v for k, v in vars(config).items() if k.startswith("DECIDE_")}),
            "grouping": digest(grouping.settings())}


def release(p: Pipeline, stage: str) -> None:
    """Ask a de2 server that has the recording open to let go before this process writes its State (``core.REBUILD``;
    the server closes the recording within PIPELINE_RELEASE_CHECK_S, writes ``core.RELEASED`` and answers
    ``recording.preparing`` until warm marks it READY again). Waits a few of the server's checks; with no server running
    nobody answers and the stage goes on."""
    if p.rebuild_path.is_file():
        return  # already released for an earlier stage of this run
    asked = now()
    write_json(p.rebuild_path, {"since": asked, "pid": os.getpid(), "stage": stage})
    deadline = time.time() + 3 * float(config.PIPELINE_RELEASE_CHECK_S)
    while time.time() < deadline:
        if (read_json(p.released_path) or {}).get("at", "") >= asked:
            return
        time.sleep(0.25)


def run_decide(p: Pipeline) -> Result:
    """``grouping.decide_again``: the join decision's appearance part on the state as it is (weak bridges of people
    whose appearance splits withdrawn and raised as comparisons; ambiguous continuations that look alike raised). Cheap
    (no regroup); idempotent; with no vectors it says the decision was geometry alone."""
    from .. import grouping
    from ..state import State
    release(p, "decide")
    st = State.open(p.ws)
    report = grouping.decide_again(st, author="decide", log=lambda m: p.log("decide", m))
    brief = {k: v for k, v in report.items() if k != "splits"}
    st.verify()
    if not report.get("vectors"):
        return Result(outputs={"decided": "geometry", "version": st.version()}, metrics=brief,
                      message="no appearance vectors yet: the decision is geometry alone")
    return Result(outputs={"decided": "appearance", "version": st.version()}, metrics=brief,
                  message=f"{report['bridges_withdrawn']} bridge(s) not kept, "
                          f"{sum(report['prompts'].values())} comparison(s) raised")


# --------------------------------------------------------------------------- j. warm
def fingerprint_warm(p: Pipeline) -> dict:
    return {"code": file_sha256(SRC / "de2" / "questions.py")}


def run_warm(p: Pipeline) -> Result:
    """The valid area's mark brought up to date (the one place a new or regrouped recording gets it, before anyone sees
    it), geometry positions, the proposers' index, the first prompts; then the recording is READY for labelers."""
    from .. import questions, valid_area
    from ..state import State
    st = State.open(p.ws)
    marked = valid_area.refresh(st, valid_area.AUTOMATIC, before_write=lambda: release(p, "warm"),
                                progress=lambda m: p.log("warm", m), why="pipeline")
    p.log("warm", f"valid area: {marked['action']}" + (f" ({marked['error']})" if marked.get("error") else ""))
    t0 = time.perf_counter()
    eng = questions.Engine.of(st)
    eng.warm()
    warm_s = round(time.perf_counter() - t0, 1)
    t1 = time.perf_counter()
    prompts = questions.prompt_options(st, None)[:20]
    prompts_s = round(time.perf_counter() - t1, 1)
    first = [{"kind": q["kind"], "sentence": q["sentence"], "leverage": q.get("leverage"),
              "targets": {k: (len(v) if isinstance(v, list) else v) for k, v in (q.get("targets") or {}).items()},
              "details": {k: v for k, v in (q.get("details") or {}).items() if k in ("settles", "seconds", "score")}}
             for q in prompts]
    write_json(p.dir / "first_prompts.json", first)
    t2 = time.perf_counter()
    st.verify()
    verify_s = round(time.perf_counter() - t2, 1)
    write_json(p.ready_path, {"ready": now(), "state_version": st.version()})
    p.rebuild_path.unlink(missing_ok=True)  # a server reopens the recording from here on
    p.released_path.unlink(missing_ok=True)
    return Result(outputs={"ready": True}, message=f"ready: {len(first)} first prompts",
                  metrics={"warm_s": warm_s, "prompts_s": prompts_s, "verify_s": verify_s, "timings": eng.timings,
                           "first_prompts": len(first),
                           "valid_area": {k: marked.get(k) for k in ("action", "enforced", "reason", "area", "plan",
                                                                     "detections", "error", "unmarked")}})

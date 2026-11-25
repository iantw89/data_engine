"""Coverage recovery: read poses at the places where tracked people must be, and triangulate them.

After the solve, every track has gaps: instants at which its person was measured shortly before and
after (or just before/after an end of the track) but not there. ``solve/coverage.py`` plans one crop
per camera that should see the person, ``workers/recover_trt.py`` reads a pose from each crop with
the production ViTPose path, and positions are accepted only as gated triangulations of those poses.
A known pose only says where to look; nothing is interpolated.

The stage works in passes: each accepted recovery is a measured pose and becomes the hint for its
neighbours in the next pass, so gaps close from both edges inwards and tracks are followed beyond
where they first appear and last disappear, until a pass finds nothing more.

Outputs, next to the solution they belong to (``rounds/rNNN``):
    tracks3d_recovered.npz   recovered person-frames in the layout of tracks3d.npz, plus ``tier``,
                             ``pass`` and the 2D poses each was triangulated from (published as 2D
                             detections by the publish stage)
    recover_rejected.npz     every instant that was looked at and is still missing, with the reason
    recover.json             counts per pass and per reason
Poses read from crops are cached in ``recovered/poses_cache.npz`` (keyed by camera, frame and box),
so a later pass or round only reads what changed.

Two things can follow a recovery, both as a lap of the round (``StageResult.rerun``):
* enough recovered poses that are detections Autofit has not seen: Autofit, the solve and the recovery
  run again (``autofit_refresh.py``);
* otherwise, recovered positions that let the identity rule link tracks it could not link before: the
  solve decides the linked tracks again on its kept association, and this stage then starts from its previous
  result (``load_seed``) and looks only around the tracks that were joined.
"""

from __future__ import annotations

import glob
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .. import autofit_refresh, pose_model
from ..config import RECIPE
from ..engine import Context, StageResult
from ..solve import coverage
from ..solve.identity import links_between_linked_tracks
from ..solve.scene import load_scene
from ..workspace import file_sha256, stable_hash
from .ingest import WORKERS, WorkerSession, log_tail

REASONS = ("no pose read in two cameras", "crops follow another person", "no consistent pose in two cameras",
           "rejected by the acceptance gate")
FEATURES = ("cameras", "body_joints", "median_residual_px", "bad_bones", "hint_distance_in", "weakest_view_peak",
            "other_identity_in")


def latest_solution(root: Path) -> Path | None:
    found = sorted(glob.glob(str(root / "rounds" / "*" / "tracks3d.npz")))
    return Path(found[-1]).parent if found else None


def job_keys(plan: coverage.Plan) -> np.ndarray:
    """(J, 6) identity of a crop request: camera, frame, box rounded to whole pixels."""
    if not len(plan.job_case):
        return np.zeros((0, 6), np.int64)
    return np.concatenate([plan.job_camera[:, None].astype(np.int64), plan.job_frame[:, None],
                           np.rint(plan.job_box).astype(np.int64)], axis=1)


class WorkerFailed(RuntimeError):
    pass


def key_bytes(keys: np.ndarray) -> list[bytes]:
    """One hashable per row of (n, 6) int64 keys (the row's bytes): what the cache is looked up by."""
    raw = np.ascontiguousarray(keys, np.int64).tobytes()
    width = 8 * keys.shape[1] if keys.ndim == 2 else 48
    return [raw[start:start + width] for start in range(0, len(raw), width)]


class CropReader:
    """Reads the crops of a plan: from the cache where this exact crop was read before, else with the worker.

    The worker (``workers/recover_trt.py --serve``) is started at the first crop that is not cached and stays up
    for all the passes of the stage: its model and TensorRT engine are loaded once. ``close()`` ends it."""

    def __init__(self, context: Context, camera_names: list[str], vitpose: Path, model_sha: str, margin: dict):
        self.context, self.names, self.vitpose, self.model_sha, self.margin = context, camera_names, vitpose, model_sha, margin
        self.path = context.workspace.path("recovered", "poses_cache.npz")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.count = 0  # rows of the cache in use; the arrays grow by doubling
        self.keys = np.zeros((0, 6), np.int64)
        self.keypoints = np.zeros((0, 17, 3), np.float32)
        self.box = np.zeros((0, 4), np.float32)
        if self.path.is_file():
            with np.load(self.path, allow_pickle=False) as data:
                if str(data["model_sha256"]) == model_sha:
                    self.keys, self.keypoints, self.box = data["keys"], data["keypoints"], data["box"]
                    self.count = len(self.keys)
        self.slot = {key: index for index, key in enumerate(key_bytes(self.keys))}
        self.read_now = self.worker_seconds = 0
        self.passes = self.recovered = 0
        self.dirty = False
        self.session: WorkerSession | None = None
        self.decode: str | None = None  # how the worker decoded, once it ran

    def worker(self) -> WorkerSession:
        if self.session is None:
            workspace = self.context.workspace
            command = [workspace.site.interpreter("data_management"), WORKERS / "recover_trt.py", "--serve",
                       "--dataset-json", workspace.dataset_json, "--vitpose", self.vitpose,
                       "--margins", ",".join(str(self.margin[side]) for side in ("left", "right", "top", "bottom")),
                       "--decoders", str(int(workspace.site.values.get("throughput", {}).get("decoders", 12))),
                       "--frames", str(int(workspace.site.values.get("throughput", {}).get("recover_frames", 32))),
                       "--decode", str(workspace.site.values.get("throughput", {}).get("decode", "cpu")),
                       "--gpu-decoders", str(int(workspace.site.values.get("throughput", {}).get("gpu_decoders", 4)))]
            try:
                self.session = WorkerSession(self.context, command)
            except RuntimeError as exc:
                raise WorkerFailed(str(exc)) from exc
            self.decode = "gpu" if self.session.ready.endswith("decoding gpu") else "cpu"
        return self.session

    def close(self) -> None:
        if self.session is not None:
            self.session.close()
            self.session = None

    def append(self, keys: np.ndarray, keypoints: np.ndarray, boxes: np.ndarray) -> None:
        need = self.count + len(keys)
        if need > len(self.keys):
            size = max(need, 2 * len(self.keys), 1024)
            for name, width in (("keys", (6,)), ("keypoints", (17, 3)), ("box", (4,))):
                old = getattr(self, name)
                new = np.zeros((size, *width), old.dtype)
                new[:self.count] = old[:self.count]
                setattr(self, name, new)
        self.keys[self.count:need], self.keypoints[self.count:need], self.box[self.count:need] = keys, keypoints, boxes
        for offset, key in enumerate(key_bytes(keys)):
            self.slot[key] = self.count + offset
        self.count = need

    def progress(self, message: str) -> None:
        """What the stage is doing now, for the dashboard (the number of passes is not known in advance)."""
        path = self.context.workspace.path("logs", "recover_progress.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"message": f"{message}; {self.recovered} positions recovered so far",
                                    "updated": time.time()}), encoding="utf-8")

    def note(self, message: str) -> None:
        """Log callback of the recovery: counts passes and recovered positions for the progress line."""
        self.context.log(message)
        if message.startswith("pass "):
            self.passes += 1
            self.recovered += int(message.rsplit(",", 1)[1].split()[0])
            self.progress(f"pass {self.passes} done")

    def __call__(self, plan: coverage.Plan) -> tuple[np.ndarray, np.ndarray]:
        keys = job_keys(plan)
        slot = np.fromiter((self.slot.get(key, -1) for key in key_bytes(keys)), np.int64, len(keys))
        keypoints = np.full((len(keys), 17, 3), np.nan, np.float32)
        boxes = np.full((len(keys), 4), np.nan, np.float32)
        known = slot >= 0
        keypoints[known], boxes[known] = self.keypoints[slot[known]], self.box[slot[known]]
        pending = np.flatnonzero(~known)
        if len(pending):
            workspace = self.context.workspace
            requests, results = workspace.path("recovered", "requests.npz"), workspace.path("recovered", "results.npz")
            results.unlink(missing_ok=True)
            np.savez(requests, cameras=np.array(self.names), camera=plan.job_camera[pending],
                     frame=plan.job_frame[pending], box=plan.job_box[pending])
            self.context.log(f"reading {len(pending)} crops ({int(known.sum())} already cached)")
            self.progress(f"pass {self.passes + 1}: reading {len(pending)} crops")
            started = time.time()
            succeeded, said = self.worker().request({"requests": str(requests), "out": str(results)})
            self.worker_seconds += time.time() - started
            if not succeeded or not results.is_file():
                self.close()
                raise WorkerFailed(f"recover worker failed: {said or log_tail(self.context)}")
            with np.load(results) as data:
                keypoints[pending], boxes[pending] = data["keypoints"], data["box"]
            read = pending[np.isfinite(keypoints[pending]).all(axis=(1, 2))]
            self.append(keys[read], keypoints[read], boxes[read])
            self.read_now += int(len(pending))
            self.dirty = True
            requests.unlink(missing_ok=True)
            results.unlink(missing_ok=True)
        return keypoints, boxes

    def save(self) -> None:
        if self.dirty:
            np.savez_compressed(self.path, model_sha256=np.array(self.model_sha), keys=self.keys[:self.count],
                                keypoints=self.keypoints[:self.count], box=self.box[:self.count])
            self.dirty = False


def recipe_signature(model_sha: str) -> str:
    """What a recovery result depends on besides the positions it started from."""
    return stable_hash({"coverage": RECIPE["coverage"], "geometry": RECIPE["geometry"], "model": model_sha})


def load_rejected(path: Path, linked_track_of_component: np.ndarray) -> dict:
    """The still-missing instants of an earlier recovery as ``recover_iteratively`` keeps them, with today's linked tracks."""
    if not path.is_file():
        return {}
    with np.load(path) as data:
        if "component" not in data.files:
            return {}
        stored = {name: data[name] for name in data.files}
    reasons, out = [str(reason) for reason in stored["reasons"]], {}
    component = stored["component"].astype(np.int64)
    known = (component >= 0) & (component < len(linked_track_of_component))
    linked_track = np.where(known, linked_track_of_component[np.clip(component, 0, len(linked_track_of_component) - 1)], -1)
    for index in np.flatnonzero(linked_track >= 0):
        record = {"reason": reasons[int(stored["reason"][index])], "hint_kind": int(stored["hint_kind"][index]),
                  "hint_frames": int(stored["hint_frames"][index])}
        if np.isfinite(stored["root"][index]).all():
            record["features"] = {name: float(value) for name, value in zip(FEATURES, stored["features"][index])}
            record["root"], record["xyz"] = stored["root"][index], stored["xyz"][index]
            record["failed"] = [part for part in str(stored["failed"][index]).split("; ") if part]
        if str(stored["tier_tried"][index]):
            record["tier_tried"] = str(stored["tier_tried"][index])
        out[(int(linked_track[index]), int(stored["t"][index]))] = record
    return out


def load_seed(workspace_root: Path, tracks: dict, measured_sha: str, recipe_sha: str, cameras: int) -> dict | None:
    """The previous recovery, if it can be continued: it started from exactly these measured person-frames,
    under the same recipe, and today's linked tracks only join linked tracks of then (never split one).

    Returns its arrays with today's linked tracks, its still-missing instants, and ``changed``: the linked tracks
    that are several linked tracks of then - the only people for whom anything is different now.
    """
    found = sorted(glob.glob(str(workspace_root / "rounds" / "*" / "tracks3d_recovered.npz")))
    if not found:
        return None
    path = Path(found[-1])
    with np.load(path) as data:
        if "source_measured_sha256" not in data.files or str(data["source_measured_sha256"]) != measured_sha \
                or str(data["recipe_sha256"]) != recipe_sha:
            return None
        old = {name: data[name] for name in data.files}
    size = int(max(tracks["component"].max(initial=-1), old["source_component_identity"][:, 0].max(initial=-1))) + 1
    now = np.full(size, -1, np.int64)
    now[tracks["component"]] = tracks["identity"]
    joined: dict[int, set[int]] = {}
    became: dict[int, int] = {}
    for component, then in old["source_component_identity"]:
        today = int(now[component])
        if today < 0 or became.setdefault(int(then), today) != today:
            return None  # a component lost its linked track, or a linked track of then is split now
        joined.setdefault(today, set()).add(int(then))
    changed = {today for today, parts in joined.items() if len(parts) > 1}
    component = old["component"].astype(np.int64)
    linked_track = np.where(component >= 0, now[np.clip(component, 0, size - 1)], -1)
    used = ((old["used"][:, None, :] >> np.arange(cameras, dtype=np.uint8)[None, :, None]) & 1).astype(bool)
    arrays = {"identity": linked_track, "t": old["t"].astype(np.int64), "xyz": old["xyz"].astype(np.float64), "used": used,
              "residual": np.where(used, old["residual"][:, None, :].astype(np.float64), np.nan),
              "root": old["root"].astype(np.float64), "tier": old["tier"], "pass": old["pass"],
              "hint_kind": old["hint_kind"], "hint_frames": old["hint_frames"],
              "pose_frame": old["pose_frame"].astype(np.int64), "pose_keypoints": old["pose_keypoints"].astype(np.float64),
              "pose_box": old["pose_box"].astype(np.float64)}
    # One position per person and instant: a measured one wins, then the first recovered one.
    measured = (tracks["identity"] >= 0) & np.isfinite(tracks["root"]).all(axis=1)
    taken = set(zip(tracks["identity"][measured].tolist(), tracks["t"][measured].tolist()))
    keep = np.zeros(len(linked_track), bool)
    for index, key in enumerate(zip(linked_track.tolist(), arrays["t"].tolist())):
        if key[0] >= 0 and key not in taken:
            taken.add(key)
            keep[index] = True
    arrays = {name: values[keep] for name, values in arrays.items()}
    return {"arrays": arrays, "rejected": load_rejected(path.parent / "recover_rejected.npz", now), "changed": changed,
            "dropped": int((~keep).sum()), "path": path}


def save_recovered(directory: Path, scene, arrays: dict, tracks_sha: str, tracks: dict, signatures: dict) -> int:
    count, cameras = len(arrays["t"]), len(scene.cameras)
    bits = np.zeros((count, 17), np.uint8)
    for camera_index in range(cameras):
        bits |= (arrays["used"][:, camera_index].astype(np.uint8) << camera_index)
    with np.errstate(all="ignore"):
        worst = np.nanmax(np.where(arrays["used"], arrays["residual"], np.nan), axis=1) if count else np.zeros((0, 17))
    pairs = np.unique(np.stack([tracks["component"], tracks["identity"]], axis=1)[tracks["identity"] >= 0], axis=0)
    np.savez_compressed(
        directory / "tracks3d_recovered.npz",
        # the component of the person's nearest person-frame: ties a position to the association, so that it
        # survives linked tracks being renumbered or joined
        component=coverage.nearest_component(tracks["identity"], tracks["t"], tracks["component"],
                                             arrays["identity"], arrays["t"]).astype(np.int32),
        source_measured_sha256=np.array(signatures["measured"]), recipe_sha256=np.array(signatures["recipe"]),
        positions_sha256=np.array(signatures["positions"]), source_component_identity=pairs.astype(np.int32),
        identity=arrays["identity"].astype(np.int32),
        t=arrays["t"].astype(np.int32), rows=np.full((count, cameras), -1, np.int32),
        xyz=arrays["xyz"].astype(np.float32), used=bits, residual=np.asarray(worst, np.float32),
        root=arrays["root"].astype(np.float32), tier=arrays["tier"], hint_kind=arrays["hint_kind"],
        hint_frames=arrays["hint_frames"], **{"pass": arrays["pass"]},
        # the 2D poses each position was triangulated from, per camera (frame -1 = camera not used)
        pose_frame=arrays["pose_frame"].astype(np.int32), pose_keypoints=arrays["pose_keypoints"].astype(np.float32),
        pose_box=arrays["pose_box"].astype(np.float32), cameras=np.array([camera.camera for camera in scene.cameras]),
        source_tracks_sha256=np.array(tracks_sha))
    return count


def save_rejected(directory: Path, rejected: dict, tracks: dict) -> dict:
    """Write the still-missing instants that were looked at; returns counts per reason and per failed condition."""
    keys = sorted(rejected)
    records = [rejected[key] for key in keys]
    features = np.full((len(keys), len(FEATURES)), np.nan)
    root = np.full((len(keys), 3), np.nan, np.float32)
    xyz = np.full((len(keys), 17, 3), np.nan, np.float32)
    failed = Counter()
    for index, record in enumerate(records):
        if "features" in record:
            features[index] = [record["features"][name] for name in FEATURES]
            root[index], xyz[index] = record["root"], record["xyz"]
            failed.update(record["failed"])
    np.savez_compressed(
        directory / "recover_rejected.npz",
        identity=np.array([key[0] for key in keys], np.int32), t=np.array([key[1] for key in keys], np.int32),
        component=coverage.nearest_component(
            tracks["identity"], tracks["t"], tracks["component"], np.array([key[0] for key in keys], np.int64),
            np.array([key[1] for key in keys], np.int64)).astype(np.int32),
        reason=np.array([REASONS.index(record["reason"]) for record in records], np.int8), reasons=np.array(REASONS),
        features=features, feature_names=np.array(FEATURES),
        failed=np.array(["; ".join(record.get("failed", [])) for record in records]),
        tier_tried=np.array([record.get("tier_tried", "") for record in records]),
        hint_kind=np.array([record["hint_kind"] for record in records], np.int8),
        hint_frames=np.array([record["hint_frames"] for record in records], np.int32), root=root, xyz=xyz)
    return {"by_reason": dict(Counter(record["reason"] for record in records)), "gate_conditions_failed": dict(failed)}


HISTORY_KEY = "autofit_refresh_history"


def consider_autofit_refresh(context: Context, scene, arrays: dict, linked_tracks: int) -> dict:
    """Should Autofit run again with the recovered poses as detections (``autofit_refresh.decide``)?

    When yes, the detections Autofit will get are written to ``evidence/autofit/extra.npz`` and the lap is
    recorded in the workspace's history; the caller asks the engine to rerun Autofit.
    """
    workspace = context.workspace
    evidence = workspace.path("evidence", "autofit")
    if not (evidence / "labels.npz").is_file() or not (evidence / "meta.json").is_file():
        return {"refresh": False, "reason": "no Autofit tracks in this workspace"}
    signature = {"sync_table": file_sha256(workspace.path("alignment", "sync_table.npz")),
                 "calibration": file_sha256(workspace.path("calibration", "calibration.json"))}
    known = autofit_refresh.load(evidence / "extra.npz", signature)
    cameras = [{"name": camera.camera, "frame_of_row": camera.detections.frame_of_row,
                "boxes": camera.detections.boxes, "kept": camera.kept} for camera in scene.cameras]
    found = autofit_refresh.new_detections(arrays, cameras)
    union, added = autofit_refresh.merge(known, found)
    meta = json.loads((evidence / "meta.json").read_text(encoding="utf-8"))
    history = list(context.db.get_meta(HISTORY_KEY, []))
    if history and history[-1].get("identities_after") is None:
        # this recovery follows the solve of the last lap: it shows what the lap achieved
        used = json.loads((evidence / "inputs.json").read_text(encoding="utf-8")) if (evidence / "inputs.json").is_file() else {}
        if (evidence / "extra.npz").is_file() and used.get("extra_detections") == file_sha256(evidence / "extra.npz"):
            history[-1]["identities_after"] = int(linked_tracks)
            history[-1]["autofit_seconds"] = meta.get("tracking_wall_s")
    laps = sum(1 for lap in history if lap["round"] == context.round)
    decision = autofit_refresh.decide(new=added, fed=int(meta.get("detections_fed", 0)), linked_tracks=linked_tracks,
                                      history=history, laps_this_round=laps, recipe=RECIPE["autofit_refresh"])
    decision["detections_autofit_has"] = int(len(known["frame"]))
    decision["autofit_seconds_last_run"] = meta.get("tracking_wall_s")
    if decision["refresh"]:
        autofit_refresh.save(evidence / "extra.npz", union, signature)
        history.append({"round": context.round, "new": added, "total": int(len(union["frame"])),
                        "identities_before": int(linked_tracks), "identities_after": None})
    context.db.set_meta(HISTORY_KEY, history)
    decision["history"] = history
    return decision


RELINK_KEY = "relink_history"


def consider_relink(context: Context, directory: Path, tracks: dict, arrays: dict, positions_sha: str, total: int) -> dict:
    """Should the solve decide the linked tracks again, now that these positions are known?

    Yes when the solve has not seen exactly these recovered positions and the linking rule, run on today's
    linked tracks, accepts at least one link with them that it does not accept without them.
    """
    rules = RECIPE["relink"]
    if not rules.get("enabled", True):
        return {"relink": False, "reason": "disabled in the recipe"}
    if not len(arrays["t"]):
        return {"relink": False, "reason": "nothing was recovered"}
    try:
        used = json.loads((directory / "solve.json").read_text(encoding="utf-8")).get("recovered") or {}
    except (OSError, ValueError):
        used = {}
    if used.get("positions_sha256") == positions_sha:
        return {"relink": False, "reason": "the identity step has already used exactly these recovered positions"}
    history = list(context.db.get_meta(RELINK_KEY, []))
    laps = sum(1 for lap in history if lap["round"] == context.round)
    links = links_between_linked_tracks(tracks["identity"].astype(np.int64), tracks["t"].astype(np.int64), tracks["rows"],
                                     tracks["root"], arrays, RECIPE, T=total)
    facts = {"links_expected": len(links), "links": links[:50], "laps_this_round": laps}
    if not links:
        return {"relink": False, "reason": "the recovered positions make no further track linkable", **facts}
    if laps >= rules["max_laps_per_round"]:
        return {"relink": False, "reason": f"{laps} identity laps already run in this round (limit "
                                           f"{rules['max_laps_per_round']}); the next round will look again", **facts}
    history.append({"round": context.round, "links_expected": len(links)})
    context.db.set_meta(RELINK_KEY, history[-200:])
    what = "decidable" if rules.get("apply") else "decidable; they will be proposed for review, not applied"
    return {"relink": True, "reason": f"with the recovered positions {len(links)} more track "
                                      f"{'link is' if len(links) == 1 else 'links are'} {what}", **facts}


def run(context: Context) -> StageResult:
    workspace = context.workspace
    site = workspace.site
    recipe, geometry = RECIPE["coverage"], RECIPE["geometry"]
    directory = latest_solution(workspace.root)
    if directory is None:
        return StageResult(status="blocked", message="no solution yet; run the solve stage")
    try:  # the model this workspace's detections were made with, never another one (pose_model.py)
        pose = pose_model.resolve(workspace)
    except pose_model.PoseModelUnavailable as exc:
        return StageResult(status="failed", message=str(exc))
    vitpose, model_sha = pose.path, pose.sha256
    scene = load_scene(workspace, joint_peak=geometry["joint_peak"], rays=False)
    with np.load(directory / "tracks3d.npz") as data:
        tracks = {name: data[name] for name in ("identity", "t", "root", "xyz", "component", "rows")}
    tracks_sha = file_sha256(directory / "tracks3d.npz")
    signatures = {"measured": coverage.measured_signature(tracks["component"], tracks["t"], tracks["root"]),
                  "recipe": recipe_signature(model_sha)}
    seed = load_seed(workspace.root, tracks, signatures["measured"], signatures["recipe"], len(scene.cameras))
    if seed is not None:
        context.log(f"the measured positions are those of the previous recovery: its {len(seed['arrays']['t'])} positions "
                    f"are kept; looking again only around {len(seed['changed'])} people whose tracks were joined since")
    inputs = {"solution": str(directory.relative_to(workspace.root)), "tracks3d_sha256": tracks_sha,
              "vitpose_onnx": str(vitpose), "vitpose_onnx_source": pose.source, "vitpose_onnx_sha256": model_sha}
    reader = CropReader(context, [camera.camera for camera in scene.cameras], vitpose, model_sha, recipe["box_margin"])
    started = time.time()
    processes = int(site.values.get("throughput", {}).get("accept_processes", 1))
    # nothing to look at when a continued recovery has nobody whose tracks were joined: no processes then
    pool = coverage.AcceptPool(scene, processes) if processes > 1 and (seed is None or seed["changed"]) else None
    try:
        result = coverage.recover_iteratively(
            scene, tracks["identity"].astype(np.int64), tracks["t"].astype(np.int64), tracks["root"], tracks["xyz"],
            reader, geometry, recipe, log=reader.note, seed=seed["arrays"] if seed else None,
            seed_rejected=seed["rejected"] if seed else None, only_linked_tracks=seed["changed"] if seed else None, pool=pool)
    except WorkerFailed as exc:
        reader.save()
        return StageResult(status="failed", inputs=inputs, message=str(exc))
    finally:
        reader.close()
        if pool is not None:
            pool.close()
    reader.save()
    arrays = result["arrays"]
    signatures["positions"] = coverage.positions_signature(arrays["t"], arrays["root"])
    count = save_recovered(directory, scene, arrays, tracks_sha, tracks, signatures)
    remaining = save_rejected(directory, result["rejected"], tracks)
    kept = result["seeded"]
    tiers = {name: int((arrays["tier"] == name).sum()) for name in ("A", "B")}
    first_pass = int((arrays["pass"] == 0).sum()) if count else 0
    summary = {"first_plan": result["first_plan"], "passes": result["passes"], "recovered": count,
               "recovered_in_first_pass": first_pass, "recovered_by_later_passes": count - first_pass,
               "recovered_by_tier": tiers, "positions_before": result["positions_before"],
               "positions_after": result["positions_before"] + count,
               "missing_inside_tracks_before": result["inside_missing_before"],
               "missing_inside_tracks_after": result["inside_missing_after"],
               "still_missing_after_looking": remaining, "stopped_by_pass_limit": result["stopped_by_pass_limit"],
               "kept_from_previous_recovery": kept, "recovered_now": count - kept,
               "people_looked_at_again": len(seed["changed"]) if seed else None,
               "crops_read_now": reader.read_now, "decode": reader.decode,
               "worker_seconds": round(reader.worker_seconds, 1), "seconds": round(time.time() - started, 1)}
    solved_linked_track = tracks["identity"][tracks["identity"] >= 0]
    refresh = consider_autofit_refresh(context, scene, arrays, int(len(np.unique(solved_linked_track))))
    summary["autofit_refresh"] = refresh
    context.log(("another Autofit lap: " if refresh["refresh"] else "no Autofit lap: ") + refresh["reason"])
    relink = {"relink": False, "reason": "an Autofit lap comes first"} if refresh["refresh"] else \
        consider_relink(context, directory, tracks, arrays, signatures["positions"], scene.T)
    summary["relink"] = relink
    context.log(("another identity lap: " if relink["relink"] else "no identity lap: ") + relink["reason"])
    (directory / "recover.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    context.log(f"recovered {count} positions in {len(result['passes'])} passes ({tiers['A']} from three or more "
                f"cameras, {tiers['B']} from two); missing inside tracks {result['inside_missing_before']} -> "
                f"{result['inside_missing_after']}")
    if result["stopped_by_pass_limit"]:
        context.log("recovery stopped at the pass limit while still finding positions (coverage.max_passes)", level="warning")
    relative = str(directory.relative_to(workspace.root)).replace("\\", "/")
    how = f"{count} positions recovered from pixels in {len(result['passes'])} passes" if seed is None else \
        (f"{count} positions recovered from pixels: {kept} kept from the previous recovery, {count - kept} new around "
         f"{len(seed['changed'])} people whose tracks were joined")
    return StageResult(
        metrics=summary, inputs=inputs,
        message=f"{how}; missing inside tracks {result['inside_missing_before']} -> {result['inside_missing_after']}",
        outputs={name: f"{relative}/{name}" for name in ("tracks3d_recovered.npz", "recover_rejected.npz", "recover.json")},
        rerun=("autofit",) if refresh["refresh"] else ("solve",) if relink["relink"] else ())

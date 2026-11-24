"""2D detection: dense YOLO + ViTPose over every native frame (``workers/detect_trt.py``, TensorRT).

The worker is resumable (finished shards are skipped), so re-running the stage continues where
a previous run stopped; if every shard already exists the worker is not launched at all.
The pose model is the workspace's (``pose_model.py``): the site's model for a dataset without detections, pinned
with the first run, and the pinned one for every later run - a resumed detect never mixes two models.
Coverage is verified afterwards: every frame of every camera must have been processed.
"""

from __future__ import annotations

import json
import time

from .. import pose_model
from ..engine import Context, StageResult
from ..store import load_camera
from ..workers.detect_trt import pending_shards
from ..workspace import file_sha256
from .ingest import WORKERS, log_tail, run_worker


DECODER_RECORD = ("detections", "decoder.json")  # per detect run: how its frames were decoded (next to pose_model.json)


def decoder_runs(workspace) -> list[dict]:
    """How the frames of this workspace's detect runs were decoded (``[]``: before the record, i.e. on the CPU)."""
    path = workspace.path(*DECODER_RECORD)
    try:
        return list(json.loads(path.read_text(encoding="utf-8")).get("runs", []))
    except (OSError, ValueError):
        return []


def run(context: Context) -> StageResult:
    workspace = context.workspace
    site = workspace.site
    dataset = workspace.dataset
    out = workspace.detections_dir
    yolo = site.model("yolo_onnx")
    vitpose, source = pose_model.choice(workspace)

    broken = {c: cam.issues for c, cam in sorted(dataset.cameras.items()) if cam.issues}
    if broken:
        return StageResult(status="blocked", message="unresolved stream layout (see stream_layout unknowns) for: "
                           + ", ".join(broken), metrics={"cameras_blocked": sorted(broken)})

    pending = {c: pending_shards(cam, out) for c, cam in dataset.cameras.items()}
    pending_frames = sum(e - s for shards in pending.values() for s, e in shards)
    inputs = {"yolo_onnx": str(yolo), "vitpose_onnx": str(vitpose), "vitpose_onnx_source": source,
              "dataset_json_sha256": file_sha256(workspace.dataset_json),
              "interpreter": str(site.interpreter("data_management")), "pending_frames_at_start": pending_frames}
    wall = 0.0
    if pending_frames:
        if not yolo.is_file():
            return StageResult(status="failed", message=f"model file missing: {yolo}", inputs=inputs)
        try:
            pose = pose_model.resolve(workspace)
        except pose_model.PoseModelUnavailable as exc:
            return StageResult(status="failed", message=str(exc), inputs=inputs)
        # the model is all of its bytes (weight files outside the .onnx too), and it is this workspace's from now on
        inputs["yolo_onnx_sha256"], inputs["vitpose_onnx_sha256"], inputs["vitpose_onnx_files"] = file_sha256(yolo), pose.sha256, pose.files
        pose_model.pin(workspace, pose, "detect")
        decode = str(site.values.get("throughput", {}).get("decode", "cpu"))
        command = [site.interpreter("data_management"), WORKERS / "detect_trt.py", "--dataset-json", workspace.dataset_json,
                   "--out", out, "--yolo", yolo, "--vitpose", vitpose,
                   "--progress", workspace.path("logs", "detect_progress.json"),
                   "--record", workspace.path(*DECODER_RECORD)]
        context.log(f"{pending_frames} frames pending; launching detector (resumable)")
        started = time.time()
        code = run_worker(context, [*command, "--decode", decode])
        if code == 3 and decode == "gpu":
            # the GPU decoder reported a damaged picture: what was written before it is the same on either decoder;
            # the rest is read by the CPU reader, whose frames are the reference
            context.log("the GPU decoder reported a damaged picture; reading the remaining frames on the CPU", level="warning")
            code = run_worker(context, [*command, "--decode", "cpu"])
        wall = time.time() - started
        if code != 0:
            return StageResult(status="failed", inputs=inputs, metrics={"wall_seconds": round(wall, 1)},
                               message=f"detect worker exited with code {code}: {log_tail(context)}")
    else:
        context.log("all detection shards already exist; worker not launched")
        if yolo.is_file():
            inputs["yolo_onnx_sha256"] = file_sha256(yolo)
        try:
            pose = pose_model.resolve(workspace)
            inputs["vitpose_onnx_sha256"], inputs["vitpose_onnx_files"] = pose.sha256, pose.files
            pose_model.pin(workspace, pose, "detect")
        except pose_model.PoseModelUnavailable as exc:
            context.log(f"pose model not recorded: {exc}")

    inputs["decode_runs"] = decoder_runs(workspace)
    per_camera, incomplete = {}, {}
    for camera_id, camera in sorted(dataset.cameras.items()):
        detections = load_camera(out, camera_id, camera.frame_count)
        covered = int(detections.covered.sum())
        per_camera[camera_id] = {"frames": camera.frame_count, "covered": covered, "detections": int(len(detections.boxes)),
                                 "detections_per_frame": round(len(detections.boxes) / max(1, covered), 3)}
        if covered != camera.frame_count:
            incomplete[camera_id] = f"{covered}/{camera.frame_count}"
    if incomplete:
        return StageResult(status="failed", inputs=inputs, metrics={"per_camera": per_camera, "wall_seconds": round(wall, 1)},
                           message="detection coverage below 100%: " + ", ".join(f"{c} {v}" for c, v in incomplete.items()))
    total_frames = sum(v["frames"] for v in per_camera.values())
    total_dets = sum(v["detections"] for v in per_camera.values())
    metrics = {"frames": total_frames, "detections": total_dets, "detections_per_frame": round(total_dets / max(1, total_frames), 3),
               "per_camera": per_camera, "wall_seconds": round(wall, 1), "frames_processed": pending_frames,
               "rate_fps": round(pending_frames / wall, 1) if wall > 0 and pending_frames else None}
    message = f"{total_frames} frames, {total_dets} detections ({metrics['detections_per_frame']}/frame)"
    message += f"; processed {pending_frames} frames in {wall / 60:.1f} min" if pending_frames else "; reused existing shards"
    return StageResult(metrics=metrics, message=message, inputs=inputs, outputs={"detections": "detections/raw"})

"""2D detection: RF-DETR 2XL person boxes at native resolution, then ViTPose inside them, over every native frame
(detector.py). With the release's ONNX export (``models.rfdetr.onnx``) both run in one pass through TensorRT
(``workers/detect_rfdetr_trt.py``: one decode per frame); otherwise in two phases (``workers/detect_rfdetr_boxes.py``,
PyTorch fp16, then ``workers/detect_rfdetr_pose.py``, TensorRT).

The workers are resumable (finished shards are skipped), so re-running the stage continues where
a previous run stopped; if every shard already exists the worker is not launched at all.
The pose model is the workspace's (``pose_model.py``): the site's model for a dataset without detections, pinned
with the first run, and the pinned one for every later run - a resumed detect never mixes two models.
Coverage is verified afterwards: every frame of every camera must have been processed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .. import detector, pose_model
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


def run_rfdetr(context: Context, inputs: dict, vitpose, pending_frames: int, out) -> StageResult | None:
    """The RF-DETR detector: phase 1 boxes (interpreter with rfdetr), phase 2 ViTPose inside them (data_management).
    Both phases are resumable; returns a failed StageResult, or None to continue with the coverage check."""
    workspace, site = context.workspace, context.workspace.site
    config = dict(site.values["models"]["rfdetr"])
    boxes = workspace.path("detections", "rfdetr_boxes")
    checkpoint = config["checkpoint"]
    if not Path(checkpoint).is_file():
        return StageResult(status="failed", message=f"model file missing: {checkpoint}", inputs=inputs)
    inputs["rfdetr"] = {**config, "checkpoint_sha256": file_sha256(Path(checkpoint))}
    decode = str(site.values.get("throughput", {}).get("decode_rfdetr", "gpu"))
    onnx = config.get("onnx")
    if onnx and Path(onnx).is_file():
        return run_rfdetr_one_pass(context, inputs, vitpose, pending_frames, out, boxes, Path(onnx), config, decode)
    context.log(f"{pending_frames} frames pending; RF-DETR boxes, then ViTPose (both resumable)")
    started = time.time()
    command = [config["interpreter"], WORKERS / "detect_rfdetr_boxes.py", "--dataset-json", workspace.dataset_json,
               "--out", boxes, "--checkpoint", checkpoint, "--size", config["size"],
               "--resolution", config["resolution"], "--floor", config["floor"],
               "--progress", workspace.path("logs", "detect_progress.json")]
    code = run_worker(context, [*command, "--decode", decode])
    if code == 3 and decode == "gpu":
        # the GPU decoder reported a damaged picture: the shards written before hold the CPU reader's frames; the
        # rest is read on the CPU
        context.log("the GPU decoder reported a damaged picture; reading the remaining frames on the CPU", level="warning")
        code = run_worker(context, [*command, "--decode", "cpu"])
    if code != 0:
        return StageResult(status="failed", inputs=inputs, message=f"RF-DETR box worker exited with code {code}: {log_tail(context)}")
    command = [site.interpreter("data_management"), WORKERS / "detect_rfdetr_pose.py", "--dataset-json",
               workspace.dataset_json, "--boxes", boxes, "--out", out, "--vitpose", vitpose,
               "--progress", workspace.path("logs", "detect_progress.json")]
    code = run_worker(context, [*command, "--decode", decode])
    if code == 3 and decode == "gpu":
        context.log("the GPU decoder reported a damaged picture; ViTPose reads the remaining frames on the CPU", level="warning")
        code = run_worker(context, [*command, "--decode", "cpu"])
    if code != 0:
        return StageResult(status="failed", inputs=inputs, message=f"ViTPose worker exited with code {code}: {log_tail(context)}")
    inputs["wall_seconds_rfdetr"] = round(time.time() - started, 1)
    return None


def run_rfdetr_one_pass(context: Context, inputs: dict, vitpose, pending_frames: int, out, boxes: Path, onnx: Path,
                        config: dict, decode: str) -> StageResult | None:
    """Both models in one pass (``workers/detect_rfdetr_trt.py``): every frame decoded once, RF-DETR's ONNX export
    and ViTPose through TensorRT on the same GPU frame. Shards whose boxes exist are only read with ViTPose."""
    workspace, site = context.workspace, context.workspace.site
    inputs["rfdetr"].update({"runtime": "onnxruntime-tensorrt-fp16", "onnx_sha256": file_sha256(onnx)})
    context.log(f"{pending_frames} frames pending; RF-DETR + ViTPose in one pass (TensorRT, resumable)")
    started = time.time()
    command = [site.interpreter("data_management"), WORKERS / "detect_rfdetr_trt.py", "--dataset-json",
               workspace.dataset_json, "--boxes", boxes, "--out", out, "--onnx", onnx, "--vitpose", vitpose,
               "--floor", config["floor"], "--progress", workspace.path("logs", "detect_progress.json")]
    code = run_worker(context, [*command, "--decode", decode])
    if code == 3 and decode == "gpu":
        context.log("the GPU decoder reported a damaged picture; reading the remaining frames on the CPU", level="warning")
        code = run_worker(context, [*command, "--decode", "cpu"])
    if code != 0:
        return StageResult(status="failed", inputs=inputs, message=f"RF-DETR one-pass worker exited with code {code}: {log_tail(context)}")
    inputs["wall_seconds_rfdetr"] = round(time.time() - started, 1)
    return None


def run(context: Context) -> StageResult:
    workspace = context.workspace
    site = workspace.site
    dataset = workspace.dataset
    out = workspace.detections_dir
    vitpose, source = pose_model.choice(workspace)

    broken = {c: cam.issues for c, cam in sorted(dataset.cameras.items()) if cam.issues}
    if broken:
        return StageResult(status="blocked", message="unresolved stream layout (see stream_layout unknowns) for: "
                           + ", ".join(broken), metrics={"cameras_blocked": sorted(broken)})

    pending = {c: pending_shards(cam, out) for c, cam in dataset.cameras.items()}
    pending_frames = sum(e - s for shards in pending.values() for s, e in shards)
    inputs = {"detector": detector.NAME, "vitpose_onnx": str(vitpose), "vitpose_onnx_source": source,
              "dataset_json_sha256": file_sha256(workspace.dataset_json),
              "interpreter": str(site.interpreter("data_management")), "pending_frames_at_start": pending_frames}
    wall = 0.0
    if pending_frames:
        try:
            pose = pose_model.resolve(workspace)
        except pose_model.PoseModelUnavailable as exc:
            return StageResult(status="failed", message=str(exc), inputs=inputs)
        # the model is all of its bytes (weight files outside the .onnx too), and it is this workspace's from now on
        inputs["vitpose_onnx_sha256"], inputs["vitpose_onnx_files"] = pose.sha256, pose.files
        pose_model.pin(workspace, pose, "detect")
        started = time.time()
        failed = run_rfdetr(context, inputs, vitpose, pending_frames, out)
        wall = time.time() - started
        if failed is not None:
            return failed
    else:
        context.log("all detection shards already exist; worker not launched")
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

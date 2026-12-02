"""2D detection workers, as de2's ``detect`` GPU job runs them (``de2.pipeline.gpu._detect``, only under gpuq).

RF-DETR 2XL person boxes at native resolution, then ViTPose inside them, over every native frame (detector.py). With
the release's ONNX export (``models.rfdetr.onnx``) both run in one pass through TensorRT
(``workers/detect_rfdetr_trt.py``: one decode per frame); otherwise in two phases (``workers/detect_rfdetr_boxes.py``,
PyTorch fp16, then ``workers/detect_rfdetr_pose.py``, TensorRT). The workers are resumable (finished shards are
skipped). The pose model is the workspace's (``pose_model.py``), pinned by the caller.
"""

from __future__ import annotations

import time
from pathlib import Path

from ..engine import Context, StageResult
from ..workspace import file_sha256
from .ingest import WORKERS, log_tail, run_worker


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

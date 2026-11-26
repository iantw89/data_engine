"""The RF-DETR detector in one pass: boxes and ViTPose keypoints from a single decode. Runs in data_management's
interpreter (ONNX Runtime with TensorRT, CuPy, PyTorch).

Every frame is decoded once (NVDEC, ``data_engine.video_gpu``: the CPU reader's own pictures), and the frame stays on
the GPU for both models:

1. RF-DETR 2XL: the ONNX export of the release (``model_b8_1520x2040.onnx``, batch 8, the native frame's centred
   2040x1520 crop) through ONNX Runtime's TensorRT provider, fp16, engine cached next to the model. The input is
   prepared on the GPU as ``RFDETR.predict`` prepares it (crop, BGR -> RGB, /255, ImageNet mean and std); the outputs
   are decoded as ``PostProcess`` decodes them (per-class sigmoid, the 300 best query/class pairs, scores above
   ``--floor``, cxcywh -> xyxy in crop pixels, clamped).
2. ViTPose inside those boxes (``GpuViTPose``), exactly as ``detect_rfdetr_pose.py`` does.

Outputs are those of the two-phase workers, so every later stage reads them unchanged and either path resumes the
other's work: ``--boxes`` shards (frames, counts, boxes (M,5)) and ``--out`` shards (frames, counts, boxes (M,5),
keypoints (M,17,3)). A shard whose boxes already exist (an earlier run) is only read with ViTPose.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_engine.dataset import Dataset  # noqa: E402
from data_engine.workers.detect_rfdetr_boxes import crop_box, write_shard as write_box_shard  # noqa: E402
from data_engine.workers.detect_rfdetr_pose import MIN_SIDE, load_boxes  # noqa: E402
from data_engine.workers.detect_trt import SHARD, decode_camera, pending_shards, write_shard  # noqa: E402

BLOCK = 40  # RF-DETR 2XL: patch 20 x 2 windows; the crop's sides are multiples of it
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class TrtRFDETR:
    """The ONNX export through ONNX Runtime's TensorRT provider, fed and read on the GPU (IO binding to torch)."""

    def __init__(self, onnx: Path, floor: float):
        import onnxruntime as ort
        import torch
        from data_management.live_detection import _preload_gpu_libraries

        _preload_gpu_libraries(ort)
        self.torch, self.floor = torch, float(floor)
        digest = hashlib.sha256(onnx.read_bytes()).hexdigest()[:16]
        cache = onnx.parent / ".cache" / "trt" / f"{digest}-{ort.__version__}-fp16"
        cache.mkdir(parents=True, exist_ok=True)
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(onnx), sess_options=options, providers=[
            ("TensorrtExecutionProvider", {
                "trt_fp16_enable": True, "trt_engine_cache_enable": True, "trt_engine_cache_path": str(cache),
                "trt_timing_cache_enable": True, "trt_timing_cache_path": str(cache),
                "trt_max_workspace_size": 8 << 30}),
            "CUDAExecutionProvider"])
        if "TensorrtExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("TensorRT initialization failed; refusing a slower provider")
        feed = self.session.get_inputs()[0]
        self.input_name = feed.name
        self.batch, _, self.height, self.width = (int(d) for d in feed.shape)
        self.inputs = torch.empty((self.batch, 3, self.height, self.width), dtype=torch.float32, device="cuda")
        outputs = {o.name: o for o in self.session.get_outputs()}
        self.dets = torch.empty([int(d) for d in outputs["dets"].shape], dtype=torch.float32, device="cuda")
        self.labels = torch.empty([int(d) for d in outputs["labels"].shape], dtype=torch.float32, device="cuda")
        self.mean = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device="cuda").view(1, 3, 1, 1)
        self.binding = self.session.io_binding()
        self.binding.bind_input(self.input_name, "cuda", 0, np.float32, tuple(self.inputs.shape), self.inputs.data_ptr())
        self.binding.bind_output("dets", "cuda", 0, np.float32, tuple(self.dets.shape), self.dets.data_ptr())
        self.binding.bind_output("labels", "cuda", 0, np.float32, tuple(self.labels.shape), self.labels.data_ptr())
        self.inputs.zero_()
        self.run(0)  # builds (or loads) the engine before the first real batch

    def run(self, count: int) -> None:
        self.torch.cuda.synchronize()  # the inputs are written on torch's stream; ONNX Runtime runs on its own
        self.session.run_with_iobinding(self.binding)

    def __call__(self, frames: list) -> list[np.ndarray]:
        """``frames``: (H, W, 3) uint8 BGR tensors on the GPU, at most ``batch``. One (n, 5) array per frame:
        xyxy in native pixels + score, best first."""
        torch = self.torch
        geometry = []
        for i, frame in enumerate(frames):
            height, width = frame.shape[:2]
            left, top, right, bottom = crop_box(width, height, BLOCK)
            if (bottom - top, right - left) != (self.height, self.width):
                raise RuntimeError(f"frame {width}x{height}: crop {right - left}x{bottom - top} is not the engine's input")
            crop = frame[top:bottom, left:right][..., [2, 1, 0]].permute(2, 0, 1).float().div_(255.0)
            self.inputs[i].copy_(crop)
            geometry.append((left, top, width, height))
        self.inputs[:len(frames)].sub_(self.mean).div_(self.std)
        self.run(len(frames))
        n = len(frames)
        prob = self.labels[:n].sigmoid().reshape(n, -1)
        classes = self.labels.shape[2]
        order = torch.argsort(prob, dim=1, descending=True, stable=True)[:, :self.dets.shape[1]]
        scores = prob.gather(1, order)
        queries = order // classes
        cx, cy, w, h = self.dets[:n].unbind(-1)
        boxes = torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)
        boxes = torch.gather(boxes, 1, queries.unsqueeze(-1).expand(-1, -1, 4))
        scale = torch.tensor([self.width, self.height, self.width, self.height], device="cuda", dtype=boxes.dtype)
        boxes = (boxes * scale).clamp_min(0.0).clamp(max=scale)
        rows = torch.cat([boxes, scores.unsqueeze(-1)], dim=-1).cpu().numpy()
        result = []
        for row, (left, top, width, height) in zip(rows, geometry):
            row = row[row[:, 4] > self.floor].copy()
            row[:, :4] += np.array([left, top, left, top], np.float32)
            row[:, [0, 2]] = row[:, [0, 2]].clip(0, width)
            row[:, [1, 3]] = row[:, [1, 3]].clip(0, height)
            result.append(row[np.argsort(-row[:, 4], kind="stable")].astype(np.float32))
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-json", required=True)
    parser.add_argument("--boxes", required=True, help="RF-DETR box shards (read when present, written otherwise)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--vitpose", required=True)
    parser.add_argument("--floor", type=float, default=0.15)
    parser.add_argument("--cameras", nargs="*")
    parser.add_argument("--limit", type=int, help="first N frames per camera only (smoke test)")
    parser.add_argument("--decode", choices=("gpu", "cpu"), default="gpu",
                        help="gpu: NVDEC with the CPU reader's own colour conversion; exit code 3 when the decoder "
                             "reports a damaged picture, so the rest is read on the CPU")
    parser.add_argument("--pose-frames", type=int, default=8, choices=range(1, 9), metavar="1-8",
                        help="frames per ViTPose call (GpuViTPose takes at most 8)")
    parser.add_argument("--pose-batch", type=int, default=64,
                        help="ViTPose crops per TensorRT run; 64 measured 3.5%% faster than 32 in this loop on felix "
                             "12-22 (8 frames a call), although 32 is the engine's optimisation shape")
    parser.add_argument("--progress")
    args = parser.parse_args()

    import torch
    from data_management.live_vitpose import GpuViTPose, decode_peaks

    dataset = Dataset.load(Path(args.dataset_json))
    boxes_dir, out = Path(args.boxes), Path(args.out)
    cameras = [dataset.cameras[c] for c in (args.cameras or sorted(dataset.cameras))]
    for camera in cameras:
        if camera.issues:
            raise SystemExit(f"{camera.camera_id}: unresolved stream layout: {camera.issues}")
    plan = {}
    for camera in cameras:
        shards = pending_shards(camera, out)
        if args.limit:
            shards = [(s, min(e, args.limit)) for s, e in shards if s < args.limit]
        plan[camera.camera_id] = shards
    total = sum(e - s for shards in plan.values() for s, e in shards)
    held = {(cid, s): load_boxes(boxes_dir, cid, s) for cid, shards in plan.items() for s, _ in shards
            if (boxes_dir / cid / f"{s:06d}.npz").is_file()}
    to_detect = sum(e - s for cid, shards in plan.items() for s, e in shards if (cid, s) not in held)
    print(f"pending frames: {total} ({to_detect} without boxes yet)", flush=True)
    if not total:
        return
    started_models = time.time()
    detector = TrtRFDETR(Path(args.onnx), args.floor) if to_detect else None
    refiner = GpuViTPose(Path(args.vitpose), batch_size=args.pose_batch)
    print(f"models ready in {time.time() - started_models:.0f} s: RF-DETR TensorRT fp16 "
          f"(batch {detector.batch if detector else '-'}), ViTPose TensorRT", flush=True)

    stop = threading.Event()
    errors: list[str] = []
    sink: queue.Queue = queue.Queue(maxsize=4 * len(cameras))
    decode_mode, watch = args.decode, None
    if decode_mode == "gpu":
        from data_engine import video_gpu

        why_not = video_gpu.available()
        if why_not:
            print(f"decoding on the CPU: {why_not}", flush=True)
            decode_mode = "cpu"
    if decode_mode == "gpu":
        import cupy

        from data_engine.workers.detect_trt import decode_camera_gpu

        converter = video_gpu.Nv12ToBgr()

        def on_gpu(source):
            cupy.cuda.get_current_stream().synchronize()  # the conversion is done before the frame is handed on
            return source
        threads = [threading.Thread(target=decode_camera_gpu, daemon=True,
                                    args=(c, plan[c.camera_id], sink, stop, errors, converter, on_gpu))
                   for c in cameras if plan[c.camera_id]]
        watch = video_gpu.ErrorWatch().__enter__()
    else:
        threads = [threading.Thread(target=decode_camera, args=(c, plan[c.camera_id], sink, stop, errors, None), daemon=True)
                   for c in cameras if plan[c.camera_id]]
    print(f"decoding: {decode_mode}", flush=True)
    for thread in threads:
        thread.start()

    shard_end = {(cid, s): e for cid, shards in plan.items() for s, e in shards}
    box_rows: dict[tuple[str, int], dict] = {}
    pose_rows: dict[tuple[str, int], dict] = {}
    alive, done, people, started, last_report = len(threads), 0, 0, time.time(), time.time()
    damaged = 0
    seconds = {"rfdetr": 0.0, "vitpose": 0.0}
    detect_batch: list = []  # (camera, frame, source, gpu tensor)
    pose_batch: list = []  # (camera, frame, source, boxes)

    def gpu_frame(source):
        if isinstance(source, np.ndarray):
            return torch.from_numpy(source).pin_memory().to("cuda", non_blocking=True)
        return torch.from_dlpack(source)

    def shard_complete(rows: dict, camera_id: str, start: int) -> bool:
        return len(rows) == shard_end[(camera_id, start)] - start

    def check_damage() -> bool:
        nonlocal damaged
        damaged = watch.count() if watch is not None else 0  # shards are written only while none was reported
        if damaged:
            stop.set()
        return bool(damaged)

    def run_detector() -> None:
        if not detect_batch:
            return
        t = time.time()
        found = detector([b[3] for b in detect_batch])
        seconds["rfdetr"] += time.time() - t
        for (camera_id, frame, source, _), row in zip(detect_batch, found):
            start = frame // SHARD * SHARD
            rows = box_rows.setdefault((camera_id, start), {})
            rows[frame] = row
            if shard_complete(rows, camera_id, start):
                if check_damage():
                    return
                write_box_shard(boxes_dir, camera_id, start, box_rows.pop((camera_id, start)))
            pose_batch.append((camera_id, frame, source, row))
        detect_batch.clear()

    def run_pose() -> None:
        # Detected frames join the batch 8 at a time, after frames read from box shards: the refiner takes at most
        # 8 sources a call, so the batch goes through in slices.
        while pose_batch and not stop.is_set():
            pose_slice(pose_batch[:args.pose_frames])
            del pose_batch[:args.pose_frames]
        if pose_batch:  # stopping: what is left is not written, its shards are redone on the next run
            pose_batch.clear()

    def pose_slice(batch: list) -> None:
        nonlocal done, people, last_report
        t = time.time()
        usable = [r[((r[:, 2] - r[:, 0]) >= MIN_SIDE) & ((r[:, 3] - r[:, 1]) >= MIN_SIDE)] if len(r) else r
                  for *_, r in batch]
        images = [b[2] for b in batch]
        sources = refiner.upload(images) if isinstance(images[0], np.ndarray) else images
        maps = refiner.peaks_from_sources(sources, [u[:, :4] for u in usable])
        combined = np.concatenate([u[:, :4] for u in usable]) if sum(map(len, usable)) else np.empty((0, 4), np.float32)
        joints = decode_peaks(maps, combined) if len(combined) else np.empty((0, 17, 3), np.float32)
        seconds["vitpose"] += time.time() - t
        offset = 0
        for (camera_id, frame, _, _), u in zip(batch, usable):
            points = joints[offset:offset + len(u)].copy()
            offset += len(u)
            camera = dataset.cameras[camera_id]
            points[:, :, 0] = points[:, :, 0].clip(0, camera.width)
            points[:, :, 1] = points[:, :, 1].clip(0, camera.height)
            points[:, :, 2] = points[:, :, 2].clip(0, 1)
            start = frame // SHARD * SHARD
            rows = pose_rows.setdefault((camera_id, start), {})
            rows[frame] = (u.astype(np.float32), points.astype(np.float32))
            people += len(u)
            if shard_complete(rows, camera_id, start):
                if check_damage():
                    return
                write_shard(out, camera_id, start, pose_rows.pop((camera_id, start)))
        done += len(batch)
        now = time.time()
        if now - last_report > 15 or done == total:
            last_report = now
            rate = done / (now - started)
            status = {"phase": "rfdetr_vitpose", "done": done, "total": total, "rate_fps": round(rate, 2),
                      "people": people, "eta_minutes": round((total - done) / max(rate, 1e-6) / 60, 1),
                      "rfdetr_seconds": round(seconds["rfdetr"], 1), "vitpose_seconds": round(seconds["vitpose"], 1),
                      "updated": now}
            print(json.dumps(status), flush=True)
            if args.progress:
                Path(args.progress).write_text(json.dumps(status), encoding="utf-8")

    while alive:
        camera_id, frame, image, *staged = sink.get()
        if frame is None:
            alive -= 1
            continue
        if stop.is_set():
            continue
        source = staged[0] if staged and staged[0] is not None else image
        start = frame // SHARD * SHARD
        if (camera_id, start) in held:
            pose_batch.append((camera_id, frame, source, held[(camera_id, start)][frame]))
        else:
            detect_batch.append((camera_id, frame, source, gpu_frame(source)))
            if len(detect_batch) == detector.batch:
                run_detector()
        if len(pose_batch) >= args.pose_frames and not stop.is_set():
            run_pose()
    if not stop.is_set():
        run_detector()
    if not stop.is_set():
        run_pose()
    if watch is not None:
        damaged = damaged or watch.count()
        watch.__exit__(None, None, None)
    if damaged:
        print(f"the GPU decoder reported {damaged} damaged picture(s); the shards written before are the CPU reader's "
              "frames, the rest is to be read on the CPU (--decode cpu)", flush=True)
        raise SystemExit(3)
    if errors:
        raise SystemExit("; ".join(errors))
    if box_rows or pose_rows:
        raise SystemExit(f"Incomplete shards left unwritten: {sorted(box_rows) + sorted(pose_rows)}")
    wall = time.time() - started
    print(json.dumps({"complete": True, "frames": done, "wall_seconds": round(wall, 1),
                      "rate_fps": round(done / max(wall, 1e-6), 2), **{f"{k}_seconds": round(v, 1) for k, v in seconds.items()}}),
          flush=True)


if __name__ == "__main__":
    main()

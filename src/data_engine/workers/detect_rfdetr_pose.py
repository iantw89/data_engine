"""Phase 2 of the RF-DETR detector: ViTPose keypoints inside the phase-1 boxes. Runs in data_management's interpreter.

Reads ``--boxes`` (``detect_rfdetr_boxes.py`` shards), decodes the same frames again, and refines every box with the
ViTPose model (TensorRT, ``GpuViTPose``) exactly as the YOLO path's refiner does: same crop, same decoding, same
raw heatmap-peak confidence. Output shards are those of ``detect_trt.py`` (frames, counts, boxes (M,5), keypoints
(M,17,3)), so every later stage reads them unchanged. Resumable per shard.
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_engine.dataset import Dataset  # noqa: E402
from data_engine.workers.detect_trt import SHARD, decode_camera, pending_shards, write_shard  # noqa: E402

MIN_SIDE = 4.0  # px: smaller boxes cannot be cropped for ViTPose


def load_boxes(directory: Path, camera_id: str, start: int) -> dict[int, np.ndarray]:
    data = np.load(directory / camera_id / f"{start:06d}.npz")
    rows, offset = {}, 0
    for frame, count in zip(data["frames"], data["counts"]):
        rows[int(frame)] = data["boxes"][offset:offset + int(count)]
        offset += int(count)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-json", required=True)
    parser.add_argument("--boxes", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--vitpose", required=True)
    parser.add_argument("--cameras", nargs="*")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--decode", choices=("gpu", "cpu"), default="gpu",
                        help="gpu: NVDEC with the CPU reader's own colour conversion, frames handed to ViTPose on the GPU "
                             "(no upload); exit code 3 when the decoder reports a damaged picture")
    parser.add_argument("--progress")
    args = parser.parse_args()

    from data_management.live_vitpose import GpuViTPose

    dataset = Dataset.load(Path(args.dataset_json))
    boxes_dir, out = Path(args.boxes), Path(args.out)
    cameras = [dataset.cameras[c] for c in (args.cameras or sorted(dataset.cameras))]
    plan = {}
    for camera in cameras:
        shards = pending_shards(camera, out)
        if args.limit:
            shards = [(s, min(e, args.limit)) for s, e in shards if s < args.limit]
        for start, _ in shards:
            if not (boxes_dir / camera.camera_id / f"{start:06d}.npz").is_file():
                raise SystemExit(f"{camera.camera_id}: no boxes for shard {start:06d} in {boxes_dir}")
        plan[camera.camera_id] = shards
    total = sum(e - s for shards in plan.values() for s, e in shards)
    print(f"pending frames: {total}", flush=True)
    if not total:
        return
    refiner = GpuViTPose(Path(args.vitpose))
    print("refiner ready: ViTPose TensorRT", flush=True)

    held = {(cid, s): load_boxes(boxes_dir, cid, s) for cid, shards in plan.items() for s, _ in shards}
    stop = threading.Event()
    errors: list[str] = []
    sink: queue.Queue = queue.Queue(maxsize=8 * len(cameras))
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
            cupy.cuda.get_current_stream().synchronize()  # the conversion is done before ViTPose's stream reads it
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
    damaged = 0
    shard_end = {(cid, s): e for cid, shards in plan.items() for s, e in shards}
    buffers: dict[tuple[str, int], dict] = {}
    alive, done, people, started, last_report = len(threads), 0, 0, time.time(), time.time()
    batch: list = []

    def flush() -> None:
        nonlocal done, people, last_report, damaged
        if not batch:
            return
        images = [b[2] for b in batch]
        rows = []
        for camera_id, frame, _ in batch:
            boxes = held[(camera_id, frame // SHARD * SHARD)][frame]
            rows.append(boxes)
        usable = [r[((r[:, 2] - r[:, 0]) >= MIN_SIDE) & ((r[:, 3] - r[:, 1]) >= MIN_SIDE)] if len(r) else r for r in rows]
        # frames decoded on the GPU are ViTPose's sources as they are; CPU frames are uploaded
        sources = refiner.upload(images) if isinstance(images[0], np.ndarray) else images
        maps = refiner.peaks_from_sources(sources, [u[:, :4] for u in usable])
        from data_management.live_vitpose import decode_peaks
        combined = np.concatenate([u[:, :4] for u in usable]) if sum(map(len, usable)) else np.empty((0, 4), np.float32)
        joints = decode_peaks(maps, combined) if len(combined) else np.empty((0, 17, 3), np.float32)
        offset = 0
        for (camera_id, frame, _), u in zip(batch, usable):
            points = joints[offset:offset + len(u)].copy()
            offset += len(u)
            points[:, :, 0] = points[:, :, 0].clip(0, dataset.cameras[camera_id].width)
            points[:, :, 1] = points[:, :, 1].clip(0, dataset.cameras[camera_id].height)
            points[:, :, 2] = points[:, :, 2].clip(0, 1)
            start = frame // SHARD * SHARD
            buffers.setdefault((camera_id, start), {})[frame] = (u.astype(np.float32), points.astype(np.float32))
            people += len(u)
            rows_done = buffers[(camera_id, start)]
            if len(rows_done) == shard_end[(camera_id, start)] - start:
                damaged = watch.count() if watch is not None else 0  # written only while no damaged picture was reported
                if damaged:
                    stop.set()
                    return
                write_shard(out, camera_id, start, buffers.pop((camera_id, start)))
        done += len(batch)
        batch.clear()
        now = time.time()
        if now - last_report > 15 or done == total:
            last_report = now
            rate = done / (now - started)
            status = {"phase": "vitpose", "done": done, "total": total, "rate_fps": round(rate, 1), "people": people,
                      "eta_minutes": round((total - done) / max(rate, 1e-6) / 60, 1), "updated": now}
            print(json.dumps(status), flush=True)
            if args.progress:
                Path(args.progress).write_text(json.dumps(status), encoding="utf-8")

    while alive:
        camera_id, frame, image, staged = sink.get()
        if frame is None:
            alive -= 1
            continue
        batch.append((camera_id, frame, staged if staged is not None else image))
        if len(batch) == args.batch and not stop.is_set():
            flush()
    if not stop.is_set():
        flush()
    if watch is not None:
        damaged = damaged or watch.count()
        watch.__exit__(None, None, None)
    if damaged:
        print(f"the GPU decoder reported {damaged} damaged picture(s); the rest is to be read on the CPU (--decode cpu)",
              flush=True)
        raise SystemExit(3)
    if errors:
        raise SystemExit("; ".join(errors))
    if buffers:
        raise SystemExit(f"Incomplete shards left unwritten: {sorted(buffers)}")
    print("complete", flush=True)


if __name__ == "__main__":
    main()

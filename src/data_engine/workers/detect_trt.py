"""Dense 2D pose detection over every native frame. Runs in data_management's interpreter.

Uses the production TensorRT path (fine-tuned YOLOv8x-pose-p6 + fine-tuned ViTPose refiner)
from data_management, which reproduces the adopted cvat_labeling single-view recipe at
roughly 20x the speed of the torch reference. Detection is independent of time alignment:
results are indexed by (camera, native frame) and stored in native pixels.

Output: ``<out>/<camera>/<first_frame:06d>.npz`` shards with
  frames   (n,)        native frame indices of the shard
  counts   (n,)        detections per frame
  boxes    (M,5)       xyxy + YOLO person score, native pixels
  keypoints(M,17,3)    COCO17 x, y, raw ViTPose heatmap peak (NOT multiplied by person score)
Shards are written atomically; rerunning resumes after the last complete shard.
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_engine.dataset import Camera, Dataset  # noqa: E402

SHARD = 2000


def pending_shards(camera: Camera, out: Path) -> list[tuple[int, int]]:
    shards = []
    for start in range(0, camera.frame_count, SHARD):
        if not (out / camera.camera_id / f"{start:06d}.npz").is_file():
            shards.append((start, min(start + SHARD, camera.frame_count)))
    return shards


def decode_camera(camera: Camera, shards, sink: queue.Queue, stop: threading.Event, errors: list, stage=None) -> None:
    """Decode the camera's pending frames in order into ``sink`` as (camera id, frame, image, staged).

    ``stage`` (the detector's ``gpu_preparer.stage``): upload the frame to the GPU here, in the decode thread.
    The detector and the pose refiner then both read that one upload (``VideoFrame.gpu``); without it YOLO
    uploads the frame in its own thread and ViTPose uploads it a second time (4 ms a frame each at 2048x1536).
    The pixels are the same either way, so the result is."""
    from data_management.frame_index import ExactFrameReader

    reader = None
    try:
        for start, end in shards:
            for frame in range(start, end):
                if stop.is_set():
                    return
                path, local = camera.locate(frame)
                if reader is None or reader.path != path:
                    if reader is not None:
                        reader.close()
                    reader = ExactFrameReader(path)
                image = reader.read(local)
                if image.shape[1] != camera.width or image.shape[0] != camera.height:
                    raise RuntimeError(f"{camera.camera_id} frame {frame}: unexpected size {image.shape}")
                sink.put((camera.camera_id, frame, image, stage(image) if stage is not None else None))
    except Exception as exc:  # surfaced by the main thread; never swallowed
        errors.append(f"{camera.camera_id}: {type(exc).__name__}: {exc}")
        stop.set()
    finally:
        if reader is not None:
            reader.close()
        sink.put((camera.camera_id, None, None, None))


def decode_camera_gpu(camera: Camera, shards, sink: queue.Queue, stop: threading.Event, errors: list, converter,
                      staged_like) -> None:
    """``decode_camera`` with the frames decoded by the GPU (``data_engine.video_gpu``): NVDEC, then the CPU
    reader's own colour conversion as a table, so the BGR frame on the GPU holds the values ``ExactFrameReader``
    returns - without the CPU decoding it and without an upload. ``staged_like(source)`` wraps the frame as the
    detector's staged image."""
    from data_engine.video_gpu import GpuDecoder
    from data_management.frame_index import frame_times

    decoder = None
    try:
        runs: list[tuple[str, int, list[int]]] = []  # file, native - local, local frames in order
        for start, end in shards:
            for frame in range(start, end):
                path, local = camera.locate(frame)
                if runs and runs[-1][0] == path and runs[-1][2][-1] == local - 1 and runs[-1][1] == frame - local:
                    runs[-1][2].append(local)
                else:
                    runs.append((path, frame - local, [local]))
        for path, offset, frames in runs:
            if decoder is None or decoder.path != str(path):
                if decoder is not None:
                    decoder.close()
                decoder = GpuDecoder(path, frame_times(path), converter)
            for local, source in decoder.stretch(frames):
                if stop.is_set():
                    return
                if source.shape[1] != camera.width or source.shape[0] != camera.height:
                    raise RuntimeError(f"{camera.camera_id} frame {local + offset}: unexpected size {source.shape}")
                sink.put((camera.camera_id, local + offset, None, staged_like(source)))
    except Exception as exc:  # surfaced by the main thread; never swallowed
        errors.append(f"{camera.camera_id}: {type(exc).__name__}: {exc}")
        stop.set()
    finally:
        if decoder is not None:
            decoder.close()
        sink.put((camera.camera_id, None, None, None))


def write_shard(out: Path, camera_id: str, start: int, rows: dict) -> None:
    frames = np.array(sorted(rows), dtype=np.int32)
    boxes = [rows[int(frame)][0] for frame in frames]
    keypoints = [rows[int(frame)][1] for frame in frames]
    directory = out / camera_id
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f"{start:06d}.tmp.npz"
    np.savez_compressed(
        temporary, frames=frames, counts=np.array([len(b) for b in boxes], dtype=np.int32),
        boxes=np.concatenate(boxes).astype(np.float32) if boxes else np.empty((0, 5), np.float32),
        keypoints=np.concatenate(keypoints).astype(np.float32) if keypoints else np.empty((0, 17, 3), np.float32),
    )
    temporary.replace(directory / f"{start:06d}.npz")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-json", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--yolo", required=True)
    parser.add_argument("--vitpose", required=True)
    parser.add_argument("--cameras", nargs="*")
    parser.add_argument("--limit", type=int, help="process only the first N frames per camera (smoke test)")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--no-gpu-staging", action="store_true",
                        help="do not upload frames to the GPU in the decode threads (the earlier behaviour)")
    parser.add_argument("--decode", choices=["cpu", "gpu"], default="cpu",
                        help="gpu: decode with NVDEC into GPU memory (the same frames; falls back to cpu when the "
                             "interpreter cannot)")
    parser.add_argument("--record", help="JSON file: how the frames of each run were decoded (appended)")
    parser.add_argument("--progress", help="JSON progress file updated while running")
    args = parser.parse_args()

    from data_management.live_detection import RollingPoseDetector
    from data_management.live_vitpose import RefinedPoseDetector
    from data_management.media import VideoFrame

    dataset = Dataset.load(Path(args.dataset_json))
    out = Path(args.out)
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
    print(f"pending frames: {total}", flush=True)
    if not total:
        return

    detector = RefinedPoseDetector(RollingPoseDetector(Path(args.yolo), imgsz=1280), Path(args.vitpose))
    print(f"detector ready: {detector.device}", flush=True)

    stop = threading.Event()
    errors: list[str] = []
    sink: queue.Queue = queue.Queue(maxsize=8 * len(cameras))
    stage = None if args.no_gpu_staging or detector.gpu_preparer is None else detector.gpu_preparer.stage
    decode = args.decode
    if decode == "gpu":
        from data_engine import video_gpu

        why_not = video_gpu.available() or (None if detector.gpu_preparer is not None else "the detector does not stage frames")
        if why_not:
            print(f"decoding on the CPU: {why_not}", flush=True)
            decode = "cpu"
    if decode == "gpu":
        from data_management.live_gpu import StagedImage

        converter = video_gpu.Nv12ToBgr()
        templates: dict[tuple[int, int], object] = {}
        lock = threading.Lock()

        def staged_like(source):
            """The detector's staged image of a frame that is on the GPU already: its letterbox geometry is the
            one the detector's own ``stage`` gives a frame of that size."""
            size = (int(source.shape[0]), int(source.shape[1]))
            with lock:
                if size not in templates:
                    templates[size] = detector.gpu_preparer.stage(np.zeros((*size, 3), np.uint8))
                template = templates[size]
            return StagedImage(template.resolution, template.geometry, source, template.size)

        threads = [
            threading.Thread(target=decode_camera_gpu, daemon=True,
                             args=(camera, plan[camera.camera_id], sink, stop, errors, converter, staged_like))
            for camera in cameras if plan[camera.camera_id]
        ]
    else:
        threads = [
            threading.Thread(target=decode_camera, args=(camera, plan[camera.camera_id], sink, stop, errors, stage), daemon=True)
            for camera in cameras if plan[camera.camera_id]
        ]
    print(f"decoding: {decode}", flush=True)
    # The GPU decoder's frames are the CPU reader's unless a picture is damaged (video_gpu.ErrorWatch): shards are
    # written only while no damaged picture has been reported; at the first one this run stops with exit code 3
    # and the stage reads what is left on the CPU. What was written before is from before any report: the same.
    watch = video_gpu.ErrorWatch().__enter__() if decode == "gpu" else None
    damaged = 0

    def record(frames: int) -> None:
        if not args.record:
            return
        path = Path(args.record)
        held = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"runs": []}
        held["runs"].append({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "decode": decode, "requested": args.decode,
                             "frames": int(frames), "damaged_pictures_reported": int(damaged)})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(held, indent=1), encoding="utf-8")
    for thread in threads:
        thread.start()

    meta: deque = deque()  # per submitted batch: [(camera_id, frame), ...]

    def batches():
        alive, counter, current, ids = len(threads), 0, [], []
        while alive:
            camera_id, frame, image, staged = sink.get()
            if frame is None:
                alive -= 1
                continue
            counter += 1
            current.append(VideoFrame(float(counter), b"", pixels=image, gpu=staged))
            ids.append((camera_id, frame))
            if len(current) == args.batch:
                meta.append(ids)
                yield current
                current, ids = [], []
        if current:
            meta.append(ids)
            yield current

    shard_end = {(cid, s): e for cid, shards in plan.items() for s, e in shards}
    buffers: dict[tuple[str, int], dict] = {}
    done, started, last_report = 0, time.time(), time.time()
    people = written = 0
    for poses in detector.infer_batches(batches(), stop):
        ids = meta.popleft()
        if len(ids) != len(poses):
            raise RuntimeError("Detector changed the batch size")
        for (camera_id, frame), pose in zip(ids, poses):
            camera = dataset.cameras[camera_id]
            if pose.resolution != (camera.width, camera.height):
                raise RuntimeError(f"{camera_id} frame {frame}: pose resolution {pose.resolution}")
            start = frame // SHARD * SHARD
            rows = buffers.setdefault((camera_id, start), {})
            rows[frame] = (np.asarray(pose.boxes), np.asarray(pose.keypoints))
            people += len(pose.boxes)
            if len(rows) == shard_end[(camera_id, start)] - start:
                damaged = watch.count() if watch is not None else 0
                if damaged:
                    break
                write_shard(out, camera_id, start, buffers.pop((camera_id, start)))
                written += len(rows)
        if damaged:
            stop.set()
            break
        done += len(ids)
        now = time.time()
        if now - last_report > 15 or done == total:
            last_report = now
            rate = done / (now - started)
            status = {"done": done, "total": total, "rate_fps": round(rate, 1), "people": people,
                      "eta_minutes": round((total - done) / max(rate, 1e-6) / 60, 1), "updated": now}
            print(json.dumps(status), flush=True)
            if args.progress:
                Path(args.progress).write_text(json.dumps(status), encoding="utf-8")
    if watch is not None:
        damaged = damaged or watch.count()
        watch.__exit__(None, None, None)
    record(written)
    if damaged:
        print(f"the GPU decoder reported {damaged} damaged picture(s): what a decoder shows for those is not specified, "
              f"so the rest of this recording has to be read on the CPU ({written} frames written before the report)", flush=True)
        raise SystemExit(3)
    if errors:
        raise SystemExit("; ".join(errors))
    if buffers:
        raise SystemExit(f"Incomplete shards left unwritten: {sorted(buffers)}")
    print("complete", flush=True)


if __name__ == "__main__":
    main()

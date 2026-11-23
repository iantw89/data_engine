"""Where the detect stage's time goes, measured on a slice of a recording. Runs in data_management's interpreter.

It drives the same objects as ``workers/detect_trt.py`` (one decode thread per camera, the production
``RefinedPoseDetector``: YOLO and ViTPose through TensorRT) and writes nothing into a workspace:

    decode    the decode threads alone, frames thrown away (what the video costs)
    pipeline  decode + YOLO + ViTPose as the worker runs them, with the detector's own timers
    refiner   the ViTPose runner alone on the boxes the pipeline found (crops per second at a batch size)

    python profile_detect.py --dataset-json D --yolo Y.onnx --vitpose V.onnx [--vitpose2 V2.onnx ...] --frames 300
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data_engine.dataset import Dataset  # noqa: E402
from data_engine.workers.detect_trt import decode_camera  # noqa: E402


def decode_only(cameras, plan, readers: int) -> dict:
    stop, errors = threading.Event(), []
    sink: queue.Queue = queue.Queue(maxsize=8 * len(cameras))
    threads = [threading.Thread(target=decode_camera, args=(camera, plan[camera.camera_id], sink, stop, errors), daemon=True)
               for camera in cameras]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    alive, frames = len(threads), 0
    while alive:
        _camera, frame, _image, _staged = sink.get()
        if frame is None:
            alive -= 1
        else:
            frames += 1
    seconds = time.perf_counter() - started
    if errors:
        raise SystemExit("; ".join(errors))
    return {"cameras": len(cameras), "frames": frames, "seconds": round(seconds, 2), "fps": round(frames / seconds, 1),
            "fps_per_camera_thread": round(frames / seconds / len(cameras), 1)}


def pipeline(cameras, plan, detector, batch: int, keep_boxes: bool, staging: bool = False, collect: list | None = None) -> dict:
    from data_management.media import VideoFrame

    stop, errors = threading.Event(), []
    sink: queue.Queue = queue.Queue(maxsize=8 * len(cameras))
    stage = detector.gpu_preparer.stage if staging else None
    threads = [threading.Thread(target=decode_camera, args=(camera, plan[camera.camera_id], sink, stop, errors, stage), daemon=True)
               for camera in cameras]
    for name in list(detector.metrics):
        detector.metrics[name] = 0.
    for name in list(detector.refiner.metrics):
        detector.refiner.metrics[name] = 0.
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    meta: deque = deque()
    kept = []

    def batches():
        alive, counter, current = len(threads), 0, []
        while alive:
            camera, frame, image, staged = sink.get()
            if frame is None:
                alive -= 1
                continue
            counter += 1
            current.append((VideoFrame(float(counter), b"", pixels=image, gpu=staged), camera, frame))
            if len(current) == batch:
                meta.append(current)
                yield [item[0] for item in current]
                current = []
        if current:
            meta.append(current)
            yield [item[0] for item in current]

    frames = people = 0
    for poses in detector.infer_batches(batches(), stop):
        sent = meta.popleft()
        frames += len(poses)
        for (frame, camera, index), pose in zip(sent, poses):
            people += len(pose.boxes)
            if keep_boxes and len(kept) < 400:
                kept.append((frame.image(), np.asarray(pose.boxes)[:, :4].copy()))
            if collect is not None:  # to compare two runs: the same frames must give the same boxes and joints
                collect.append((camera, index, np.asarray(pose.boxes).copy(), np.asarray(pose.keypoints).copy()))
    seconds = time.perf_counter() - started
    if errors:
        raise SystemExit("; ".join(errors))
    timers = {name: round(float(value), 2) for name, value in detector.metrics.items()}
    return {"frames": frames, "people": people, "people_per_frame": round(people / max(frames, 1), 2), "seconds": round(seconds, 2),
            "fps": round(frames / seconds, 1), "batch": batch, "staging": staging, "timers_seconds": timers, "kept": kept}


def refiner_alone(model: Path, kept, batch_size: int, repeats: int = 3) -> dict:
    """Crops per second of the ViTPose runner on real frames and boxes (upload, crop, TensorRT, peaks download)."""
    from data_management.live_vitpose import GpuViTPose

    runner = GpuViTPose(model, batch_size=batch_size)
    groups = [kept[i:i + 8] for i in range(0, len(kept), 8)]
    groups = [[(image, boxes) for image, boxes in group if len(boxes)] for group in groups]
    groups = [group for group in groups if group]

    def once():
        crops = 0
        for group in groups:
            sources = runner.upload([image for image, _ in group])
            runner.peaks_from_sources(sources, [boxes for _, boxes in group])
            crops += sum(len(boxes) for _, boxes in group)
        return crops

    once()  # warm-up: engine build or load, first allocations
    once()
    for name in list(runner.metrics):
        runner.metrics[name] = 0.
    started = time.perf_counter()
    crops = sum(once() for _ in range(repeats))
    seconds = time.perf_counter() - started
    execute = float(runner.metrics["execute_seconds"])
    return {"model": model.name, "batch_size": batch_size, "crops": crops, "seconds": round(seconds, 2),
            "crops_per_second": round(crops / seconds, 1), "crops_per_second_tensorrt_only": round(crops / max(execute, 1e-9), 1),
            "timers_seconds": {name: round(float(value), 2) for name, value in runner.metrics.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-json", required=True)
    parser.add_argument("--yolo", required=True)
    parser.add_argument("--vitpose", required=True)
    parser.add_argument("--vitpose2", nargs="*", default=[], help="further refiners to time on the same frames and boxes")
    parser.add_argument("--cameras", nargs="*")
    parser.add_argument("--start", type=int, default=6000)
    parser.add_argument("--frames", type=int, default=300, help="frames per camera")
    parser.add_argument("--batch", type=int, nargs="*", default=[8])
    parser.add_argument("--refiner-batch", type=int, nargs="*", default=[32, 64, 96])
    parser.add_argument("--skip", nargs="*", default=[], choices=("decode", "pipeline", "refiner"))
    parser.add_argument("--staging", nargs="*", type=int, default=[0], help="0: frames uploaded by the detector threads; "
                        "1: uploaded once in the decode threads. Both: also checks that the results are the same")
    parser.add_argument("--out")
    args = parser.parse_args()

    dataset = Dataset.load(Path(args.dataset_json))
    cameras = [dataset.cameras[c] for c in (args.cameras or sorted(dataset.cameras))]
    plan = {camera.camera_id: [(args.start, min(args.start + args.frames, camera.frame_count))] for camera in cameras}
    report: dict = {"dataset": dataset.dataset_id if hasattr(dataset, "dataset_id") else str(args.dataset_json),
                    "cameras": [c.camera_id for c in cameras], "start": args.start, "frames_per_camera": args.frames,
                    "resolution": [cameras[0].width, cameras[0].height]}
    if "decode" not in args.skip:
        report["decode_one_camera"] = decode_only(cameras[:1], plan, 1)
        report["decode_all_cameras"] = decode_only(cameras, plan, len(cameras))
        print(json.dumps({k: report[k] for k in ("decode_one_camera", "decode_all_cameras")}), flush=True)
    kept = []
    if "pipeline" not in args.skip:
        from data_management.live_detection import RollingPoseDetector
        from data_management.live_vitpose import RefinedPoseDetector

        detector = RefinedPoseDetector(RollingPoseDetector(Path(args.yolo), imgsz=1280), Path(args.vitpose))
        pipeline(cameras[:1], {cameras[0].camera_id: [(args.start, args.start + 16)]}, detector, 8, False)  # warm-up
        report["pipeline"] = []
        outputs = {}
        for batch in args.batch:
            for staging in args.staging:
                collect: list = []
                result = pipeline(cameras, plan, detector, batch, keep_boxes=not kept, staging=bool(staging), collect=collect)
                kept = kept or result.pop("kept")
                result.pop("kept", None)
                report["pipeline"].append(result)
                print(json.dumps(result), flush=True)
                outputs[(batch, staging)] = {(camera, index): (boxes, points) for camera, index, boxes, points in collect}
        if len(outputs) > 1:
            first, *others = outputs.values()
            same = all(set(first) == set(other) and all(np.array_equal(first[key][0], other[key][0]) and
                                                         np.array_equal(first[key][1], other[key][1]) for key in first)
                       for other in others)
            worst = max((float(np.abs(first[key][1] - other[key][1]).max()) for other in others for key in first
                         if key in other and first[key][1].shape == other[key][1].shape and first[key][1].size), default=0.0)
            report["runs_identical"] = bool(same)
            report["largest_keypoint_difference"] = worst
            print(json.dumps({"runs_identical": bool(same), "frames_compared": len(first), "largest_keypoint_difference": worst}), flush=True)
        del detector
    if "refiner" not in args.skip and kept:
        report["refiner"] = []
        import gc

        for model in [args.vitpose, *args.vitpose2]:
            for size in args.refiner_batch:
                result = refiner_alone(Path(model), kept, size)
                report["refiner"].append(result)
                print(json.dumps(result), flush=True)
                gc.collect()
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("complete", flush=True)


if __name__ == "__main__":
    main()

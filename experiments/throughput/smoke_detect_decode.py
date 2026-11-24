"""The detect worker's GPU decoding path without the models (data_management's interpreter):
``decode_camera_gpu`` threads into a queue, the staged images built as the worker builds them, compared with
what the CPU path stages (``decode_camera`` + the detector's own ``stage``): pixels and letterbox geometry.

    <python> experiments/throughput/smoke_detect_decode.py DATASET_JSON [frames per camera]
"""
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data_engine import video_gpu  # noqa: E402
from data_engine.dataset import Dataset  # noqa: E402
from data_engine.workers.detect_trt import decode_camera, decode_camera_gpu  # noqa: E402

from data_management.live_gpu import GpuPreprocessor, StagedImage  # noqa: E402

dataset = Dataset.load(Path(sys.argv[1]))
count = int(sys.argv[2]) if len(sys.argv) > 2 else 40
cameras = [dataset.cameras[name] for name in sorted(dataset.cameras)]
preparer = GpuPreprocessor(1280)
converter = video_gpu.Nv12ToBgr()
templates, lock = {}, threading.Lock()


def staged_like(source):  # as in workers/detect_trt.py
    size = (int(source.shape[0]), int(source.shape[1]))
    with lock:
        if size not in templates:
            templates[size] = preparer.stage(np.zeros((*size, 3), np.uint8))
        template = templates[size]
    return StagedImage(template.resolution, template.geometry, source, template.size)


def collect(target, extra):
    sink, stop, errors, out = queue.Queue(maxsize=8 * len(cameras)), threading.Event(), [], {}
    threads = [threading.Thread(target=target, args=(camera, [(0, count)], sink, stop, errors, *extra), daemon=True) for camera in cameras]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    alive = len(threads)
    while alive:
        camera_id, frame, image, staged = sink.get()
        if frame is None:
            alive -= 1
            continue
        out[(camera_id, frame)] = (staged.resolution, staged.geometry, staged.size, staged.source.get())
    assert not errors, errors
    return out, time.perf_counter() - started


with video_gpu.ErrorWatch() as watch:
    gpu, gpu_seconds = collect(decode_camera_gpu, (converter, staged_like))
    damaged = watch.count()
cpu, cpu_seconds = collect(decode_camera, (preparer.stage,))
assert sorted(gpu) == sorted(cpu) and len(gpu) == count * len(cameras)
differing = sum(1 for key in cpu if cpu[key][:3] != gpu[key][:3] or not np.array_equal(cpu[key][3], gpu[key][3]))
print(f"{len(cpu)} staged frames of {len(cameras)} cameras: {differing} differ between GPU decoding and the CPU path "
      f"(pixels and letterbox geometry); GPU {len(gpu) / gpu_seconds:.0f} frames/s, CPU {len(cpu) / cpu_seconds:.0f} frames/s; "
      f"damaged pictures reported: {damaged}")
raise SystemExit(1 if differing else 0)

"""Decode a dataset (or files) on the GPU, converting every frame, without keeping anything: how fast, how much
GPU memory, and does the decoder report damaged pictures? (data_management's interpreter)

    <python> experiments/throughput/gpu_scan.py DATASET_JSON [--cameras a,b] [--frames N] [--streams K]

``--frames``: only the first N frames of each camera. ``--streams``: cameras decoded side by side (default all).
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data_engine.dataset import Dataset  # noqa: E402
from data_engine.video_gpu import ErrorWatch, GpuDecoder, Nv12ToBgr  # noqa: E402

from data_management.frame_index import frame_times  # noqa: E402


def option(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def gpu_memory() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(out.stdout.split()[0])


dataset = Dataset.load(Path(sys.argv[1]))
names = option("--cameras", ",".join(sorted(dataset.cameras))).split(",")
limit, streams = option("--frames", 0), option("--streams", len(names))
names = names[:streams]
before = gpu_memory()
converter = Nv12ToBgr()
done = {name: 0 for name in names}
failures = []


def work(name: str) -> None:
    camera = dataset.cameras[name]
    count = min(camera.frame_count, limit) if limit else camera.frame_count
    runs: list[tuple[str, list[int]]] = []
    for frame in range(count):
        path, local = camera.locate(frame)
        if runs and runs[-1][0] == path and runs[-1][1][-1] == local - 1:
            runs[-1][1].append(local)
        else:
            runs.append((path, [local]))
    try:
        for path, frames in runs:
            decoder = GpuDecoder(path, frame_times(path), converter)
            for _ in decoder.stretch(frames):
                done[name] += 1
            decoder.close()
    except Exception as exc:
        failures.append(f"{name}: {type(exc).__name__}: {exc}")


with ErrorWatch() as watch:
    started = time.perf_counter()
    threads = [threading.Thread(target=work, args=(name,)) for name in names]
    for thread in threads:
        thread.start()
    peak = before
    while any(thread.is_alive() for thread in threads):
        time.sleep(2)
        peak = max(peak, gpu_memory())
    seconds = time.perf_counter() - started
    errors = watch.count()
total = sum(done.values())
print(json.dumps({"cameras": len(names), "frames": total, "seconds": round(seconds, 1), "frames_per_second": round(total / seconds, 1),
                  "per_stream": round(total / seconds / len(names), 1), "gpu_memory_mb_added_at_peak": peak - before,
                  "damaged_pictures_reported": errors, "failures": failures}))

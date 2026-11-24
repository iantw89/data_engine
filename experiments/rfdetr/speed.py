"""Detector execution time through ONNX Runtime's TensorRT provider (fp16), as the detect stage runs its detector.

    <data_management venv> speed.py NAME=path.onnx [NAME=path.onnx ...] [--rounds 5]

Each model is given a fixed batch already on the GPU (I/O binding: no upload, no download beyond the outputs staying
on the device), warmed up, then timed in ``--rounds`` rounds that alternate between the models, so that a busy GPU
slows all of them alike. Engines are cached in ``<scratch>/trt_cache``. Reported: milliseconds per image (median of
the rounds) and images per second, plus the GPU memory in use after loading each model.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

SCRATCH = Path(r"C:\data_engine_data\_scratch\rfdetr")


def gpu_used_mb() -> float:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return float(out.stdout.strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--batches", type=int, default=20)
    args = parser.parse_args()
    import onnxruntime as ort

    try:
        from data_management.live_detection import _preload_gpu_libraries

        _preload_gpu_libraries(ort)
    except Exception as exc:  # the provider may still load
        print("preload skipped:", type(exc).__name__, exc)
    sessions = {}
    for spec in args.models:
        name, path = spec.split("=", 1)
        fixed = None
        if "@" in path:  # a model with dynamic input sizes: NAME=path.onnx@8x3x1280x1280
            path, fixed = path.rsplit("@", 1)
        cache = SCRATCH / "trt_cache" / name
        cache.mkdir(parents=True, exist_ok=True)
        before = gpu_used_mb()
        started = time.time()
        options = {"trt_fp16_enable": True, "trt_engine_cache_enable": True, "trt_engine_cache_path": str(cache),
                   "trt_max_workspace_size": 8 << 30}
        if fixed:
            import onnx

            input_name = onnx.load(path, load_external_data=False).graph.input[0].name
            options.update({f"trt_profile_{kind}_shapes": f"{input_name}:{fixed}" for kind in ("min", "opt", "max")})
        session = ort.InferenceSession(path, providers=[("TensorrtExecutionProvider", options), "CUDAExecutionProvider"])
        feed = session.get_inputs()[0]
        shape = [int(d) for d in fixed.split("x")] if fixed else [int(d) for d in feed.shape]
        value = ort.OrtValue.ortvalue_from_numpy(np.random.default_rng(0).random(shape, np.float32), "cuda", 0)
        binding = session.io_binding()
        binding.bind_ortvalue_input(feed.name, value)
        for output in session.get_outputs():
            binding.bind_output(output.name, "cuda", 0)
        for _ in range(5):
            session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        sessions[name] = (session, binding, shape, value)
        print(f"{name}: input {feed.name} {shape}, providers {session.get_providers()[:1]}, ready in {time.time() - started:.0f} s, "
              f"GPU memory +{gpu_used_mb() - before:.0f} MB", flush=True)
    times = {name: [] for name in sessions}
    for _ in range(args.rounds):
        for name, (session, binding, shape, _value) in sessions.items():
            started = time.perf_counter()
            for _ in range(args.batches):
                session.run_with_iobinding(binding)
            binding.synchronize_outputs()
            times[name].append((time.perf_counter() - started) / (args.batches * shape[0]) * 1000)
    report = {}
    for name, values in times.items():
        ms = float(np.median(values))
        report[name] = {"ms_per_image": ms, "images_per_second": 1000 / ms, "rounds_ms": [round(v, 3) for v in values],
                        "input": sessions[name][2]}
        print(f"{name}: {ms:.2f} ms an image ({1000 / ms:.0f} images/s); rounds {', '.join(f'{v:.2f}' for v in values)}")
    (SCRATCH / "speed.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

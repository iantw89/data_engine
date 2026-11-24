"""How fast can the re-id model embed, and what limits the engine's passes? (2026-11-23 check; GPU)

    python experiments/reid_tracking/embed_bench.py model      # the model alone against batch size and precision
    python experiments/reid_tracking/embed_bench.py paths      # stored crops -> vectors: the engine's path and a batched one
    python experiments/reid_tracking/embed_bench.py cut        # decoding and cutting, one camera of golden

Crops: felix's kept crop store (read only). Results: ``C:\\data_engine_data\\_scratch\\reid_check\\bench_*.json``.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

import common

OUT = common.SCRATCH.parent / "reid_check"
FELIX = Path("C:/data_engine_data/felix_20251223173052_20251223183103")


def crops(n: int) -> tuple[np.ndarray, np.ndarray]:
    """``n`` stored crops of felix-0 with their masks (the store's valid crops, repeated when it holds fewer)."""
    store = FELIX / "evidence" / "reid_crops"
    index = np.flatnonzero(np.load(store / "felix-0.valid.npy"))[:n]
    images = np.load(store / "felix-0.images.npy", mmap_mode="r")[index]
    others = np.load(store / "felix-0.others.npy", mmap_mode="r")[index]
    repeat = np.arange(n) % len(index)
    return np.ascontiguousarray(images[repeat]), np.ascontiguousarray(others[repeat])


def free_gb() -> float:
    import torch

    free, _ = torch.cuda.mem_get_info()
    return free / 2 ** 30


def polite() -> None:
    """The GPU is shared: no exhaustive cudnn search (on 2026-11-23 it took 18 GB of workspace and pushed everybody
    into shared memory), and never more than a third of the card."""
    import torch

    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(0.33)


def timed(model, x, batch: int, half: bool, rounds: int = 3) -> float:
    import torch

    best = 0.0
    with torch.inference_mode(), torch.autocast("cuda", enabled=half):
        model(x[:batch])  # warm up (cudnn picks its algorithms)
        torch.cuda.synchronize()
        for _ in range(rounds):
            started = time.perf_counter()
            for a in range(0, len(x), batch):
                model(x[a:a + batch])
            torch.cuda.synchronize()
            best = max(best, len(x) / (time.perf_counter() - started))
    return best


def model_alone() -> None:
    import torch

    from data_engine.reid_finetune import train

    ws, _ = common.open_golden()
    model = train.base_model(ws, "cuda").eval()
    images, _ = crops(int(sys.argv[2]) if len(sys.argv) > 2 else 4096)
    x = torch.from_numpy(images).cuda().flip(3).permute(0, 3, 1, 2).float().contiguous()
    rows = []
    polite()
    for channels_last in (False, True):
        m = model.to(memory_format=torch.channels_last) if channels_last else model.to(memory_format=torch.contiguous_format)
        xx = x.contiguous(memory_format=torch.channels_last) if channels_last else x
        for half in (False, True):
            for batch in (16, 32, 64, 128, 256, 512, 1024):
                if batch > len(x):
                    continue
                torch.cuda.reset_peak_memory_stats()
                try:
                    speed = timed(m, xx, batch, half)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    rows.append({"channels_last": channels_last, "half": half, "batch": batch, "crops_per_second": None})
                    continue
                rows.append({"channels_last": channels_last, "half": half, "batch": batch, "crops_per_second": round(speed),
                             "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)})
                print(rows[-1], flush=True)
    (OUT / "bench_model.json").write_text(json.dumps({"gpu_free_gb_at_end": round(free_gb(), 1), "crops": len(x), "rows": rows}, indent=1))


def paths() -> None:
    """Stored crops (uint8, with the masks of the other people) to unit vectors."""
    import torch

    from data_engine.reid_finetune import train
    from data_engine.reid_finetune.model import embed_crops
    from data_engine.reid_finetune.regions import model_input

    ws, _ = common.open_golden()
    model = train.base_model(ws, "cuda").eval()
    polite()
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 16384
    images, others = crops(n)
    result = {"crops": n}

    def engine_before(batch: int = 128) -> np.ndarray:  # reid_finetune.model.embedder before this check
        new = np.zeros((n, 2048), np.float16)
        with torch.inference_mode():
            for start in range(0, n, batch):
                x = np.stack([model_input(images[i], others[i]) for i in range(start, min(start + batch, n))])
                z = torch.nn.functional.normalize(model(torch.from_numpy(x).to("cuda")).float(), dim=1)
                new[start:start + len(x)] = z.cpu().numpy().astype(np.float16)
        return new

    def run(name, function):
        torch.cuda.synchronize()
        started = time.perf_counter()
        vectors = function()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        result[name] = {"crops_per_second": round(n / seconds)}
        print(name, result[name], flush=True)
        return vectors

    engine_before(128)  # warm up
    reference = run("engine before (batch 128, full precision, input built per crop on the CPU)", engine_before).astype(np.float32)
    for half in (False, True):
        for batch in (128, 256, 512, 1024):
            name = f"batched on the GPU, batch {batch}, {'half' if half else 'full'} precision"
            embed_crops(model, images[:batch * 2], others[:batch * 2], batch=batch, half=half)
            vectors = run(name, lambda: embed_crops(model, images, others, batch=batch, half=half)).astype(np.float32)
            cosine = (vectors * reference).sum(axis=1) / np.maximum(np.linalg.norm(vectors, axis=1) * np.linalg.norm(reference, axis=1), 1e-12)
            result[name].update({"largest_difference_from_before": float(np.abs(vectors - reference).max()),
                                 "lowest_cosine_to_before": float(cosine.min())})
            print(result[name], flush=True)
    (OUT / "bench_paths.json").write_text(json.dumps(result, indent=1))


def cut() -> None:
    """One camera of golden, 300 frames with detections: decoding alone, and decoding with the crops cut."""
    from data_engine.reid import _frame_iterator
    from data_engine.reid_finetune.context import FrameContext
    from data_engine.reid_finetune.regions import crop_and_mask

    ws, scene = common.open_golden()
    camera = scene.cameras[0]
    rows = np.flatnonzero(camera.kept)
    frame_of = camera.detections.frame_of_row[rows]
    frames = np.unique(frame_of)[1000:1300]
    started = time.perf_counter()
    for _ in _frame_iterator(ws, camera.camera, frames):
        pass
    decode = time.perf_counter() - started
    context = FrameContext(scene, None)
    cut_seconds, count = 0.0, 0
    for frame, image in _frame_iterator(ws, camera.camera, frames):
        mine = rows[frame_of == frame]
        tick = time.perf_counter()
        for row in mine:
            crop_and_mask(image, *context.people(camera.index, int(row)))
        cut_seconds += time.perf_counter() - tick
        count += len(mine)
    result = {"frames": int(len(frames)), "crops": int(count), "decode_seconds": round(decode, 2),
              "decode_frames_per_second": round(len(frames) / decode, 1), "cut_seconds": round(cut_seconds, 2),
              "cut_crops_per_second_one_thread": round(count / cut_seconds), "crops_per_frame": round(count / len(frames), 2),
              "crops_per_second_one_camera_decode_and_cut": round(count / (decode + cut_seconds))}
    (OUT / "bench_cut.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"model": model_alone, "paths": paths, "cut": cut}[sys.argv[1]]()

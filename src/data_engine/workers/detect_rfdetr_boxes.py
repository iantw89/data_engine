"""Phase 1 of the RF-DETR detector: person boxes over every native frame. Runs in an interpreter that has ``rfdetr``.

The frames are the recording's native pictures. RF-DETR runs on the centred crop whose sides are multiples of
patch x windows (2048x1536 -> 2040x1520), at its own size, with no resize and no padding - the way
The retired engine's experiments (REDESIGN 19.2) measured the fine-tuned 2xlarge checkpoint on golden and felix. Boxes are in native pixels.

Output ``<out>/<camera>/<first_frame:06d>.npz`` shards, written atomically and resumable:
  frames (n,), counts (n,), boxes (M,5) xyxy + RF-DETR person score (>= ``--floor``)
Phase 2 (``detect_rfdetr_pose.py``, the data_management interpreter) refines them with ViTPose.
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
# the frame reader (data_management.frame_index) is the repository's; this interpreter does not have it installed
sys.path.insert(1, str(Path(__file__).resolve().parents[4] / "data_management" / "src"))

from data_engine.dataset import Dataset  # noqa: E402
from data_engine.workers.detect_trt import SHARD, pending_shards  # noqa: E402


def crop_box(width: int, height: int, block: int) -> tuple[int, int, int, int]:
    W, H = width // block * block, height // block * block
    left, top = (width - W) // 2, (height - H) // 2
    return left, top, left + W, top + H


def decode(camera, shards, sink: queue.Queue, stop: threading.Event, errors: list) -> None:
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
                sink.put((camera.camera_id, frame, image))
    except Exception as exc:  # surfaced by the main thread
        errors.append(f"{camera.camera_id}: {type(exc).__name__}: {exc}")
        stop.set()
    finally:
        if reader is not None:
            reader.close()
        sink.put((camera.camera_id, None, None))


def write_shard(out: Path, camera_id: str, start: int, rows: dict) -> None:
    frames = np.array(sorted(rows), dtype=np.int32)
    boxes = [rows[int(f)] for f in frames]
    directory = out / camera_id
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f"{start:06d}.tmp.npz"
    np.savez_compressed(temporary, frames=frames, counts=np.array([len(b) for b in boxes], dtype=np.int32),
                        boxes=np.concatenate(boxes).astype(np.float32) if boxes else np.empty((0, 5), np.float32))
    temporary.replace(directory / f"{start:06d}.npz")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-json", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--size", default="2xlarge")
    parser.add_argument("--resolution", type=int, default=1520)
    parser.add_argument("--floor", type=float, default=0.15)
    parser.add_argument("--cameras", nargs="*")
    parser.add_argument("--limit", type=int, help="first N frames per camera only (smoke test)")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--no-half", dest="half", action="store_false", help="fp32 (2.6x slower)")
    parser.add_argument("--decode", choices=("gpu", "cpu"), default="gpu",
                        help="gpu: NVDEC with the CPU reader's own colour conversion (data_engine.video_gpu; the same "
                             "frames); exit code 3 when the decoder reports a damaged picture, so the rest is read on the CPU")
    parser.add_argument("--progress")
    args = parser.parse_args()

    import rfdetr
    import torch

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

    cls = {"large": "RFDETRLarge", "xlarge": "RFDETRXLarge", "2xlarge": "RFDETR2XLarge"}[args.size]
    model = getattr(rfdetr, cls)(pretrain_weights=str(args.checkpoint), resolution=int(args.resolution))
    block = model.model_config.patch_size * model.model_config.num_windows
    print(f"detector ready: RF-DETR {args.size} {args.checkpoint} resolution {args.resolution} block {block}", flush=True)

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
        threads = [threading.Thread(target=decode, args=(c, plan[c.camera_id], sink, stop, errors), daemon=True)
                   for c in cameras if plan[c.camera_id]]
    print(f"decoding: {decode_mode}", flush=True)
    for thread in threads:
        thread.start()
    shard_end = {(cid, s): e for cid, shards in plan.items() for s, e in shards}
    buffers: dict[tuple[str, int], dict] = {}
    alive, done, people, started, last_report = len(threads), 0, 0, time.time(), time.time()
    damaged = 0

    batch: list = []

    def as_tensor(image) -> "torch.Tensor":
        """The frame as a (H, W, 3) uint8 BGR tensor on the GPU: a CuPy frame shared (no copy), a NumPy one uploaded."""
        if isinstance(image, np.ndarray):
            return torch.from_numpy(image).pin_memory().to("cuda", non_blocking=True)
        return torch.from_dlpack(image)

    def flush() -> None:
        """One batch (any cameras) through RF-DETR under fp16 autocast: 2.6x the fp32 frame rate on the 4090 and the
        same boxes for every score >= 0.3 (measured 2026-11-24 on golden; only 0.15-0.3 candidates differ).
        The crop, BGR -> RGB and the scaling to [0, 1] are done on the GPU: ``predict`` takes the tensor as it is
        (rfdetr's documented path without a host round trip), so no picture is converted on the CPU."""
        nonlocal done, people, last_report, damaged
        if not batch:
            return
        crops, geometry = [], []
        for _, _, image in batch:
            height, width = image.shape[:2]
            left, top, right, bottom = crop_box(width, height, block)
            crops.append(as_tensor(image)[top:bottom, left:right])
            geometry.append((left, top, right, bottom, width, height))
        pixels = torch.stack(crops)[..., [2, 1, 0]].permute(0, 3, 1, 2).float().div_(255.0)
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.half):
            found = model.predict(pixels, threshold=args.floor, shape=(geometry[0][3] - geometry[0][1], geometry[0][2] - geometry[0][0]))
        found = list(found) if isinstance(found, (list, tuple)) else [found]
        if len(found) != len(batch):
            raise RuntimeError("RF-DETR changed the batch size")
        for (camera_id, frame, _), result, (left, top, _, _, width, height) in zip(batch, found, geometry):
            xyxy = np.asarray(result.xyxy, np.float32).reshape(-1, 4) + np.array([left, top, left, top], np.float32)
            xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, width)
            xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, height)
            row = np.concatenate([xyxy, np.asarray(result.confidence, np.float32).reshape(-1, 1)], axis=1)
            start = frame // SHARD * SHARD
            rows = buffers.setdefault((camera_id, start), {})
            rows[frame] = row[np.argsort(-row[:, 4], kind="stable")]
            people += len(row)
            if len(rows) == shard_end[(camera_id, start)] - start:
                # a shard is written only while the GPU decoder has reported no damaged picture (video_gpu.ErrorWatch)
                damaged = watch.count() if watch is not None else 0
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
            status = {"phase": "rfdetr_boxes", "done": done, "total": total, "rate_fps": round(rate, 2), "people": people,
                      "eta_minutes": round((total - done) / max(rate, 1e-6) / 60, 1), "updated": now}
            print(json.dumps(status), flush=True)
            if args.progress:
                Path(args.progress).write_text(json.dumps(status), encoding="utf-8")

    while alive:
        camera_id, frame, image, *staged = sink.get()
        if frame is None:
            alive -= 1
            continue
        batch.append((camera_id, frame, staged[0] if staged and staged[0] is not None else image))
        if len(batch) == args.batch and not stop.is_set():
            flush()
    if not stop.is_set():
        flush()
    if watch is not None:
        damaged = damaged or watch.count()
        watch.__exit__(None, None, None)
    if damaged:
        print(f"the GPU decoder reported {damaged} damaged picture(s); the shards written before are the CPU reader's "
              "frames, the rest is to be read on the CPU (--decode cpu)", flush=True)
        raise SystemExit(3)
    if errors:
        raise SystemExit("; ".join(errors))
    if buffers:
        raise SystemExit(f"Incomplete shards left unwritten: {sorted(buffers)}")
    print("complete", flush=True)


if __name__ == "__main__":
    main()

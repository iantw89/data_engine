"""A vector for every kept detection of a recording, in one pass.

What a tracker that uses appearance needs (``experiments/reid_tracking``): not the few thousand clear views the
fine-tune and the questions use (``model.embedder``, crops kept on disk), but every detection - 1.4 million for an
hour of seven cameras, far too many crops to keep (0.2 MB each). So this pass streams:

* only frames with a wanted detection are decoded, many stretches side by side (``video.FrameFeed``);
* the crops of a frame are cut in the thread that decoded it (``regions.crop_and_mask``: the box as the model
  sees it and where the other people are), so no full frame waits anywhere;
* the main thread gathers crops into batches, blanks the other people and embeds on the GPU; only the vectors
  are kept: ``<out>/<camera>.npy`` (float16, one row per kept detection of the camera, in row order),
  ``<camera>.rows.npy`` (their detection rows) and ``<camera>.state.npy`` (0 not done, 1 vector, 2 box too small).

Resumable: a detection that has its vector is not cut again. Memory: ``queue_items`` frames' crops wait at most
(a frame's crops are about 0.2 MB each), plus one decoded frame per decoding thread.

The crops and the blanking are exactly ``model.embedder``'s (same functions), so with ``half=False`` a vector is
the one the engine computes elsewhere for that detection, up to the order of a batch.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np

from .context import FrameContext
from .regions import INPUT_HW, MEAN_BGR, crop_and_mask

DIM = 2048


def embed_all(workspace, scene, model, out_dir: Path, *, blank: bool = True, tracks3d: Path | dict | None = None,
              bad_pose=(), batch: int = 256, half: bool = False, workers: int | None = None, queue_items: int = 64,
              cameras: list[int] | None = None, frame_limit: int | None = None,
              log: Callable[[str], None] = print) -> dict:
    """Embed every kept detection (of ``cameras``: camera indices; default all) with ``model`` (on the GPU, eval).

    ``blank``: replace the other people in a crop by the mean colour (``regions``); ``tracks3d`` then says who is
    in front (None: the lower box is in front - all there is before a solve). ``half``: half precision on the GPU
    (about 1.5 times the model's speed; vectors differ in the fourth decimal). ``frame_limit``: only the first N
    wanted frames per camera (to measure). Returns counts and timings."""
    import torch

    from ..video import FrameFeed, times_lookup

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    context = FrameContext(scene, tracks3d, bad_pose)
    device = next(model.parameters()).device
    stores, states, rows_of, slot_of = {}, {}, {}, {}
    wanted: dict[str, np.ndarray] = {}
    of_frame: dict[tuple[str, int], np.ndarray] = {}
    index_of = {camera.camera: camera.index for camera in scene.cameras}
    todo = 0
    for camera in scene.cameras:
        if cameras is not None and camera.index not in cameras:
            continue
        name = camera.camera
        rows = np.flatnonzero(camera.kept)
        rows_path, state_path = out_dir / f"{name}.rows.npy", out_dir / f"{name}.state.npy"
        if rows_path.is_file() and not np.array_equal(np.load(rows_path), rows):
            raise ValueError(f"{out_dir} holds vectors of other detections of {name}; use another directory")
        np.save(rows_path, rows)
        path = out_dir / f"{name}.npy"
        stores[name] = np.lib.format.open_memmap(path, mode="r+" if path.is_file() else "w+", dtype=np.float16,
                                                 shape=(len(rows), DIM))
        states[name] = np.load(state_path) if state_path.is_file() else np.zeros(len(rows), np.uint8)
        rows_of[name] = rows
        slot = np.full(len(camera.kept), -1, np.int64)
        slot[rows] = np.arange(len(rows))
        slot_of[name] = slot
        pending = rows[states[name] == 0]
        frame_of = camera.detections.frame_of_row[pending]  # rows are sorted, so frames are
        frames, starts = np.unique(frame_of, return_index=True)
        parts = np.split(pending, starts[1:])
        if frame_limit is not None:
            frames, parts = frames[:frame_limit], parts[:frame_limit]
        for frame, part in zip(frames.tolist(), parts):
            of_frame[(name, int(frame))] = part
        wanted[name] = frames
        todo += int(sum(len(part) for part in parts))

    def cut_frame(name: str, frame: int, image: np.ndarray):
        """In the decoding thread: (slots, crops, masks, slots whose box is too small)."""
        rows = of_frame[(name, frame)]
        crops = np.zeros((len(rows), INPUT_HW[0], INPUT_HW[1], 3), np.uint8)
        masks = np.zeros((len(rows), INPUT_HW[0], INPUT_HW[1]), np.uint8)
        good = np.zeros(len(rows), bool)
        for i, row in enumerate(rows.tolist()):
            found = crop_and_mask(image, *context.people(index_of[name], row))
            if found is not None:
                crops[i], masks[i], good[i] = found[0], found[1], True
        slots = slot_of[name][rows]
        return slots[good], crops[good], masks[good], slots[~good]

    mean = torch.from_numpy(MEAN_BGR).to(device).view(1, 1, 1, 3)
    clock = {"model": 0.0, "wait": 0.0}
    held: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    held_count = 0
    embedded = small = 0

    def flush() -> None:
        nonlocal held, held_count, embedded
        if not held:
            return
        tick = time.perf_counter()
        crops = torch.from_numpy(np.concatenate([item[2] for item in held])).to(device, non_blocking=True).float()
        if blank:
            weight = torch.from_numpy(np.concatenate([item[3] for item in held])).to(device).float().unsqueeze(-1) / 255.0
            crops = crops * (1.0 - weight) + mean * weight  # regions.model_input
        x = crops.flip(-1).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)  # RGB, channels first
        with torch.inference_mode(), torch.autocast("cuda", enabled=half and device.type == "cuda"):
            vectors = torch.nn.functional.normalize(model(x).float(), dim=1)
        vectors = vectors.cpu().numpy().astype(np.float16)
        if device.type == "cuda":
            torch.cuda.synchronize()
        offset = 0
        for name, slots, _, _ in held:
            stores[name][slots] = vectors[offset:offset + len(slots)]
            states[name][slots] = 1
            offset += len(slots)
        embedded += offset
        held, held_count = [], 0
        clock["model"] += time.perf_counter() - tick

    def save() -> None:
        for name, store in stores.items():
            store.flush()
            np.save(out_dir / f"{name}.state.npy", states[name])

    if workers is None:
        workers = int(workspace.site.values.get("throughput", {}).get("decoders", 12))
    started = last = time.perf_counter()
    frames_done = 0
    with FrameFeed(workspace.dataset, times_lookup(workspace.path("frame_index")), wanted, workers=workers,
                   queue_items=queue_items, transform=cut_frame) as feed:
        tick = time.perf_counter()
        for name, _, (slots, crops, masks, too_small) in feed:
            clock["wait"] += time.perf_counter() - tick
            frames_done += 1
            states[name][too_small] = 2
            small += len(too_small)
            if len(slots):
                held.append((name, slots, crops, masks))
                held_count += len(slots)
            if held_count >= batch:
                flush()
            if time.perf_counter() - last > 60:
                last = time.perf_counter()
                save()
                log(f"{embedded} of {todo} crops embedded, {embedded / (last - started):.0f} crops/s")
            tick = time.perf_counter()
        flush()
        decoded = feed.decoded
    save()
    seconds = time.perf_counter() - started
    return {"crops": int(embedded), "too_small": int(small), "frames": int(frames_done), "frames_decoded": int(decoded),
            "seconds": round(seconds, 1), "crops_per_second": round(embedded / max(seconds, 1e-9), 1),
            "frames_per_second": round(frames_done / max(seconds, 1e-9), 1),
            "model_seconds": round(clock["model"], 1), "waiting_for_frames_seconds": round(clock["wait"], 1),
            "batch": int(batch), "half": bool(half), "blank": bool(blank), "decoders": int(workers)}


def load(out_dir: Path, camera: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(detection rows, unit vectors float16 (memory-mapped), state: 0 not done, 1 vector, 2 box too small)."""
    out_dir = Path(out_dir)
    return (np.load(out_dir / f"{camera}.rows.npy"), np.load(out_dir / f"{camera}.npy", mmap_mode="r"),
            np.load(out_dir / f"{camera}.state.npy"))

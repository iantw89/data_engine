"""A vector for every kept detection of a recording, in one pass.

What a tracker that uses appearance needs (measured in the retired engine's experiments, git history before the prune): not the few thousand clear views the
fine-tune and the questions use (``model.embedder``, crops kept on disk), but every detection - 1.4 million for an
hour of seven cameras, far too many crops to keep (0.2 MB each). So this pass streams:

* ``processes`` processes decode and cut side by side. Each walks stretches of frames that hold wanted detections
  (``video.ExactDecoder``: from the key frame before a stretch) and cuts their crops (``regions.crop_and_mask``:
  the box as the model sees it and where the other people are). Cutting is Python and does not run side by side
  in threads, hence processes; they read the detections from memory-mapped files, so the scene is held once.
* crops come back through a fixed set of shared-memory blocks (``BLOCK`` crops each): a process waits for a free
  block, so nothing piles up when the GPU is the slower side;
* this process gathers crops into batches, blanks the other people and embeds on the GPU; only the vectors are
  kept: ``<out>/<camera>.npy`` (float16, one row per kept detection of the camera, in row order),
  ``<camera>.rows.npy`` (their detection rows) and ``<camera>.state.npy`` (0 not done, 1 vector, 2 box too small).

Resumable: a detection that has its vector is not cut again. Memory: ``processes + 4`` blocks of 25 MB, one
decoded frame per process, and what a Python process with OpenCV costs (about 0.2 GB each).

The crops and the blanking are exactly ``model.embedder``'s (same functions), so with ``half=False`` a vector is
the one the engine computes elsewhere for that detection, up to the order of a batch.
"""
from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import numpy as np

from .context import FrameContext
from .regions import INPUT_HW, MEAN_BGR, crop_and_mask

DIM = 2048
BLOCK = 128  # crops per shared-memory block
CROP_BYTES = INPUT_HW[0] * INPUT_HW[1] * 3
MASK_BYTES = INPUT_HW[0] * INPUT_HW[1]
FIELDS = ("frame_of_row", "start", "boxes", "keypoints", "kept", "depth", "bad")


def _views(buffer) -> tuple[np.ndarray, np.ndarray]:
    crops = np.ndarray((BLOCK, INPUT_HW[0], INPUT_HW[1], 3), np.uint8, buffer, 0)
    masks = np.ndarray((BLOCK, INPUT_HW[0], INPUT_HW[1]), np.uint8, buffer, BLOCK * CROP_BYTES)
    return crops, masks


def _camera_context(directory: Path, name: str) -> FrameContext:
    """``FrameContext`` of one camera from the memory-mapped arrays ``embed_all`` wrote (camera index 0)."""
    held = {field: np.load(directory / f"{name}.{field}.npy", mmap_mode=None if field == "bad" else "r") for field in FIELDS}
    camera = SimpleNamespace(camera=name, index=0, kept=held["kept"], cam=None, detections=SimpleNamespace(
        frame_of_row=held["frame_of_row"], start=held["start"], boxes=held["boxes"], keypoints=held["keypoints"]))
    context = FrameContext.__new__(FrameContext)
    context.scene = SimpleNamespace(cameras=[camera])
    context.bad_pose = {(0, int(row)) for row in held["bad"]}
    context.depth = [held["depth"]]
    return context


def _cutter(tasks, results, free, names: list[str], dataset_json: dict, index_dir: str, context_dir: str) -> None:
    """A process: decode the frames of each task and cut their crops into shared-memory blocks."""
    from multiprocessing import shared_memory

    from ..dataset import Dataset
    from ..video import ExactDecoder, times_lookup

    try:
        dataset, times_of = Dataset.from_json(dataset_json), times_lookup(Path(index_dir))
        blocks = [shared_memory.SharedMemory(name=name) for name in names]
        views = [_views(block.buf) for block in blocks]
        contexts: dict[str, FrameContext] = {}
        decoder = None
        while True:
            task = tasks.get()
            if task is None:
                break
            camera, path, offset, frames, rows_of_frame, slots_of_frame = task
            if camera not in contexts:
                contexts[camera] = _camera_context(Path(context_dir), camera)
            context = contexts[camera]
            if decoder is None or decoder.path != str(path):
                if decoder is not None:
                    decoder.close()
                decoder = ExactDecoder(path, times_of(path))
            index, used, slots, small = None, 0, [], []
            before = decoder.decoded
            for local, rows, row_slots in zip(frames.tolist(), rows_of_frame, slots_of_frame):
                image = decoder.read(int(local))
                for row, slot in zip(rows.tolist(), row_slots.tolist()):
                    found = crop_and_mask(image, *context.people(0, row))
                    if found is None:
                        small.append(slot)
                        continue
                    if index is None:
                        index, used = free.get(), 0  # waits while every block is on its way to the GPU
                    views[index][0][used], views[index][1][used] = found
                    slots.append(slot)
                    used += 1
                    if used == BLOCK:
                        results.put(("crops", camera, index, slots, small))
                        index, slots, small = None, [], []
            if index is not None or small:
                results.put(("crops", camera, index, slots, small))
            results.put(("task", int(len(frames)), int(decoder.decoded - before)))
        if decoder is not None:
            decoder.close()
    except Exception as exc:  # the parent raises it; a process never dies silently
        results.put(("error", f"{type(exc).__name__}: {exc}"))


def embed_all(workspace, scene, model, out_dir: Path, *, blank: bool = True, tracks3d: Path | dict | None = None,
              bad_pose=(), batch: int = 256, half: bool = False, processes: int | None = None,
              cameras: list[int] | None = None, frame_limit: int | None = None,
              log: Callable[[str], None] = print) -> dict:
    """Embed every kept detection (of ``cameras``: camera indices; default all) with ``model`` (eval mode; on the
    GPU for anything but a test).

    ``blank``: replace the other people in a crop by the mean colour (``regions``); ``tracks3d`` then says who is
    in front (None: the lower box is in front - all there is before a solve). ``half``: half precision on the GPU
    (about 1.5 times the model's speed; vectors differ in the fourth decimal). ``processes``: decoding and cutting
    processes (default: the site's ``throughput.cut_processes``). ``frame_limit``: only the first N wanted frames
    per camera (to measure). Returns counts and timings."""
    import multiprocessing
    import os
    import queue
    from multiprocessing import shared_memory

    import torch

    from ..video import stretches

    out_dir = Path(out_dir)
    context_dir = out_dir / "_context"
    context_dir.mkdir(parents=True, exist_ok=True)
    context = FrameContext(scene, tracks3d, bad_pose)
    device = next(model.parameters()).device
    stores, states = {}, {}
    tasks_list, todo = [], 0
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
        slot = np.full(len(camera.kept), -1, np.int64)
        slot[rows] = np.arange(len(rows))
        pending = rows[states[name] == 0]
        frame_of = camera.detections.frame_of_row[pending]  # rows are sorted, so their frames are
        frames, starts = np.unique(frame_of, return_index=True)
        parts = np.split(pending, starts[1:])
        if frame_limit is not None:
            frames, parts = frames[:frame_limit], parts[:frame_limit]
        if not len(frames):
            continue
        # what the cutting processes read, memory-mapped: the detections of this camera and who is in front
        detections = camera.detections
        bad = np.array(sorted(row for index, row in context.bad_pose if index == camera.index), np.int64)
        for field, value in (("frame_of_row", detections.frame_of_row), ("start", detections.start),
                             ("boxes", np.asarray(detections.boxes)), ("keypoints", np.asarray(detections.keypoints)),
                             ("kept", np.asarray(camera.kept, bool)), ("depth", context.depth[camera.index]), ("bad", bad)):
            np.save(context_dir / f"{name}.{field}.npy", np.asarray(value))
        described = workspace.dataset.cameras[name]
        rows_at = dict(zip(frames.tolist(), parts))
        by_file: dict[str, list[tuple[int, int]]] = {}
        for native in frames.tolist():
            file, local = described.locate(int(native))
            by_file.setdefault(file, []).append((local, native))
        for file, pairs in by_file.items():
            offset = pairs[0][1] - pairs[0][0]
            for part in stretches(np.array([local for local, _ in pairs])):
                mine = [rows_at[int(local) + offset] for local in part.tolist()]
                tasks_list.append((name, file, offset, part, mine, [slot[item] for item in mine]))
        todo += int(sum(len(part) for part in parts))

    if processes is None:
        processes = int(workspace.site.values.get("throughput", {}).get("cut_processes", 8))
    processes = max(1, min(int(processes), len(tasks_list)))
    summary = {"crops": 0, "too_small": 0, "frames": 0, "frames_decoded": 0, "seconds": 0.0, "crops_per_second": 0.0,
               "frames_per_second": 0.0, "model_seconds": 0.0, "waiting_for_crops_seconds": 0.0, "batch": int(batch),
               "half": bool(half), "blank": bool(blank), "processes": processes}
    if not tasks_list:
        return summary

    mean = torch.from_numpy(MEAN_BGR).to(device).view(1, 1, 1, 3)
    clock = {"model": 0.0, "wait": 0.0}
    # Crops wait in one buffer (pinned for the GPU) that holds a batch and a block: a block is copied once, from
    # the shared memory into it, and a batch goes to the GPU from its front.
    room = batch + BLOCK
    held_images = torch.empty((room, INPUT_HW[0], INPUT_HW[1], 3), dtype=torch.uint8)
    held_masks = torch.empty((room, INPUT_HW[0], INPUT_HW[1]), dtype=torch.uint8)
    if device.type == "cuda":
        held_images, held_masks = held_images.pin_memory(), held_masks.pin_memory()
    images_view, masks_view = held_images.numpy(), held_masks.numpy()
    held_slot, held_camera = np.zeros(room, np.int64), np.zeros(room, np.int64)
    camera_names = list(stores)
    held_count = 0

    def embed(count: int) -> None:
        """Embed the first ``count`` crops held and move the rest to the front. Batches are always ``batch``
        crops, but for the last one: the convolution library settles on its algorithms once."""
        nonlocal held_count
        tick = time.perf_counter()
        crops = held_images[:count].to(device, non_blocking=True).float()
        if blank:
            weight = held_masks[:count].to(device, non_blocking=True).float().unsqueeze(-1) / 255.0
            crops = crops * (1.0 - weight) + mean * weight  # regions.model_input
        x = crops.flip(-1).permute(0, 3, 1, 2).contiguous()  # RGB, channels first
        with torch.inference_mode(), torch.autocast("cuda", enabled=half and device.type == "cuda"):
            vectors = torch.nn.functional.normalize(model(x).float(), dim=1)
        vectors = vectors.cpu().numpy().astype(np.float16)  # also waits for the uploads: the buffer may change now
        for index in np.unique(held_camera[:count]).tolist():
            mine = held_camera[:count] == index
            stores[camera_names[index]][held_slot[:count][mine]] = vectors[mine]
            states[camera_names[index]][held_slot[:count][mine]] = 1
        rest = held_count - count
        if rest:
            images_view[:rest], masks_view[:rest] = images_view[count:held_count].copy(), masks_view[count:held_count].copy()
            held_slot[:rest], held_camera[:rest] = held_slot[count:held_count].copy(), held_camera[count:held_count].copy()
        held_count = rest
        summary["crops"] += count
        clock["model"] += time.perf_counter() - tick

    def hold(name: str, slots: list, index: int) -> None:
        """Take the crops of a shared-memory block; embed whenever a batch is full."""
        nonlocal held_count
        count = len(slots)
        images_view[held_count:held_count + count] = views[index][0][:count]
        masks_view[held_count:held_count + count] = views[index][1][:count]
        held_slot[held_count:held_count + count] = slots
        held_camera[held_count:held_count + count] = camera_names.index(name)
        held_count += count
        while held_count >= batch:
            embed(batch)

    def save() -> None:
        for name, store in stores.items():
            store.flush()
            np.save(out_dir / f"{name}.state.npy", states[name])

    spawn = multiprocessing.get_context("spawn")
    blocks = [shared_memory.SharedMemory(create=True, size=BLOCK * (CROP_BYTES + MASK_BYTES)) for _ in range(processes + 4)]
    views = [_views(block.buf) for block in blocks]
    tasks, results, free = spawn.Queue(), spawn.Queue(), spawn.Queue()
    for index in range(len(blocks)):
        free.put(index)
    tasks_list.sort(key=lambda task: -len(task[3]))  # long stretches first
    for task in tasks_list:
        tasks.put(task)
    for _ in range(processes):
        tasks.put(None)
    index_dir = str(workspace.path("frame_index"))
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")  # one core each: see solve/coverage.AcceptPool
    before = {name: os.environ.get(name) for name in names}
    os.environ.update({name: "1" for name in names})
    workers = [spawn.Process(target=_cutter, daemon=True, args=(
        tasks, results, free, [block.name for block in blocks], workspace.dataset.to_json(), index_dir, str(context_dir)))
        for _ in range(processes)]
    try:
        for worker in workers:
            worker.start()
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    started = last = time.perf_counter()
    remaining = len(tasks_list)
    try:
        while remaining:
            tick = time.perf_counter()
            try:
                message = results.get(timeout=5)
            except queue.Empty:  # is anybody still working?
                if not any(worker.is_alive() for worker in workers):
                    raise RuntimeError("the cutting processes ended without finishing") from None
                continue
            clock["wait"] += time.perf_counter() - tick
            if message[0] == "error":
                raise RuntimeError(f"cutting failed: {message[1]}")
            if message[0] == "task":
                remaining -= 1
                summary["frames"] += message[1]
                summary["frames_decoded"] += message[2]
                continue
            _, name, index, slots, too_small = message
            states[name][np.array(too_small, np.int64)] = 2
            summary["too_small"] += len(too_small)
            if index is not None:
                hold(name, slots, index)
                free.put(index)
            if time.perf_counter() - last > 60:
                last = time.perf_counter()
                save()
                log(f"{summary['crops']} of {todo} crops embedded, {summary['crops'] / (last - started):.0f} crops/s")
        if held_count:
            embed(held_count)
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.join(timeout=5)
            if worker.is_alive():
                worker.terminate()
        del views
        for block in blocks:
            try:
                block.close()
                block.unlink()
            except (OSError, BufferError):
                pass
        save()
    seconds = time.perf_counter() - started
    summary.update(seconds=round(seconds, 1), crops_per_second=round(summary["crops"] / max(seconds, 1e-9), 1),
                   frames_per_second=round(summary["frames"] / max(seconds, 1e-9), 1),
                   model_seconds=round(clock["model"], 1), waiting_for_crops_seconds=round(clock["wait"], 1))
    return summary


def load(out_dir: Path, camera: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(detection rows, unit vectors float16 (memory-mapped), state: 0 not done, 1 vector, 2 box too small)."""
    out_dir = Path(out_dir)
    return (np.load(out_dir / f"{camera}.rows.npy"), np.load(out_dir / f"{camera}.npy", mmap_mode="r"),
            np.load(out_dir / f"{camera}.state.npy"))

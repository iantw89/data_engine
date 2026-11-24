"""The crops of a set of detections: only their frames are decoded, many stretches side by side.

Each detection gives its box as the model sees it (384 x 128) and the mask of the other people in it
(``regions.crop_and_mask``). ``video.FrameFeed`` decodes the wanted frames from the key frame before each, in
``workers`` threads, and the crops of a frame are cut in the thread that decoded it (decoding and OpenCV release
the interpreter), so no full frame waits anywhere. The pixels are those of the sequential reader, byte for byte.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np

from .context import FrameContext
from .regions import INPUT_HW, crop_and_mask


def cut(workspace, scene, context: FrameContext, picked: np.ndarray, *, workers: int | None = None,
        log: Callable[[str], None] = print) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crops of ``picked`` ((n, >=2): camera index, detection row).

    Returns (images uint8 (n, 384, 128, 3) BGR, others uint8 (n, 384, 128), valid bool (n,)): ``valid`` is False
    where the box was too small to cut or its frame could not be read. ``workers``: decoding threads (default: the
    site's ``throughput.decoders``)."""
    from ..video import FrameFeed, times_lookup

    n = len(picked)
    images = np.zeros((n, INPUT_HW[0], INPUT_HW[1], 3), np.uint8)
    others = np.zeros((n, INPUT_HW[0], INPUT_HW[1]), np.uint8)
    valid = np.zeros(n, bool)
    started = time.time()
    of_frame: dict[tuple[str, int], np.ndarray] = {}  # (camera, native frame) -> positions in ``picked``
    wanted: dict[str, np.ndarray] = {}
    index_of = {camera.camera: camera.index for camera in scene.cameras}
    for camera in scene.cameras:
        mine = np.flatnonzero(picked[:, 0] == camera.index)
        if not len(mine):
            continue
        frame_of = camera.detections.frame_of_row[picked[mine, 1]]
        order = np.argsort(frame_of, kind="stable")
        mine, frame_of = mine[order], frame_of[order]
        frames, starts = np.unique(frame_of, return_index=True)
        for frame, part in zip(frames.tolist(), np.split(mine, starts[1:])):
            of_frame[(camera.camera, int(frame))] = part
        wanted[camera.camera] = frames

    def cut_frame(camera: str, frame: int, image: np.ndarray) -> int:
        done = 0
        for i in of_frame[(camera, frame)]:  # each position belongs to one frame: threads never write the same slot
            found = crop_and_mask(image, *context.people(index_of[camera], int(picked[i, 1])))
            if found is not None:
                images[i], others[i] = found
                valid[i] = True
                done += 1
        return done

    if workers is None:
        workers = int(workspace.site.values.get("throughput", {}).get("decoders", 12))
    with FrameFeed(workspace.dataset, times_lookup(workspace.path("frame_index")), wanted, workers=workers,
                   transform=cut_frame) as feed:
        frames = sum(1 for _ in feed)
    seconds = time.time() - started
    if n:
        log(f"{int(valid.sum())} crops of {frames} frames ({feed.decoded} decoded) cut in {seconds:.0f} s "
            f"({n / max(seconds, 1e-9):.0f} crops/s)")
    return images, others, valid


def save(path: Path, picked: np.ndarray, images: np.ndarray, others: np.ndarray, valid: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, picked=picked, images=images, others=others, valid=valid)
    temporary.replace(path)


def load(path: Path, picked: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The kept crops of exactly these detections, or None."""
    path = Path(path)
    if not path.is_file():
        return None
    with np.load(path) as data:
        if data["picked"].shape != picked.shape or not np.array_equal(data["picked"][:, :2], picked[:, :2]):
            return None
        return data["images"], data["others"], data["valid"]

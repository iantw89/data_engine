"""The training crops of a sample: one sequential decoding pass per camera.

Each detection gives its box as the model sees it (384 x 128) and the mask of the other people in it
(``regions.crop_and_mask``). Cameras are decoded side by side in threads (decoding releases the interpreter).
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from .context import FrameContext
from .regions import INPUT_HW, crop_and_mask


def cut(workspace, scene, context: FrameContext, picked: np.ndarray, *, workers: int = 7,
        log: Callable[[str], None] = print) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crops of ``picked`` ((n, >=2): camera index, detection row).

    Returns (images uint8 (n, 384, 128, 3) BGR, others uint8 (n, 384, 128), valid bool (n,)): ``valid`` is False
    where the box was too small to cut or its frame could not be read."""
    from ..reid import _frame_iterator

    n = len(picked)
    images = np.zeros((n, INPUT_HW[0], INPUT_HW[1], 3), np.uint8)
    others = np.zeros((n, INPUT_HW[0], INPUT_HW[1]), np.uint8)
    valid = np.zeros(n, bool)

    def one_camera(camera) -> str:
        started = time.time()
        mine = np.flatnonzero(picked[:, 0] == camera.index)
        if not len(mine):
            return ""
        frame_of = camera.detections.frame_of_row[picked[mine, 1]]
        order = np.argsort(frame_of, kind="stable")
        mine, frame_of = mine[order], frame_of[order]
        frames, starts = np.unique(frame_of, return_index=True)
        ends = np.append(starts[1:], len(mine))
        for (_, image), a, b in zip(_frame_iterator(workspace, camera.camera, frames), starts, ends):
            for i in mine[a:b]:
                found = crop_and_mask(image, *context.people(camera.index, int(picked[i, 1])))
                if found is not None:
                    images[i], others[i] = found
                    valid[i] = True
        return f"{camera.camera}: {int(valid[mine].sum())} crops of {len(frames)} frames in {time.time() - started:.0f} s"

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for line in pool.map(one_camera, scene.cameras):
            if line:
                log(line)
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

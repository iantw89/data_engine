"""A recording-specific metric on frozen fast-reid vectors, fitted in closed form on the engine's free labels (CPU).

    python experiments/part_appearance/linear_head.py golden --half 0 --out lin_g0 [--dim 256] [--shrink 0.3]
                                                      [--exclude ROWS.npz] [--round r017]   (as finetune_reid.py)

Training detections and labels are those of ``finetune_reid.py`` (trusted detections of the engine's identities;
only "same identity" is used here). The vectors (``reid_variants.py``: plain and noother) are centred, reduced to
``dim`` principal components and whitened by the within-identity covariance (shrunk towards its mean variance):
directions in which one person varies - pose, place, lighting - count less, the rest counts more.
No model is run: the engine could do this from its cached vectors in a few seconds per round.

Writes <scratch>/emb/<store>_<out>/<camera>.npz with ``plain`` and ``noother`` (transformed), for all crops.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import finetune_reid  # noqa: E402


def main() -> None:
    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    options = {sys.argv[i][2:]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
    workspace = arguments[0]
    store_name = options.get("name", workspace)
    half = int(options["half"]) if "half" in options else None
    dim, shrink = int(options.get("dim", 256)), float(options.get("shrink", 0.3))
    exclude = dict(np.load(options["exclude"])) if "exclude" in options else None
    finetune_reid.LABEL_ROUND = options.get("round")
    ws, scene = common.open_workspace(workspace)
    picked, ids, _ = finetune_reid.training_rows(ws, scene, workspace, store_name, half, exclude, 10 ** 9, 0)
    source = common.SCRATCH / "emb" / store_name
    data = {}
    for camera in scene.cameras:
        path = source / f"{camera.camera}.npz"
        if path.is_file():
            with np.load(path) as loaded:
                data[camera.index] = {"rows": loaded["rows"], "plain": loaded["plain"].astype(np.float32),
                                      "noother": loaded["noother"].astype(np.float32)}
    started = time.process_time()

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)

    train, labels = [], []
    for camera_index, entry in data.items():
        mine = picked[picked[:, 0] == camera_index]
        slot = {int(r): i for i, r in enumerate(entry["rows"])}
        index = np.array([slot[int(r)] for r in mine[:, 1] if int(r) in slot], np.int64)
        label = np.array([i for r, i in zip(mine[:, 1], mine[:, 2]) if int(r) in slot])
        for key in ("plain", "noother"):
            train.append(unit(entry[key][index])), labels.append(label)
    x, y = np.concatenate(train), np.concatenate(labels)
    mean = x.mean(axis=0)
    _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
    basis = vt[:dim].T
    z = (x - mean) @ basis
    within = np.zeros((dim, dim))
    for label in np.unique(y):
        mine = z[y == label]
        if len(mine) >= 2:
            centred = mine - mine.mean(axis=0)
            within += centred.T @ centred
    within /= len(z)
    within = (1 - shrink) * within + shrink * np.trace(within) / dim * np.eye(dim)
    values, vectors = np.linalg.eigh(within)
    whiten = vectors @ np.diag(1.0 / np.sqrt(np.maximum(values, 1e-9))) @ vectors.T
    transform = basis @ whiten
    seconds = time.process_time() - started
    target = common.SCRATCH / "emb" / f"{store_name}_{options['out']}"
    target.mkdir(parents=True, exist_ok=True)
    for camera_index, entry in data.items():
        np.savez(target / f"{scene.cameras[camera_index].camera}.npz", rows=entry["rows"],
                 plain=((unit(entry["plain"]) - mean) @ transform).astype(np.float16),
                 noother=((unit(entry["noother"]) - mean) @ transform).astype(np.float16))
    print(f"fitted on {len(x)} vectors of {len(np.unique(y))} identities in {seconds:.1f} CPU s -> {target}")


if __name__ == "__main__":
    main()

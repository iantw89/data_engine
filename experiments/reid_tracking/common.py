"""Shared by the experiment on appearance (re-id) inside the two trackers that run before the solve.

Not a script. Everything is read from the golden workspace; outputs go to ``C:\\data_engine_data\\_scratch\\reid_tracking``.
Nothing here changes a production setting: the variants are run by this experiment's own copies of the tracking loop.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from data_engine.config import RECIPE  # noqa: E402
from data_engine.solve.scene import load_scene  # noqa: E402
from data_engine.workspace import Workspace  # noqa: E402

SCRATCH = Path("C:/data_engine_data/_scratch/reid_tracking")
GOLDEN = "golden_20250505071549_20250505080000@first600s"
LABELS = Path(r"C:\Users\iantw\git\data_management\data\labels")
G0 = Path("C:/data_engine_data/_scratch/reid_finetune/models/g0/model.pt")  # fine-tuned on golden's first 300 s
MODELS = ("general_plain", "general_blank", "g0_blank")  # embedding sets: model, and whether the other people are blanked
DIM = 2048
HALF = 3054  # sync instant where the second half starts (experiments/autofit, experiments/reid_finetune: dev half = t < 3054)
FIRST_END = 2400  # the "first" window is sync t < 2400 (240 s): the stretch every camera had vectors for when the
#                   GPU was taken by another job on 2026-11-23 (the fine-tuned model has SEEN this stretch)


def open_golden():
    ws = Workspace(GOLDEN)
    return ws, load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)


def slots(scene) -> tuple[np.ndarray, list[np.ndarray]]:
    """Every kept detection gets a slot. Returns (picked (n, 2): camera index, row; slot_of per camera (rows,) or -1)."""
    picked, slot_of, n = [], [], 0
    for camera in scene.cameras:
        rows = np.flatnonzero(camera.kept)
        table = np.full(len(camera.kept), -1, np.int64)
        table[rows] = n + np.arange(len(rows))
        slot_of.append(table)
        picked.append(np.column_stack([np.full(len(rows), camera.index), rows]))
        n += len(rows)
    return np.concatenate(picked), slot_of


def embeddings(name: str, mode: str = "r"):
    """(n, 2048) float16 unit vectors of every slot (zeros where ``valid`` is False)."""
    return np.load(SCRATCH / "emb" / f"{name}.npy", mmap_mode=mode)


def valid_slots() -> np.ndarray:
    return np.load(SCRATCH / "emb" / "valid.npy")

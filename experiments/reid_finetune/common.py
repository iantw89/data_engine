"""Shared by the experiments on the recording-specific ReID model (``src/data_engine/reid_finetune``).

Not a script. Outputs go to ``C:\\data_engine_data\\_scratch\\reid_finetune``; the workspaces are only read (the
engine database through a copy).
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from data_engine.config import RECIPE  # noqa: E402
from data_engine.solve.scene import load_scene  # noqa: E402
from data_engine.workspace import Workspace  # noqa: E402

SCRATCH = Path("C:/data_engine_data/_scratch/reid_finetune")
WORKSPACES = {"golden": "golden_20250505071549_20250505080000@first600s", "felix": "felix_20251223173052_20251223183103"}


def open_workspace(name: str):
    ws = Workspace(WORKSPACES.get(name, name))
    return ws, load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)


def database_copy(ws: Workspace, tag: str) -> Path:
    """A scratch copy of the workspace's engine database, taken through a read-only connection."""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    target_path = SCRATCH / f"_db_{tag}.sqlite3"
    target_path.unlink(missing_ok=True)
    source = sqlite3.connect(f"file:{ws.path('engine.sqlite3')}?mode=ro", uri=True)
    target = sqlite3.connect(str(target_path))
    source.backup(target)
    source.close(), target.close()
    return target_path


def options(argv: list[str]) -> tuple[list[str], dict[str, str]]:
    positional = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or not argv[i - 1].startswith("--"))]
    named = {argv[i][2:]: argv[i + 1] for i in range(len(argv) - 1) if argv[i].startswith("--")}
    return positional, named

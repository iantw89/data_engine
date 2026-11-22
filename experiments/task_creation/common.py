"""Shared helpers of the task-creation replays (read-only on the workspaces). Not a script.

The felix workspace is only read: its scene (detections, tracklets, alignment) and its stored rounds through
files, its engine database through a scratch copy taken with a read-only connection. Everything written goes to
``C:\\data_engine_data\\_scratch\\task_creation`` (``SCRATCH``).
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from data_engine.config import RECIPE  # noqa: E402
from data_engine.solve.scene import Scene, load_scene  # noqa: E402
from data_engine.workspace import Workspace  # noqa: E402

SCRATCH = Path(r"C:\data_engine_data\_scratch\task_creation")
FELIX = "felix_20251223173052_20251223183103"


def open_scene(dataset: str = FELIX) -> tuple[Workspace, Scene]:
    """The workspace's scene without rays. The engine database is never opened (``database_copy`` instead)."""
    workspace = Workspace(dataset)
    workspace.__dict__["db"] = None  # a guard: nothing here may open the real database
    return workspace, load_scene(workspace, joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)


def database_copy(dataset: str = FELIX, *, fresh: bool = False) -> Path:
    """Path of a scratch copy of the workspace's engine database, taken through a read-only connection."""
    target_path = SCRATCH / f"db_{dataset.split('_')[0]}.sqlite3"
    if fresh or not target_path.is_file():
        SCRATCH.mkdir(parents=True, exist_ok=True)
        source = sqlite3.connect(f"file:{Workspace(dataset).path('engine.sqlite3')}?mode=ro", uri=True)
        target = sqlite3.connect(str(target_path))
        source.backup(target)
        target.close(), source.close()
    return target_path


def read_only(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def tasks(connection: sqlite3.Connection) -> list[dict]:
    out = []
    for row in connection.execute("select * from tasks order by id"):
        task = dict(row)
        task["payload"] = json.loads(task["payload"]) if task["payload"] else {}
        task["answer"] = json.loads(task["answer"]) if task["answer"] else None
        out.append(task)
    return out


def unknowns_open_after(connection: sqlite3.Connection, round_number: int) -> list[dict]:
    """The unknowns that were open when the tasks of ``round_number`` were chosen: opened by then and not closed
    by then. An unknown that was closed in that round and came back later keeps its first ``opened_round`` and
    cannot be told from one that stayed open (felix round 18: 18 too many, of 622)."""
    out = []
    for row in connection.execute(
            "select * from unknowns where opened_round <= ? and (closed_round is null or closed_round > ?) "
            "order by severity desc, id", (round_number, round_number)):
        unknown = dict(row)
        unknown["detail"] = json.loads(unknown["detail"]) if unknown["detail"] else {}
        out.append(unknown)
    return out


def write_report(name: str, lines: list[str]) -> None:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    (SCRATCH / name).write_text(text, encoding="utf-8")
    print(text)

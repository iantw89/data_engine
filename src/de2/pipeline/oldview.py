"""The old engine's stage code, called on a pipeline workspace's ``inputs/`` (read-only use of ``src/data_engine``).

The old stages take a ``Context`` whose ``workspace`` is an old ``data_engine.workspace.Workspace``. ``OldView`` is one
rooted at ``inputs/`` (``dataset.json``, ``frame_index/``, ``tracklets/``, ``calibration/``, ``alignment/`` sit there in
the old layout) whose detection store is the one ``source.json`` names (read in place, never copied), and which has no
engine database: anything that would open ``engine.sqlite3`` raises. ``OldContext`` logs to the pipeline stage log.
"""
from __future__ import annotations

from functools import cached_property
from pathlib import Path

from data_engine.workspace import Workspace as _OldWorkspace


class NoEngineDatabase(RuntimeError):
    pass


class OldView(_OldWorkspace):
    def __init__(self, dataset_id: str, inputs: Path, store: Path | None):
        super().__init__(dataset_id, root=inputs)
        self._store = Path(store) if store is not None else None

    @property
    def detections_dir(self) -> Path:
        if self._store is None:
            raise FileNotFoundError("no detection store yet (detect stage)")
        return self._store

    @cached_property
    def db(self):
        raise NoEngineDatabase("a pipeline workspace has no engine database")


class OldContext:
    """What the old stage functions use of ``data_engine.engine.Context``."""

    def __init__(self, p, stage: str, store: Path | None = None):
        self.p = p
        self.stage = stage
        self.round = 0
        self.workspace = OldView(p.dataset, p.inputs, store)

    @property
    def db(self):
        raise NoEngineDatabase("a pipeline workspace has no engine database")

    def log(self, message: str, level: str = "info") -> None:
        self.p.log(self.stage, (f"{level.upper()}: " if level != "info" else "") + str(message))

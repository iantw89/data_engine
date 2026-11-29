"""Where a de2 workspace keeps its files (docs/REDESIGN.md, section 2)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

DATA_ROOT = Path(os.environ.get("DE2_DATA_ROOT", r"C:\data_engine_data\_next"))
OLD_DATA_ROOT = Path(os.environ.get("DE2_OLD_DATA_ROOT", r"C:\data_engine_data"))


@dataclass(frozen=True)
class Workspace:
    dataset: str
    root: Path

    @classmethod
    def of(cls, dataset: str, data_root: Path | None = None) -> "Workspace":
        return cls(dataset, Path(data_root or DATA_ROOT) / dataset)

    @property
    def source_json(self) -> Path:
        return self.root / "source.json"

    @property
    def arrays(self) -> Path:
        return self.root / "arrays"

    @property
    def det_npz(self) -> Path:
        return self.arrays / "det.npz"

    @property
    def tracklet_of_npy(self) -> Path:
        return self.arrays / "tracklet_of.npy"

    @property
    def flags_npy(self) -> Path:
        return self.arrays / "flags.npy"

    @property
    def db(self) -> Path:
        return self.root / "state.sqlite3"

    @property
    def imported(self) -> Path:
        return self.root / "import"

    @property
    def cache(self) -> Path:
        return self.root / "cache"

    def source(self) -> dict:
        return json.loads(self.source_json.read_text(encoding="utf-8"))

    def make(self) -> None:
        for d in (self.root, self.arrays, self.imported, self.cache):
            d.mkdir(parents=True, exist_ok=True)


def datasets(data_root: Path | None = None) -> list[str]:
    """The recordings with a state that people may work on: a workspace the pipeline is still preparing (its warm
    stage not finished, ``de2.pipeline.is_ready``) is left out; ``preparing`` lists those."""
    from .pipeline.core import is_ready
    root = Path(data_root or DATA_ROOT)
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "state.sqlite3").exists() and is_ready(p))


def preparing(data_root: Path | None = None) -> list[str]:
    """Recordings the pipeline is preparing (``de2.pipeline``): shown to admins only, with the stage and progress."""
    from .pipeline.core import is_ready
    root = Path(data_root or DATA_ROOT)
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "pipeline" / "options.json").is_file() and not is_ready(p))

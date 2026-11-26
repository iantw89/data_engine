r"""A frozen copy of what a solve reads, so that rounds started meanwhile do not change it under a measurement.

    python experiments/windowed_resolve/snapshot.py DATASET

Copies into ``C:\data_engine_data\_scratch\windowed_resolve\snapshots\DATASET``: dataset.json, alignment,
calibration, the current detections (``detections/raw`` and ``pose_model.json``), tracklets, Autofit's evidence, manifests,
the kept association (``solve_state``) and the database (through SQLite's backup, read-only on the source).
"""
from __future__ import annotations

import shutil
import sqlite3
import sys
from pathlib import Path

SOURCE_ROOT = Path("C:/data_engine_data")
TARGET_ROOT = Path("C:/data_engine_data/_scratch/windowed_resolve/snapshots")


def main(dataset: str) -> None:
    source, target = SOURCE_ROOT / dataset, TARGET_ROOT / dataset
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for name in ("alignment", "calibration", "tracklets", "manifests", "solve_state", "frame_index"):
        if (source / name).is_dir():
            shutil.copytree(source / name, target / name)
    # of the evidence, only what the solve reads (Autofit's tracks); not the re-identification crops
    shutil.copytree(source / "evidence" / "autofit", target / "evidence" / "autofit", ignore=shutil.ignore_patterns("_parity"))
    (target / "detections").mkdir()
    shutil.copytree(source / "detections" / "raw", target / "detections" / "raw")
    for name in ("pose_model.json",):
        if (source / "detections" / name).is_file():
            shutil.copy2(source / "detections" / name, target / "detections" / name)
    shutil.copy2(source / "dataset.json", target / "dataset.json")
    (target / "logs").mkdir()
    live = sqlite3.connect(f"file:{source / 'engine.sqlite3'}?mode=ro", uri=True)
    mine = sqlite3.connect(str(target / "engine.sqlite3"))
    live.backup(mine)
    live.close(), mine.close()
    print(f"snapshot of {dataset} in {target}")


if __name__ == "__main__":
    main(sys.argv[1])

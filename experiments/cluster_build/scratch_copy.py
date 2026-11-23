"""A scratch copy of a workspace in which the "build a person" screens can be tried without touching the original.

    python experiments/cluster_build/scratch_copy.py [DATASET]            # default: the felix hour
    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\cluster_build\\site_scratch.json
    python -m data_engine.cli cluster-index DATASET                       # the index, written into the copy
    python -c "from data_engine.web.app import serve; serve('127.0.0.1', 8612)"   # the screens, on the copy

Copied: the engine database (through a read-only connection), detections, tracklets, alignment, calibration, frame
index, manifests, recovered poses, the recording's model, the crop store and the latest solved round. Videos are
read where the dataset says they are. ``site_scratch.json`` points the data root at the copy and the sibling
repositories at their real places (a git worktree is not next to them).

This is how the screens were checked on 2026-11-22 (REPORT.md): nothing was answered in the live workspace.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from pathlib import Path

LIVE = Path("C:/data_engine_data")
SCRATCH = Path("C:/data_engine_data/_scratch/cluster_build")
GIT = Path("C:/Users/iantw/git")


def main() -> None:
    dataset = sys.argv[1] if len(sys.argv) > 1 else "felix_20251223173052_20251223183103"
    source, target = LIVE / dataset, SCRATCH / "data_root" / dataset
    target.mkdir(parents=True, exist_ok=True)
    for name in ("frame_index", "detections", "tracklets", "manifests", "calibration", "alignment", "recovered", "reid_finetune"):
        if (source / name).is_dir() and not (target / name).exists():
            shutil.copytree(source / name, target / name)
    shutil.copy2(source / "dataset.json", target / "dataset.json")
    solved = sorted(path.parent for path in (source / "rounds").glob("r[0-9]*/solution.npz"))[-1]
    if not (target / "rounds" / solved.name).exists():
        shutil.copytree(solved, target / "rounds" / solved.name)
    if (source / "evidence" / "reid_crops").is_dir() and not (target / "evidence" / "reid_crops").exists():
        shutil.copytree(source / "evidence" / "reid_crops", target / "evidence" / "reid_crops")
    (target / "logs").mkdir(exist_ok=True)
    database = target / "engine.sqlite3"
    database.unlink(missing_ok=True)
    live = sqlite3.connect(f"file:{source / 'engine.sqlite3'}?mode=ro", uri=True)
    copy = sqlite3.connect(str(database))
    live.backup(copy)
    live.close(), copy.close()
    venv = lambda repo: str(GIT / repo / ".venv" / "Scripts" / "python.exe")  # noqa: E731
    site = {
        "data_root": str(SCRATCH / "data_root"),
        "repos": {"data_management": str(GIT / "data_management"), "cvat_labeling": str(GIT / "cvat_labeling"),
                  "autofit": str(GIT / "Autofit"), "fast_reid": str(GIT / "fast-reid")},
        "interpreters": {"engine": venv("data_engine"), "data_management": venv("data_management"), "autofit": venv("Autofit")},
        "models": {"reid_fastreid": str(GIT / "fast-reid" / "pretrained_download" / "msmt_sbs_R50.pth")},
    }
    (SCRATCH / "site_scratch.json").write_text(json.dumps(site, indent=1), encoding="utf-8")
    print(f"copy of {dataset} (round {solved.name}) in {target}; site file {SCRATCH / 'site_scratch.json'}")


if __name__ == "__main__":
    main()

"""Cut the crops the experiments work on into a scratch crop store (one decoding pass per camera, CPU).

    python experiments/part_appearance/extract_crops.py golden            # every detection that has a cached
                                                                          # fast-reid embedding (labelled frames)
    python experiments/part_appearance/extract_crops.py felix ROWS.npz    # rows listed per camera in ROWS.npz
                                                                          # (keys = camera ids), into crops/felix
    optional: --name NAME (store directory under crops/, default the workspace name), --workers N (default 7)

Output: C:\\data_engine_data\\_scratch\\part_appearance\\crops\\<name>\\<camera>.{bin,npz}. Read-only on the workspace.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402


def job(args) -> str:
    workspace, camera_index, rows, directory = args
    ws, scene = common.open_workspace(workspace)
    lines = []
    common.extract_crops(ws, scene, camera_index, rows, Path(directory), lines.append)
    return lines[-1] if lines else ""


def main() -> None:
    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    options = {sys.argv[i][2:]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
    workspace = arguments[0]
    name = options.get("name", workspace)
    directory = common.SCRATCH / "crops" / name
    ws, scene = common.open_workspace(workspace)
    jobs = []
    if len(arguments) > 1:
        with np.load(arguments[1]) as wanted:
            for camera in scene.cameras:
                if camera.camera in wanted.files and len(wanted[camera.camera]):
                    jobs.append((workspace, camera.index, wanted[camera.camera].astype(np.int64), str(directory)))
    else:
        from data_engine import reid
        for camera in scene.cameras:
            rows, _ = reid.load_embeddings(common.GOLDEN_EMBEDDINGS, camera.camera)
            jobs.append((workspace, camera.index, rows.astype(np.int64), str(directory)))
    started = time.time()
    with ProcessPoolExecutor(max_workers=int(options.get("workers", 7))) as pool:
        for line in pool.map(job, jobs):
            print(line, flush=True)
    print(f"done in {time.time() - started:.0f} s -> {directory}")


if __name__ == "__main__":
    main()

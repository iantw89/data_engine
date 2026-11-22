"""What KPR needs besides the crops: the target's keypoints and the keypoints of the other people in each crop.

    python experiments/part_appearance/kpr_export.py golden
    python experiments/part_appearance/kpr_export.py felix [--rows <scratch>\\felix_rows_judged.npz]

Runs in the engine's environment (it reads the scene); ``kpr_embed.py`` then runs in KPR's own environment and
reads only the crop store and this file. Writes <scratch>/kpr_in/<store>/<camera>.npz:
    rows       detection rows (those of the crop store, or of ``--rows``)
    box        (n, 4)      the detection box, native pixels
    keypoints  (n, 17, 3)  the target's COCO-17 keypoints: x, y (native pixels), heatmap peak
    neg_start  (n + 1,)    the other people of row i are neg_keypoints[neg_start[i]:neg_start[i + 1]]
    neg_keypoints (m, 17, 3)  keypoints of the other kept detections of the frame whose box touches the row's box
                           widened by 12% (the same "others" as ``parts.py`` and ``reid_variants.py`` use)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
from context import FrameContext  # noqa: E402


def main() -> None:
    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    options = {sys.argv[i][2:]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
    workspace = arguments[0]
    store_name = options.get("name", workspace)
    only = dict(np.load(options["rows"])) if "rows" in options else None
    ws, scene = common.open_workspace(workspace)
    context = FrameContext(scene)
    target = common.SCRATCH / "kpr_in" / store_name
    target.mkdir(parents=True, exist_ok=True)
    for camera in scene.cameras:
        if not (common.SCRATCH / "crops" / store_name / f"{camera.camera}.npz").is_file():
            continue
        store = common.CropStore(common.SCRATCH / "crops" / store_name, camera.camera)
        rows = store.rows
        if only is not None:
            rows = rows[np.isin(rows, only.get(camera.camera, np.zeros(0, np.int64)))]
        detections = camera.detections
        negatives, start = [], [0]
        for row in rows:
            others = context.overlappers(camera.index, int(row))
            negatives.append(detections.keypoints[others])
            start.append(start[-1] + len(others))
        np.savez(target / f"{camera.camera}.npz", rows=rows, box=detections.boxes[rows, :4].astype(np.float32),
                 keypoints=detections.keypoints[rows].astype(np.float32), neg_start=np.array(start, np.int64),
                 neg_keypoints=(np.concatenate(negatives) if negatives else np.zeros((0, 17, 3))).astype(np.float32))
        print(f"{camera.camera}: {len(rows)} crops, {start[-1]} other skeletons "
              f"({np.mean(np.diff(start) > 0) * 100:.0f}% of the crops have at least one)", flush=True)


if __name__ == "__main__":
    main()

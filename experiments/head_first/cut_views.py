"""Border-cut detections in the 3D tracks (felix): how much of the 3D rests on them?

    python experiments/head_first/cut_views.py [felix|golden]

The owner sees many detections cut by the image border into which the pose model fits a whole skeleton. For the latest
round's ``tracks3d.npz``: how many measured 3D joints use a border-cut view (``used`` bitmask), and the worst used-view
reprojection residual of joints with and without such a view (a joint measured from more views tends to have a larger
worst residual, so this is an indication, not a test). Writes <scratch>/report_cut_views_<name>.txt.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "felix"
    table = common.detection_table(name)
    ws, scene = common.open_scene(name)
    directory = common.round_dirs(name)[-1]
    with np.load(directory / "tracks3d.npz") as tr:
        rows, used, residual = tr["rows"], tr["used"], tr["residual"]
        cams = [str(c) for c in tr["cameras"]]
    cut = np.zeros(rows.shape, bool)
    for j, camera_name in enumerate(cams):
        c = scene.camera_index(camera_name)
        sel = np.flatnonzero(table["cam"] == c)
        lookup = np.full(len(scene.cameras[c].kept), -1, np.int64)
        lookup[table["row"][sel]] = sel
        present = rows[:, j] >= 0
        index = lookup[rows[present, j]]
        flag = np.zeros(int(present.sum()), bool)
        flag[index >= 0] = table["cut"][index[index >= 0]]
        cut[present, j] = flag
    bits = np.array([1 << j for j in range(len(cams))])
    uses_cut = np.zeros(used.shape, bool)
    contributes = np.zeros(rows.shape, bool)
    for j in range(len(cams)):
        uses_cut |= ((used & bits[j]) > 0) & cut[:, j:j + 1]
        contributes[:, j] = ((used & bits[j]) > 0).any(axis=1)
    measured = used > 0
    lines = [f"# Border-cut views in the 3D tracks ({name}, {directory.name})", "",
             f"Measured 3D joints: {int(measured.sum()):,}; using a border-cut view: {int((uses_cut & measured).sum()):,} "
             f"({100 * (uses_cut & measured).sum() / measured.sum():.1f}%).",
             f"Border-cut detections in the tracks: {int(cut.sum()):,}; contributing to at least one joint: {int((cut & contributes).sum()):,}.",
             f"Worst used-view residual (px, 1280 scale), joints using a cut view: median {np.nanmedian(residual[uses_cut & measured]):.2f}, "
             f"p90 {np.nanpercentile(residual[uses_cut & measured], 90):.2f}; joints without: median "
             f"{np.nanmedian(residual[~uses_cut & measured]):.2f}, p90 {np.nanpercentile(residual[~uses_cut & measured], 90):.2f}."]
    common.write_report(f"report_cut_views_{name}.txt", lines)


if __name__ == "__main__":
    main()

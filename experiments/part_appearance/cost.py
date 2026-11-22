"""CPU cost of the part-colour descriptor and of comparisons (single thread).

    python experiments/part_appearance/cost.py

Times 1,000 golden crops: JPEG decode of the stored crop (the engine would cut the crop from a decoded frame
instead), part regions + occlusion masks, histograms; then one two-candidate decision (query against two galleries
of six crops) and one change score.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import change  # noqa: E402
import common  # noqa: E402
import descriptors as D  # noqa: E402
import parts  # noqa: E402
from context import FrameContext  # noqa: E402

import cv2  # noqa: E402

cv2.setNumThreads(1)
ws, scene = common.open_workspace("golden")
context = FrameContext(scene, common.latest_round_file(ws, "tracks3d.npz"))
camera = scene.cameras[2]
size = common.image_sizes(scene)[camera.index]
store = common.CropStore(common.SCRATCH / "crops" / "golden", camera.camera)
rows = store.rows[np.random.default_rng(0).choice(len(store.rows), 1000, replace=False)]
spent = {"decode stored JPEG": 0.0, "who else is in the frame": 0.0, "part regions and occlusion masks": 0.0, "histograms": 0.0}
for row in rows:
    t0 = time.perf_counter()
    image, geometry = store.image(row)
    t1 = time.perf_counter()
    me, others = context.people(camera.index, int(row))
    t2 = time.perf_counter()
    found = parts.analyse(image, geometry, me, others, size)
    t3 = time.perf_counter()
    parts.describe(found)
    t4 = time.perf_counter()
    for name, value in zip(spent, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
        spent[name] += value
for name, value in spent.items():
    print(f"{name}: {value:.2f} ms per crop")
print(f"descriptor in all (without the JPEG decode): {sum(v for k, v in spent.items() if 'JPEG' not in k):.2f} ms per crop "
      "(all three occlusion modes; one mode is cheaper)")
table = D.PartTable(scene, "golden", "occ3d")
kernel = D.smooth_kernel(0.7)
rows = np.sort(rows)
t0 = time.perf_counter()
n = 0
for i in range(0, 980, 13):
    query = D.pool(*table.get(camera.index, rows[i:i + 1]), kernel)
    candidates = [D.pool(*table.get(camera.index, rows[i + 1:i + 7]), kernel), D.pool(*table.get(camera.index, rows[i + 7:i + 13]), kernel)]
    D.part_similarity(query, candidates)
    n += 1
print(f"two-candidate decision (query + two galleries of six crops, from stored histograms): {1000 * (time.perf_counter() - t0) / n:.2f} ms")
scorer = change.PartScorer(table)
t0 = time.perf_counter()
change.boundary_scores(scorer, camera.index, rows[:300], 3)
print(f"change score: {1000 * (time.perf_counter() - t0) / 299:.2f} ms per boundary (k = 3)")
t0 = time.perf_counter()
change.segment_guess([scorer], [1.0], camera.index, rows[:300])
print(f"one change guess for a stretch of 300 detections: {1000 * (time.perf_counter() - t0):.0f} ms")
print(f"storage: {parts.N_PARTS} x {parts.HIST} bins per detection (sparse; {table.hist[camera.index].nbytes / len(table.hist[camera.index]) / 1024:.1f} KB raw, "
      "about 0.6 KB compressed)")

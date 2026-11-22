"""Part colour descriptors of every crop of a crop store (CPU, one process per camera).

    python experiments/part_appearance/describe.py golden [--name STORE] [--workers 7]

Reads   <scratch>/crops/<STORE>/<camera>.{bin,npz}  (``extract_crops.py``)
Writes  <scratch>/desc/<STORE>/<camera>.npz:
    rows                      detection rows
    hist_<mode>   (N, 7, 294) uint16  Lab colour histogram of each part's own pixels, per occlusion mode
                                      (plain / occ2d / occ3d, see ``parts.py``)
    mean_<mode>   (N, 7, 3)   float32 mean Lab colour of the part
    share_<mode>  (N, 7)      float32 share of the part's region that is the person's own
    box_hist      (N, 3, 294) uint16  histograms of three horizontal stripes of the plain box (no pose)
    seconds                   CPU seconds spent describing (decode + regions + histograms)
Depth order for "occ3d" comes from the workspace's latest ``tracks3d.npz`` (the engine's own tracks).
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import parts  # noqa: E402
from context import FrameContext  # noqa: E402


def job(args) -> str:
    workspace, store_name, camera_index = args
    ws, scene = common.open_workspace(workspace)
    camera = scene.cameras[camera_index]
    path = common.SCRATCH / "crops" / store_name / f"{camera.camera}.npz"
    if not path.is_file():
        return f"{camera.camera}: no crops"
    store = common.CropStore(common.SCRATCH / "crops" / store_name, camera.camera)
    context = FrameContext(scene, common.latest_round_file(ws, "tracks3d.npz"))
    size = common.image_sizes(scene)[camera_index]
    n = len(store.rows)
    out = {f"hist_{mode}": np.zeros((n, parts.N_PARTS, parts.HIST), np.uint16) for mode in parts.MODES}
    out.update({f"mean_{mode}": np.zeros((n, parts.N_PARTS, 3), np.float32) for mode in parts.MODES})
    out.update({f"share_{mode}": np.zeros((n, parts.N_PARTS), np.float32) for mode in parts.MODES})
    box_hist = np.zeros((n, 3, parts.HIST), np.uint16)
    started = time.process_time()
    for i, row in enumerate(store.rows):
        image, geometry = store.image(row)
        me, others = context.people(camera_index, int(row))
        found = parts.analyse(image, geometry, me, others, size)
        described = parts.describe(found)
        for mode in parts.MODES:
            out[f"hist_{mode}"][i] = np.minimum(described[mode]["hist"], 65535)
            out[f"mean_{mode}"][i] = described[mode]["mean"]
            out[f"share_{mode}"][i] = described[mode]["share"]
        box_hist[i] = np.minimum(parts.box_histograms(found["image"], found["transform"], me.box), 65535)
    seconds = time.process_time() - started
    target = common.SCRATCH / "desc" / store_name
    target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target / f"{camera.camera}.tmp.npz", rows=store.rows, box_hist=box_hist, seconds=seconds, **out)
    (target / f"{camera.camera}.tmp.npz").replace(target / f"{camera.camera}.npz")
    return f"{camera.camera}: {n} crops described in {seconds:.0f} CPU s ({1000 * seconds / max(n, 1):.1f} ms per crop)"


def main() -> None:
    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    options = {sys.argv[i][2:]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
    workspace = arguments[0]
    store_name = options.get("name", workspace)
    _, scene = common.open_workspace(workspace)
    with ProcessPoolExecutor(max_workers=int(options.get("workers", 7))) as pool:
        for line in pool.map(job, [(workspace, store_name, camera.index) for camera in scene.cameras]):
            print(line, flush=True)


if __name__ == "__main__":
    main()

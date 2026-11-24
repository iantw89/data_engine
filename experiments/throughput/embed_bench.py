"""The pass that embeds every kept detection: how fast, and are the vectors the earlier ones?

    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\throughput\\site.json
    python experiments/throughput/embed_bench.py cut [FRAMES] [--decoders N]        decode and cut only (no GPU)
    python experiments/throughput/embed_bench.py embed [FRAMES] [--half] [--batch N] [--processes N] [--cpu]
    python experiments/throughput/embed_bench.py check                               against experiments/reid_tracking

``FRAMES``: wanted frames per camera (default 300; 0 = the whole recording). Golden's scratch copy. ``embed`` uses
the generic fast-reid model on crops with the other people blanked, no 3D tracks (the "general_blank" set of
``experiments/reid_tracking``), into ``<scratch>/embed/<name>``; ``check`` compares those vectors with that
experiment's (``C:\\data_engine_data\\_scratch\\reid_tracking\\emb``).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
SCRATCH = Path("C:/data_engine_data/_scratch/throughput")
GOLDEN = "golden_20250505071549_20250505080000@first600s"
EARLIER = Path("C:/data_engine_data/_scratch/reid_tracking/emb")


def option(name: str, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def open_scene():
    from data_engine.config import RECIPE
    from data_engine.solve.scene import load_scene
    from data_engine.workspace import Workspace

    workspace = Workspace(GOLDEN)
    return workspace, load_scene(workspace, joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)


def main() -> None:
    command = sys.argv[1]
    numbers = [value for value in sys.argv[2:] if value.isdigit()
               and sys.argv[sys.argv.index(value) - 1] not in ("--batch", "--decoders", "--processes")]
    frames = int(numbers[0]) if numbers else 300
    decoders = int(option("--decoders", 12))
    workspace, scene = open_scene()
    if command == "cut":
        from data_engine.reid_finetune.context import FrameContext
        from data_engine.reid_finetune.regions import crop_and_mask
        from data_engine.video import FrameFeed, times_lookup

        context = FrameContext(scene, None)
        wanted, of_frame = {}, {}
        for camera in scene.cameras:
            rows = np.flatnonzero(camera.kept)
            frame_of = camera.detections.frame_of_row[rows]
            found, starts = np.unique(frame_of, return_index=True)
            parts = np.split(rows, starts[1:])
            if frames:
                found, parts = found[:frames], parts[:frames]
            wanted[camera.camera] = found
            of_frame.update({(camera.camera, int(frame)): (camera.index, part) for frame, part in zip(found.tolist(), parts)})
        for label, transform in (("decode only", lambda name, frame, image: 0),
                                 ("decode and cut", lambda name, frame, image: sum(
                                     crop_and_mask(image, *context.people(of_frame[(name, frame)][0], int(row))) is not None
                                     for row in of_frame[(name, frame)][1]))):
            started = time.perf_counter()
            with FrameFeed(workspace.dataset, times_lookup(workspace.path("frame_index")), wanted, workers=decoders,
                           queue_items=64, transform=transform) as feed:
                count, crops = 0, 0
                for _, _, cut in feed:
                    count, crops = count + 1, crops + cut
            seconds = time.perf_counter() - started
            print(json.dumps({"what": label, "decoders": decoders, "frames": count, "frames_decoded": feed.decoded, "crops": crops,
                              "seconds": round(seconds, 1), "frames_per_second": round(count / seconds, 1),
                              "crops_per_second": round(crops / seconds, 1)}))
    elif command == "embed":
        from data_engine.reid_finetune import dense, train

        half, batch = "--half" in sys.argv, int(option("--batch", 256))
        name = f"general_blank_{'half' if half else 'full'}"
        if "--cpu" in sys.argv:  # no model at all: how fast do crops arrive? (a stand-in that only averages)
            import torch

            class Mean(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.one = torch.nn.Parameter(torch.ones(1))

                def forward(self, x):
                    return x[:, :, ::8, ::8].mean(dim=(1, 2, 3))[:, None].repeat(1, dense.DIM) * self.one
            model, name = Mean().eval(), "no_model"
            if "--on-gpu" in sys.argv:  # the stand-in on the GPU: uploads and blanking as in the real pass
                model = model.cuda()
        else:
            model = train.base_model(workspace, "cuda").eval()
        result = dense.embed_all(workspace, scene, model, SCRATCH / "embed" / name, blank=True, tracks3d=None, batch=batch,
                                 half=half, processes=int(option("--processes", 8)), frame_limit=frames or None)
        print(json.dumps({"set": name, **result}))
    elif command == "check":
        from data_engine.reid_finetune import dense

        picked, valid = np.load(EARLIER / "picked.npy"), np.load(EARLIER / "valid.npy")
        earlier = np.load(EARLIER / "general_blank.npy", mmap_mode="r")
        for name in ("general_blank_full", "general_blank_half"):
            if not (SCRATCH / "embed" / name).is_dir():
                continue
            compared, worst, lowest = 0, 0.0, 1.0
            for camera in scene.cameras:
                rows, vectors, state = dense.load(SCRATCH / "embed" / name, camera.camera)
                slot = np.full(len(camera.kept), -1, np.int64)
                mine = np.flatnonzero(picked[:, 0] == camera.index)
                slot[picked[mine, 1]] = mine
                both = np.flatnonzero((state == 1) & (slot[rows] >= 0) & valid[np.maximum(slot[rows], 0)])
                if not len(both):
                    continue
                a = np.asarray(vectors[both], np.float32)
                b = np.asarray(earlier[np.sort(slot[rows[both]])], np.float32)  # rows and slots ascend together
                compared += len(both)
                worst = max(worst, float(np.abs(a - b).max()))
                lowest = min(lowest, float((a * b).sum(axis=1).min()))
            print(json.dumps({"set": name, "vectors_compared": compared, "largest_difference": round(worst, 6),
                              "lowest_cosine": round(lowest, 6)}))


if __name__ == "__main__":
    main()

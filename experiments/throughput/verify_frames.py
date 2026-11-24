"""Are the frames of ``video.ExactDecoder`` / ``FrameFeed`` the same bytes as the reader the detections were made with?

    <data_management python> experiments/throughput/verify_frames.py DATASET_JSON [frames per camera]

For every camera: frames drawn at random over the whole recording (and a run of consecutive ones) are read with
``data_management.frame_index.ExactFrameReader`` (OpenCV; what the detect and recover workers used) and through
``FrameFeed``; the images must be equal byte for byte. Run it in data_management's interpreter: that is the
OpenCV build the detections were made with. Also prints how fast each read them.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data_engine.dataset import Dataset  # noqa: E402
from data_engine.video import FrameFeed  # noqa: E402

from data_management.frame_index import ExactFrameReader, frame_times  # noqa: E402

dataset = Dataset.load(Path(sys.argv[1]))
numbers = [value for value in sys.argv[2:] if value.isdigit()]
per_camera = int(numbers[0]) if numbers else 40
rng = np.random.default_rng(0)
wanted = {}
for name, camera in dataset.cameras.items():
    count = camera.frame_count
    scattered = rng.choice(count, size=min(per_camera, count), replace=False)
    start = int(rng.integers(0, max(1, count - 30)))
    wanted[name] = np.unique(np.concatenate([scattered, np.arange(start, min(count, start + 25)), [0, count - 1]]))
total = sum(len(frames) for frames in wanted.values())

started = time.perf_counter()
if "--gpu" in sys.argv:  # NVDEC + the table conversion, downloaded for the comparison
    from data_engine.video_gpu import GpuFrameFeed

    feed = GpuFrameFeed(dataset, frame_times, wanted, workers=4, transform=lambda camera, frame, image: image.get())
else:
    feed = FrameFeed(dataset, frame_times, wanted, workers=12)
mine = {(camera, frame): image for camera, frame, image in feed}
feed_seconds = time.perf_counter() - started
print(f"{type(feed).__name__}: {total} frames in {feed_seconds:.1f} s ({feed.decoded} decoded)")

started = time.perf_counter()
worst, differing = 0, 0
for name, frames in wanted.items():
    camera = dataset.cameras[name]
    reader = None
    for frame in frames.tolist():
        path, local = camera.locate(int(frame))
        if reader is None or reader.path != path:
            if reader is not None:
                reader.close()
            reader = ExactFrameReader(path)
        reference = reader.read(local)
        image = mine[(name, int(frame))]
        if reference.shape != image.shape or not np.array_equal(reference, image):
            differing += 1
            worst = max(worst, int(np.abs(reference.astype(np.int16) - image.astype(np.int16)).max()))
    if reader is not None:
        reader.close()
print(f"ExactFrameReader (OpenCV): {total} frames in {time.perf_counter() - started:.1f} s")
print(f"{total} frames of {len(wanted)} cameras compared: {differing} differ" + (f" (largest difference {worst})" if differing else
                                                                              " - byte for byte the same"))
raise SystemExit(1 if differing else 0)

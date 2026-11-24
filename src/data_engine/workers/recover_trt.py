"""Read poses from given boxes with the production ViTPose path. Runs in data_management's interpreter.

Input ``--requests``: npz with ``cameras`` (names), ``camera`` (J,) index into ``cameras``,
``frame`` (J,) native frame, ``box`` (J, 4) native pixels (may extend beyond the image).
Every request is read twice, as usual for a top-down pose model: on the given box, then on the box
derived from the first result's confident keypoints (``--margins``: left,right,top,bottom as fractions
of the keypoint-box height - the same margins the engine uses to turn a skeleton into a box).

Output ``--out``: npz with ``keypoints_first`` and ``keypoints`` (J, 17, 3: x, y native pixels clipped to
the image, heatmap peak - exactly as the detector stage stores them) and ``box`` (J, 4) the second box.
Requests whose frame could not be read keep NaN.

``--serve``: stay alive and answer one request file after the other (the recover stage asks once per pass,
dozens of times): each line on stdin is a JSON object ``{"requests": path, "out": path}``; the answer is a line
``RESULT ok <seconds>`` or ``RESULT failed <why>`` on stdout. The model is loaded once. The worker ends when
stdin closes - so it never outlives the engine process that started it.

Frames: only the wanted ones are decoded, from the key frame before each (``data_engine.video.FrameFeed``,
``--decoders`` threads side by side); the pixels are those of ``ExactFrameReader``, byte for byte. What a pose
is does not depend on the order or the grouping of the frames.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data_engine.dataset import Dataset  # noqa: E402
from data_engine.video import FrameFeed  # noqa: E402

BATCH = 8  # frames per upload for the legacy reader (the limit of GpuViTPose.upload)
FRAMES = 32  # frames gathered before the model runs: a recovery frame holds one or two wanted people, and a call
#              to the model costs the same for nine crops as for sixty-four (0.3 GB of frames on the GPU)


def second_box(keypoints: np.ndarray, box: np.ndarray, margins: tuple[float, float, float, float],
               peak: float = 0.3) -> np.ndarray:
    """Box around the confident keypoints of the first read; the given box if fewer than 8 are confident."""
    confident = keypoints[:, 2] >= peak
    if confident.sum() < 8:
        return box
    x1, y1 = keypoints[confident, :2].min(axis=0)
    x2, y2 = keypoints[confident, :2].max(axis=0)
    left, right, top, bottom = margins
    height = y2 - y1
    return np.array([x1 - left * height, y1 - top * height, x2 + right * height, y2 + bottom * height], np.float32)


class Reader:
    """The model and everything that stays between requests."""

    def __init__(self, dataset: Dataset, vitpose: Path, margins: tuple[float, float, float, float], decoders: int,
                 legacy_decode: bool = False, frames: int = FRAMES):
        from data_management.frame_index import frame_times
        from data_management.live_vitpose import GpuViTPose, decode_peaks

        self.dataset, self.margins, self.decoders, self.legacy_decode = dataset, margins, decoders, legacy_decode
        self.frames = max(1, int(frames))
        self.decode_peaks = decode_peaks
        started = time.perf_counter()
        self.model = GpuViTPose(vitpose)
        self.seconds = {"model_load": time.perf_counter() - started, "wait_for_frames": 0.0, "gpu": 0.0}
        self._times: dict[str, np.ndarray] = {}
        self._frame_times = frame_times
        self._local = threading.local()

    def stage(self, _camera: str, _frame: int, image: np.ndarray):
        """In a decoding thread: the frame on the GPU (as ``live_gpu``'s ``stage`` does for the detector), so the
        one thread that runs the model does not spend its time uploading 9 MB frames one after the other."""
        import cupy as cp

        if not hasattr(self._local, "stream"):
            self._local.stream = cp.cuda.Stream(non_blocking=True)
        pinned = cp.cuda.alloc_pinned_memory(image.nbytes)
        host = np.frombuffer(pinned, np.uint8, count=image.size).reshape(image.shape)
        np.copyto(host, image)
        with self._local.stream:
            source = cp.empty(image.shape, np.uint8)
            source.set(host, stream=self._local.stream)
        self._local.stream.synchronize()  # the frame is on the device before the pinned buffer goes
        return source

    def times_of(self, path: str) -> np.ndarray:
        if path not in self._times:
            self._times[path] = self._frame_times(path)
        return self._times[path]

    def peaks(self, sources, rows: list[np.ndarray]) -> np.ndarray:
        """``GpuViTPose.peaks_from_sources`` without its limit of eight source images: the crops of all the
        sources go to the model in its own batches (the same two calls it makes itself)."""
        if len(sources) <= BATCH:
            return self.model.peaks_from_sources(sources, rows)
        total, size = sum(map(len, rows)), self.model.batch_size
        chunks = [self.model.execute_peaks(self.model.prepare(sources, rows, start, min(start + size, total)))
                  for start in range(0, total, size)]
        self.model.metrics["people"] += total
        return np.concatenate(chunks)

    def read(self, sources, rows: list[np.ndarray], shapes: list[tuple[int, int]]) -> list[np.ndarray]:
        peaks = self.peaks(sources, rows)
        decoded = self.decode_peaks(peaks, np.concatenate(rows))
        out, offset = [], 0
        for part, (width, height) in zip(rows, shapes):
            poses = decoded[offset:offset + len(part)].copy()
            poses[:, :, 0] = poses[:, :, 0].clip(0, width)
            poses[:, :, 1] = poses[:, :, 1].clip(0, height)
            poses[:, :, 2] = poses[:, :, 2].clip(0, 1)
            out.append(poses)
            offset += len(part)
        return out

    def process(self, requests: Path, out: Path) -> str:
        started = time.perf_counter()
        with np.load(requests) as data:
            names = [str(name) for name in data["cameras"]]
            camera, frame, box = data["camera"].astype(np.int64), data["frame"].astype(np.int64), data["box"].astype(np.float32)
        count = len(camera)
        first = np.full((count, 17, 3), np.nan, np.float32)
        second = np.full((count, 17, 3), np.nan, np.float32)
        boxes = np.full((count, 4), np.nan, np.float32)
        order = np.lexsort((frame, camera))
        groups: dict[tuple[str, int], np.ndarray] = {}
        if count:
            cuts = np.flatnonzero((np.diff(camera[order]) != 0) | (np.diff(frame[order]) != 0)) + 1
            for part in np.split(order, cuts):
                groups[(names[int(camera[part[0]])], int(frame[part[0]]))] = part
        wanted: dict[str, list[int]] = defaultdict(list)
        for name, native in groups:
            wanted[name].append(native)
        print(f"{count} boxes on {len(groups)} frames of {len(wanted)} cameras", flush=True)

        def flush(batch: list) -> None:
            tick = time.perf_counter()
            images = [item[2] for item in batch]
            jobs = [groups[(item[0], item[1])] for item in batch]
            rows = [box[job_list].reshape(-1, 4) for job_list in jobs]
            shapes = [(image.shape[1], image.shape[0]) for image in images]
            # frames of the feed are on the GPU already (uploaded by the thread that decoded them)
            sources = self.model.upload(images) if isinstance(images[0], np.ndarray) else images
            once = self.read(sources, rows, shapes)
            again_boxes = [np.stack([second_box(poses[j], part[j], self.margins) for j in range(len(part))]).astype(np.float32)
                           for part, poses in zip(rows, once)]
            twice = self.read(sources, again_boxes, shapes)
            for job_list, a, b, new_boxes in zip(jobs, once, twice, again_boxes):
                first[job_list], second[job_list], boxes[job_list] = a, b, new_boxes
            self.seconds["gpu"] += time.perf_counter() - tick

        decoded = 0
        if count:
            feed = self.legacy_feed(wanted) if self.legacy_decode else \
                FrameFeed(self.dataset, self.times_of, wanted, workers=self.decoders, queue_items=self.frames,
                          transform=self.stage)
            size = BATCH if self.legacy_decode else self.frames
            try:
                batch, done, tick = [], 0, time.perf_counter()
                for item in feed:
                    self.seconds["wait_for_frames"] += time.perf_counter() - tick
                    batch.append(item)
                    if len(batch) == size:
                        flush(batch)
                        done += len(batch)
                        batch = []
                        if done % (size * 64) == 0:
                            print(f"{done}/{len(groups)} frames, {time.perf_counter() - started:.0f} s", flush=True)
                    tick = time.perf_counter()
                if batch:
                    flush(batch)
            finally:
                if hasattr(feed, "close"):
                    feed.close()
            decoded = getattr(feed, "decoded", 0)
        temporary = out.with_name(out.stem + ".tmp.npz")
        np.savez_compressed(temporary, keypoints_first=first, keypoints=second, box=boxes)
        os.replace(temporary, out)
        seconds = time.perf_counter() - started
        timers = ", ".join(f"{name} {value:.1f}" for name, value in {**self.seconds, **self.model.metrics}.items()
                           if name != "people")
        print(f"read {count} boxes on {len(groups)} frames ({decoded} decoded) in {seconds:.1f} s; "
              f"running totals in seconds: {timers}", flush=True)
        return f"{seconds:.1f}"

    def legacy_feed(self, wanted: dict):
        """The reader of before 2026-11-23 (OpenCV, one thread per camera, frames in order): kept to compare."""
        import queue

        from data_management.frame_index import ExactFrameReader

        sink: queue.Queue = queue.Queue(maxsize=3 * BATCH)
        errors: list[str] = []

        def decode(name: str) -> None:
            described, reader = self.dataset.cameras[name], None
            try:
                for native in sorted(wanted[name]):
                    path, local = described.locate(native)
                    if reader is None or reader.path != path:
                        if reader is not None:
                            reader.close()
                        reader = ExactFrameReader(path)
                    sink.put((name, native, reader.read(local)))
            except Exception as exc:
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
            finally:
                if reader is not None:
                    reader.close()
                sink.put(None)

        threads = [threading.Thread(target=decode, args=(name,), daemon=True) for name in wanted]
        for thread in threads:
            thread.start()
        alive = len(threads)
        while alive:
            item = sink.get()
            if item is None:
                alive -= 1
                continue
            yield item
        if errors:
            raise RuntimeError("decode errors: " + "; ".join(errors))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-json", required=True)
    parser.add_argument("--requests")
    parser.add_argument("--vitpose", required=True)
    parser.add_argument("--out")
    parser.add_argument("--margins", default="0.10,0.10,0.13,0.14")
    parser.add_argument("--serve", action="store_true", help="answer request files named on stdin until it closes")
    parser.add_argument("--decoders", type=int, default=12, help="decoding threads")
    parser.add_argument("--frames", type=int, default=FRAMES, help="frames gathered before the model runs")
    parser.add_argument("--legacy-decode", action="store_true", help="decode as before 2026-11-23 (to compare)")
    args = parser.parse_args()
    if not args.serve and not (args.requests and args.out):
        parser.error("--requests and --out, or --serve")

    reader = Reader(Dataset.load(Path(args.dataset_json)), Path(args.vitpose),
                    tuple(float(v) for v in args.margins.split(",")), args.decoders, args.legacy_decode, args.frames)
    if not args.serve:
        try:
            reader.process(Path(args.requests), Path(args.out))
        except Exception as exc:
            print(f"failed: {type(exc).__name__}: {exc}", flush=True)
            return 2
        return 0
    print(f"READY model loaded in {reader.seconds['model_load']:.1f} s", flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            seconds = reader.process(Path(request["requests"]), Path(request["out"]))
            print(f"RESULT ok {seconds}", flush=True)
        except Exception as exc:  # the stage decides what a failed pass means; the worker stays up for the next
            print(f"RESULT failed {type(exc).__name__}: {exc}".replace("\n", " "), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

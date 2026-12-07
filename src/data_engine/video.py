"""Exact frame access by native frame index.

Naive ``CAP_PROP_POS_FRAMES`` seeks can return the wrong frame on these recordings
(data_management README), so every returned frame is verified by its presentation time
against the file's frame-time index, the same rule as data_management's ExactFrameReader.
The frame-time index per file is computed once with ffprobe and cached in the workspace.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import threading
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from .dataset import Dataset


def index_cache_path(path: str, cache_dir: Path) -> Path:
    source = Path(path)
    stat = source.stat()
    digest = hashlib.sha256(f"{source.name}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()[:20]
    return Path(cache_dir) / f"{digest}.npy"


def frame_times(path: str, cache_dir: Path | None = None) -> np.ndarray:
    """Presentation times (seconds from the first frame) of every video frame, in display order.

    The ingest stage pre-fills the cache from data_management's MP4 index (it parses the
    moov box, which takes milliseconds); ffprobe is the fallback and reads the whole file.
    """
    cache = index_cache_path(path, cache_dir) if cache_dir is not None else None
    if cache is not None and cache.is_file():
        return np.load(cache)
    output = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
         "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    times = np.sort(np.array([float(p["pts_time"]) for p in json.loads(output)["packets"] if "pts_time" in p]))
    times = times - times[0]
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, times)
    return times


class ExactReader:
    """Thread-safe reader for one file; frames are checked against the time index."""

    def __init__(self, path: str, times: np.ndarray):
        self.path, self.times = path, times
        self._lock = threading.Lock()
        self._capture: cv2.VideoCapture | None = None
        self._position = -1
        spacing = np.diff(times)
        self._tolerance_ms = 0.4 * 1000 * float(spacing[spacing > 0].min()) if (spacing > 0).any() else 1.0

    def close(self) -> None:
        with self._lock:
            if self._capture is not None:
                self._capture.release()
            self._capture, self._position = None, -1

    def _open(self) -> cv2.VideoCapture:
        if self._capture is None:
            capture = cv2.VideoCapture(self.path)
            if not capture.isOpened():
                raise OSError(f"Cannot open {self.path}")
            self._capture, self._position = capture, -1
        return self._capture

    def _next(self, capture: cv2.VideoCapture) -> np.ndarray:
        ok, frame = capture.read()
        if not ok or frame is None:
            raise OSError(f"Decode failed in {self.path} after frame {self._position}")
        milliseconds = capture.get(cv2.CAP_PROP_POS_MSEC)
        index = int(np.searchsorted(self.times * 1000, milliseconds - self._tolerance_ms))
        if index >= len(self.times) or abs(self.times[index] * 1000 - milliseconds) > self._tolerance_ms:
            raise RuntimeError(f"Decoded timestamp {milliseconds:.3f} ms has no exact match in {self.path}")
        self._position = index
        return frame

    def _drop(self) -> None:
        if self._capture is not None:
            self._capture.release()
        self._capture, self._position = None, -1

    def read(self, index: int) -> np.ndarray:
        """Frame ``index``. A failed decode can leave the capture unusable: every later read on it fails, forward
        ones too (seen on the shared drive's files, a reader stuck "after frame 13744" for every request). So a
        failure drops the capture and tries once more from a freshly opened file; if that fails too, the capture is
        dropped again and the error raised, and the next read starts afresh."""
        if not 0 <= index < len(self.times):
            raise IndexError(f"Frame {index} outside 0..{len(self.times) - 1}")
        with self._lock:
            try:
                return self._read(index)
            except (OSError, RuntimeError):
                self._drop()
            try:
                return self._read(index)
            except (OSError, RuntimeError):
                self._drop()
                raise

    def _read(self, index: int) -> np.ndarray:
        capture = self._open()
        if not (self._position < index <= self._position + 120):
            back = 40
            while True:
                start = max(0, index - back)
                if start == 0:
                    capture.release()
                    self._capture = None
                    capture = self._open()
                else:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
                frame = self._next(capture)
                if self._position <= index:
                    break
                if start == 0:
                    raise RuntimeError(f"Cannot reach frame {index} in {self.path}")
                back *= 4
            if self._position == index:
                return frame
        while True:
            frame = self._next(capture)
            if self._position == index:
                return frame
            if self._position > index:
                raise RuntimeError(f"Frame {index} was skipped while decoding {self.path}")


class FrameSource:
    """Read any (camera, native frame) of a dataset as a BGR image, with a small LRU cache."""

    def __init__(self, dataset: Dataset, index_dir: Path, *, readers: int = 16, cache_frames: int = 48):
        self.dataset, self.index_dir = dataset, Path(index_dir)
        self._readers: OrderedDict[tuple[str, int], ExactReader] = OrderedDict()
        self._frames: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self._max_readers, self._max_frames = readers, cache_frames

    def _reader(self, path: str, lane: int) -> ExactReader:
        # A few readers per file ("lanes") keep sequential access cheap when several
        # requests walk different parts of the same file.
        with self._lock:
            key = (path, lane)
            reader = self._readers.pop(key, None)
            if reader is None:
                reader = ExactReader(path, frame_times(path, self.index_dir))
            self._readers[key] = reader
            while len(self._readers) > self._max_readers:
                _, evicted = self._readers.popitem(last=False)
                evicted.close()
            return reader

    def read(self, camera: str, frame: int) -> np.ndarray:
        key = (camera, int(frame))
        with self._lock:
            cached = self._frames.get(key)
            if cached is not None:
                self._frames.move_to_end(key)
                return cached
        path, local = self.dataset.cameras[camera].locate(int(frame))
        image = self._reader(path, lane=(local // 600) % 4).read(local)
        with self._lock:
            self._frames[key] = image
            while len(self._frames) > self._max_frames:
                self._frames.popitem(last=False)
        return image

    def close(self) -> None:
        with self._lock:
            for reader in self._readers.values():
                reader.close()
            self._readers.clear()
            self._frames.clear()


# --------------------------------------------------------------------------- many frames, fast
#
# ``ExactReader`` walks a file with OpenCV: one frame after the other at 15 to 60 frames per second per thread at
# 2048x1536, and a frame that is not within reach costs a seek plus forty frames. ``ExactDecoder`` decodes with
# libav (PyAV, the library behind OpenCV's reader): it seeks to the key frame before the wanted frame and decodes
# from there, and converts to BGR with the same libswscale routine, so the pixels are the same bytes (checked by
# a verification script of the retired engine's experiments on every camera of a dataset; git history before the
# prune). ``FrameFeed`` runs many of them side
# by side over stretches of the wanted frames. Frames are still identified by their presentation time against the
# file's time index - never by counting.

FORWARD = 24  # decode on instead of seeking when the next wanted frame is at most this many frames ahead


class ExactDecoder:
    """Frames of one file by index, decoded with libav; pixels identical to ``ExactReader``'s. Not thread-safe:
    one decoder per thread."""

    def __init__(self, path: str, times: np.ndarray, *, threads: str = "NONE"):
        import av
        from av.video.reformatter import VideoReformatter

        self.path, self.times = str(path), np.asarray(times, np.float64)
        self._container = av.open(self.path)
        self._stream = self._container.streams.video[0]
        self._stream.thread_type = threads  # "NONE": one core per decoder (many run side by side); "AUTO": all cores
        self._base = int(self._stream.start_time or 0)
        self._tick = float(self._stream.time_base)
        spacing = np.diff(self.times)
        self._tolerance = 0.4 * float(spacing[spacing > 0].min()) if (spacing > 0).any() else 0.001
        self._reformatter = VideoReformatter()
        self._frames = None
        self._position = -1  # index of the frame most recently decoded
        self.decoded = 0  # frames decoded, wanted or not (for profiles)

    def close(self) -> None:
        if self._container is not None:
            self._container.close()
        self._container, self._frames, self._position = None, None, -1

    def _index(self, frame) -> int:
        seconds = (frame.pts - self._base) * self._tick
        index = int(np.searchsorted(self.times, seconds - self._tolerance))
        if index >= len(self.times) or abs(self.times[index] - seconds) > self._tolerance:
            raise RuntimeError(f"Decoded timestamp {seconds * 1000:.3f} ms has no exact match in {self.path}")
        return index

    def _next(self):
        try:
            frame = next(self._frames)
        except StopIteration:
            raise OSError(f"Decode failed in {self.path} after frame {self._position}") from None
        self._position = self._index(frame)
        self.decoded += 1
        return frame

    def _seek(self, index: int):
        """Position the decoder on the key frame at or before ``index``; returns that frame."""
        back = 0
        while True:
            target = max(0, index - back)
            self._container.seek(self._base + int(round(self.times[target] / self._tick)), stream=self._stream,
                                 backward=True, any_frame=False)
            self._frames = self._container.decode(self._stream)
            frame = self._next()
            if self._position <= index:
                return frame
            if target == 0:
                raise RuntimeError(f"Cannot reach frame {index} in {self.path}")
            back = max(40, back * 4)

    def read(self, index: int) -> np.ndarray:
        if not 0 <= index < len(self.times):
            raise IndexError(f"Frame {index} outside 0..{len(self.times) - 1}")
        if self._frames is None or not (self._position < index <= self._position + FORWARD):
            frame = self._seek(index)
        else:
            frame = self._next()
        while self._position < index:
            frame = self._next()
        if self._position != index:
            raise RuntimeError(f"Frame {index} was skipped while decoding {self.path}")
        return self._reformatter.reformat(frame, format="bgr24").to_ndarray()


def times_lookup(index_dir: Path):
    """``times_of(path)`` for a ``FrameFeed``: the workspace's frame-time index, read once per file."""
    held: dict[str, np.ndarray] = {}
    lock = threading.Lock()

    def times_of(path: str) -> np.ndarray:
        with lock:
            if path not in held:
                held[path] = frame_times(path, index_dir)
            return held[path]

    return times_of


def stretches(frames: np.ndarray, *, forward: int = FORWARD, longest: int = 240) -> list[np.ndarray]:
    """Sorted frame numbers cut into stretches one decoder walks through without a seek: a new stretch where the
    next frame is more than ``forward`` ahead, and after ``longest`` wanted frames (so that a long run is shared
    between decoders; each cut costs one seek, at most a key-frame interval of extra frames)."""
    frames = np.unique(np.asarray(frames, np.int64))
    if not len(frames):
        return []
    parts = np.split(frames, np.flatnonzero(np.diff(frames) > forward) + 1)
    return [part[start:start + longest] for part in parts for start in range(0, len(part), longest)]


class FrameFeed:
    """Many frames of a dataset, decoded side by side: iterate for ``(camera, native frame, item)``, in no
    particular order. ``item`` is the BGR image, or ``transform(camera, frame, image)`` computed in the decoding
    thread (cut what is needed there and the full frame never waits in a queue).

    ``wanted``: ``{camera: frame numbers}``. ``times_of(path)`` gives a file's frame times (the workspace's index).
    Memory: at most ``queue_items`` items wait, plus one frame in each of the ``workers`` threads - a 2048x1536
    frame is 9.4 MB, so the defaults hold about 0.3 GB of frames. A decoding error stops the feed and is raised
    by the iteration. ``close()`` (or leaving a ``with`` block) stops the threads; they are daemon threads and
    never outlive the process."""

    def __init__(self, dataset: Dataset, times_of, wanted: dict, *, workers: int = 12, queue_items: int = 16,
                 transform=None, forward: int = FORWARD, longest: int = 240):
        import queue

        self.dataset, self.times_of, self.transform = dataset, times_of, transform
        self.jobs: list[tuple[str, str, int, np.ndarray]] = []  # camera, file, native - local, local frames
        for camera, frames in wanted.items():
            described = dataset.cameras[camera]
            by_file: dict[str, list[tuple[int, int]]] = {}
            for native in np.unique(np.asarray(frames, np.int64)).tolist():
                path, local = described.locate(int(native))
                by_file.setdefault(path, []).append((local, native))
            for path, pairs in by_file.items():
                offset = pairs[0][1] - pairs[0][0]
                if any(native - local != offset for local, native in pairs):
                    raise ValueError(f"{camera}: {path} is used at two offsets")
                for part in stretches(np.array([local for local, _ in pairs]), forward=forward, longest=longest):
                    self.jobs.append((camera, path, offset, part))
        self.jobs.sort(key=lambda job: -len(job[3]))  # the long stretches first: the short ones fill in at the end
        self.total = int(sum(len(job[3]) for job in self.jobs))
        self.decoded = 0  # frames decoded in all, wanted or not
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(queue_items)))
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._next_job = 0
        self._errors: list[str] = []
        self._threads = [threading.Thread(target=self._work, daemon=True)
                         for _ in range(max(1, min(int(workers), len(self.jobs))))] if self.jobs else []
        self._alive = len(self._threads)
        for thread in self._threads:
            thread.start()

    def _work(self) -> None:
        decoder = None
        try:
            while not self._stop.is_set():
                with self._lock:
                    if self._next_job >= len(self.jobs):
                        return
                    camera, path, offset, frames = self.jobs[self._next_job]
                    self._next_job += 1
                if decoder is None or decoder.path != str(path):
                    if decoder is not None:
                        decoder.close()
                    decoder = ExactDecoder(path, self.times_of(path))
                before = decoder.decoded
                for local in frames.tolist():
                    if self._stop.is_set():
                        return
                    image = decoder.read(int(local))
                    item = image if self.transform is None else self.transform(camera, int(local) + offset, image)
                    self._put((camera, int(local) + offset, item))
                with self._lock:
                    self.decoded += decoder.decoded - before
        except Exception as exc:  # surfaced by the iteration; never swallowed
            with self._lock:
                self._errors.append(f"{type(exc).__name__}: {exc}")
            self._stop.set()
        finally:
            if decoder is not None:
                decoder.close()
            self._put(None, last=True)

    def _put(self, item, last: bool = False) -> None:
        import queue

        while True:
            try:
                self._queue.put(item, timeout=0.2)
                return
            except queue.Full:
                if not self._stop.is_set():
                    continue
                if not last:
                    return  # stopped: nobody wants this frame
                try:  # stopped and nobody reads: make room for the end marker
                    self._queue.get_nowait()
                except queue.Empty:
                    pass

    def __iter__(self):
        while self._alive:
            item = self._queue.get()
            if item is None:
                self._alive -= 1
                continue
            yield item
        if self._errors:
            raise RuntimeError("decoding failed: " + "; ".join(self._errors))

    def close(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=10)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

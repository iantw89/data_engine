"""Crops of detections and whole frames, from the shared video (docs/REDESIGN.md sections 3 and 9).

A detection id ``det`` is looked up in the workspace's ``arrays/det.npz`` (columns ``cam``, ``frame``, ``idx``, ``gen``
and the ``cameras`` list), read directly here so images work without ``State``. Its box and keypoints come from the old
workspace's detection store and its pixels from the old workspace's videos, both named by ``source.json``
(``old_workspace``). The old workspace is only read: frame-time indexes it lacks are computed into this workspace's
``cache/frame_index``.

One long-lived ``Source`` per recording keeps the old package's ``FrameSource`` (a few readers per video file, so
requests that walk different parts of one file do not make each other seek) and the loaded detection store. Rendered
crops are kept in memory (LRU) and on disk under ``cache/crops/``; identical concurrent requests render once. All of
it runs in the server's thread pool (the routes are plain functions), never on the event loop.

Images the person is likely to open next are made ahead of time by ``de2.web.prefetch`` through ``Images.warm``: on
video readers of their own (WARM_READERS), standing back while the server is busy answering image requests
(``foreground``), only for a recording whose image source is already open, and into the same caches, so the page's
later request is an ordinary cache hit.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from data_engine.dataset import Dataset
from data_engine.render import COLORS_BGR, GREY, JOINT_PEAK, MAX_UPSCALE, crop_window
from data_engine.store import DetectionStore
from data_engine.video import ExactReader, FrameSource, frame_times, index_cache_path

from ..workspace import Workspace
from .errors import AppError

log = logging.getLogger("de2.web.images")

MIN_W, MAX_W = 64, 2048
# Sizes an image is rendered at (crops: height; room and frame: width). A request is rounded up to the next one, so the
# browser can ask for "displayed size x devicePixelRatio" while the caches hold a handful of sizes per detection.
SIZES = (64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 1024, 1536, 2048)
PAD = 0.25                 # margin around the box of a crop (the crop route's default; the pose geometry's)
JPEG_QUALITY = 86
MEMORY_ITEMS = 1024        # rendered JPEGs kept in memory, all recordings together
FRAME_CACHE = 16           # decoded frames kept per recording (a 2048x1536 frame is 9 MB)
READERS = 32               # open video readers per recording (4 lanes per file)
DECODER_THREADS = 4        # FFmpeg decoder threads per reader (OpenCV's default, one per CPU, held 47 threads and
                           # ~181 MB per open reader: 1544 threads / 6.2 GB for one browsing session on felix; 4
                           # measured as fast for bursts, seeks, strips and room views, 264 threads / 2.3 GB)
TABLE_RECHECK_S = 2.0      # how often det.npz's modification time is looked at
RUN_GAP_FRAMES = 30        # a batch's frames this close decode forward on one reader; farther ones are a new run
BATCH_THREADS = 6          # runs of a batch rendered side by side
READER_SPAN = 300          # frames of a file sharing one reader (lane): far-apart requests do not wait on each other
WARM_READERS = 8           # readers per recording of their own for warm-ups (de2.web.prefetch): a warm-up never holds
                           # a reader a person's request is waiting for


@dataclass
class DetTable:
    cam: np.ndarray
    frame: np.ndarray
    idx: np.ndarray
    gen: np.ndarray
    cameras: list[str]
    mtime: int

    def __len__(self) -> int:
        return len(self.cam)


def load_det_table(path: Path) -> DetTable:
    mtime = path.stat().st_mtime_ns
    with np.load(path, allow_pickle=False) as data:
        n = len(data["cam"])
        gen = data["gen"] if "gen" in data.files else np.zeros(n, np.int16)
        return DetTable(np.asarray(data["cam"]), np.asarray(data["frame"]), np.asarray(data["idx"]), np.asarray(gen),
                        [str(c) for c in data["cameras"]], mtime)


class _Reader(ExactReader):
    """The old package's ExactReader, opened with DECODER_THREADS decoder threads (its own open uses OpenCV's default)."""

    def _open(self) -> cv2.VideoCapture:
        if self._capture is None:
            capture = cv2.VideoCapture(self.path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, DECODER_THREADS])
            if not capture.isOpened():
                raise OSError(f"Cannot open {self.path}")
            self._capture, self._position = capture, -1
        return self._capture


class _Frames(FrameSource):
    """The old ``FrameSource``, reading frame-time indexes from the old workspace and writing missing ones here."""

    def __init__(self, dataset: Dataset, old_index: Path, own_index: Path):
        super().__init__(dataset, own_index, readers=READERS + WARM_READERS, cache_frames=FRAME_CACHE)
        self.old_index = Path(old_index)

    def read(self, camera: str, frame: int) -> np.ndarray:
        """As FrameSource.read, but frames more than READER_SPAN apart use different readers (of READERS), so that
        requests far apart in one file decode side by side instead of seeking one reader back and forth."""
        key = (camera, int(frame))
        with self._lock:
            cached = self._frames.get(key)
            if cached is not None:
                self._frames.move_to_end(key)
                return cached
        path, local = self.dataset.cameras[camera].locate(int(frame))
        lane = (local // READER_SPAN) % (READERS // 2)
        if getattr(_warming, "on", False):  # a warm-up: its own lanes (WARM_READERS), past the requests' ones
            lane = READERS // 2 + (local // READER_SPAN) % WARM_READERS
        image = self._reader(path, lane=lane).read(local)
        with self._lock:
            self._frames[key] = image
            while len(self._frames) > self._max_frames:
                self._frames.popitem(last=False)
        return image

    def _times(self, path: str) -> np.ndarray:
        old = index_cache_path(path, self.old_index)
        if old.is_file():
            return np.load(old)
        return frame_times(path, self.index_dir)

    def _reader(self, path: str, lane: int) -> ExactReader:
        key = (path, lane)
        with self._lock:
            reader = self._readers.get(key)
            if reader is not None:
                self._readers.move_to_end(key)
                return reader
        times = self._times(path)  # outside the lock: a missing index runs ffprobe
        with self._lock:
            reader = self._readers.get(key)
            if reader is None:
                reader = self._readers[key] = _Reader(path, times)
            self._readers.move_to_end(key)
            while len(self._readers) > self._max_readers:
                _, evicted = self._readers.popitem(last=False)
                evicted.close()
            return reader


class Source:
    """What a recording's images are made from: the old workspace's dataset, detection store and videos."""

    def __init__(self, workspace: Workspace):
        try:
            src = workspace.source()
            if src.get("pipeline"):  # a pipeline workspace names its own inputs and the store (de2.pipeline)
                self.dataset = Dataset.load(Path(src["dataset_json"]["path"]))
                index, store = Path(src["frame_index"]["path"]), src.get("detection_store", {}).get("path")
            else:
                old = Path(src["old_workspace"])
                self.dataset = Dataset.load(old / "dataset.json")
                index, store = old / "frame_index", old / "detections" / "raw"
        except (OSError, KeyError, ValueError, TypeError) as exc:
            log.warning("%s: no image source (%s)", workspace.dataset, exc)
            raise AppError(404, "image.unavailable") from exc
        self.frames = _Frames(self.dataset, index, workspace.cache / "frame_index")
        self.store = DetectionStore(Path(store), self.dataset) if store else None
        self._camera_locks = {camera: threading.Lock() for camera in self.dataset.cameras}

    def detection(self, camera: str, frame: int, index: int) -> tuple[np.ndarray, np.ndarray]:
        with self._camera_locks[camera]:  # a camera's store loads once, even when asked for twice at the same time
            detections = self.store.camera(camera)
        row = detections.row(frame, index)
        return detections.boxes[row], detections.keypoints[row]

    def frame_boxes(self, camera: str, frame: int) -> np.ndarray:
        """Boxes of every detection of one frame (rows of the store, in index order)."""
        with self._camera_locks[camera]:
            detections = self.store.camera(camera)
        return detections.boxes[detections.rows(frame)]

    def image(self, camera: str, frame: int) -> np.ndarray:
        info = self.dataset.cameras.get(camera)
        if info is None:
            raise AppError(404, "image.camera_unknown", camera=camera[:60])
        if not 0 <= frame < info.frame_count:
            raise AppError(404, "image.frame_missing", camera=camera, frame=int(frame))
        try:
            return self.frames.read(camera, frame)
        except (OSError, RuntimeError, IndexError, ValueError) as exc:
            log.warning("%s frame %d unreadable: %s", camera, frame, exc)
            raise AppError(404, "image.frame_missing", camera=camera, frame=int(frame)) from exc

    def close(self) -> None:
        self.frames.close()


def _encode(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return encoded.tobytes()


def snap(size: int) -> int:
    """The rendered size for a requested one: the smallest of SIZES at least as large (MAX_W at most)."""
    return next((s for s in SIZES if s >= size), MAX_W)


def render_crop(image: np.ndarray, box, height: int, pad: float) -> bytes:
    """The detection's window (crop_window) scaled to ``height`` pixels (upscaled at most MAX_UPSCALE times). No
    skeleton: the browser draws it over the image from GET dets (``pose``), so it can hide it under the pointer."""
    height_px, width_px = image.shape[:2]
    x0, y0, x1, y1 = crop_window(box, width_px, height_px, pad=pad)
    crop = image[y0:y1, x0:x1]
    scale = min(height / crop.shape[0], MAX_UPSCALE)
    out_w, out_h = max(2, round(crop.shape[1] * scale)), max(2, round(crop.shape[0] * scale))
    canvas = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    return _encode(canvas)


def pose_geometry(box, keypoints, width_px: int, height_px: int) -> dict:
    """What the browser needs to draw a detection's skeleton over its crop or its room view: the crop window
    ``win`` [x0, y0, x1, y1] (crop_window at PAD, exactly as render_crop cuts it), the frame ``size`` [w, h] and the
    joints ``kp`` in frame pixels, ``None`` for a joint below JOINT_PEAK (not drawn, as data_engine.render)."""
    x0, y0, x1, y1 = crop_window(box, width_px, height_px, pad=PAD)
    kp = [[round(float(x), 1), round(float(y), 1)] if np.isfinite(x) and np.isfinite(y) and c >= JOINT_PEAK else None
          for x, y, c in np.asarray(keypoints, float)[:, :3]]
    return {"win": [int(x0), int(y0), int(x1), int(y1)], "size": [int(width_px), int(height_px)], "kp": kp}


def render_room(image: np.ndarray, box, others, width: int, also=None) -> bytes:
    """The whole camera frame: the detection's box drawn bold, the frame's other detections faintly (the old
    application's room view, data_engine.render._render with full=True). The skeleton is the browser's (pose)."""
    scale = min(width / image.shape[1], 1.0)
    out_w, out_h = max(2, round(image.shape[1] * scale)), max(2, round(image.shape[0] * scale))
    canvas = cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()
    thin = max(1, round(out_w / 1400))
    for b in others:
        cv2.rectangle(canvas, (int(b[0] * scale), int(b[1] * scale)), (int(b[2] * scale), int(b[3] * scale)), GREY, thin)
    color = COLORS_BGR["green"]
    p0, p1 = (int(box[0] * scale), int(box[1] * scale)), (int(box[2] * scale), int(box[3] * scale))
    cv2.rectangle(canvas, p0, p1, (0, 0, 0), thin * 4 + 2)
    cv2.rectangle(canvas, p0, p1, color, thin * 3)
    if also is not None:  # the second person of a same-time measurement: bold too, in another colour
        q0, q1 = (int(also[0] * scale), int(also[1] * scale)), (int(also[2] * scale), int(also[3] * scale))
        cv2.rectangle(canvas, q0, q1, (0, 0, 0), thin * 4 + 2)
        cv2.rectangle(canvas, q0, q1, COLORS_BGR.get("orange", (0, 140, 255)), thin * 3)
    return _encode(canvas)


def render_frame(image: np.ndarray, width: int) -> bytes:
    scale = min(width / image.shape[1], 1.0)
    if scale >= 1.0:
        return _encode(image)
    size = (max(2, round(image.shape[1] * scale)), max(2, round(image.shape[0] * scale)))
    return _encode(cv2.resize(image, size, interpolation=cv2.INTER_AREA))


class Images:
    """Images of every recording under one data root (one instance per app)."""

    def __init__(self, data_root: Path):
        self.data_root = Path(data_root)
        self._lock = threading.Lock()
        self._tables: dict[str, tuple[DetTable, float]] = {}
        self._sources: dict[str, Source] = {}
        self._memory: OrderedDict[tuple, bytes] = OrderedDict()
        self._inflight: dict[tuple, threading.Lock] = {}
        self._foreground = 0  # image requests being answered now (someone waits on each): warm-ups hold back
        self._quiet = threading.Condition(self._lock)
        from .prefetch import Prefetcher
        self.prefetch = Prefetcher(self)  # images made ahead of time from the pages' hints (de2.web.prefetch)

    @contextmanager
    def foreground(self):
        """An image someone is waiting for is being made: counted, so that warm-ups (``warm``) stand back when many are."""
        with self._lock:
            self._foreground += 1
        try:
            yield
        finally:
            with self._lock:
                self._foreground -= 1
                self._quiet.notify_all()

    def wait_quiet(self, timeout: float, room: int = 1) -> bool:
        """Wait until fewer than ``room`` image requests are being answered; False when as many still are after
        ``timeout`` seconds."""
        with self._lock:
            return self._quiet.wait_for(lambda: self._foreground < room, timeout)

    def place(self, dataset: str, det: int) -> tuple[int, int] | None:
        """(camera index, native frame) of a detection from the held table (None when unknown): cheap, never loads."""
        with self._lock:
            held = self._tables.get(dataset)
        table = held[0] if held is not None else None
        if table is None or not 0 <= det < len(table):
            return None
        return int(table.cam[det]), int(table.frame[det])

    def is_open(self, dataset: str) -> bool:
        """The recording's image source is open (a page asked for one of its images since the last release)."""
        with self._lock:
            return dataset in self._sources

    # ------------------------------------------------------------------ per recording
    def table(self, dataset: str) -> DetTable:
        """The detection table, reloaded when det.npz changes. 404 ``image.unavailable`` before the import."""
        path = Workspace.of(dataset, self.data_root).det_npz
        with self._lock:
            held = self._tables.get(dataset)
        if held is not None and time.monotonic() - held[1] < TABLE_RECHECK_S:
            return held[0]
        try:
            mtime = path.stat().st_mtime_ns
            table = held[0] if held is not None and held[0].mtime == mtime else load_det_table(path)
        except (OSError, KeyError, ValueError) as exc:
            raise AppError(404, "image.unavailable") from exc
        with self._lock:
            self._tables[dataset] = (table, time.monotonic())
        return table

    def source(self, dataset: str) -> Source:
        with self._lock:
            source = self._sources.get(dataset)
        if source is None and getattr(_warming, "on", False):  # a warm-up never (re)opens a recording (warm)
            raise AppError(404, "image.unavailable")
        if source is None:
            source = Source(Workspace.of(dataset, self.data_root))
            with self._lock:
                source = self._sources.setdefault(dataset, source)
        return source

    # ------------------------------------------------------------------ rendering, cached
    def _cached(self, key: tuple, make, disk: Path | None = None) -> bytes:
        with self._lock:
            hit = self._memory.get(key)
            if hit is not None:
                self._memory.move_to_end(key)
                return hit
            gate = self._inflight.setdefault(key, threading.Lock())
        with gate:  # identical concurrent requests render once
            with self._lock:
                hit = self._memory.get(key)
            if hit is not None:
                return hit
            try:
                if disk is not None and disk.is_file():
                    hit = disk.read_bytes()
                else:
                    hit = make()
                    if disk is not None:
                        _write_atomic(disk, hit)
                with self._lock:
                    self._memory[key] = hit
                    while len(self._memory) > MEMORY_ITEMS:
                        self._memory.popitem(last=False)
            finally:
                with self._lock:
                    self._inflight.pop(key, None)
        return hit

    def crop_tag(self, dataset: str, det: int, height: int, pad: float) -> tuple[str, int]:
        """(ETag, gen) of a crop, without rendering it. 404 ``image.det_unknown`` for an id the table lacks."""
        table = self.table(dataset)
        if not 0 <= det < len(table):
            raise AppError(404, "image.det_unknown", det=int(det))
        gen = int(table.gen[det])
        return f'"c{det}-h{snap(height)}-{round(pad * 100)}-{gen}"', gen

    # ------------------------------------------------------------------ detections: where and what (one place)
    def _where(self, dataset: str, det: int) -> tuple[str, int, int]:
        """(camera, native frame, row in the frame) of a detection id."""
        table = self.table(dataset)
        return table.cameras[int(table.cam[det])], int(table.frame[det]), int(table.idx[det])

    def _lookup(self, dataset: str, det: int):
        """Box and keypoints of a detection: the ONLY place that reads them (de2.detstore: every generation's
        shared store and the recovered store)."""
        from ..detstore import DetStore
        camera, _, _ = self._where(dataset, det)
        source = self.source(dataset)  # 404 image.unavailable without a source
        if camera not in source.dataset.cameras:
            raise AppError(404, "image.camera_unknown", camera=camera[:60])
        try:
            return DetStore.of(Workspace.of(dataset, self.data_root)).detection(int(det))
        except (KeyError, IndexError, FileNotFoundError, ValueError, OSError) as exc:
            raise AppError(404, "image.det_unknown", det=int(det)) from exc

    def _others(self, dataset: str, det: int) -> list:
        """Boxes of the other live detections of the detection's frame (same camera)."""
        from ..detstore import DetStore
        store = DetStore.of(Workspace.of(dataset, self.data_root))
        cols, _ = store.columns()
        try:
            dets, boxes = store.frame_boxes(int(cols["cam"][det]), int(cols["frame"][det]))
        except (KeyError, IndexError, FileNotFoundError, ValueError, OSError) as exc:
            raise AppError(404, "image.det_unknown", det=int(det)) from exc
        return [b for d, b in zip(dets.tolist(), boxes) if d != int(det)]

    # ------------------------------------------------------------------ poses (drawn by the browser)
    def poses(self, dataset: str, dets) -> dict:
        """{det: pose_geometry} for detections whose observation and camera are known (others left out)."""
        from ..detstore import DetStore
        table = self.table(dataset)
        dets = [int(d) for d in dets if 0 <= int(d) < len(table)]
        if not dets:
            return {}
        try:
            source = self.source(dataset)
            boxes, keypoints = DetStore.of(Workspace.of(dataset, self.data_root)).observations(dets)
        except (AppError, KeyError, IndexError, FileNotFoundError, ValueError, OSError):
            return {}
        out = {}
        for det, box, kp in zip(dets, boxes, keypoints):
            info = source.dataset.cameras.get(table.cameras[int(table.cam[det])])
            if info is not None:
                out[det] = pose_geometry(box, kp, int(info.width), int(info.height))
        return out

    # ------------------------------------------------------------------ crops
    def _crop_key(self, dataset: str, det: int, height: int, pad: float):
        height, pad = snap(height), round(float(pad), 2)
        _tag, gen = self.crop_tag(dataset, det, height, pad)
        name = f"{det}_h{height}_p{round(pad * 100)}_g{gen}.jpg"
        disk = Workspace.of(dataset, self.data_root).cache / "crops" / f"{det // 10000:04d}" / name
        return (dataset, "crop", det, height, pad, gen), disk, height, pad

    def crop(self, dataset: str, det: int, height: int, pad: float) -> bytes:
        with self.foreground():
            return self._crop(dataset, det, height, pad)

    def _crop(self, dataset: str, det: int, height: int, pad: float) -> bytes:
        key, disk, height, pad = self._crop_key(dataset, det, height, pad)
        camera, frame, _ = self._where(dataset, det)

        def make() -> bytes:
            box, _keypoints = self._lookup(dataset, det)
            return render_crop(self.source(dataset).image(camera, frame), box, height, pad)

        return self._cached(key, make, disk)

    def warm(self, dataset: str, kind: str, det: int, size: int, pad: float = PAD) -> bool:
        """Make one image ahead of time into the caches (de2.web.prefetch); True when it had to be made. Never opens a
        recording's image source (a released or not yet shown recording stays closed) and never raises: an image that
        cannot be had is not warmed (the page's own request then says why)."""
        if not self.is_open(dataset):
            return False
        _warming.on = True
        try:
            table = self.table(dataset)
            if not 0 <= det < len(table):
                return False
            if kind == "crop":
                key, disk, _h, _p = self._crop_key(dataset, det, size, pad)
                with self._lock:
                    hit = key in self._memory
                if hit or disk.is_file():
                    return False
                self._crop(dataset, det, size, pad)
                return True
            if kind == "room":
                with self._lock:
                    hit = (dataset, "room", det, snap(size), int(table.gen[det])) in self._memory
                if hit:
                    return False
                self._room(dataset, det, size, None)
                return True
        except (AppError, OSError, KeyError, IndexError, ValueError, RuntimeError) as exc:
            log.debug("%s: %s %d not warmed (%s)", dataset, kind, det, exc)
        finally:
            _warming.on = False
        return False

    def crops(self, dataset: str, dets, height: int, pad: float) -> dict:
        """Render many crops into the cache with as few seeks as possible: by camera, in frame order, one after the
        other on this thread (a strip is consecutive frames of one camera: one sequential decode). Returns counts."""
        with self.foreground():
            return self._crops(dataset, dets, height, pad)

    def _crops(self, dataset: str, dets, height: int, pad: float) -> dict:
        todo, cached = [], 0
        for det in dict.fromkeys(int(d) for d in dets):
            key, disk, w, p = self._crop_key(dataset, det, height, pad)
            with self._lock:
                hit = key in self._memory
            if hit or disk.is_file():
                cached += 1
                continue
            camera, frame, _ = self._where(dataset, det)
            todo.append((camera, frame, det, key, disk, w, p))
        todo.sort(key=lambda x: (x[0], x[1]))
        # runs of nearby frames decode forward on one reader; runs far apart (a coarse strip over minutes) each need
        # a seek, so they go side by side on separate readers (_Frames.read gives far-apart frames their own reader)
        runs: list[list] = []
        for item in todo:
            if runs and runs[-1][-1][0] == item[0] and item[1] - runs[-1][-1][1] <= RUN_GAP_FRAMES:
                runs[-1].append(item)
            else:
                runs.append([item])

        def render(run) -> int:
            bad = 0
            for camera, frame, det, key, disk, w, p in run:
                try:
                    self._cached(key, lambda: render_crop(self.source(dataset).image(camera, frame),
                                                          self._lookup(dataset, det)[0], w, p), disk)
                except AppError:
                    bad += 1
            return bad

        if len(runs) <= 1:
            failed = sum(render(r) for r in runs)
        else:
            with ThreadPoolExecutor(min(BATCH_THREADS, len(runs))) as pool:
                failed = sum(pool.map(render, runs))
        return {"rendered": len(todo) - failed, "cached": cached, "failed": failed}

    def room(self, dataset: str, det: int, width: int, also: int | None = None) -> bytes:
        """The detection's whole camera frame with its box highlighted and the others drawn faintly; ``also``: a
        second detection highlighted too when it is in the same camera frame (else ignored)."""
        with self.foreground():
            return self._room(dataset, det, width, also)

    def _room(self, dataset: str, det: int, width: int, also: int | None) -> bytes:
        width = snap(width)
        _tag, gen = self.crop_tag(dataset, det, width, 0.0)
        table = self.table(dataset)
        camera, frame, index = table.cameras[int(table.cam[det])], int(table.frame[det]), int(table.idx[det])
        if also is not None and not (0 <= also < len(table) and int(table.cam[also]) == int(table.cam[det])
                                     and int(table.frame[also]) == frame and also != det):
            also = None

        def make() -> bytes:
            source = self.source(dataset)
            if camera not in source.dataset.cameras:
                raise AppError(404, "image.camera_unknown", camera=camera[:60])
            box, _keypoints = self._lookup(dataset, det)
            others = self._others(dataset, det)
            second = self._lookup(dataset, also)[0] if also is not None else None
            return render_room(source.image(camera, frame), box, others, width, second)

        key = (dataset, "room", det, width, gen) if also is None else (dataset, "room", det, width, gen, "also", also)
        return self._cached(key, make)

    def frame(self, dataset: str, camera: str, frame: int, width: int) -> bytes:
        width = snap(width)
        self.table(dataset)  # an imported recording only
        with self.foreground():
            return self._cached((dataset, "frame", camera, int(frame), width),
                                lambda: render_frame(self.source(dataset).image(camera, int(frame)), width))

    def close(self) -> None:
        self.prefetch.close()
        with self._lock:
            for source in self._sources.values():
                source.close()
            self._sources.clear()
            self._memory.clear()


_warming = threading.local()  # set while this thread runs Images.warm: source() then refuses to open a recording


def _write_atomic(path: Path, data: bytes) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        temporary.write_bytes(data)
        os.replace(temporary, path)
    except OSError as exc:  # a full or read-only disk costs speed, not the image
        log.warning("crop cache not written: %s", exc)

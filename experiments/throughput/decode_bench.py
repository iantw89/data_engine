"""How fast can the recordings be decoded, and are the pixels the same? (experiment; run in any interpreter with av + cv2)

    python experiments/throughput/decode_bench.py VIDEO [frames]

Prints: the stream's structure (key frames), frames per second of OpenCV's reader (what ExactFrameReader uses),
of PyAV on the CPU with and without frame threads, of PyAV with the NVDEC hardware decoder (frames downloaded),
whether each gives OpenCV's BGR pixels exactly, and how decoding scales over segments in parallel threads.
"""
from __future__ import annotations

import sys
import threading
import time

import av
import cv2
import numpy as np

path = sys.argv[1]
count = int(sys.argv[2]) if len(sys.argv) > 2 else 300


def stream_info():
    with av.open(path) as container:
        stream = container.streams.video[0]
        keys, pts = [], []
        for index, packet in enumerate(container.demux(stream)):
            if packet.pts is None:
                continue
            pts.append(packet.pts)
            if packet.is_keyframe:
                keys.append(len(pts) - 1)
        gaps = np.diff(keys)
        print(f"{stream.codec_context.name} {stream.codec_context.width}x{stream.codec_context.height} {stream.codec_context.pix_fmt}, "
              f"{len(pts)} packets, {len(keys)} key frames, gap median {np.median(gaps):.0f} max {gaps.max()} frames, "
              f"time base {stream.time_base}, colour {stream.codec_context.colorspace} range {stream.codec_context.color_range}")
        return np.array(keys), np.array(pts)


def opencv(n):
    capture = cv2.VideoCapture(path)
    frames = []
    started = time.perf_counter()
    for _ in range(n):
        ok, frame = capture.read()
        assert ok
        frames.append(frame) if len(frames) < 40 else None
    seconds = time.perf_counter() - started
    capture.release()
    return n / seconds, frames


def pyav(n, threads="AUTO", hw=None, to="bgr24", keep=40, interpolation=None):
    options = {}
    hwaccel = None
    if hw:
        from av.codec.hwaccel import HWAccel
        hwaccel = HWAccel(device_type=hw, allow_software_fallback=False)
    with av.open(path, hwaccel=hwaccel) as container:
        stream = container.streams.video[0]
        if not hw:
            stream.thread_type = threads
        frames, done = [], 0
        started = time.perf_counter()
        for frame in container.decode(stream):
            if to == "yuv":
                image = frame.to_ndarray()  # planes as they are
            elif interpolation is not None:
                image = frame.to_ndarray(format="bgr24", interpolation=interpolation)
            else:
                image = frame.to_ndarray(format="bgr24")
            if done < keep:
                frames.append(image)
            done += 1
            if done == n:
                break
        seconds = time.perf_counter() - started
    return n / seconds, frames


def same(a, b, label):
    worst = max(int(np.abs(x.astype(np.int16) - y.astype(np.int16)).max()) for x, y in zip(a, b))
    share = float(np.mean([np.mean(x != y) for x, y in zip(a, b)]))
    print(f"   {label}: largest pixel difference {worst}, share of differing values {share:.6f}")


keys, pts = stream_info()
fps, reference = opencv(count)
print(f"OpenCV reader: {fps:.1f} frames/s (one stream)")
for threads in ("AUTO", "NONE"):
    try:
        fps, frames = pyav(count, threads)
        print(f"PyAV CPU threads={threads} -> bgr24: {fps:.1f} frames/s")
        same(reference, frames, "against OpenCV")
    except Exception as exc:
        print("PyAV", threads, "failed:", type(exc).__name__, exc)
fps, _ = pyav(count, "AUTO", to="yuv")
print(f"PyAV CPU threads=AUTO -> yuv planes (no colour conversion): {fps:.1f} frames/s")
for name in ("BICUBIC", "BILINEAR", "POINT", "FAST_BILINEAR"):
    try:
        from av.video.reformatter import Interpolation
        fps, frames = pyav(60, "AUTO", interpolation=getattr(Interpolation, name), keep=40)
        same(reference, frames, f"PyAV bgr24 interpolation {name} against OpenCV")
    except Exception as exc:
        print("interpolation", name, "failed:", type(exc).__name__, exc)
for hw in ("cuda", "d3d11va"):
    try:
        fps, frames = pyav(count, hw=hw)
        print(f"PyAV hwaccel {hw} (download + bgr24): {fps:.1f} frames/s")
        same(reference, frames, "against OpenCV")
        fps, _ = pyav(count, hw=hw, to="yuv")
        print(f"PyAV hwaccel {hw} (download, yuv planes): {fps:.1f} frames/s")
    except Exception as exc:
        print("PyAV hwaccel", hw, "failed:", type(exc).__name__, exc)

# scaling: N threads, each decoding its own stretch with OpenCV / PyAV
def worker_cv(start, n, out):
    capture = cv2.VideoCapture(path)
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    for _ in range(n):
        capture.read()
    capture.release()
    out.append(n)


def worker_av(start, n, out):
    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "NONE"
        container.seek(int(pts[keys[np.searchsorted(keys, start, side="right") - 1]]), stream=stream)
        done = 0
        for frame in container.decode(stream):
            frame.to_ndarray(format="bgr24")
            done += 1
            if done == n:
                break
    out.append(n)


for label, worker in (("OpenCV", worker_cv), ("PyAV (no frame threads)", worker_av)):
    for parallel in (1, 4, 8, 16, 24):
        out, n = [], max(60, count // 2)
        threads = [threading.Thread(target=worker, args=(int(keys[min(len(keys) - 1, 3 * i)]), n, out)) for i in range(parallel)]
        started = time.perf_counter()
        [t.start() for t in threads]
        [t.join() for t in threads]
        print(f"{label}, {parallel} threads: {sum(out) / (time.perf_counter() - started):.1f} frames/s in total")

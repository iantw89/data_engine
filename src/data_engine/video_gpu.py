"""Frames decoded on the GPU (NVDEC) that are, byte for byte, the frames of the CPU readers - and stay on the GPU.

Two facts make that possible (REDESIGN 19.2, GPU decoding):

* **Decoding H.264 is specified bit-exactly.** The hardware decoder's Y and UV planes equal the software
  decoder's (checked on every recording tried). What differs between decoders is only what happens afterwards.
* **The CPU readers' colour conversion is a table.** OpenCV's reader (``ExactFrameReader``) and PyAV
  (``video.ExactDecoder``) both hand libswscale a yuv420p frame and ask for bgr24 at the same size. For that case
  libswscale computes every pixel from its own Y and its chroma sample alone - nearest chroma, limited-range
  BT.601 whatever the stream is tagged with, its own fixed-point rounding - with no dependence on position or
  neighbours. So the conversion *is* a table of 16.7 million (Y, U, V) -> BGR entries, and the table can be made by
  asking libswscale itself (``conversion_tables``: one frame holding every value, through the PyAV of this
  interpreter). B depends on (Y, U) only and R on (Y, V) only, so the tables are 64 kB, 16 MB and 64 kB.
  ``Nv12ToBgr`` looks them up on the GPU. Nothing about the arithmetic is assumed: whatever libswscale does on
  this machine is what the GPU reproduces.

``GpuDecoder`` demuxes with PyAV (the same seeking and the same identification of a frame by its presentation
time as ``video.ExactDecoder``), feeds the packets to NVDEC (PyNvVideoCodec) and converts the frames that are
wanted. ``GpuFrameFeed`` is ``video.FrameFeed`` with such decoders: items are CuPy arrays (H, W, 3) uint8 BGR.

Needs CuPy and PyNvVideoCodec - data_management's interpreter. ``available()`` says whether it can be used here
and why not; callers fall back to the CPU feed, which gives the same frames.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from .video import FORWARD, FrameFeed

# Versions of PyNvVideoCodec whose "Decode Error occurred for picture N" line ``ErrorWatch`` was checked against
# (measured as "damaged" by the retired engine's GPU verification, git history before the prune): the one signal that a GPU frame may differ from the CPU's.
VERIFIED = ("2.2.4",)
_TABLES = None
_TABLES_LOCK = threading.Lock()


def available() -> str | None:
    """None when frames can be decoded on the GPU in this interpreter, else the reason they cannot."""
    try:
        import av  # noqa: F401
        import cupy  # noqa: F401
        import PyNvVideoCodec  # noqa: F401
    except ImportError as exc:
        return f"{exc.name or exc} is not installed in this interpreter"
    version = getattr(PyNvVideoCodec, "__version__", "?")
    if version not in VERIFIED:
        return (f"PyNvVideoCodec {version}: how this version reports a damaged picture has not been checked "
                f"(video_gpu.VERIFIED: {', '.join(VERIFIED)})")
    try:
        import cupy

        if cupy.cuda.runtime.getDeviceCount() < 1:
            return "no CUDA device"
    except Exception as exc:  # no driver, no device
        return f"CUDA is not usable ({type(exc).__name__}: {exc})"
    return None


def all_values() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """4096 x 4096 luma and 2048 x 2048 chroma planes that hold every (Y, U, V) exactly once."""
    ly, lx = np.mgrid[0:4096, 0:4096]
    y = (((ly % 16) << 4) | (lx % 16)).astype(np.uint8)
    cy, cx = np.mgrid[0:2048, 0:2048]
    return y, (cx // 8).astype(np.uint8), (cy // 8).astype(np.uint8)


def swscale_bgr(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """What the CPU readers make of yuv420p planes: libswscale to bgr24 at the same size, through PyAV."""
    import av

    width = y.shape[1]
    frame = av.VideoFrame.from_ndarray(np.concatenate([y, u.reshape(-1, width), v.reshape(-1, width)]), format="yuv420p")
    return frame.reformat(format="bgr24").to_ndarray()


def conversion_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(B [Y, U], G [Y, U, V], R [Y, V]) uint8: libswscale's yuv420p -> bgr24 for every value, asked of the
    libswscale this interpreter's PyAV uses. Built once per process (about a second)."""
    global _TABLES
    with _TABLES_LOCK:
        if _TABLES is None:
            y, u, v = all_values()
            bgr = swscale_bgr(y, u, v)
            table = np.zeros((256, 256, 256, 3), np.uint8)
            table[y, np.repeat(np.repeat(u, 2, axis=0), 2, axis=1), np.repeat(np.repeat(v, 2, axis=0), 2, axis=1)] = bgr
            blue, red = table[:, :, 0, 0], table[:, 0, :, 2]
            if (table[..., 0] != blue[:, :, None]).any() or (table[..., 2] != red[:, None, :]).any():
                raise RuntimeError("libswscale's blue or red depends on the other chroma value: the conversion is not "
                                   "the per-pixel table this module assumes")
            _TABLES = (np.ascontiguousarray(blue), np.ascontiguousarray(table[..., 1]), np.ascontiguousarray(red))
        return _TABLES


def bgr_from_tables(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The table conversion on the CPU (planes: Y (H, W), U and V (H/2, W/2)) - what ``Nv12ToBgr`` computes;
    for tests and checks without a GPU."""
    blue, green, red = conversion_tables()
    up_u, up_v = np.repeat(np.repeat(u, 2, axis=0), 2, axis=1), np.repeat(np.repeat(v, 2, axis=0), 2, axis=1)
    return np.stack([blue[y, up_u], green[y, up_u, up_v], red[y, up_v]], axis=-1)


_DLLS: list = []


def _load_compiler() -> None:
    """Windows: CuPy compiles its kernels with NVRTC, which this interpreter has only inside the torch wheel
    (as data_management's ``live_detection._preload_gpu_libraries`` knows). Load it from there, once."""
    import importlib.util
    import os

    if os.name != "nt" or _DLLS:
        return
    import ctypes

    spec = importlib.util.find_spec("torch")
    directory = Path(spec.origin).parent / "lib" if spec is not None and spec.origin else None
    if directory is None or not directory.is_dir():
        return
    _DLLS.append(os.add_dll_directory(str(directory)))
    for pattern in ("nvrtc-builtins64*.dll", "nvrtc64_*.dll"):
        for library in directory.glob(pattern):
            try:
                _DLLS.append(ctypes.WinDLL(str(library)))
            except OSError:
                pass


class Nv12ToBgr:
    """NV12 planes on the GPU -> BGR (H, W, 3) uint8 on the GPU, by libswscale's own table. Thread-safe."""

    def __init__(self):
        _load_compiler()
        import cupy as cp

        blue, green, red = conversion_tables()
        self.blue, self.green, self.red = cp.asarray(blue.ravel()), cp.asarray(green.ravel()), cp.asarray(red.ravel())
        self.kernel = cp.RawKernel(r'''
        extern "C" __global__ void nv12_bgr(
            const unsigned char* y, const unsigned char* uv, const unsigned char* blue, const unsigned char* green,
            const unsigned char* red, unsigned char* out, int width, int height, int y_pitch, int uv_pitch) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= width * height) return;
            int column = i % width, row = i / width;
            int Y = y[row * y_pitch + column];
            const unsigned char* chroma = uv + (row / 2) * uv_pitch + (column / 2) * 2;  // nearest: one sample per 2x2
            int U = chroma[0], V = chroma[1];
            out[3 * i] = blue[(Y << 8) | U];
            out[3 * i + 1] = green[(Y << 16) | (U << 8) | V];
            out[3 * i + 2] = red[(Y << 8) | V];
        }
        ''', "nv12_bgr")
        self.kernel.compile()

    def __call__(self, y, uv, width: int, height: int, y_pitch: int, uv_pitch: int):
        """``y`` and ``uv``: CuPy arrays (any shape) whose memory starts at the planes."""
        import cupy as cp

        out = cp.empty((height, width, 3), np.uint8)
        count = width * height
        self.kernel(((count + 255) // 256,), (256,),
                    (y, uv, self.blue, self.green, self.red, out, np.int32(width), np.int32(height),
                     np.int32(y_pitch), np.int32(uv_pitch)))
        # the planes are the decoder's and are reused by its next call: the conversion has to be over before that
        cp.cuda.get_current_stream().synchronize()
        return out


def _plane(view):
    """A CuPy view of one plane of a decoded frame (the memory is the decoder's: valid until its next call)."""
    import cupy as cp

    described = view.__cuda_array_interface__
    shape = tuple(int(n) for n in described["shape"])
    memory = cp.cuda.UnownedMemory(int(described["data"][0]), int(np.prod(shape)), view)
    return cp.ndarray(shape, np.uint8, cp.cuda.MemoryPointer(memory, 0)), int(described["strides"][0])


FILTERS = {"h264": "h264_mp4toannexb", "hevc": "hevc_mp4toannexb"}


class GpuDecoder:
    """Frames of one file by index, decoded by NVDEC, as BGR CuPy arrays equal to ``video.ExactDecoder``'s
    images. One decoder per thread. ``stretch(frames)`` gives the wanted frames of one run of frames that lie
    close together (``video.stretches``): it seeks to the key frame before the first, feeds packets until the
    last has come out, and drains the decoder - so the next stretch starts clean, wherever it is."""

    def __init__(self, path: str, times: np.ndarray, converter: Nv12ToBgr):
        import av
        import PyNvVideoCodec as nvc
        from av.bitstream import BitStreamFilterContext

        self.path, self.times, self.converter = str(path), np.asarray(times, np.float64), converter
        self._nvc = nvc
        self._container = av.open(self.path)
        self._stream = self._container.streams.video[0]
        name = self._stream.codec_context.name
        if name not in FILTERS:
            raise RuntimeError(f"{self.path}: no GPU decoding for {name}")
        self._filter = BitStreamFilterContext(FILTERS[name], self._stream)  # NVDEC wants Annex B, MP4 holds AVCC
        self._reordered = bool(self._stream.codec_context.has_b_frames)
        codec = nvc.cudaVideoCodec.H264 if name == "h264" else nvc.cudaVideoCodec.HEVC
        self._decoder = nvc.CreateDecoder(gpuid=0, codec=codec, usedevicememory=True)
        self._base = int(self._stream.start_time or 0)
        self._tick = float(self._stream.time_base)
        spacing = np.diff(self.times)
        self._tolerance = 0.4 * float(spacing[spacing > 0].min()) if (spacing > 0).any() else 0.001
        self.decoded = 0  # frames that came out of the decoder, wanted or not

    def close(self) -> None:
        if self._container is not None:
            self._container.close()
        self._container, self._decoder = None, None

    def _index(self, pts: int) -> int:
        seconds = (pts - self._base) * self._tick
        index = int(np.searchsorted(self.times, seconds - self._tolerance))
        if index >= len(self.times) or abs(self.times[index] - seconds) > self._tolerance:
            raise RuntimeError(f"Decoded timestamp {seconds * 1000:.3f} ms has no exact match in {self.path}")
        return index

    def _feed(self, data: bytes | None, pts: int = 0) -> list:
        packet = self._nvc.PacketData()
        if data is None:  # end of stream: the decoder hands out what it still holds
            packet.bsl, packet.bsl_data = 0, 0
            packet.decode_flag = int(self._nvc.VideoPacketFlag.ENDOFSTREAM.value)
            return list(self._decoder.Decode(packet))
        held = np.frombuffer(data, np.uint8)  # keeps the bytes alive for the call
        packet.bsl, packet.bsl_data, packet.pts = len(data), int(held.ctypes.data), int(pts)
        return list(self._decoder.Decode(packet))

    def _packets(self, index: int):
        """Packets from the key frame at or before ``index`` on, as (frame index, Annex B bytes, pts, key)."""
        back = 0
        while True:
            target = max(0, index - back)
            self._container.seek(self._base + int(round(self.times[target] / self._tick)), stream=self._stream,
                                 backward=True, any_frame=False)
            self._filter.flush()
            demux = self._container.demux(self._stream)
            first = next((packet for packet in demux if packet.pts is not None), None)
            if first is None:
                raise OSError(f"Decode failed in {self.path}: nothing to read at frame {index}")
            if self._index(first.pts) <= index:
                break
            if target == 0:
                raise RuntimeError(f"Cannot reach frame {index} in {self.path}")
            back = max(40, back * 4)

        def walk():
            packet = first
            while packet is not None:
                if packet.pts is not None:
                    for out in self._filter.filter(packet):
                        yield self._index(out.pts), bytes(out), int(out.pts), bool(packet.is_keyframe)
                packet = next(demux, None)

        return walk()

    def stretch(self, frames):
        """Yield ``(index, BGR CuPy array)`` for the sorted frame numbers of one stretch."""
        wanted = [int(frame) for frame in frames]
        if not wanted:
            return
        if wanted[0] < 0 or wanted[-1] >= len(self.times):
            raise IndexError(f"Frames {wanted[0]}..{wanted[-1]} outside 0..{len(self.times) - 1}")
        waiting = set(wanted)
        last, past = wanted[-1], 0
        self._feed(None)  # whatever an earlier stretch left in the decoder

        def convert(decoded):
            for frame in decoded:
                self.decoded += 1
                index = self._index(frame.getPTS())
                if index in waiting:
                    waiting.discard(index)
                    (y, y_pitch), (uv, uv_pitch) = (_plane(view) for view in frame.cuda())
                    yield index, self.converter(y, uv, y.shape[1], y.shape[0], y_pitch, uv_pitch)

        for index, data, pts, key in self._packets(wanted[0]):
            # Everything up to the last wanted frame has been fed once a packet beyond it arrives - with reordered
            # (B) frames only at the next key frame, or after a decoder's worth of later packets.
            if index > last and (not self._reordered or key or past >= 16):
                break
            past += index > last
            yield from convert(self._feed(data, pts))
            if not waiting:
                return
        yield from convert(self._feed(None))
        if waiting:
            raise RuntimeError(f"Frame {min(waiting)} was skipped while decoding {self.path}")


class GpuFrameFeed(FrameFeed):
    """``video.FrameFeed`` whose frames are decoded by NVDEC: ``(camera, native frame, item)`` with ``item`` the
    BGR frame as a CuPy array (H, W, 3) uint8 - the same values as the CPU feed's image - or
    ``transform(camera, frame, array)``. Each of the ``workers`` threads owns a decoder session."""

    def __init__(self, dataset, times_of, wanted: dict, *, workers: int = 4, queue_items: int = 16, transform=None,
                 forward: int = FORWARD, longest: int = 240, converter: Nv12ToBgr | None = None):
        self.converter = converter if converter is not None else Nv12ToBgr()
        super().__init__(dataset, times_of, wanted, workers=workers, queue_items=queue_items, transform=transform,
                         forward=forward, longest=longest)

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
                    decoder = GpuDecoder(path, self.times_of(path), self.converter)
                before = decoder.decoded
                for local, image in decoder.stretch(frames.tolist()):
                    if self._stop.is_set():
                        return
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


class ErrorWatch:
    """Counts the damaged pictures the GPU decoder reports while the block runs.

    A frame whose bitstream is damaged is the one case where GPU and CPU frames differ: what a decoder shows
    for a picture it could not decode is not specified, and NVDEC conceals differently from libavcodec (found
    on the first picture of a segment file that starts with a duplicated key frame). NVDEC knows which pictures
    those are, but PyNvVideoCodec only *prints* it ("Decode Error occurred for picture N", on the process's
    standard output). So this routes file descriptor 1 through a pipe for the duration: every line still reaches
    the real output, and the decoder's error lines are counted. ``count()`` flushes first.
    """

    MARK = b"Decode Error occurred"

    def __init__(self):
        self.errors = 0
        self._saved = self._thread = None

    def __enter__(self):
        import atexit
        import os
        import sys

        sys.stdout.flush()
        self._flush_c()
        self._saved = os.dup(1)
        read, write = os.pipe()
        os.dup2(write, 1)
        os.close(write)
        self._thread = threading.Thread(target=self._pump, args=(read,), daemon=True)
        self._thread.start()
        atexit.register(self.__exit__)  # a worker that ends inside the block still gets its last lines out
        return self

    @staticmethod
    def _flush_c() -> None:
        import ctypes
        import os

        try:  # the decoder prints through the C runtime, which buffers when the output is not a console
            (ctypes.CDLL("ucrtbase") if os.name == "nt" else ctypes.CDLL(None)).fflush(None)
        except OSError:
            pass

    def _pump(self, read: int) -> None:
        import os

        rest = b""
        while True:
            data = os.read(read, 65536)
            if not data:
                break
            os.write(self._saved, data)
            lines = (rest + data).split(b"\n")
            rest = lines.pop()
            self.errors += sum(self.MARK in line for line in lines)
        self.errors += self.MARK in rest
        os.close(read)

    def count(self) -> int:
        """Damaged pictures reported so far (flushes what is buffered; a line still in the pipe may follow)."""
        import sys
        import time

        sys.stdout.flush()
        self._flush_c()
        time.sleep(0.05)
        return self.errors

    def __exit__(self, *exc) -> None:
        import os
        import sys

        if self._saved is None:
            return
        sys.stdout.flush()
        self._flush_c()
        os.dup2(self._saved, 1)  # closes the pipe's last writing end: the pump sees the end and stops
        self._thread.join(timeout=5)
        os.close(self._saved)
        self._saved = None

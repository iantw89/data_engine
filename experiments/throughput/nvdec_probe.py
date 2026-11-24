"""First look at NVDEC through PyNvVideoCodec (run in data_management's interpreter; experiment).

    <python> experiments/throughput/nvdec_probe.py VIDEO [frames]

Decodes with the package's demuxer and decoder into GPU memory, prints what a frame is (planes, shapes, pts),
compares the decoded Y and UV planes with the software decoder's (PyAV, yuv420p), and times decoding alone.
"""
from __future__ import annotations

import sys
import time

import av
import cupy as cp
import numpy as np
import PyNvVideoCodec as nvc

path = sys.argv[1]
count = int(sys.argv[2]) if len(sys.argv) > 2 else 120

def plane(view):
    """A CuPy view of one plane of a decoded frame (the memory belongs to the decoder)."""
    cai = view.__cuda_array_interface__
    shape = tuple(cai["shape"])
    memory = cp.cuda.UnownedMemory(cai["data"][0], int(np.prod(shape)), view)
    return cp.ndarray(shape, np.uint8, cp.cuda.MemoryPointer(memory, 0))


demuxer = nvc.CreateDemuxer(filename=path)
print("codec", demuxer.GetNvCodecId(), "size", demuxer.Width(), demuxer.Height(), "timebase", demuxer.GetTimebaseNum(),
      demuxer.GetTimebaseDen(), "colour", demuxer.ColorSpace(), demuxer.ColorRange(), "fps", demuxer.FrameRate())
print("caps", nvc.GetDecoderCaps(gpuid=0, codec=demuxer.GetNvCodecId(), chromaformat=demuxer.ChromaFormat(), bitdepth=demuxer.BitDepth()))
decoder = nvc.CreateDecoder(gpuid=0, codec=demuxer.GetNvCodecId(), usedevicememory=True)
frames, stamps = [], []
started = time.perf_counter()
first = True
for packet in demuxer:
    for frame in decoder.Decode(packet):
        if first:
            first = False
            views = frame.cuda()
            print("frame: format", frame.format, "shape", frame.shape, "strides", frame.strides, "framesize", frame.framesize(),
                  "pts", frame.getPTS(), "timestamp", frame.timestamp, "planes", len(views))
            for view in views:
                print("   plane", view.__cuda_array_interface__)
            print("packet: pts", packet.pts, "dts", packet.dts, "key", packet.key, "bsl", packet.bsl)
        if len(frames) < count:
            planes = [plane(view).get() for view in frame.cuda()]  # copies now: the surface is reused
            frames.append(planes)
        stamps.append(frame.getPTS())
    if len(stamps) >= max(count, 600):
        break
seconds = time.perf_counter() - started
print(f"{len(stamps)} frames in {seconds:.2f} s ({len(stamps) / seconds:.0f} frames/s including {len(frames)} downloads); "
      f"pts first {stamps[:5]} monotonic {all(b > a for a, b in zip(stamps, stamps[1:]))}")

with av.open(path) as container:
    stream = container.streams.video[0]
    print("pyav: start_time", stream.start_time, "time_base", stream.time_base)
    worst_y = worst_uv = 0
    for index, frame in enumerate(container.decode(stream)):
        if index >= len(frames):
            break
        y = np.frombuffer(frame.planes[0], np.uint8).reshape(frame.planes[0].height, frame.planes[0].line_size)[:, :frame.width]
        u = np.frombuffer(frame.planes[1], np.uint8).reshape(frame.planes[1].height, frame.planes[1].line_size)[:, :frame.width // 2]
        v = np.frombuffer(frame.planes[2], np.uint8).reshape(frame.planes[2].height, frame.planes[2].line_size)[:, :frame.width // 2]
        mine = frames[index]
        gy = mine[0].reshape(mine[0].shape[0], -1)[:frame.height, :frame.width]
        guv = mine[1].reshape(mine[1].shape[0], -1)[:frame.height // 2, :frame.width]
        worst_y = max(worst_y, int(np.abs(gy.astype(np.int16) - y).max()))
        worst_uv = max(worst_uv, int(np.abs(guv[:, 0::2].astype(np.int16) - u).max()), int(np.abs(guv[:, 1::2].astype(np.int16) - v).max()))
        if index == 0:
            print("pyav frame pts", frame.pts, "nvdec first pts", stamps[0])
    print(f"{min(index, len(frames))} frames compared with the software decoder: largest difference Y {worst_y}, UV {worst_uv}")

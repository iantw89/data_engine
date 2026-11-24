"""NVDEC fed by PyAV's demuxer: packets as Annex B bytes, flush and go on, seek. (experiment; data_management's python)

    <python> experiments/throughput/nvdec_probe2.py VIDEO
"""
from __future__ import annotations

import sys
import time

import av
import numpy as np
import PyNvVideoCodec as nvc
from av.bitstream import BitStreamFilterContext

path = sys.argv[1]
container = av.open(path)
stream = container.streams.video[0]
print("codec", stream.codec_context.name, "extradata", len(stream.codec_context.extradata or b""), "has_b_frames", stream.codec_context.has_b_frames)
bsf = BitStreamFilterContext("h264_mp4toannexb", stream)
decoder = nvc.CreateDecoder(gpuid=0, codec=nvc.cudaVideoCodec.H264, usedevicememory=True)
print("PacketData fields", [name for name in dir(nvc.PacketData) if not name.startswith("_")])


def feed(data: bytes | None, pts: int = 0):
    packet = nvc.PacketData()
    if data is None:
        packet.bsl, packet.bsl_data = 0, 0
        try:
            packet.decode_flag = int(nvc.VideoPacketFlag.ENDOFSTREAM.value)
        except Exception as exc:
            print("  (could not set the end-of-stream flag:", exc, ")")
    else:
        array = np.frombuffer(data, np.uint8)
        packet.bsl, packet.bsl_data, packet.pts = len(data), array.ctypes.data, pts
    return [frame.getPTS() for frame in decoder.Decode(packet)]


def run(start_pts: int, packets: int) -> list[int]:
    container.seek(start_pts, stream=stream, backward=True, any_frame=False)
    bsf.flush()
    seen, fed = [], 0
    for packet in container.demux(stream):
        if packet.pts is None:
            continue
        for out in bsf.filter(packet):
            seen += feed(bytes(out), out.pts)
        fed += 1
        if fed == packets:
            break
    return seen


started = time.perf_counter()
first = run(0, 40)
print("40 packets from the start ->", len(first), "frames, pts", first[:4], "...", first[-2:])
flushed = feed(None)
print("flush ->", len(flushed), "more:", flushed[:3], "...", flushed[-2:] if flushed else "")
target = int(round(300.0 / float(stream.time_base)))
second = run(target, 25)
print("after a seek to 300 s, 25 packets ->", len(second), "frames, pts", second[:3], "...")
flushed = feed(None)
print("flush ->", len(flushed), "more; last pts", flushed[-1] if flushed else None)
third = run(int(round(100.0 / float(stream.time_base))), 25)
flushed = feed(None)
print("after a seek back to 100 s ->", len(third) + len(flushed), "frames of 25 packets; first pts", (third + flushed)[0], "sorted",
      (third + flushed) == sorted(third + flushed))
# speed: 600 packets in order, no conversion
container.seek(0, stream=stream)
bsf.flush()
started, count = time.perf_counter(), 0
for packet in container.demux(stream):
    if packet.pts is None:
        continue
    for out in bsf.filter(packet):
        count += len(feed(bytes(out), out.pts))
    if count >= 1500:
        break
print(f"{count} frames in order: {count / (time.perf_counter() - started):.0f} frames/s (decode only, PyAV demux)")

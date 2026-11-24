"""Is GPU decoding the CPU reader's frames, value for value? (data_management's interpreter, with PyNvVideoCodec)

    <python> experiments/throughput/verify_gpu.py videos FILE [FILE ...] [--frames N]
    <python> experiments/throughput/verify_gpu.py bframes SOURCE_VIDEO OUT_DIR
    <python> experiments/throughput/verify_gpu.py planes FILE [--frames N]

``videos``: for each file, N frames drawn over the whole file plus a run of consecutive frames, the first and the
last frame are read with ``ExactFrameReader`` (OpenCV) and with ``video_gpu.GpuDecoder`` (NVDEC + the table
conversion, downloaded): every value must be equal. ``bframes``: the same on a clip encoded from SOURCE_VIDEO with
reordered (B) frames, every frame of it, in order and after seeks. ``planes``: the hardware decoder's Y and UV
planes against the software decoder's.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data_engine.video import stretches  # noqa: E402
from data_engine.video_gpu import GpuDecoder, Nv12ToBgr, _plane  # noqa: E402

from data_management.frame_index import ExactFrameReader, frame_times  # noqa: E402


def option(name: str, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def compare(path: str, wanted: np.ndarray, converter: Nv12ToBgr) -> tuple[int, int, float, float]:
    times = frame_times(path)
    started = time.perf_counter()
    decoder = GpuDecoder(path, times, converter)
    mine = {}
    for part in stretches(wanted):
        for index, image in decoder.stretch(part.tolist()):
            mine[index] = image.get()
    decoded = decoder.decoded
    decoder.close()
    gpu_seconds = time.perf_counter() - started
    started = time.perf_counter()
    reader = ExactFrameReader(path)
    differing = 0
    for index in wanted.tolist():
        reference = reader.read(int(index))
        if reference.shape != mine[int(index)].shape or not np.array_equal(reference, mine[int(index)]):
            differing += 1
    reader.close()
    return differing, decoded, gpu_seconds, time.perf_counter() - started


def main() -> int:
    command = sys.argv[1]
    files = [value for index, value in enumerate(sys.argv[2:], 2) if not value.startswith("--") and sys.argv[index - 1] != "--frames"]
    count = option("--frames", 30)
    rng = np.random.default_rng(0)
    if command == "planes":
        import av
        import PyNvVideoCodec as nvc

        worst = {"Y": 0, "UV": 0}
        compared = 0
        demuxer = nvc.CreateDemuxer(filename=files[0])
        decoder = nvc.CreateDecoder(gpuid=0, codec=demuxer.GetNvCodecId(), usedevicememory=True)
        with av.open(files[0]) as container:
            software = container.decode(container.streams.video[0])
            for packet in demuxer:
                for frame in decoder.Decode(packet):
                    (y, _), (uv, _) = (_plane(view) for view in frame.cuda())
                    y, uv = y.get()[..., 0], uv.get()
                    reference = next(software)
                    assert reference.pts == frame.getPTS(), (reference.pts, frame.getPTS())
                    planes = [np.frombuffer(p, np.uint8).reshape(p.height, p.line_size)[:, :p.width] for p in reference.planes]
                    worst["Y"] = max(worst["Y"], int(np.abs(y.astype(np.int16) - planes[0]).max()))
                    worst["UV"] = max(worst["UV"], int(np.abs(uv[..., 0].astype(np.int16) - planes[1]).max()),
                                      int(np.abs(uv[..., 1].astype(np.int16) - planes[2]).max()))
                    compared += 1
                if compared >= count:
                    break
        print(f"{files[0]}: {compared} frames, hardware against software decoder: largest difference Y {worst['Y']}, UV {worst['UV']}")
        return 1 if worst["Y"] or worst["UV"] else 0
    converter = Nv12ToBgr()
    bad = 0
    if command == "bframes":
        import av

        source, out = files[0], Path(files[1])
        out.mkdir(parents=True, exist_ok=True)
        clip = out / "reordered.mp4"
        with av.open(source) as container:
            pictures = [frame.to_ndarray(format="bgr24") for _, frame in zip(range(45), container.decode(container.streams.video[0]))]
        target = av.open(str(clip), "w")
        stream = target.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = pictures[0].shape[1], pictures[0].shape[0], "yuv420p"
        stream.options = {"g": "12", "bf": "3", "b-pyramid": "normal", "preset": "veryfast", "crf": "20"}
        for picture in pictures:
            for packet in stream.encode(av.VideoFrame.from_ndarray(picture, format="bgr24")):
                target.mux(packet)
        for packet in stream.encode():
            target.mux(packet)
        target.close()
        with av.open(str(clip)) as container:
            video = container.streams.video[0]
            packets = [packet for packet in container.demux(video) if packet.pts is not None]
            reordered = sum(1 for a, b in zip(packets, packets[1:]) if b.pts < a.pts)
            print(f"{clip.name}: {len(packets)} frames, has_b_frames {video.codec_context.has_b_frames}, "
                  f"{reordered} packets come before an earlier-shown one")
        total = len(frame_times(str(clip)))
        for label, wanted in (("every frame in order", np.arange(total)), ("the last three", np.arange(total - 3, total)),
                              ("scattered", np.array([0, 5, 6, 7, 19, 20, 33, total - 1])), ("one in the middle of a group", np.array([17]))):
            differing, decoded, _, _ = compare(str(clip), wanted, converter)
            bad += differing
            print(f"   {label}: {len(wanted)} frames compared, {differing} differ ({decoded} decoded)")
        return 1 if bad else 0
    for path in files:
        times = frame_times(path)
        total = len(times)
        start = int(rng.integers(0, max(1, total - 30)))
        wanted = np.unique(np.concatenate([rng.choice(total, size=min(count, total), replace=False),
                                           np.arange(start, min(total, start + 25)), [0, total - 1]]))
        differing, decoded, gpu_seconds, cpu_seconds = compare(path, wanted, converter)
        bad += differing
        print(f"{Path(path).name}: {len(wanted)} of {total} frames compared, {differing} differ"
              + ("" if differing else " - every value equal") + f"; GPU {gpu_seconds:.1f} s ({decoded} decoded), OpenCV {cpu_seconds:.1f} s")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

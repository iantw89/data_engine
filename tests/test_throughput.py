"""The fast paths give what the slow ones gave: frames, the recovery's cache keys, cases judged in processes,
and the worker that stays up (no GPU, no recordings: a small encoded clip and a simulated scene)."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from data_engine.config import RECIPE
from data_engine.dataset import Camera, Dataset, Part
from data_engine.engine import Context
from data_engine.solve import coverage
from data_engine.stages import ingest, recover
from data_engine.video import ExactDecoder, ExactReader, FrameFeed, stretches
from synthetic_scene import HAVE_CALIBRATION, IMG_H, IMG_W, SceneBuilder, stationary

av = pytest.importorskip("av")


# --------------------------------------------------------------------------- frames
def encode_clip(path, frames: int = 70, size=(96, 64), key_every: int = 10):
    """An H.264 clip whose frames can be told apart; returns the frame times (seconds from the first)."""
    try:
        container = av.open(str(path), "w")
        stream = container.add_stream("libx264", rate=10)
    except Exception as exc:  # no encoder in this build: nothing to test with
        pytest.skip(f"no H.264 encoder: {exc}")
    stream.width, stream.height, stream.pix_fmt = size[0], size[1], "yuv420p"
    stream.options = {"g": str(key_every), "bf": "0", "preset": "ultrafast"}
    rng = np.random.default_rng(3)
    base = rng.integers(0, 255, (size[1], size[0], 3), np.uint8)
    for index in range(frames):
        image = np.roll(base, 3 * index, axis=1).copy()
        image[:8, :8] = index * 3
        for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        pts = sorted(packet.pts for packet in container.demux(video) if packet.pts is not None)
        times = (np.array(pts) - pts[0]) * float(video.time_base)
    assert len(times) == frames
    return times


def test_the_libav_decoder_returns_the_bytes_of_the_opencv_reader_at_any_frame(tmp_path):
    times = encode_clip(tmp_path / "clip.mp4")
    reference = ExactReader(str(tmp_path / "clip.mp4"), times)
    decoder = ExactDecoder(str(tmp_path / "clip.mp4"), times)
    try:
        for index in (0, 1, 2, 37, 38, 5, 69, 30, 31, 55, 9, 10, 11):  # in order, backwards, across key frames
            assert np.array_equal(decoder.read(index), reference.read(index)), index
        with pytest.raises(IndexError):
            decoder.read(70)
    finally:
        reference.close()
        decoder.close()


def test_a_wanted_frame_costs_at_most_a_key_frame_interval(tmp_path):
    times = encode_clip(tmp_path / "clip.mp4")
    decoder = ExactDecoder(str(tmp_path / "clip.mp4"), times)
    decoder.read(47)  # key frames every 10: decoding starts at 40
    assert decoder.decoded == 8
    decoder.read(49)  # within reach: no seek
    assert decoder.decoded == 10
    decoder.close()


def test_stretches_cut_where_a_seek_is_cheaper_and_after_a_long_run():
    parts = stretches(np.array([3, 4, 5, 40, 41, 300]), forward=24)
    assert [part.tolist() for part in parts] == [[3, 4, 5], [40, 41], [300]]
    parts = stretches(np.arange(10), longest=4)
    assert [part.tolist() for part in parts] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert stretches(np.zeros(0, int)) == []


def test_the_feed_delivers_every_wanted_frame_once_whatever_the_order(tmp_path):
    times = {name: encode_clip(tmp_path / f"{name}.mp4", frames=60) for name in ("a", "b")}
    dataset = Dataset("unit_20250101000000_20250101010000", "unit", "20250101000000", "20250101010000")
    for name in times:  # camera b starts five frames into its file
        dataset.cameras[name] = Camera(camera_id=name, calibration_id="0", width=96, height=64, fps=10.0,
                                       parts=[Part(str(tmp_path / f"{name}.mp4"), 5 if name == "b" else 0, 50)])
    wanted = {"a": np.array([0, 1, 2, 30, 49, 17]), "b": np.array([44, 3, 4, 5])}
    seen = {}
    with FrameFeed(dataset, lambda path: times[path[-5]], wanted, workers=3, queue_items=2,
                   transform=lambda camera, frame, image: int(image[0, 0, 0])) as feed:
        for camera, frame, marker in feed:
            assert (camera, frame) not in seen
            seen[(camera, frame)] = marker
    assert sorted(seen) == sorted((camera, int(frame)) for camera, frames in wanted.items() for frame in frames)
    # the corner patch holds 3 * the file's frame number (the encoder may move it by a little)
    assert all(abs(marker - 3 * (frame + (5 if camera == "b" else 0))) <= 4 for (camera, frame), marker in seen.items())


def test_a_decoding_error_ends_the_feed_and_is_raised(tmp_path):
    times = encode_clip(tmp_path / "a.mp4", frames=20)
    dataset = Dataset("unit_20250101000000_20250101010000", "unit", "20250101000000", "20250101010000")
    dataset.cameras["a"] = Camera(camera_id="a", calibration_id="0", width=96, height=64, fps=10.0,
                                  parts=[Part(str(tmp_path / "a.mp4"), 0, 40)])  # claims more frames than the file has
    feed = FrameFeed(dataset, lambda path: np.concatenate([times, times[-1] + 0.1 * np.arange(1, 21)]), {"a": np.array([2, 35])})
    with pytest.raises(RuntimeError, match="decoding failed"):
        list(feed)
    feed.close()


# --------------------------------------------------------------------------- the recovery's cache and worker
def test_cache_keys_are_the_rows_bytes():
    keys = np.array([[0, 5, 10, 20, 30, 40], [1, 5, 10, 20, 30, 40], [0, 5, 10, 20, 30, 40]], np.int64)
    found = recover.key_bytes(keys)
    assert len(found) == 3 and found[0] == found[2] != found[1] and len(found[0]) == 48
    assert recover.key_bytes(np.zeros((0, 6), np.int64)) == []


WORKER = r"""
import json, sys
print("loading", flush=True)
print("READY in 0.0 s", flush=True)
for line in sys.stdin:
    request = json.loads(line)
    if request.get("crash"):
        sys.exit(3)
    print("working on", request["n"], flush=True)
    print("RESULT ok" if request["n"] % 2 == 0 else "RESULT failed odd number", request["n"], flush=True)
"""


def make_context(tmp_path):
    workspace = SimpleNamespace(path=lambda *parts: tmp_path.joinpath(*parts))
    return Context(workspace=workspace, round=4, stage="recover")  # type: ignore[arg-type]


def test_a_worker_session_answers_request_after_request_and_ends_with_close(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(WORKER, encoding="utf-8")
    session = ingest.WorkerSession(make_context(tmp_path), [sys.executable, script])
    assert session.request({"n": 2}) == (True, "2")
    assert session.request({"n": 3}) == (False, "odd number 3")
    assert session.request({"n": 4}) == (True, "4")  # a failed request does not end the worker
    process = session.process
    assert session.close() == 0 and process.poll() == 0
    log = (tmp_path / "logs" / "recover.log").read_text(encoding="utf-8")
    assert "working on 3" in log and "exit code 0 after 3 requests" in log


def test_a_worker_that_dies_is_a_failed_request_not_a_hang(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(WORKER, encoding="utf-8")
    session = ingest.WorkerSession(make_context(tmp_path), [sys.executable, script])
    succeeded, said = session.request({"crash": True})
    assert not succeeded and "exit code 3" in said
    assert session.request({"n": 2})[0] is False
    session.close()
    with pytest.raises(RuntimeError, match="did not start"):
        ingest.WorkerSession(make_context(tmp_path), [sys.executable, "-c", "print('no ready line')"])


# --------------------------------------------------------------------------- cases judged in processes
@pytest.mark.skipif(not HAVE_CALIBRATION, reason="standard calibration not available")
def test_cases_judged_in_processes_give_what_one_after_the_other_gives():
    T = 40
    sim = SceneBuilder(T=T, seed=2)
    people = [sim.add_person(stationary((100 + 60 * k, 50 + 30 * k), T)) for k in range(2)]
    for person in people:
        sim.see(person, ["0", "1", "3", "5"])
    built = sim.build()
    scene = built.scene
    scene.workspace = SimpleNamespace(dataset=SimpleNamespace(
        cameras={camera.camera: SimpleNamespace(width=IMG_W, height=IMG_H) for camera in scene.cameras}))
    # the tracks know both people except between 12 and 26: the recovery has to find those from "pixels"
    linked_track, when, xyz = [], [], []
    for person in people:
        for t in [t for t in range(T) if not 12 <= t < 26]:
            linked_track.append(person), when.append(t), xyz.append(built.truth[person][t])
    linked_track, when, xyz = np.array(linked_track), np.array(when), np.array(xyz, np.float64)
    root = xyz[:, [11, 12]].mean(axis=1)

    def read(plan):
        """The pose model: the person nearest the hint, as that camera sees them."""
        keypoints = np.full((len(plan.job_case), 17, 3), np.nan, np.float32)
        for job, case in enumerate(plan.job_case):
            t, cam = int(plan.t[case]), scene.cameras[int(plan.job_camera[job])].cam
            truth = min((built.truth[person][t] for person in people),
                        key=lambda pose: np.linalg.norm(pose[[11, 12]].mean(axis=0) - plan.root[case]))
            keypoints[job, :, :2], keypoints[job, :, 2] = cam.project(truth), 0.9
        return keypoints, plan.job_box.copy()

    def run(pool):
        return coverage.recover_iteratively(scene, linked_track, when, root, xyz, read, RECIPE["geometry"], RECIPE["coverage"],
                                            log=lambda message: None, pool=pool)

    alone = run(None)
    pool = coverage.AcceptPool(scene, 2, chunk=3, at_least=1)
    try:
        together = run(pool)
    finally:
        pool.close()
    assert len(alone["arrays"]["t"]) >= 20  # it did recover the gap
    assert alone["passes"] == together["passes"]
    for name, value in alone["arrays"].items():
        assert np.array_equal(value, together["arrays"][name], equal_nan=value.dtype.kind == "f"), name
    assert json.dumps(sorted(map(str, alone["rejected"]))) == json.dumps(sorted(map(str, together["rejected"])))


# --------------------------------------------------------------------------- a vector for every kept detection
def test_the_dense_pass_embeds_every_kept_detection_once_and_can_be_continued(tmp_path):
    torch = pytest.importorskip("torch")
    from data_engine.reid_finetune import dense
    from data_engine.video import index_cache_path

    clip = tmp_path / "a.mp4"
    times = encode_clip(clip, frames=30)
    (tmp_path / "frame_index").mkdir()
    np.save(index_cache_path(str(clip), tmp_path / "frame_index"), times)
    dataset = Dataset("unit_20250101000000_20250101010000", "unit", "20250101000000", "20250101010000")
    dataset.cameras["a"] = Camera(camera_id="a", calibration_id="0", width=96, height=64, fps=10.0, parts=[Part(str(clip), 0, 30)])
    workspace = SimpleNamespace(dataset=dataset, path=lambda *parts: tmp_path.joinpath(*parts),
                                site=SimpleNamespace(values={"throughput": {"cut_processes": 2}}))
    # two detections on every third frame; the second of each frame is not kept, one kept box is too small to cut
    frames = np.arange(0, 30, 3)
    frame_of_row = np.repeat(frames, 2)
    start = np.zeros(31, np.int64)
    start[1:] = np.cumsum(np.isin(np.arange(30), frames) * 2)
    boxes = np.tile(np.array([[10.0, 8.0, 50.0, 60.0, 0.9], [40.0, 4.0, 90.0, 62.0, 0.8]], np.float32), (len(frames), 1))
    boxes[4, :4] = [10, 10, 12, 13]
    keypoints = np.zeros((len(boxes), 17, 3), np.float32)
    kept = np.tile([True, False], len(frames))
    camera = SimpleNamespace(camera="a", index=0, kept=kept, cam=None,
                             detections=SimpleNamespace(frame_of_row=frame_of_row, start=start, boxes=boxes, keypoints=keypoints))
    scene = SimpleNamespace(cameras=[camera])

    class Mean(torch.nn.Module):  # a vector that says which crop it came from
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            return (x.mean(dim=(1, 2, 3))[:, None] * self.scale).repeat(1, dense.DIM) + torch.arange(dense.DIM)[None] * 1e-3

    first = dense.embed_all(workspace, scene, Mean().eval(), tmp_path / "vectors", batch=4, frame_limit=6, log=lambda m: None)
    assert first["frames"] == 6 and first["crops"] == 5 and first["too_small"] == 1
    rest = dense.embed_all(workspace, scene, Mean().eval(), tmp_path / "vectors", batch=4, log=lambda m: None)
    assert rest["frames"] == 4 and rest["crops"] == 4  # only what was left
    rows, vectors, state = dense.load(tmp_path / "vectors", "a")
    assert rows.tolist() == np.flatnonzero(kept).tolist()
    assert state.tolist() == [1, 1, 2, 1, 1, 1, 1, 1, 1, 1]
    norms = np.linalg.norm(np.asarray(vectors, np.float32), axis=1)
    assert np.allclose(norms[state == 1], 1.0, atol=1e-3) and norms[2] == 0
    again = dense.embed_all(workspace, scene, Mean().eval(), tmp_path / "vectors", log=lambda m: None)
    assert again["crops"] == 0 and again["frames"] == 0


# --------------------------------------------------------------------------- the GPU decoder's colour conversion (its CPU twin)
def test_the_colour_table_is_libswscale_for_every_value_and_any_frame():
    """``video_gpu`` converts NV12 by a table asked of libswscale itself: the table must be what libswscale makes of
    a frame, whatever the frame (own Y, nearest chroma - no dependence on position or neighbours)."""
    from data_engine import video_gpu

    rng = np.random.default_rng(5)
    for width, height in ((96, 64), (132, 72), (2048, 16)):
        y = rng.integers(0, 256, (height, width), np.uint8)
        u = rng.integers(0, 256, (height // 2, width // 2), np.uint8)
        v = rng.integers(0, 256, (height // 2, width // 2), np.uint8)
        assert np.array_equal(video_gpu.bgr_from_tables(y, u, v), video_gpu.swscale_bgr(y, u, v)), (width, height)
    blue, green, red = video_gpu.conversion_tables()
    assert blue.shape == (256, 256) and green.shape == (256, 256, 256) and red.shape == (256, 256)
    assert tuple(int(table[16, 128] if table.ndim == 2 else table[16, 128, 128]) for table in (blue, green, red)) == (0, 0, 0)
    assert tuple(int(table[235, 128] if table.ndim == 2 else table[235, 128, 128]) for table in (blue, green, red)) == (255, 255, 255)


def test_the_table_conversion_gives_the_decoders_frames_of_an_encoded_clip(tmp_path):
    """Decoded planes through the table = the BGR frame the CPU decoder (and OpenCV's reader) hands out."""
    from data_engine import video_gpu

    times = encode_clip(tmp_path / "clip.mp4", frames=12)
    reference = ExactReader(str(tmp_path / "clip.mp4"), times)
    with av.open(str(tmp_path / "clip.mp4")) as container:
        for index, frame in enumerate(container.decode(container.streams.video[0])):
            planes = [np.frombuffer(p, np.uint8).reshape(p.height, p.line_size)[:, :p.width] for p in frame.planes]
            assert np.array_equal(video_gpu.bgr_from_tables(*planes), reference.read(index)), index
    reference.close()


def test_gpu_decoding_says_why_it_is_not_available_instead_of_failing():
    from data_engine import video_gpu

    reason = video_gpu.available()
    assert reason is None or isinstance(reason, str) and reason  # the engine's own interpreter has no CuPy: a reason


def test_the_decoders_damage_reports_are_counted_and_still_reach_the_output(tmp_path):
    """NVDEC reports a damaged picture only as a printed line; ``ErrorWatch`` counts those lines (child process:
    it reroutes the process's standard output)."""
    import subprocess

    script = tmp_path / "watch.py"
    script.write_text(
        "import os, sys\n"
        "from data_engine.video_gpu import ErrorWatch\n"
        "print('before', flush=True)\n"
        "with ErrorWatch() as watch:\n"
        "    print('a line of the worker', flush=True)\n"
        "    os.write(1, b'Decode Error occurred for picture 0\\nsomething else\\nDecode Error occurred for picture 8\\n')\n"
        "    first = watch.count()\n"
        "    os.write(1, b'Decode Error occurred for picture 9\\n')\n"
        "    second = watch.count()\n"
        "print('counted', first, second, watch.errors, flush=True)\n", encoding="utf-8")
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                          env={**__import__("os").environ, "PYTHONPATH": str(__import__("pathlib").Path(recover.__file__).parents[2])})
    assert done.returncode == 0, done.stderr
    lines = done.stdout.split("\n")
    assert "counted 2 3 3" in lines and "a line of the worker" in lines and lines.count("something else") == 1
    assert sum("Decode Error occurred" in line for line in lines) == 3

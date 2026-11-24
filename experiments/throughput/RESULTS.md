# Decoding, cutting and the recovery: where the time went and what was built (2026-11-23)

The owner: "can we parallelize the process that decodes and cuts. Or better yet, can we move that to GPU too?
Let's also optimize the recovery implementation through parallelization, GPU usage, and anything else we can do."

Two consumers of the same machinery: the recover stage, and the re-id embedding passes. Nothing here changes a
result; the evidence is in section 5. Branch `throughput` (on top of `vitpose-switch`). Scripts in this
directory; outputs in `C:\data_engine_data\_scratch\throughput`.

**All timings were taken on a shared machine**: two ViTPose fine-tunes held 15 to 23 of 24.5 GB of the GPU and
used it at 20 to 100%, tracker sweeps kept the CPU 65 to 90% busy, and free memory fell to 2 GB at times (two of
my runs had to be stopped for it). Before/after pairs were run the same afternoon; absolute numbers on a quiet
machine will be better, and I could not take them.

## 1. Profile: where the time went

**Recovery** (felix's records; golden rerun with the unchanged code, section 3):

| what | measured | why |
|---|---|---|
| reading frames | OpenCV's reader: 54-65 frames/s in order, 0.56-0.70 s for a frame that is not the next one (398 scattered golden frames: 277 s; 273 felix frames: 153 s) | one thread per camera; a frame out of reach costs a seek plus forty frames; one within 120 frames is reached by decoding everything in between |
| starting the worker | about 37 s per pass on golden (Python, CUDA, the TensorRT engine); felix had 40 to 74 passes | the worker was a new process for every pass |
| the pose model | fed 8 frames = about 9 crops per call; the engine alone does 4,000 crops/s | `GpuViTPose` takes at most 8 source images per call, and a recovery frame holds one or two wanted people |
| uploading frames | 4 ms a frame, in the one thread that also runs the model | 9.4 MB per frame |
| planning and judging cases (CPU) | felix: 872-907 s of a round with no crop to read; golden: 82 s | Python, one case after the other: 548,000 calls to OpenCV's projection for golden; plus tables rebuilt from every measured row on each pass |
| looking up the pose cache | a Python tuple per key, 663,000 keys | |

Felix's big round: 216,594 crops in 3,501 s of worker time (62 crops/s) plus about 14 minutes of CPU.

**Re-id embedding** (measured by the "reid-check" fork, `reid_check/batching_measurements.md`, and here):
decoding 63 frames/s per camera with OpenCV; cutting a crop with its mask 0.5 ms (1,900/s in one thread, but
Python: threads do not add up - 695 crops/s with 12 or 24 threads cutting); the model alone 1,700-1,800 crops/s
at full and 2,600-3,100 at half precision on a free GPU, 390-790 / 620-1,180 on the shared one. The engine's own
passes (a few crops on frames far apart) ran at 4 to 22 crops/s: seeks.

## 2. Decoding: what is possible (golden camera 0: H.264 High, 2048x1536, a key frame every 20 frames)

| decoder | frames/s |
|---|---:|
| OpenCV reader, one stream in order (what `ExactReader` / `ExactFrameReader` use) | 54-65 |
| OpenCV, 4 / 8 / 16 / 24 streams side by side | 135 / 160 / 202 / 206 |
| libav (PyAV), one stream, frame threads | 225 |
| libav, one stream, no frame threads | 81 |
| libav, 4 / 8 / 16 / 24 streams side by side, no frame threads | 221 / 315 / 385 / 399 |
| ffmpeg on the CPU, all threads, no colour conversion | 366 (9.5 s of CPU per 1,000 frames) |
| NVDEC (ffmpeg), frames stay on the GPU | 536 per stream (0.4 s of CPU per 1,000 frames) |
| NVDEC (ffmpeg), frames downloaded | 384 |
| PyAV's hardware path (cuda or d3d11va), downloaded | 77-105; its BGR differs from the CPU's in 25% of the values (up to 63) |

* **libav on the CPU gives OpenCV's bytes** (same libswscale conversion): all four interpolation settings, both
  interpreters (OpenCV 4.13 in data_management, 5.1 in the engine).
* **`FrameFeed`** (12 threads): 398 scattered golden frames in 8.5 s (2,613 decoded) against 277 s; 273 felix
  frames in 10.4 s against 153 s; every frame of seven cameras: 221 frames/s (283 with 24 threads) with the
  machine 90% busy.
* **GPU decoding was not built.** It is the next lever (section 7): faster per stream and almost free of CPU,
  but it needs a package in data_management's interpreter and an exact colour conversion.

## 3. Recovery: what was built, and before / after

* `video.ExactDecoder` + `FrameFeed`: only wanted frames are decoded, from the key frame before each, in
  `throughput.decoders` threads (12); a bounded queue.
* The worker stays up for all passes of a stage (`recover_trt.py --serve`, `WorkerSession`): one start, one
  engine load. It ends when the engine's pipe closes.
* A frame is uploaded by the thread that decoded it; the model gets `throughput.recover_frames` (32) frames per
  call - the crops of all of them in its own batches of 64 (`prepare` / `execute_peaks`, the two calls
  `heatmaps_from_sources` makes itself, without its limit of eight sources).
* The CPU side: a case is judged from its own inputs (`coverage.accept_case`), so `AcceptPool`
  (`throughput.accept_processes`, 6) judges the cases of a pass and projects the hints of a plan in processes,
  in order; the per-pass tables are built from the instants a plan asks about; the cache is keyed by row bytes
  and grows by doubling.

Golden copy, recovery from nothing (8 passes, 17,399 crops asked, 14,113 read, 1,108 positions), same afternoon:

| | stage | worker | crops read per second of worker |
|---|---:|---:|---:|
| unchanged code (968fb04) | 880.6 s | 811.8 s (550 s reading, about 260 s in seven starts) | 17 |
| new, 8 frames per call | 259.4 s | 203.5 s | 69 |
| new, 32 frames per call | 202.5 s | 174.0 s | 81 |

4.3 times in all. In the last run the worker waited 28 s for frames in total (27,515 decoded for 12,726 wanted);
124 s were the pose model's side on the shared GPU (crop kernel 28 s, execution 69 s for 28,000 crop reads -
about 400 a second where the engine alone does 4,000 - download 16 s), 18 s the one engine load, about 28 s the
CPU side. On a free GPU the model's side should shrink to 15-20 s, the stage to roughly 90 s.

The CPU side alone (every crop served from a kept cache; `profile_cpu.py`):

| | before | after, 6 processes |
|---|---:|---:|
| golden (8 passes, 17,399 crops) | 82.3 s (same afternoon; 43 s in the live record) | 20.0-21.7 s |
| felix (49 passes, 419,877 crops, 33,643 positions - the live result) | 872-907 s (live records, r010 and r012) | 414 s, machine 85-90% busy |

**Felix, projected** (390,000 crops asked = 780,000 pose reads on about 146,000 distinct frames, twice as many
decoded as in golden): decoding 13-19 minutes at 300-400 frames/s, beside it the pose model: ViTPose-B about
6.5 minutes at 2,000 reads/s, ViTPose-H about 21 minutes at 620/s (both with upload, free GPU); then the CPU
side, 7 minutes as measured under load. **About 20-26 minutes with B and 28-30 with H**, against 92 minutes for
the same work as recorded (4,642 s of worker time in r006 + r009, 15 minutes of CPU). An estimate: no felix run
was made. With H the recovery is bound by the model, with B by decoding.

## 4. Re-id embedding: what was built, and before / after

* `reid.extract_embeddings` (generic model: swap check, link ranking) and `reid_finetune.crops.cut` (the
  recording's model: fine-tune, link ranking, Build-people index) read through `FrameFeed`: the frames they
  want are far apart, which is what cost 0.26 to 0.7 s each. Same crops, same vectors. (A quadratic grouping of
  rows by frame in `extract_embeddings` is gone too.)
* `reid_finetune/dense.py` `embed_all`: the pass that embeds **every kept detection** (what a tracker with
  appearance needs). `throughput.cut_processes` (8) processes decode and cut - processes, because cutting is
  Python; they read the detections memory-mapped - crops come back through `processes + 4` shared-memory blocks
  of 25 MB (a process waits for a free block: nothing piles up), one copy into a pinned buffer, fixed batches
  on the GPU, only vectors kept (float16), resumable per detection.

Golden, 300 frames of each camera (17,080 crops), generic model, other people blanked:

| | crops/s | bound by |
|---|---:|---|
| the experiment's pass (`experiments/reid_tracking/embed.py`, earlier report) | about 300 (three vectors per crop) | the GPU and small batches |
| cutting in the decoding threads (first version here) | 695 for decode + cut | Python (the GIL) |
| `dense.embed_all`, a stand-in that only averages, on the GPU | 991 including start-up | waiting for crops 5.5 of 17 s |
| `dense.embed_all`, the model, full precision, batch 256 | 868 | the model: 14.3 of 19.7 s; waited 2.2 s for crops |
| `dense.embed_all`, half precision | 328 and 384 in two runs | the shared GPU (half precision was the slower one all afternoon) |

Vectors against the earlier experiment's `general_blank` set, 17,080 crops: full precision largest difference
0.00013 (the float16 step), lowest cosine 0.99994; half precision 0.0014 / 0.99994.

**Felix, projected** (1,411,377 crops): 27 minutes at today's 868 crops/s; on a free GPU the model allows
1,700-1,800 crops/s at full precision (13-14 minutes) and 2,600-3,100 at half (8-9 minutes, if this process
keeps up: with the stand-in it moved about 2,200 crops/s on the shared GPU). Against about 80 minutes.

## 5. Nothing changes: the evidence

* Frames: `verify_frames.py` in data_management's interpreter - 398 frames of golden's seven cameras and 273 of
  felix's, drawn over the whole recordings plus runs of consecutive frames, read with `ExactFrameReader` and
  through `FrameFeed`: byte for byte the same. A unit test does the same on an encoded clip.
* Recovery: `bench_recover.py compare baseline new` and `baseline new2` - `tracks3d_recovered.npz` (21
  arrays), `recover_rejected.npz` (13) and `poses_cache.npz` (keys, keypoints, boxes of 14,113 crops): identical.
  The poses do not depend on the order of the frames or on how many crops a call holds.
* CPU side: `profile_cpu.py compare` - the recovered arrays and the rejected set identical between the
  unchanged code, the new code in one process and in six.
* Tests: 646 passed, 2 skipped, 2 xfailed; new in `tests/test_throughput.py` (10): the decoder against the
  OpenCV reader, the cost of a seek, the feed (every frame once, errors raised), cache keys, the worker session
  (requests, a failed one, a dead worker), cases judged in processes against one after the other on a simulated
  scene, the dense pass (every kept detection once, resumable).

## 6. Memory

* Decoded frames are never kept: 9.4 MB each. `FrameFeed` holds its queue (16 to 32 items) and one frame per
  thread; the recovery's worker holds up to 76 frames on the GPU (0.7 GB) at the defaults.
* The recovery's worker: 9 to 12 GB of commit (CUDA, TensorRT and onnxruntime; it was 8.9 GB before the change),
  and it held about 5 GB of GPU memory with 32 frames per call when I looked - not measured in isolation.
* `AcceptPool`: its processes held 0.78 GB each because each started a BLAS thread pool of the machine's size;
  they now run their linear algebra on one thread (not measured again after that).
* The dense pass: 12 blocks of 25 MB, a pinned buffer of 75 MB, eight Python processes.

## 7. What would need a change in another repository

* **Decoding on the GPU** (data_management's interpreter): NVDEC decodes 536 frames/s per stream at almost no
  CPU cost and the frame would already be where the pose model and the detector want it (no 4 ms upload either).
  It needs (a) a package that hands decoded frames to CuPy without a download (PyNvVideoCodec or similar; PyAV's
  hardware path downloads and is slower than the CPU), and (b) BGR exactly as libswscale makes it, or keypoints
  change: the decoded YUV is the same by the H.264 standard, the conversion is not - PyAV's hardware path
  differs in a quarter of the values. An exact conversion is possible (a table of all 16.7 million YUV values
  built with libswscale itself, looked up on the GPU) but has to be verified per machine. Worth it for the
  detect stage and for a recovery with ViTPose-B; with ViTPose-H the model is the limit anyway.
* **`GpuViTPose` takes at most eight source images per call** (`upload`, `heatmaps_from_sources`). The worker
  goes around it with `prepare` and `execute_peaks`; if the limit were lifted there, that could go. `prepare`
  also copies one small matrix per source image to the GPU (one wait each): one copy per call would do.
* **Re-id crops in the detect worker** (no second decode at all). Specified, not built - it is not contained:
  the re-id model would have to run in data_management's runtime (ONNX + TensorRT export of fast-reid next to
  ViTPose); the crop (`regions.crop_and_mask`: an area reduction, then bilinear) needs a GPU kernel that is close
  to OpenCV's, not equal; the masks of the other people are drawn from keypoints on the CPU (0.5 ms a crop, 4 ms
  a frame at 7.5 people - a third of the detect stage's time per frame, so in threads or as a GPU rasteriser);
  and the post-filter (`kept`) only runs in the tracklet stage, so either every raw detection is embedded and
  blanked against raw neighbours (felix: 1.54 instead of 1.41 million crops, and not the vectors the second pass
  gives), or the post-filter moves into the worker. Vectors would be a side store per shard (5.4 GB an hour).
  Estimated: 9-10 minutes of GPU at half precision on top of the detect stage, against 8-14 minutes for
  `dense.embed_all` afterwards on a free GPU - what it saves is the second decode's CPU, not wall time.

## 8. Ideas that would change WHAT is recovered (not built: recipe changes)

No measurement of their effect was made; the scale is from felix's round r009 (passes 1 to 5 asked for 190,000
crops and accepted 12,400 positions).

* The pose cache is keyed by the box rounded to a pixel: a hint that moves by one pixel reads the crop again.
  Reusing a pose when the box moved by less than a tolerance would cut most reads of the later passes.
* Looking again only where the hint changed materially, and not at cases rejected for image confidence.
* Fewer, larger passes (a longer `reach_frames`, or several hint steps before reading).
* `video.FORWARD` (decode on when the next wanted frame is at most 24 ahead) is not tuned: with a key frame
  every 20 frames, seeking is cheaper from about 10; golden decoded 2.2 frames per wanted frame.

## 9. Not done

* Timings on a quiet machine, and any end-to-end recovery of felix (projections only).
* GPU decoding; re-id crops in the detect worker (section 7).
* The detect worker still reads with `ExactFrameReader` (after the staging change the detector is its limit,
  not decoding).
* `model.embedder` still builds its model input per crop on the CPU (a few thousand crops per round).
* The memory of `AcceptPool`'s processes after the BLAS limit; the worker's GPU memory in isolation.

## 10. Reproduce

    python experiments/throughput/bench_recover.py copy                    (scratch copy of golden + site file)
    set DATA_ENGINE_CONFIG=C:\data_engine_data\_scratch\throughput\site.json
    python experiments/throughput/bench_recover.py stage NAME              (recovery from nothing, timed)
    python experiments/throughput/bench_recover.py compare A B
    python experiments/throughput/profile_cpu.py CACHE.npz [DATASET] [--processes 6] [--profile] [--save OUT]
    <data_management python> experiments/throughput/verify_frames.py DATASET_JSON [frames per camera]
    <any python with av, cv2> experiments/throughput/decode_bench.py VIDEO
    python experiments/throughput/embed_bench.py embed 300 [--half] [--batch N] [--processes N] | check

## 11. GPU decoding (added 2026-11-23, evening): "Please do the GPU decoding work."

**Result: frames decoded by the GPU are the CPU reader's frames, value for value - with one exception that is
detected and handled (a damaged picture).** `src/data_engine/video_gpu.py`; switched on with the site setting
`"throughput": {"decode": "gpu"}` (default `"cpu"`). **It is not a speed-up for the recovery** (scattered
frames: on a par with twelve CPU threads), and for the detect stage the end-to-end time could not be measured
(memory): see below.

### What the CPU path does, exactly

`ExactFrameReader` (OpenCV's FFmpeg reader) and `video.ExactDecoder` (PyAV) both give libswscale a yuv420p frame
and ask for bgr24 at the same size. `swscale_table.py` established, in data_management's interpreter (PyAV
19.0.2 with libswscale 10.1.102; OpenCV 4.13):

1. Pushing one 4096 x 4096 frame that holds **every one of the 16,777,216 (Y, U, V) values** through libswscale
   gives a table (Y, U, V) -> BGR.
2. On random frames of four sizes (2048x1536, 2560x1920, 1280x960, 96x64) libswscale's output equals the table
   applied to each pixel's own Y and its chroma sample - **nearest chroma** (one sample per 2x2 block, no
   interpolation), **no dependence on position or neighbours**: largest difference 0.
3. The table is not a sum of per-channel offsets (libswscale rounds per term), so no formula is assumed; but blue
   depends on (Y, U) only and red on (Y, V) only: three tables of 64 kB, 16 MB and 64 kB.
4. **OpenCV's reader gives the same table for every value**: the all-values frame encoded losslessly (H.264,
   qp 0), decoded with `cv2.VideoCapture`: 0 of 16,777,216 values differ.

The matrix is limited-range BT.601 to full-range RGB whatever the stream is tagged with (neither reader passes
the stream's colour tags to libswscale; these recordings are untagged anyway). `video_gpu.conversion_tables()`
builds the tables from the libswscale of the running interpreter (about a second), so the GPU reproduces
whatever the CPU path does on this machine; `Nv12ToBgr` is a CUDA kernel that looks them up.

### The decoder's planes

`verify_gpu.py planes` / `nvdec_probe.py`: NVDEC's Y and UV planes against libavcodec's - golden 120 frames,
felix 200 frames, a clip with reordered (B) frames 45 frames: largest difference 0 in both planes.

### Frames against `ExactFrameReader` (`verify_gpu.py`, `verify_frames.py --gpu`)

| what | frames compared | differing |
|---|---:|---:|
| golden, seven cameras (scattered, a run, first and last frame of each) | 245 | 0 |
| felix 2025-12-23, camera 0, both segment files | 94 | 0 |
| felix 2025-12-10 (a 118-frame segment) | 42 | 0 |
| felix 2026-04-29 (2048x1536, 25 fps) | 47 | 0 |
| 2024-03-22 (896x672, 30 fps) | 47 | 0 |
| 2024-04-04 import (2304x1296, 30 fps) | 47 | 0 |
| golden camera 5 | 47 | 0 |
| a clip encoded with reordered frames (19 of 45 packets out of display order): every frame, the last three, scattered, one mid-group after a seek | 57 | 0 |
| felix 2025-12-12, one segment file | 47 | **1** |

**The one differing frame is a damaged picture.** That segment file begins with its first key frame stored
twice (two identical packets of 581,916 bytes) followed by frames that refer to an earlier group; libavcodec logs
errors there ("Frame num change", "error while decoding MB") and NVDEC reports "Decode Error occurred for
picture 0". What a decoder shows for a picture it cannot decode is not specified: frame 0 differs in 92% of its
values; frames 1 to 29 of the same file are equal again. (The two CPU decoders agree with each other there -
they are the same library.) Such segment starts are what the ingest stage trims (felix: 12 to 18 frames of
most second segments), but nothing guarantees that damage only occurs there.

**What is done about it.** NVDEC knows which pictures are damaged; PyNvVideoCodec only prints it. `ErrorWatch`
routes the worker's standard output through a pipe and counts those lines (2 on that file's first 40 frames, 0
further in). The detect worker writes a shard only while no damaged picture has been reported; at the first
report it stops with exit code 3 and the stage reads the remaining frames with the CPU reader. The recovery
worker reads a request again on the CPU. Only package versions whose report line was seen are used
(`video_gpu.VERIFIED`, 2.2.4). Golden's whole recording (42,700 frames): 0 damaged pictures reported. How each
detect run decoded is recorded in `detections/decoder.json`. This handling is covered by a unit test of the
watch and by the runs on the damaged file; the two stage paths (the rerun on exit 3, the request read again)
have not been exercised on a damaged recording.

### Speed of decoding (GPU otherwise idle, CPU 70% busy with other jobs)

| | frames/s |
|---|---:|
| NVDEC + table conversion, frames stay on the GPU, 1 stream | 289 |
| the same, 3 streams | 619 (206 each) |
| the same, 7 streams (golden, all 42,700 frames) | 639 (91 each) |
| NVDEC alone fed by PyAV's demuxer, 1 stream | 358 (ffmpeg's own: 536) |
| CPU `FrameFeed`, every frame of 7 cameras, 12 / 24 threads (machine 90% busy) | 221 / 283 |
| OpenCV reader, one stream per camera (what the detect worker uses) | 54-65 per stream, 104 for seven (earlier profile) |

The card has one NVDEC engine: seven sessions share it, so the total stops at about 640 frames/s. GPU memory:
0.5 GB for the first stream (context, tables), about 0.17 GB for each further one (1.5 GB for seven). Almost no
CPU. Scattered frames: 47 frames of a felix file (235 decoded) in 1.2 s, against 21.8 s with OpenCV.

### What changed where

* engine, branch `throughput`: `video_gpu.py` (tables, kernel, `GpuDecoder`, `GpuFrameFeed`, `ErrorWatch`,
  `available()`); `workers/detect_trt.py --decode gpu` (the frame is decoded straight into the detector's staged
  image: no CPU decode, no upload; `--record`); `workers/recover_trt.py --decode gpu --gpu-decoders N`;
  `stages/detect.py` (the rerun on exit 3, `detections/decoder.json`), `stages/recover.py` (records how it
  decoded); `SITE_DEFAULTS["throughput"]`: `decode`, `gpu_decoders`; tests (the table against libswscale, decoded
  planes through the table against the reader, the damage watch, availability).
* data_management, `main`, commit e6bbaba: `PyNvVideoCodec==2.2.4` in the `live` extra of `pyproject.toml` -
  one line and its comment, nothing else; the owner's uncommitted work in that checkout is untouched. The
  package is installed in its venv (`pip install --dry-run` showed that it adds that one package and changes
  none). No code of data_management changed: `GpuViTPose` and the detector already take frames that are on the
  GPU, and the worker builds the detector's staged image from the detector's own geometry.

### The workers with GPU decoding: what ran

* **Recovery worker, a request of 1,458 crops on 1,393 scattered golden frames** (`smoke_recover.sh`; one
  worker at a time, GPU otherwise idle): keypoints and boxes **identical** between CPU and GPU decoding. Time:
  14.3 s with CPU decoding (9.6 s waiting for frames, 4.7 s the model's side), 17.2 s with GPU decoding (13.3 s
  waiting for frames, including 2 s for the tables and the kernel once; 2.8 s the model's side - no upload).
  The feeds alone on the same frames (6,317 decoded for 1,393 wanted), machine 91% busy: GPU 15.1-15.5 s with 4
  sessions, 13.4 s with 7, 20.1 s with 2; CPU 14.8 s with 12 threads. **For the recovery's scattered frames GPU
  decoding is no faster**: every stretch costs a seek, a drain of the decoder and its latency, and the card has
  one decoding engine.
* **Detect worker, its decoding path without the models** (`smoke_detect_decode.py`: the worker's own
  `decode_camera_gpu` threads and its staged images, against `decode_camera` + the detector's `stage`): 2,100
  staged frames of golden's seven cameras, pixels and letterbox geometry: 0 differ.

### Not done

* **The detect stage timed end to end with GPU decoding, and its shards compared** (ViTPose-B and -H), and the
  recovery stage on the golden copy. The machine's commit limit was 104 GB that evening with 4 to 19 GB free;
  the detect worker takes 13.6 GB and the rule was to leave 8 GB free (one attempt was stopped when free memory
  fell to 2.6 GB; the recovery smoke above ran in a moment with 19 GB free). The commands:

      bash experiments/throughput/bench_detect.sh b_felix <felix dataset.json> <vitpose-curated-v6.onnx> 600
      bash experiments/throughput/bench_detect.sh h_felix <felix dataset.json> <the released H model.onnx> 600
      set DATA_ENGINE_CONFIG=C:\data_engine_data\_scratch\throughput\site_gpu.json
      python experiments/throughput/bench_recover.py stage gpu
      python experiments/throughput/bench_recover.py compare new2 gpu

  So the detect worker's loop with GPU decoding (the model loop, the gate on damaged pictures, exit 3, the
  record) has not run with real models; the stage's side of it is tested with a faked worker. What to expect:
  decoding for detect moves from 104 frames/s over seven CPU threads to a ceiling of 640 on the GPU with no
  upload left, but the stage was bound by YOLO at 89 frames/s with ViTPose-B and by the GPU at 49 with
  ViTPose-H (earlier profile) - so the gain is freed CPU rather than a faster stage, and with H the decoder
  competes with the models for the card. Whether it is faster end to end is not measured.
* **The pass that embeds every detection** (`reid_finetune/dense.py`) decodes on the CPU: its crops are cut on
  the CPU in processes (cutting on the GPU would not give the same crops), so frames decoded on the GPU would
  have to be downloaded again (384 frames/s with download, from one process) - no gain over eight processes
  that decode and cut side by side, and it would compete with the re-id model. Not built.
* The default stays `"cpu"`: for the recovery GPU decoding gains nothing, for detect the gain is unmeasured.

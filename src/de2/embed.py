"""A vector for every clear view in a tracklet, with both re-identification models, in one pass (GPU, queue only).

Why: the "same person?" questions rank candidates by appearance, and the old engine embedded only the ~20,000 crops
its questions and its cluster index asked for (de2.appearance's sparse cache). This pass embeds every detection that
is ``clear``, in a tracklet (``tracklet_of >= 0``) and not flagged, with

* ``recording``: the recording's own fine-tuned model (``<old workspace>/reid_finetune/model.pt`` on the site's
  fast-reid R50; input = the box widened and cut as ``data_engine.reid_finetune.regions.crop_and_mask`` cuts it, with
  the OTHER people's body regions - drawn from their skeletons, ``reid_finetune.context.FrameContext`` - blanked);
* ``generic``: the site's fast-reid model as it comes (``data_engine.appearance``; input = the box,
  ``appearance.prepare``).

Both crops come from ONE decoded frame (the generic crop is the same pixels as the recording's whenever the box is at
most 320 px tall; taller boxes the old recording path shrinks first, so each model gets its own old crop and its
vectors are exactly the old engine's).

How (``data_engine.reid_finetune.dense.embed_all``'s design, measured in the retired engine's experiments, git history before the prune):

* ``processes`` processes decode (``video.ExactDecoder``, CPU, byte-identical to the readers) and cut. GPU decoding
  (NVDEC, ``data_engine.video_gpu``) needs CuPy and PyNvVideoCodec, which the engine's interpreter does not have; and
  the crops must be cut by OpenCV on the CPU to be the old crops (the old measurement: GPU-decoded frames would have
  to be downloaded again, no gain over eight processes). ``--decode gpu`` therefore refuses with the reason.
* crops come back through fixed shared-memory blocks (a process waits for a free one); this process copies them into
  one pinned buffer, and for each fixed-size batch (the last one padded) runs both models (channels-last,
  ``torch.inference_mode``, optional fp16 autocast: ``--half``; measured slower on a shared GPU, the trial decides).
* work is cut into CHUNKS of about ``config.EMBED_CHUNK_CROPS`` crops: consecutive frames of one camera, in (camera,
  frame) order, at most ``config.EMBED_INFLIGHT_CHUNKS`` at a time.

Outputs (``<workspace>/cache/appearance/dense/`` by default, ``--out`` overrides):

* ``plan.npz``: the rows: ``det`` (det ids in (camera, frame) order), ``key`` (``detstore.content_key`` of each det
  when planned: a vector applies only while the det's observation is unchanged), ``chunk_start`` (row offsets);
  written once, atomically, and reused by every rerun (the state may change meanwhile: the plan does not).
* ``<model>.vec.npy``: float16 (rows, 2048) memory map, unit vectors, row-aligned with ``plan.npz``.
* ``done/<model>.<chunk>.npy``: per chunk the rows that got a vector (False: box too small, or the det no longer in
  the table); written (temp name + ``os.replace``) only after that chunk's rows were written and flushed. Readers trust
  only rows of chunks with a marker; a killed run redoes only chunks without one.
* ``<model>.r256.npy`` / ``<model>.r256.basis.npy``: after the last chunk, a 256-d copy for ranking (uncentred
  truncated SVD: dot products approximate the full ones; ``finalize``), float16.
* ``manifest.json`` (atomic, rewritten after every chunk): model identities (weights sha256), the det table it was
  planned on, counts, chunks done, timings, the reduced copies.

``run`` refuses to use the GPU outside ``gpuq run`` (no ``GPUQ_JOB_ID``). ``--limit N`` (trial): the first N wanted
frames of every camera, nothing written but ``trial.json``; prints peak GPU memory, crops/s and the extrapolated time.
``--dry-run``: the plan only (CPU, nothing written).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import numpy as np

from . import config

DIM = 2048
INPUT_HW = (384, 128)
BLOCK = 64  # crops per shared-memory block
REC_BYTES = INPUT_HW[0] * INPUT_HW[1] * 3
MASK_BYTES = INPUT_HW[0] * INPUT_HW[1]
FIELDS = ("frame_of_row", "start", "boxes", "keypoints", "kept", "depth", "bad")  # dense._camera_context reads these
MODELS = ("recording", "generic")
from .state import BAD_POSE, OUT, RETIRED  # noqa: E402 - the state's flag bits (one definition)


# --------------------------------------------------------------------------- paths and small files
def default_out(ws) -> Path:
    return Path(ws.cache) / "appearance" / "dense"


def _write_json(path: Path, value: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _save_npy(path: Path, value: np.ndarray) -> None:
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, value)
    os.replace(tmp, path)


def _marker(out: Path, model: str, k: int) -> Path:
    return Path(out) / "done" / f"{model}.{k:05d}.npy"


# why a row has no vector (``done/<model>.<chunk>.why.npy``, uint8 per row; written with the chunk's marker)
WHY_VECTOR, WHY_NO_CROP, WHY_UNDECODABLE, WHY_GONE = 0, 1, 2, 3
WHY_NAMES = {WHY_VECTOR: "vector", WHY_NO_CROP: "box too small to cut", WHY_UNDECODABLE: "undecodable frame",
             WHY_GONE: "detection changed or retired since the plan"}


def _why(out: Path, model: str, k: int) -> Path:
    return Path(out) / "done" / f"{model}.{k:05d}.why.npy"


def read_manifest(out: Path) -> dict | None:
    p = Path(out) / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- the plan
def read_table(ws) -> tuple[dict, np.ndarray, np.ndarray]:
    """(det columns incl. 'cameras' and 'store', tracklet_of, flags) from the workspace's arrays (read-only)."""
    with np.load(ws.det_npz, allow_pickle=False) as z:
        cols = {k: np.asarray(z[k]) for k in z.files if k != "cameras"}
        cols["cameras"] = [str(c) for c in z["cameras"]]
    n = len(cols["cam"])
    cols.setdefault("gen", np.zeros(n, np.int16))
    cols.setdefault("store", np.zeros(n, np.int8))
    cols.setdefault("kept", np.ones(n, bool))
    tracklet_of = np.load(ws.tracklet_of_npy)
    flags = np.load(ws.flags_npy) if Path(ws.flags_npy).is_file() else np.zeros(n, np.uint8)
    return cols, tracklet_of, flags


def plan(ws, chunk_crops: int | None = None) -> dict:
    """The rows to embed (no writes): clear, in a tracklet, no flag, in the shared store; in (camera, frame, det)
    order, cut into chunks at frame boundaries (a frame's rows never straddle two chunks)."""
    from .detstore import content_key

    chunk_crops = int(chunk_crops or config.EMBED_CHUNK_CROPS)
    cols, tracklet_of, flags = read_table(ws)
    # clear views in a tracklet with no flag: nothing in state.OUT (unusable included) and no bad pose
    wanted = cols["clear"].astype(bool) & (tracklet_of >= 0) & ((flags & (OUT | BAD_POSE)) == 0)
    recovered = int((wanted & (cols["store"] != 0)).sum())  # the de2 recovered store: not embedded here
    sel = np.flatnonzero(wanted & (cols["store"] == 0))
    sel = sel[np.lexsort((sel, cols["frame"][sel], cols["cam"][sel]))]
    cam, frame = cols["cam"][sel].astype(np.int64), cols["frame"][sel].astype(np.int64)
    starts = [0]
    for c in np.unique(cam).tolist():
        lo, hi = np.searchsorted(cam, [c, c + 1])
        f = frame[lo:hi]
        first = np.r_[True, f[1:] != f[:-1]]  # first row of each frame
        chunk = np.maximum.accumulate(np.where(first, np.arange(hi - lo) // chunk_crops, 0))
        cuts = np.flatnonzero(np.diff(chunk)) + 1
        starts += [lo + int(x) for x in cuts] + [int(hi)]
    chunk_start = np.unique(np.asarray(starts, np.int64))
    return {"det": sel.astype(np.int64), "key": content_key(cols, sel) if len(sel) else np.zeros(0, np.int64),
            "cam": cam, "frame": frame, "chunk_start": chunk_start, "cameras": cols["cameras"],
            "n_det": int(len(cols["cam"])), "recovered_skipped": recovered}


def _plan_file(out: Path) -> Path:
    return Path(out) / "plan.npz"


def save_plan(out: Path, p: dict) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "plan.tmp.npz"
    np.savez(tmp, det=p["det"], key=p["key"], cam=p["cam"], frame=p["frame"], chunk_start=p["chunk_start"],
             cameras=np.array(p["cameras"]), n_det=np.int64(p["n_det"]), recovered_skipped=np.int64(p["recovered_skipped"]))
    os.replace(tmp, _plan_file(out))


def load_plan(out: Path) -> dict | None:
    path = _plan_file(out)
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        p = {k: z[k] for k in z.files}
    p["cameras"] = [str(c) for c in p["cameras"]]
    p["n_det"], p["recovered_skipped"] = int(p["n_det"]), int(p["recovered_skipped"])
    return p


def chunk_ranges(p: dict) -> list[tuple[int, int]]:
    s = p["chunk_start"]
    return [(int(s[k]), int(s[k + 1])) for k in range(len(s) - 1)]


def done_mask(out: Path, p: dict, model: str) -> tuple[np.ndarray, np.ndarray]:
    """(chunk done (K,), row has a vector (rows,)) from the markers (a marker of the wrong length is not trusted)."""
    ranges = chunk_ranges(p)
    done = np.zeros(len(ranges), bool)
    ok = np.zeros(len(p["det"]), bool)
    for k, (r0, r1) in enumerate(ranges):
        path = _marker(out, model, k)
        if path.is_file():
            try:
                m = np.load(path)
            except (OSError, ValueError):
                continue
            if m.shape == (r1 - r0,) and m.dtype == bool:
                done[k], ok[r0:r1] = True, m
    return done, ok


def describe(ws, p: dict, models=MODELS) -> dict:
    """What the dry run prints: per camera detections, frames and chunks; sizes; a time estimate."""
    per = {}
    ranges = chunk_ranges(p)
    chunk_cam = np.array([p["cam"][r0] for r0, _ in ranges], np.int64) if ranges else np.zeros(0, np.int64)
    for c, name in enumerate(p["cameras"]):
        m = p["cam"] == c
        per[name] = {"detections": int(m.sum()), "frames": int(len(np.unique(p["frame"][m]))),
                     "chunks": int((chunk_cam == c).sum())}
    n = len(p["det"])
    frames = sum(v["frames"] for v in per.values())
    gb = n * DIM * 2 / 1e9
    rate = config.EMBED_CROPS_PER_S_ESTIMATE
    return {"dataset": ws.dataset, "rows": n, "frames_to_decode": frames, "chunks": len(ranges),
            "chunk_crops": config.EMBED_CHUNK_CROPS, "per_camera": per, "models": list(models),
            "recovered_skipped": p["recovered_skipped"],
            "output_gb": {"full_per_model": round(gb, 2), "reduced_per_model": round(n * config.EMBED_RANK_DIM * 2 / 1e9, 2),
                          "total": round(len(models) * (gb + n * config.EMBED_RANK_DIM * 2 / 1e9), 2)},
            "estimate_minutes": round(n / rate / 60.0, 1),
            "estimate_basis": f"{rate} crops/s for both models (config.EMBED_CROPS_PER_S_ESTIMATE); a --limit trial "
                              f"measures the real rate"}


# --------------------------------------------------------------------------- inputs of the cutting processes
def _dataset(ws):
    from data_engine.dataset import Dataset

    src = ws.source()
    path = src["dataset_json"]["path"] if src.get("dataset_json") else Path(src["old_workspace"]) / "dataset.json"
    return Dataset.load(Path(path))


def index_dirs(ws, ctx_dir: Path) -> list[str]:
    """Where frame-time indices are read: the old workspace's ``frame_index`` (read-only), then our own (written only
    when a video has no index there)."""
    src = ws.source()
    dirs = []
    if src.get("old_workspace"):
        dirs.append(str(Path(src["old_workspace"]) / "frame_index"))
    dirs.append(str(Path(ctx_dir) / "frame_index"))
    return dirs


def times_lookup(dirs: list[str]):
    """``times_of(path)``: the first index found in ``dirs``; else ffprobe, cached in the last dir."""
    from data_engine.video import frame_times, index_cache_path

    held: dict = {}

    def times_of(path: str) -> np.ndarray:
        if path not in held:
            for d in dirs:
                p = index_cache_path(path, Path(d))
                if p.is_file():
                    held[path] = np.load(p)
                    break
            else:
                held[path] = frame_times(path, Path(dirs[-1]))
        return held[path]

    return times_of


def _depths(ws, c: int, name: str, raw_to_local, log) -> np.ndarray | None:
    """Depth in camera c of the old round's 3D roots (``import/tracks3d.npz``: raw rows of the generation-0 store),
    per local row - who is in front when the other people are blanked, as the old embedder used the latest round's
    tracks3d. None when there is no round or no calibration (then the lower box is in front, as in the old code)."""
    src = ws.source()
    path = Path(ws.imported) / "tracks3d.npz"
    if not path.is_file():
        path = Path(((src.get("round") or {}).get("files") or {}).get("tracks3d.npz", {}).get("path", ""))
    if not path.is_file() or not src.get("calibration"):
        return None
    try:
        from data_engine.geometry import load_calibration

        dataset = _dataset(ws)
        cal_id = dataset.cameras[name].calibration_id
        if cal_id is None:
            return None
        from .geometry3d import calibration_path
        cam = load_calibration(calibration_path(src, Path(ws.root).parent),
                               {cal_id: float(dataset.cameras[name].width)}).get(cal_id)
        if cam is None:
            return None
        with np.load(path) as z:
            if [str(x) for x in z["cameras"]] and str(z["cameras"][c]) != name:
                return None
            rows, root = z["rows"][:, c].astype(np.int64), z["root"]
    except (OSError, KeyError, ValueError, IndexError, RuntimeError) as exc:
        log(f"embed: no depth order for {name} ({type(exc).__name__}: {exc}); the lower box is in front")
        return None
    used = np.flatnonzero((rows >= 0) & np.isfinite(root).all(axis=1))
    local = raw_to_local(rows[used])
    ok = local >= 0
    return np.asarray(cam.depth(root[used][ok]), np.float32), local[ok]


def prepare_context(ws, p: dict, ctx_dir: Path, log=print) -> np.ndarray:
    """Write, per camera, what ``dense._camera_context`` reads (memory-mapped by the cutting processes): every live
    detection of the camera in the shared store, ordered by (frame, idx) = "local rows", with its box, keypoints,
    ``kept`` (the other people a crop blanks are the kept detections of its frame), depth and bad poses. Returns the
    local row of each plan row (-1: the det is gone or changed since the plan)."""
    from data_engine.store import load_camera

    from .detstore import content_key, stores

    ctx_dir = Path(ctx_dir)
    ctx_dir.mkdir(parents=True, exist_ok=True)
    cols, _, flags = read_table(ws)
    dataset = _dataset(ws)
    store_dirs = stores(ws)
    local_of_plan = np.full(len(p["det"]), -1, np.int64)
    n = len(cols["cam"])
    det = p["det"]
    alive = det < n
    same = np.zeros(len(det), bool)
    if alive.any():
        same[alive] = content_key(cols, det[alive]) == p["key"][alive]
    if cols["cameras"] != p["cameras"]:
        raise ValueError("embed.cameras_changed: the det table's cameras differ from the plan's")
    for c, name in enumerate(p["cameras"]):
        if not (p["cam"] == c).any():
            continue
        frame_count = dataset.cameras[name].frame_count
        d = np.flatnonzero((cols["cam"] == c) & (cols["store"] == 0) & ((flags & RETIRED) == 0))
        d = d[np.lexsort((cols["idx"][d], cols["frame"][d]))]
        m = len(d)
        boxes, kps = np.zeros((m, 5), np.float32), np.zeros((m, 17, 3), np.float32)
        gen0 = None
        for g in np.unique(cols["gen"][d]).tolist():
            st = load_camera(Path(store_dirs[int(g)]), name, frame_count)
            sel = np.flatnonzero(cols["gen"][d] == g)
            rows = st.start[cols["frame"][d[sel]]] + cols["idx"][d[sel]]
            boxes[sel], kps[sel] = st.boxes[rows], st.keypoints[rows]
            if g == 0:
                gen0 = st
        frame_of_row = cols["frame"][d].astype(np.int64)
        start = np.searchsorted(frame_of_row, np.arange(frame_count + 1)).astype(np.int64)
        kept = cols["kept"][d].astype(bool)
        bad = np.flatnonzero(flags[d] & BAD_POSE).astype(np.int64)
        depth = np.full(m, np.nan, np.float32)
        if gen0 is not None:
            key0 = np.where(cols["gen"][d] == 0, frame_of_row << 20 | cols["idx"][d].astype(np.int64), -1)
            order0 = np.argsort(key0, kind="stable")

            def raw_to_local(raw):
                fr = np.searchsorted(gen0.start, raw, side="right") - 1
                q = fr.astype(np.int64) << 20 | (raw - gen0.start[fr])
                pos = np.clip(np.searchsorted(key0[order0], q), 0, max(m - 1, 0))
                return np.where(key0[order0][pos] == q, order0[pos], -1) if m else np.full(len(raw), -1)

            found = _depths(ws, c, name, raw_to_local, log)
            if found is not None:
                depth[found[1]] = found[0]
        for field, value in zip(FIELDS, (frame_of_row, start, boxes, kps, kept, depth, bad)):
            np.save(ctx_dir / f"{name}.{field}.npy", value)
        # plan rows of this camera -> local rows (by det id; only dets whose observation is unchanged)
        mine = np.flatnonzero((p["cam"] == c) & same)
        pos = np.full(n, -1, np.int64)
        pos[d] = np.arange(m)
        local_of_plan[mine] = pos[det[mine]]
    return local_of_plan


def generic_crop(image_bgr: np.ndarray, box) -> np.ndarray | None:
    """``data_engine.appearance.prepare``'s crop as uint8 BGR (384, 128, 3): the model input is this crop as float,
    channels reversed and first (checked equal to ``prepare`` in tests_de2/test_embed.py)."""
    import cv2

    height, width = image_bgr.shape[:2]
    x0, y0 = max(0, int(np.floor(box[0]))), max(0, int(np.floor(box[1])))
    x1, y1 = min(width, int(np.ceil(box[2]))), min(height, int(np.ceil(box[3])))
    if x1 - x0 < 4 or y1 - y0 < 8:
        return None
    return cv2.resize(image_bgr[y0:y1, x0:x1], (INPUT_HW[1], INPUT_HW[0]), interpolation=cv2.INTER_LINEAR)


def _views(buffer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rec = np.ndarray((BLOCK, INPUT_HW[0], INPUT_HW[1], 3), np.uint8, buffer, 0)
    mask = np.ndarray((BLOCK, INPUT_HW[0], INPUT_HW[1]), np.uint8, buffer, BLOCK * REC_BYTES)
    gen = np.ndarray((BLOCK, INPUT_HW[0], INPUT_HW[1], 3), np.uint8, buffer, BLOCK * (REC_BYTES + MASK_BYTES))
    return rec, mask, gen


BLOCK_BYTES = BLOCK * (2 * REC_BYTES + MASK_BYTES)


DECODE_ERRORS: tuple = (OSError, RuntimeError, EOFError)  # + av.error.FFmpegError (added where av is imported)


def read_frame(decoder, local: int, times, log=None):
    """(image or None, decoder, how): ``decoder.read``; on a decoding error (a damaged packet: PyAV raises where
    ffmpeg itself would warn and go on) a fresh decoder that seeks again from the key frame before it, then the
    OpenCV reader (the old engine's CPU reader, byte-identical frames, tolerant of damaged packets). None when the
    frame cannot be read at all: its detections get no vector (``WHY_UNDECODABLE``). ``how``: 'ok' | 'reseek' |
    'opencv' | 'undecodable'."""
    import av

    from data_engine.video import ExactDecoder

    errors = DECODE_ERRORS + (av.error.FFmpegError,)
    try:
        return decoder.read(int(local)), decoder, "ok"
    except errors:
        pass
    path = decoder.path
    decoder.close()
    decoder = ExactDecoder(path, times)
    try:
        return decoder.read(int(local)), decoder, "reseek"
    except errors:
        decoder.close()
        decoder = ExactDecoder(path, times)
    image = _opencv_frame(path, np.asarray(times, np.float64), int(local))
    return (image, decoder, "opencv") if image is not None else (None, decoder, "undecodable")


def _opencv_frame(path: str, times: np.ndarray, index: int):
    """One frame through OpenCV's reader (``video.ExactReader``'s decoder and time check), stepping over frames it
    cannot decode on the way (a damaged packet costs its own frame there, not the rest of the group). None if the
    frame itself cannot be read."""
    import cv2

    spacing = np.diff(times)
    tol = 0.4 * 1000 * float(spacing[spacing > 0].min()) if (spacing > 0).any() else 1.0
    for back in (40, 160, 640, index):
        start = max(0, index - back)
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                return None
            if start:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            first, misses = True, 0
            for _ in range(back + 400):
                ok, frame = cap.read()
                if not ok or frame is None:
                    misses += 1
                    if misses > 8:
                        break
                    continue
                ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                i = int(np.searchsorted(times * 1000, ms - tol))
                if i >= len(times) or abs(times[i] * 1000 - ms) > tol:
                    continue
                if first and i > index:
                    break  # the seek landed past it: back further
                first = False
                if i == index:
                    return frame
                if i > index:
                    return None  # stepped over it: this frame cannot be decoded
        finally:
            cap.release()
        if start == 0:
            return None
    return None


def _cutter(tasks, results, free, names: list[str], index_dirs_: list[str], context_dir: str) -> None:
    """A process: decode the frames of each task and cut both crops of each wanted detection into shared memory."""
    from multiprocessing import shared_memory

    from data_engine.reid_finetune.dense import _camera_context
    from data_engine.reid_finetune.regions import crop_and_mask
    from data_engine.video import ExactDecoder

    try:
        times_of = times_lookup(index_dirs_)
        blocks = [shared_memory.SharedMemory(name=name) for name in names]
        views = [_views(block.buf) for block in blocks]
        contexts: dict = {}
        decoder = None
        while True:
            task = tasks.get()
            if task is None:
                break
            chunk, camera, path, frames, rows_of_frame, slots_of_frame = task
            if camera not in contexts:
                contexts = {camera: _camera_context(Path(context_dir), camera)}  # one camera's arrays at a time
            context = contexts[camera]
            boxes = context.scene.cameras[0].detections.boxes
            if decoder is None or decoder.path != str(path):
                if decoder is not None:
                    decoder.close()
                decoder = ExactDecoder(path, times_of(path))
            index, used, slots, ok_rec, ok_gen, small = None, 0, [], [], [], []
            undecodable, repaired = [], {"reseek": 0, "opencv": 0, "undecodable": 0}
            decoded = 0
            for local, rows, row_slots in zip(frames.tolist(), rows_of_frame, slots_of_frame):
                before = decoder.decoded
                image, decoder, how = read_frame(decoder, int(local), times_of(path))
                decoded += decoder.decoded - before if how == "ok" else 0
                if how != "ok":
                    repaired[how] += 1
                if image is None:
                    undecodable += [int(x) for x in row_slots.tolist()]
                    continue
                for row, slot in zip(rows.tolist(), row_slots.tolist()):
                    rec = crop_and_mask(image, *context.people(0, row))
                    gen = generic_crop(image, boxes[row, :4])
                    if rec is None and gen is None:
                        small.append(slot)
                        continue
                    if index is None:
                        index, used = free.get(), 0  # waits while every block is on its way to the GPU
                    r, m, g = views[index]
                    if rec is not None:
                        r[used], m[used] = rec
                    if gen is not None:
                        g[used] = gen
                    slots.append(slot)
                    ok_rec.append(rec is not None)
                    ok_gen.append(gen is not None)
                    used += 1
                    if used == BLOCK:
                        results.put(("crops", chunk, index, slots, ok_rec, ok_gen, small))
                        index, slots, ok_rec, ok_gen, small = None, [], [], [], []
            if index is not None or small:
                results.put(("crops", chunk, index, slots, ok_rec, ok_gen, small))
            results.put(("task", chunk, int(len(frames)), int(decoded), undecodable, repaired))
        if decoder is not None:
            decoder.close()
    except Exception as exc:  # the parent raises it; a process never dies silently
        import traceback
        results.put(("error", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))


def make_tasks(p: dict, local: np.ndarray, dataset, k: int, r0: int, r1: int) -> list[tuple]:
    """The decoding tasks of chunk k (rows r0..r1 of one camera): stretches of frames one decoder walks through."""
    from data_engine.video import stretches

    rows = np.arange(r0, r1)
    rows = rows[local[rows] >= 0]
    if not len(rows):
        return []
    name = p["cameras"][int(p["cam"][r0])]
    described = dataset.cameras[name]
    frame = p["frame"][rows]
    frames, starts = np.unique(frame, return_index=True)
    parts = np.split(rows, starts[1:])
    at = dict(zip(frames.tolist(), parts))
    by_file: dict = {}
    for native in frames.tolist():
        file, lf = described.locate(int(native))
        by_file.setdefault(file, []).append((lf, native))
    out = []
    for file, pairs in by_file.items():
        offset = pairs[0][1] - pairs[0][0]
        for part in stretches(np.array([lf for lf, _ in pairs])):
            mine = [at[int(lf) + offset] for lf in part.tolist()]
            out.append((k, name, file, part, [local[x] for x in mine], mine))
    return out


# --------------------------------------------------------------------------- the models
def model_paths(ws) -> dict:
    from data_engine.config import load_site

    site = load_site()
    src = ws.source()
    own = Path(ws.cache) / "reid" / "model.pt"  # de2's (reid_train), preferred to the old engine's
    return {"repo": Path(site.repo("fast_reid")), "weights": Path(site.model("reid_fastreid")),
            "recording": own if own.is_file() else Path(src["old_workspace"]) / "reid_finetune" / "model.pt"}


def model_identity(ws, model: str) -> dict:
    from data_engine.appearance import MODEL_NAME

    paths = model_paths(ws)
    base = {"base": MODEL_NAME, "base_weights_sha256": sha256_file(paths["weights"])}
    if model == "generic":
        return {**base, "name": "generic", "weights_sha256": base["base_weights_sha256"],
                "input": "data_engine.appearance.prepare: box crop, cv2 bilinear 128x384, RGB 0..255"}
    info = paths["recording"].with_suffix(".json")
    source = "de2" if paths["recording"].parent == Path(ws.cache) / "reid" else "old engine"
    return {**base, "name": "recording", "source": source, "weights": str(paths["recording"]),
            "weights_sha256": sha256_file(paths["recording"]),
            "trained": json.loads(info.read_text(encoding="utf-8")).get("trained_at") if info.is_file() else None,
            "input": "data_engine.reid_finetune.regions.crop_and_mask + model_input: others blanked (FrameContext)"}


def load_model(ws, model: str, device: str, channels_last: bool = False):
    """The old engine's model exactly as it loads it (``appearance.build_model``; the recording's as
    ``reid_finetune.model._load_model``), in eval mode; channels-last only when asked (the old dense pass: NCHW)."""
    import torch

    from data_engine.appearance import build_model

    paths = model_paths(ws)
    net = build_model(paths["repo"], paths["weights"], device="cpu")
    if model == "recording":
        net.load_state_dict(torch.load(paths["recording"], map_location="cpu", weights_only=True), strict=False)
    net = net.to(device).eval()
    return net.to(memory_format=torch.channels_last) if channels_last else net


# --------------------------------------------------------------------------- the GPU side
class _Batcher:
    """Crops wait in pinned buffers that hold a batch and a block; full batches go to the models."""

    def __init__(self, nets: dict, device: str, batch: int, half: bool, channels_last: bool = False):
        import torch

        from data_engine.reid_finetune.regions import MEAN_BGR

        self.torch, self.nets, self.device, self.batch, self.half = torch, nets, device, int(batch), bool(half)
        self.channels_last = bool(channels_last)
        self.cuda = device.startswith("cuda")
        self.seconds = {"prepare": 0.0, **{m: 0.0 for m in nets}, "to_cpu": 0.0}  # GPU time (CUDA events)
        self.shapes: set = set()
        room = self.batch + BLOCK
        cuda = device.startswith("cuda")
        self.rec = torch.zeros((room, INPUT_HW[0], INPUT_HW[1], 3), dtype=torch.uint8)
        self.mask = torch.zeros((room, INPUT_HW[0], INPUT_HW[1]), dtype=torch.uint8)
        self.gen = torch.zeros((room, INPUT_HW[0], INPUT_HW[1], 3), dtype=torch.uint8)
        if cuda:
            self.rec, self.mask, self.gen = self.rec.pin_memory(), self.mask.pin_memory(), self.gen.pin_memory()
        self.rec_v, self.mask_v, self.gen_v = self.rec.numpy(), self.mask.numpy(), self.gen.numpy()
        self.slots = np.zeros(room, np.int64)
        self.count = 0
        self.mean = torch.from_numpy(np.asarray(MEAN_BGR, np.float32)).to(device).view(1, 1, 1, 3)
        self.model_s = 0.0
        self.crops = 0

    def add(self, views, n: int, slots, sink) -> None:
        r, m, g = views
        c = self.count
        self.rec_v[c:c + n], self.mask_v[c:c + n], self.gen_v[c:c + n] = r[:n], m[:n], g[:n]
        self.slots[c:c + n] = slots
        self.count += n
        while self.count >= self.batch:
            self._embed(self.batch, sink)

    def flush(self, sink) -> None:
        if self.count:
            self._embed(self.count, sink)

    def input(self, name: str, n: int):
        """One model's input (B, 3, 384, 128) float RGB 0..255 of the first n held crops, padded to the batch size
        (every call has one shape): exactly what the old dense pass builds per batch (uint8 up, blanking on the
        device = regions.model_input; the generic crop as appearance.prepare)."""
        torch = self.torch
        size = max(n, self.batch)
        if name == "recording":
            x = self.rec[:size].to(self.device, non_blocking=True).float()
            w = self.mask[:size].to(self.device, non_blocking=True).float().unsqueeze(-1) / 255.0
            x = x * (1.0 - w) + self.mean * w
        else:
            x = self.gen[:size].to(self.device, non_blocking=True).float()
        x = x.flip(-1).permute(0, 3, 1, 2)
        return x.contiguous(memory_format=torch.channels_last) if self.channels_last else x.contiguous()

    def inputs(self, n: int) -> dict:
        return {name: self.input(name, n) for name in self.nets}

    def _mark(self):
        if self.cuda:
            e = self.torch.cuda.Event(enable_timing=True)
            e.record()
            return e
        return time.perf_counter()

    @staticmethod
    def _between(a, b) -> float:
        return a.elapsed_time(b) / 1000.0 if not isinstance(a, float) else b - a

    def _embed(self, n: int, sink) -> None:
        """Both models, one after the other; only one model's input and activations live at a time; each model's
        unit vectors go to the CPU as float16 right after it (nothing kept on the GPU between batches)."""
        torch = self.torch
        tick = time.perf_counter()
        vectors, marks = {}, []
        with torch.inference_mode(), torch.autocast("cuda", enabled=self.half and self.cuda):
            for name in self.nets:
                m0 = self._mark()
                x = self.input(name, n)  # padded with whatever the buffer holds beyond n: those vectors are dropped
                m1 = self._mark()
                z = torch.nn.functional.normalize(self.nets[name](x).float(), dim=1)[:n].half()
                m2 = self._mark()
                self.shapes.add(tuple(x.shape))
                del x
                vectors[name] = z.cpu().numpy()  # waits for this model (the old dense pass synchronised per batch too)
                m3 = self._mark()
                marks.append((name, m0, m1, m2, m3))
                del z
        if self.cuda:
            torch.cuda.current_stream().synchronize()
        for name, m0, m1, m2, m3 in marks:
            self.seconds["prepare"] += self._between(m0, m1)
            self.seconds[name] += self._between(m1, m2)
            self.seconds["to_cpu"] += self._between(m2, m3)
        sink(self.slots[:n].copy(), vectors)
        rest = self.count - n
        if rest:
            self.rec_v[:rest] = self.rec_v[n:self.count].copy()
            self.mask_v[:rest] = self.mask_v[n:self.count].copy()
            self.gen_v[:rest] = self.gen_v[n:self.count].copy()
            self.slots[:rest] = self.slots[n:self.count].copy()
        self.count = rest
        self.crops += n
        self.model_s += time.perf_counter() - tick


def _gpu_memory(device: str) -> float:
    if not device.startswith("cuda"):
        return 0.0
    import torch
    return torch.cuda.max_memory_allocated() / 1e9


# --------------------------------------------------------------------------- the pass
def run(ws, models=MODELS, out: Path | None = None, limit: int | None = None, batch: int | None = None,
        half: bool = False, processes: int | None = None, decode: str = "cpu", device: str = "cuda",
        nets: dict | None = None, max_gpu_gb: float | None = None, channels_last: bool = False,
        benchmark: bool = False, log: Callable[[str], None] = print) -> dict:
    """Embed every planned row that has no vector yet (or, with ``limit``, the first ``limit`` wanted frames of each
    camera as a trial that writes only ``trial.json``). ``nets``: {model: callable (B, 3, 384, 128) float -> (B, D)}
    in place of the real models (tests). Returns counts and timings.

    GPU memory: the caching allocator is capped at ``max_gpu_gb`` (``torch.cuda.set_per_process_memory_fraction``;
    exceeding it fails loudly). ``benchmark``: cudnn.benchmark (off by default, as in the old dense pass: its algorithm
    search allocates the largest workspace it can - a first trial peaked at 23 GB allocated with it on); input shapes
    are fixed (every batch padded to ``batch``) and both models are warmed up at that shape before anything is timed.
    ``channels_last``: NHWC models and inputs (off by default, as in the old dense pass; worth a trial with ``half``)."""
    import multiprocessing
    import queue
    from multiprocessing import shared_memory

    import torch

    models = [m for m in MODELS if m in set(models)]
    if not models:
        raise ValueError(f"embed.no_models: choose from {', '.join(MODELS)}")
    if decode != "cpu":
        from data_engine.video_gpu import available
        reason = available() or "the crops must be cut by OpenCV on the CPU to be the old crops"
        raise RuntimeError(f"embed.no_gpu_decoding: {reason}; use --decode cpu")
    if device.startswith("cuda") and not os.environ.get("GPUQ_JOB_ID"):
        raise RuntimeError("embed.not_in_queue: the pass runs on the GPU and starts only under 'gpuq run'")
    out = Path(out) if out is not None else default_out(ws)
    trial = limit is not None
    batch = int(batch or config.EMBED_BATCH)
    processes = int(processes or config.EMBED_PROCESSES)
    started = time.perf_counter()

    # ---- the plan (written once) and what is left
    p = load_plan(out)
    if p is None:
        p = plan(ws)
        if not trial:
            save_plan(out, p)
    ranges = chunk_ranges(p)
    manifest = read_manifest(out) or {}
    identities = {}
    for m in models:
        identities[m] = {"name": m, "weights_sha256": "test"} if nets is not None else model_identity(ws, m)
        held = (manifest.get("models") or {}).get(m)
        if held and held.get("weights_sha256") != identities[m]["weights_sha256"] and not trial:
            # vectors of another model: invalidated and computed again with this one, never mixed
            log(f"embed: {m} vectors were made by another model ({held.get('weights_sha256', '?')[:12]}, "
                f"{held.get('source', '?')}); they are discarded and computed again")
            invalidate(out, m)
            manifest = read_manifest(out) or {}
    if trial:
        work = []
        for c in np.unique(p["cam"]).tolist():
            lo, hi = np.searchsorted(p["cam"], [c, c + 1])
            frames = np.unique(p["frame"][lo:hi])[:int(limit)]
            r1 = lo + int(np.searchsorted(p["frame"][lo:hi], frames[-1], side="right")) if len(frames) else lo
            if r1 > lo:
                work.append((len(work), int(lo), int(r1), list(models)))
    else:
        done = {m: done_mask(out, p, m)[0] for m in models}
        work = [(k, r0, r1, [m for m in models if not done[m][k]]) for k, (r0, r1) in enumerate(ranges)]
        work = [w for w in work if w[3]]
    total_rows = len(p["det"])
    todo_rows = sum(r1 - r0 for _, r0, r1, _ in work)
    summary = {"rows": total_rows, "chunks": len(ranges), "chunks_todo": len(work), "rows_todo": todo_rows,
               "crops": 0, "too_small": 0, "frames": 0, "frames_decoded": 0, "batch": batch, "half": bool(half),
               "processes": processes, "models": models, "out": str(out), "trial": trial}
    log(f"embed {ws.dataset}: {total_rows} rows in {len(ranges)} chunks; to do now: {todo_rows} rows in {len(work)} "
        f"chunk(s){' (trial: first %d frames per camera)' % limit if trial else ''}; models {', '.join(models)}")
    if not work:
        if not trial:
            _finish(ws, out, p, models, identities, summary, log)
        return summary

    # ---- inputs of the cutting processes; the models; the output memory maps
    import tempfile

    scratch = tempfile.TemporaryDirectory(prefix="de2_embed_trial_") if trial else None  # a trial leaves no files
    ctx_dir = Path(scratch.name) if trial else out / "_context"
    local = prepare_context(ws, p, ctx_dir, log)
    dataset = _dataset(ws)
    needed = sorted({m for w in work for m in w[3]}, key=MODELS.index)
    cuda = device.startswith("cuda")
    max_gpu_gb = float(max_gpu_gb or config.EMBED_MAX_GPU_GB)
    if cuda:
        index = torch.device(device).index
        index = torch.cuda.current_device() if index is None else index
        total = torch.cuda.get_device_properties(index).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, max_gpu_gb * 1e9 / total), index)
        torch.backends.cudnn.benchmark = bool(benchmark)
        torch.cuda.reset_peak_memory_stats()
    if nets is None:
        nets = {m: load_model(ws, m, device, channels_last) for m in needed}
    else:
        nets = {m: nets[m] for m in needed}
    batcher = _Batcher(nets, device, batch, half, channels_last)
    # warm-up at the one input shape (cudnn's choices, the allocator's blocks), then the steady-state peak is measured
    batcher.count = batch  # a batch of the (empty) buffer, dropped
    batcher._embed(batch, lambda slots, vectors: None)
    batcher.crops = 0
    batcher.seconds = {k: 0.0 for k in batcher.seconds}
    batcher.model_s = 0.0
    warmup_peak = _gpu_memory(device)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    log(f"embed: models {', '.join(needed)} on {device}: batch {batch}, half {bool(half)}, channels-last "
        f"{bool(channels_last)}, cudnn.benchmark {bool(benchmark) and cuda}, GPU cap {max_gpu_gb:g} GB; peak "
        f"{warmup_peak:.2f} GB allocated after loading and one warm-up batch")
    vec = {}
    if not trial:
        out.mkdir(parents=True, exist_ok=True)
        (out / "done").mkdir(exist_ok=True)
        for m in needed:
            path = out / f"{m}.vec.npy"
            ok = False
            if path.is_file():
                try:
                    vec[m] = np.load(path, mmap_mode="r+")
                    ok = vec[m].shape == (total_rows, DIM) and vec[m].dtype == np.float16
                except (OSError, ValueError):
                    ok = False
            if not ok:
                if done_mask(out, p, m)[0].any():
                    raise RuntimeError(f"embed.vectors_unreadable: {path} does not match its done-markers")
                vec[m] = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(total_rows, DIM))
        manifest.update({"dataset": ws.dataset, "plan": {"rows": total_rows, "chunks": len(ranges), "n_det": p["n_det"],
                                                          "recovered_skipped": p["recovered_skipped"]},
                         "models": {**(manifest.get("models") or {}), **identities}, "dim": DIM})
        _write_json(out / "manifest.json", manifest)

    state: dict = {}  # open chunk -> bookkeeping

    def open_chunk(w) -> list:
        k, r0, r1, ms = w
        state[k] = {"r0": r0, "r1": r1, "models": ms, "tasks": 0, "outstanding": 0, "frames": 0, "decoded": 0,
                    "crops": 0, "t0": time.perf_counter(),
                    "vec": {m: np.zeros((r1 - r0, DIM), np.float16) for m in ms},
                    "ok": {m: np.zeros(r1 - r0, bool) for m in ms}, "ok_in": {},
                    "undecodable": np.zeros(r1 - r0, bool)}
        t = make_tasks(p, local, dataset, k, r0, r1)
        state[k]["tasks"] = len(t)
        return t

    def sink(slots, vectors) -> None:
        chunk_of = np.searchsorted(np.array([state[k]["r1"] for k in sorted(state)]), slots, side="right")
        keys = sorted(state)
        for j in np.unique(chunk_of).tolist():
            k = keys[j]
            s = state[k]
            sel = chunk_of == j
            rows = slots[sel] - s["r0"]
            for m in s["models"]:
                if m in vectors:
                    s["vec"][m][rows] = vectors[m][sel]
                    s["ok"][m][rows] = s["ok_in"][m][rows]
            s["outstanding"] -= int(sel.sum())
            s["crops"] += int(sel.sum())

    clock = {"wait": 0.0}
    t_first = None
    finished = []

    def complete(k) -> None:
        s = state.pop(k)
        seconds = max(time.perf_counter() - s["t0"], 1e-9)
        if not trial:
            gone = local[s["r0"]:s["r1"]] < 0
            for m in s["models"]:
                vec[m][s["r0"]:s["r1"]] = s["vec"][m]
                vec[m].flush()
                why = np.where(s["ok"][m], WHY_VECTOR, np.where(gone, WHY_GONE, np.where(
                    s["undecodable"], WHY_UNDECODABLE, WHY_NO_CROP))).astype(np.uint8)
                _save_npy(_why(out, m, k), why)  # before the marker: a trusted chunk always has its reasons
                _save_npy(_marker(out, m, k), s["ok"][m])
            _progress(out, p, models, summary, started)
        finished.append(k)
        done_rows = summary["crops"] + summary["too_small"]
        elapsed = time.perf_counter() - started
        rate = summary["crops"] / max(elapsed, 1e-9)
        cam = p["cameras"][int(p["cam"][s["r0"]])]
        log(f"chunk {k + 1}/{len(ranges) if not trial else len(work)} {cam} frames {int(p['frame'][s['r0']])}-"
            f"{int(p['frame'][s['r1'] - 1])}: {s['crops']} crops, {s['frames']} frames in {seconds:.1f} s "
            f"({s['frames'] / seconds:.0f} frames/s, {s['crops'] / seconds:.0f} crops/s); overall {done_rows}/{todo_rows} "
            f"at {rate:.0f} crops/s; GPU peak {_gpu_memory(device):.2f} GB; model {batcher.model_s:.0f} s, "
            f"waited for crops {clock['wait']:.0f} s")

    spawn = multiprocessing.get_context("spawn")
    processes = max(1, min(processes, len(work) * 8))
    blocks = [shared_memory.SharedMemory(create=True, size=BLOCK_BYTES) for _ in range(processes + 4)]
    views = [_views(block.buf) for block in blocks]
    tasks, results, free = spawn.Queue(), spawn.Queue(), spawn.Queue()
    for index in range(len(blocks)):
        free.put(index)
    pending = list(work)
    sentinels_sent = False

    def refill() -> None:
        """Open chunks (their tasks queued) while fewer than EMBED_INFLIGHT_CHUNKS are open; then end the workers."""
        nonlocal sentinels_sent
        while pending and len(state) < config.EMBED_INFLIGHT_CHUNKS:
            w = pending.pop(0)
            t = open_chunk(w)
            for task in t:
                tasks.put(task)
            if not t:
                complete(w[0])
        if not pending and not sentinels_sent:
            for _ in range(processes):
                tasks.put(None)
            sentinels_sent = True

    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")  # one core each (dense.embed_all)
    before = {name: os.environ.get(name) for name in names}
    os.environ.update({name: "1" for name in names})
    workers = [spawn.Process(target=_cutter, daemon=True, args=(
        tasks, results, free, [b.name for b in blocks], index_dirs(ws, ctx_dir), str(ctx_dir)))
        for _ in range(processes)]
    try:
        for worker in workers:
            worker.start()
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    failed = True
    try:
        refill()
        last = time.perf_counter()
        while state:
            tick = time.perf_counter()
            try:
                message = results.get(timeout=5)
            except queue.Empty:
                if not any(worker.is_alive() for worker in workers):
                    raise RuntimeError("embed.cutters_died: the cutting processes ended without finishing") from None
                if time.perf_counter() - last > 60 * config.EMBED_STALL_MINUTES:
                    raise RuntimeError(f"embed.stalled: no crops for {config.EMBED_STALL_MINUTES:g} min") from None
                continue
            last = time.perf_counter()
            clock["wait"] += time.perf_counter() - tick
            if message[0] == "error":
                raise RuntimeError(f"embed.cutting_failed: {message[1]}")
            if message[0] == "task":
                _, k, n_frames, n_decoded, undecodable, repaired = message
                s = state[k]
                s["tasks"] -= 1
                if undecodable:
                    s["undecodable"][np.asarray(undecodable, np.int64) - s["r0"]] = True
                for how, n in repaired.items():
                    summary["frames_" + how] = summary.get("frames_" + how, 0) + n
                if repaired.get("undecodable") or repaired.get("opencv"):
                    log(f"embed: chunk {k + 1}: {repaired} (damaged packets; {len(undecodable)} detections without "
                        f"a frame get no vector)")
                s["frames"] += n_frames
                s["decoded"] += n_decoded
                summary["frames"] += n_frames
                summary["frames_decoded"] += n_decoded
                if s["tasks"] == 0 and s["outstanding"] > 0:
                    batcher.flush(sink)  # this chunk's last crops (the batch is padded)
            else:
                _, k, index, slots, ok_rec, ok_gen, small = message
                s = state[k]
                summary["too_small"] += len(small)
                if index is not None:
                    if t_first is None:
                        t_first = time.perf_counter()
                    slots = np.asarray(slots, np.int64)
                    for m, flags_ in (("recording", ok_rec), ("generic", ok_gen)):
                        if m in s["models"]:
                            s["ok_in"].setdefault(m, np.zeros(s["r1"] - s["r0"], bool))[slots - s["r0"]] = flags_
                    s["outstanding"] += len(slots)
                    summary["crops"] += len(slots)
                    batcher.add(views[index], len(slots), slots, sink)
                    free.put(index)
            for k in [k for k in state if state[k]["tasks"] == 0 and state[k]["outstanding"] == 0]:
                complete(k)
            refill()
        batcher.flush(sink)
        failed = False
    finally:
        # never wait on a worker or on a queue's feeder thread once something went wrong: a feeder thread blocked on
        # a full pipe nobody reads kept the interpreter from exiting (2026-11-29: hung two hours after an error)
        for worker in workers:
            if worker.is_alive() and not failed:
                worker.join(timeout=10)
            if worker.is_alive():
                worker.terminate()
        for worker in workers:
            worker.join(timeout=5)
        for q in (tasks, results, free):
            q.cancel_join_thread()
            q.close()
        del views
        for block in blocks:
            try:
                block.close()
                block.unlink()
            except (OSError, BufferError):
                pass
        if scratch is not None:
            try:
                scratch.cleanup()
            except OSError:
                pass
    seconds = time.perf_counter() - started
    steady = time.perf_counter() - (t_first or started)
    summary.update(seconds=round(seconds, 1), steady_seconds=round(steady, 1),
                   crops_per_second=round(summary["crops"] / max(seconds, 1e-9), 1),
                   steady_crops_per_second=round(summary["crops"] / max(steady, 1e-9), 1),
                   frames_per_second=round(summary["frames"] / max(seconds, 1e-9), 1),
                   model_seconds=round(batcher.model_s, 1), waiting_for_crops_seconds=round(clock["wait"], 1),
                   gpu_peak_warmup_gb=round(warmup_peak, 3), gpu_peak_gb=round(_gpu_memory(device), 3),
                   gpu_reserved_gb=round(torch.cuda.max_memory_reserved() / 1e9, 3) if cuda else 0.0,
                   gpu_cap_gb=max_gpu_gb, gpu_seconds={k: round(v, 2) for k, v in batcher.seconds.items()},
                   batch_shapes=sorted(list(s) for s in batcher.shapes), channels_last=bool(channels_last),
                   cudnn_benchmark=bool(benchmark) and cuda)
    if trial:
        rate = summary["steady_crops_per_second"] or 1.0
        startup = seconds - steady
        summary["extrapolated_minutes"] = round((startup + total_rows / rate) / 60.0, 1)
        log(f"trial: {summary['crops']} crops of {summary['frames']} frames in {seconds:.1f} s ({startup:.1f} s start-up); "
            f"{summary['steady_crops_per_second']:.0f} crops/s steady, {summary['frames_per_second']:.0f} frames/s; GPU "
            f"peak allocated {summary['gpu_peak_warmup_gb']:.2f} GB at warm-up, {summary['gpu_peak_gb']:.2f} GB steady "
            f"({summary['gpu_reserved_gb']:.2f} GB reserved, cap {max_gpu_gb:g}); GPU seconds {summary['gpu_seconds']}; "
            f"the whole recording ({total_rows} crops): about {summary['extrapolated_minutes']} min")
        out.mkdir(parents=True, exist_ok=True)
        _write_json(out / "trial.json", {**summary, "dataset": ws.dataset, "limit_frames_per_camera": int(limit),
                                         "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        return summary
    _finish(ws, out, p, models, identities, summary, log)
    return summary


def invalidate(out: Path, model: str) -> None:
    """Forget one model's vectors in ``out``: the manifest first (readers stop using them at once), then its
    done-markers and ranking copy; its rows are overwritten as the chunks are done again."""
    out = Path(out)
    manifest = read_manifest(out) or {}
    for key in ("models", "complete", "reduced", "counts", "chunks_done"):
        (manifest.get(key) or {}).pop(model, None)
    _write_json(out / "manifest.json", manifest)
    for p in (out / "done").glob(f"{model}.*.npy"):
        p.unlink()
    for p in out.glob(f"{model}.r*.npy"):
        p.unlink()


def _progress(out: Path, p: dict, models, summary: dict, started: float) -> None:
    manifest = read_manifest(out) or {}
    chunks = {m: int(done_mask(out, p, m)[0].sum()) for m in models}
    manifest["chunks_done"] = {**(manifest.get("chunks_done") or {}), **chunks}
    manifest["last_run"] = {k: summary[k] for k in ("crops", "too_small", "frames", "frames_decoded", "batch", "half",
                                                    "processes")}
    manifest["last_run"]["seconds"] = round(time.perf_counter() - started, 1)
    manifest["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / "manifest.json", manifest)


def _finish(ws, out: Path, p: dict, models, identities: dict, summary: dict, log) -> None:
    """When every chunk of a model is done: its reduced copy, counts in the manifest; the context files go."""
    import shutil

    manifest = read_manifest(out) or {}
    complete = True
    for m in models:
        done, ok = done_mask(out, p, m)
        manifest.setdefault("counts", {})[m] = {"vectors": int(ok.sum()), "rows": int(len(ok)),
                                                "chunks_done": int(done.sum()), "chunks": int(len(done)),
                                                "no_vector": why_counts(out, p, m)}
        if done.all():
            if (manifest.get("reduced") or {}).get(m, {}).get("rows") != int(ok.sum()):
                manifest.setdefault("reduced", {})[m] = finalize(out, p, m, ok, log)
        else:
            complete = False
    manifest["complete"] = {**(manifest.get("complete") or {}),
                            **{m: bool(done_mask(out, p, m)[0].all()) for m in models}}
    _write_json(out / "manifest.json", manifest)
    if complete:
        shutil.rmtree(out / "_context", ignore_errors=True)
    log(f"embed: {json.dumps(manifest.get('counts', {}))}")


def remaining(out: Path, p: dict, models=MODELS) -> dict:
    """Per model: chunks done / to do (1-based numbers, as the log prints them), rows to do, and the done chunks' rows
    without a vector by reason (from the manifest's run so far)."""
    out_ = {}
    for m in models:
        done, ok = done_mask(out, p, m)
        ranges = chunk_ranges(p)
        todo = np.flatnonzero(~done)
        out_[m] = {"chunks_done": int(done.sum()), "chunks_to_do": [int(k) + 1 for k in todo],
                   "rows_to_do": int(sum(ranges[k][1] - ranges[k][0] for k in todo)),
                   "vectors_held": int(ok.sum()), "no_vector_in_done_chunks": why_counts(out, p, m)}
    return out_


def why_counts(out: Path, p: dict, model: str) -> dict:
    """Rows of the done chunks without a vector, by reason (chunks made before reasons were recorded: 'not recorded')."""
    counts: dict = {}
    for k, (r0, r1) in enumerate(chunk_ranges(p)):
        if not _marker(out, model, k).is_file():
            continue
        wp = _why(out, model, k)
        if wp.is_file():
            why = np.load(wp)
            for code, n in zip(*np.unique(why[why != WHY_VECTOR], return_counts=True)):
                name = WHY_NAMES[int(code)]
                counts[name] = counts.get(name, 0) + int(n)
        else:
            n = int((~np.load(_marker(out, model, k))).sum())
            if n:
                counts["not recorded"] = counts.get("not recorded", 0) + n
    return counts


def finalize(out: Path, p: dict, model: str, ok: np.ndarray, log=print) -> dict:
    """The ranking copy: rows projected on the top ``config.EMBED_RANK_DIM`` right singular vectors of the (uncentred)
    vectors - the best rank-k approximation, so dot products (and cosines of means) approximate the full ones.
    CPU, blocks of 65,536 rows. Returns {rows, dim, energy} (energy: share of the squared norm kept)."""
    out = Path(out)
    v = np.load(out / f"{model}.vec.npy", mmap_mode="r")
    rows = np.flatnonzero(ok)
    k = int(config.EMBED_RANK_DIM)
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(rows, size=min(len(rows), int(config.EMBED_PCA_SAMPLE)), replace=False)) \
        if len(rows) else rows
    second = np.zeros((v.shape[1], v.shape[1]), np.float64)
    for s in range(0, len(sample), 65536):
        x = np.asarray(v[sample[s:s + 65536]], np.float32)
        second += x.T.astype(np.float64) @ x
    w, u = np.linalg.eigh(second)
    order = np.argsort(w)[::-1][:k]
    basis = np.ascontiguousarray(u[:, order], np.float32)
    energy = float(w[order].sum() / max(w.sum(), 1e-12))
    tmp = out / f"{model}.r{k}.tmp.npy"
    r = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(ok), k))
    for s in range(0, len(ok), 65536):
        r[s:s + 65536] = (np.asarray(v[s:s + 65536], np.float32) @ basis).astype(np.float16)
    r.flush()
    del r
    os.replace(tmp, out / f"{model}.r{k}.npy")
    _save_npy(out / f"{model}.r{k}.basis.npy", basis)
    log(f"embed: {model}: {k}-d ranking copy of {len(rows)} vectors keeps {energy:.3f} of the energy")
    return {"rows": int(len(rows)), "dim": k, "energy": round(energy, 4), "file": f"{model}.r{k}.npy"}


# --------------------------------------------------------------------------- readers
class RowView:
    """Rows ``rows`` of a (memory-mapped) array, indexed like an array of len(rows): ``view[i]`` reads base[rows[i]]."""

    def __init__(self, base, rows: np.ndarray):
        self.base, self.rows = base, np.asarray(rows, np.int64)

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def shape(self) -> tuple:
        return (len(self.rows),) + tuple(self.base.shape[1:])

    @property
    def dtype(self):
        return self.base.dtype

    def __getitem__(self, key):
        return np.asarray(self.base[self.rows[key]])

    def __array__(self, dtype=None, copy=None):
        a = np.asarray(self.base[self.rows])
        return a.astype(dtype) if dtype is not None else a

    def subset(self, mask) -> "RowView":
        return RowView(self.base, self.rows[mask])


def load_dense(ws, cols: dict | None = None, out: Path | None = None, reduced: bool = True,
               complete_only: bool = True) -> dict:
    """{model: (det (k,) int64, vectors RowView (k, D))} of the rows with a vector whose det still has the observation
    it was embedded from; D = the ranking copy's dimension when it exists (and ``reduced``), else 2048. Only models
    whose pass is complete (a pass still running or stopped half-way leaves the sparse vectors in use), unless
    ``complete_only`` is False. {} when there is no dense output."""
    from .detstore import content_key

    out = Path(out) if out is not None else default_out(ws)
    manifest = read_manifest(out)
    p = load_plan(out) if manifest else None
    if p is None:
        return {}
    if cols is None:
        cols = read_table(ws)[0]
    det = p["det"]
    n = len(cols["cam"])
    current = det < n
    if current.any():
        current[current] = content_key({**cols, "store": cols.get("store", np.zeros(n, np.int8))},
                                       det[current]) == p["key"][current]
    result = {}
    for m in (manifest.get("models") or {}):
        path = out / f"{m}.vec.npy"
        if not path.is_file() or (complete_only and not (manifest.get("complete") or {}).get(m)):
            continue
        _, ok = done_mask(out, p, m)
        ok &= current
        if not ok.any():
            continue
        red = (manifest.get("reduced") or {}).get(m)
        if reduced and red and (out / red["file"]).is_file():
            base = np.load(out / red["file"], mmap_mode="r")
        else:
            base = np.load(path, mmap_mode="r")
        rows = np.flatnonzero(ok)
        result[m] = (det[rows], RowView(base, rows))
    return result

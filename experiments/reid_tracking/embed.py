"""Embed every kept detection of golden with the re-id models, on the engine's crops (one decoding pass per camera).

    python experiments/reid_tracking/embed.py [--limit-frames N] [--small]

Three sets (``common.MODELS``): the generic fast-reid model on the plain crop and on the crop with the other people
blanked (``reid_finetune.regions``), and the model fine-tuned on golden's first 300 s ("g0") with the others blanked.
No 3D tracks are used for the blanking (before a solve there are none): the person with the lower feet is in front.

One process per camera decodes and cuts the crops (cutting is Python and does not run side by side in threads);
this process embeds them. Resumable: a slot that is done is not cut again; run it again after a failure. The speed
printed at the end is what an embedding pass costs per recording.

``--small``: for a GPU that another job fills (2026-11-23: the pass stalled whenever the other job held 23 of 24 GB):
half precision, batches of 16, and only the two sets with the others blanked - ``general_plain`` is then left
without vectors for the remaining slots, and its variants cannot be run on them.
"""
from __future__ import annotations

import json
import multiprocessing
import sys
import time

import numpy as np

import common

BATCH = 64
GROUP = 48  # crops handed over at a time


def produce(camera_index: int, limit: int | None, work) -> None:
    """Cut the crops of one camera that are not done yet, in frame order (a process of its own)."""
    from data_engine.reid import _frame_iterator
    from data_engine.reid_finetune.context import FrameContext
    from data_engine.reid_finetune.regions import INPUT_HW, crop_and_mask

    try:
        ws, scene = common.open_golden()
        _, slot_of = common.slots(scene)
        done_path = common.SCRATCH / "emb" / "done.npy"
        done = np.load(done_path) if done_path.is_file() else np.zeros(int(sum((t >= 0).sum() for t in slot_of)), bool)
        camera = scene.cameras[camera_index]
        context = FrameContext(scene, None)
        mine = slot_of[camera.index]
        rows = np.flatnonzero((mine >= 0) & ~done[np.maximum(mine, 0)])
        frame_of = camera.detections.frame_of_row[rows]
        frames, starts = np.unique(frame_of, return_index=True)
        ends = np.append(starts[1:], len(rows))
        if limit is not None:
            frames, starts, ends = frames[:limit], starts[:limit], ends[:limit]
        slots, crops, masks, small = [], [], [], []

        def hand_over() -> None:
            if slots or small:
                work.put((np.array(slots, np.int64), np.stack(crops) if crops else np.zeros((0, *INPUT_HW, 3), np.uint8),
                          np.stack(masks) if masks else np.zeros((0, *INPUT_HW), np.uint8), np.array(small, np.int64)))
                slots.clear(), crops.clear(), masks.clear(), small.clear()

        for (_, image), a, b in zip(_frame_iterator(ws, camera.camera, frames), starts, ends):
            for row in rows[a:b]:
                found = crop_and_mask(image, *context.people(camera.index, int(row)))
                if found is None:
                    small.append(int(mine[row]))  # a box too small to cut: no vector
                else:
                    slots.append(int(mine[row])), crops.append(found[0]), masks.append(found[1])
            if len(slots) >= GROUP:
                hand_over()
        hand_over()
    finally:
        work.put(None)


def main() -> None:
    import torch

    from data_engine.reid_finetune import train
    from data_engine.reid_finetune.regions import MEAN_BGR

    limit = int(sys.argv[sys.argv.index("--limit-frames") + 1]) if "--limit-frames" in sys.argv else None
    lean = "--small" in sys.argv
    batch = 16 if lean else BATCH
    ws, scene = common.open_golden()
    picked, _ = common.slots(scene)
    n = len(picked)
    out = common.SCRATCH / "emb"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "picked.npy", picked)
    done_path, valid_path = out / "done.npy", out / "valid.npy"
    done = np.load(done_path) if done_path.is_file() else np.zeros(n, bool)
    valid = np.load(valid_path) if valid_path.is_file() else np.zeros(n, bool)
    np.save(done_path, done)
    stores = {}
    for name in common.MODELS:
        path = out / f"{name}.npy"
        stores[name] = np.lib.format.open_memmap(path, mode="r+" if path.is_file() else "w+", dtype=np.float16, shape=(n, common.DIM))
    general = train.base_model(ws, "cuda").eval()
    g0 = train.base_model(ws, "cuda")
    g0.load_state_dict(torch.load(common.G0, map_location="cpu", weights_only=True), strict=False)
    g0.cuda().eval()
    mean = torch.from_numpy(MEAN_BGR).cuda().view(1, 1, 1, 3)

    context = multiprocessing.get_context("spawn")
    work = context.Queue(maxsize=24)
    workers = [context.Process(target=produce, args=(camera.index, limit, work), daemon=True) for camera in scene.cameras]
    for worker in workers:
        worker.start()
    started, running, embedded, last = time.time(), len(workers), 0, time.time()

    def save() -> None:
        for store in stores.values():
            store.flush()
        np.save(done_path, done), np.save(valid_path, valid)

    while running:
        item = work.get()
        if item is None:
            running -= 1
            continue
        slots, crops, masks, small = item
        done[small] = True
        for a in range(0, len(slots), batch):
            index = slots[a:a + batch]
            image = torch.from_numpy(crops[a:a + batch]).cuda().float()  # (b, 384, 128, 3) BGR
            weight = torch.from_numpy(masks[a:a + batch]).cuda().float().unsqueeze(-1) / 255.0
            blanked = image * (1.0 - weight) + mean * weight  # regions.model_input: the others replaced by the mean colour
            plain, blank = (x.flip(-1).permute(0, 3, 1, 2).contiguous() for x in (image, blanked))  # RGB, channels first
            with torch.inference_mode(), torch.autocast("cuda", enabled=lean):
                vectors = {"general_blank": general(blank), "g0_blank": g0(blank)}
                if not lean:
                    vectors["general_plain"] = general(plain)
                for name, value in vectors.items():
                    stores[name][index] = torch.nn.functional.normalize(value.float(), dim=1).cpu().numpy().astype(np.float16)
            valid[index], done[index] = True, True
            embedded += len(index)
        if time.time() - last > 60:
            last = time.time()
            save()
            print(f"{embedded} crops embedded, {int(done.sum())} of {n} done, {embedded / (time.time() - started):.0f} crops/s", flush=True)
    save()
    seconds = time.time() - started
    summary = {"slots": int(n), "done": int(done.sum()), "valid": int(valid.sum()), "embedded_this_run": int(embedded),
               "seconds": round(seconds, 1), "crops_per_second": round(embedded / max(seconds, 1e-9), 1),
               "models_per_crop": 2 if lean else len(common.MODELS), "processes_cutting": len(workers), "small": lean}
    with open(out / "summary.jsonl", "a", encoding="utf-8") as stream:
        stream.write(json.dumps(summary) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

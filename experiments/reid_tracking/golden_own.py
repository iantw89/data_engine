"""Golden's own model - trained by the engine on its own tracks, never shown the reference - as a fourth vector set.

    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\reid_check\\golden_site.json     (a scratch copy of golden)
    python -m data_engine.cli reid-finetune golden_20250505071549_20250505080000@first600s
    python experiments/reid_tracking/golden_own.py embed        (GPU: the reference-labelled detections only)

``g0`` of REPORT.md was trained with the reference's identities of the first half: an upper bracket. This is the
model the engine itself trains (``reid_finetune.model.train_workspace`` on round 8's tracks, the recipe as it is).
Its vectors are written for the 60,767 detections that carry a reference label (every fifth frame), cut exactly as
``embed.py`` cut them (others blanked, "lower feet in front", no 3D tracks), into
``reid_tracking/emb/own_blank.npy`` (zeros elsewhere), so that ``sample_check.py gaps`` and ``golden_joins.py joins``
can score it beside the other sets.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import common

OUT = common.SCRATCH.parent / "reid_check"


def embed() -> None:
    import torch

    from data_engine.reid_finetune import crops, train
    from data_engine.reid_finetune.context import FrameContext
    from data_engine.reid_finetune.model import embed_crops

    ws, scene = common.open_golden()
    assert "reid_check" in str(ws.root), ws.root  # the scratch copy
    picked, _ = common.slots(scene)
    assert np.array_equal(picked, np.load(common.SCRATCH / "emb" / "picked.npy"))  # the copy's slots are the live ones
    person = np.load(OUT / "person.npy")
    torch.cuda.set_per_process_memory_fraction(0.3)
    model = train.base_model(ws, "cuda")
    model.load_state_dict(torch.load(ws.path("reid_finetune", "model.pt"), map_location="cpu", weights_only=True), strict=False)
    model.cuda().eval()
    general = train.base_model(ws, "cuda").eval()
    path = common.SCRATCH / "emb" / "own_blank.npy"
    store = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(len(picked), common.DIM))
    held = common.embeddings("general_blank")
    context = FrameContext(scene, None)
    report = {"labelled_slots": int((person >= 0).sum()), "cameras": {}}
    started = time.time()
    labelled = np.flatnonzero(person >= 0)
    # one pass, the cameras side by side (12 GB of crops in memory)
    all_images, all_others, all_valid = crops.cut(ws, scene, context, picked[labelled], log=lambda line: print(line, flush=True))
    print(f"cut in {time.time() - started:.0f} s", flush=True)
    for camera in scene.cameras:
        mine = np.flatnonzero(picked[labelled, 0] == camera.index)
        slots, valid = labelled[mine], all_valid[mine]
        images, others = all_images[mine], all_others[mine]
        vectors = embed_crops(model, images[valid], others[valid], batch=256, half=True)
        store[slots[valid]] = vectors
        # the same crops through the generic model must give the vectors embed.py stored: the crops are the same
        check = embed_crops(general, images[valid][:512], others[valid][:512], batch=256, half=True).astype(np.float32)
        before = np.asarray(held[slots[valid][:512]], np.float32)
        cosine = (check * before).sum(axis=1) / np.maximum(np.linalg.norm(check, axis=1) * np.linalg.norm(before, axis=1), 1e-12)
        report["cameras"][camera.camera] = {"crops": int(valid.sum()), "generic_vectors_agree_lowest_cosine": round(float(cosine.min()), 5),
                                            "median_cosine": round(float(np.median(cosine)), 6)}
        print(camera.camera, report["cameras"][camera.camera], f"{time.time() - started:.0f} s", flush=True)
    store.flush()
    report["seconds"] = round(time.time() - started, 1)
    report["model"] = json.loads(ws.path("reid_finetune", "model.json").read_text(encoding="utf-8"))
    (OUT / "golden_own_embed.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"embed": embed}[sys.argv[1]]()

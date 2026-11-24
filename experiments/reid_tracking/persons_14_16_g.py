"""Retrain golden's engine-trained re-id model WITHOUT anything around the 14/16 hand-over, then score 14 against 16.

    python p14_16g.py train     (GPU, about 10-20 min)
    python p14_16g.py score

Left out of training: every crop of engine identities 48 (person 14) and 337 (person 16) with sync t in 2250..3100 -
the stretch in which the two people use the same spot and in which the reference has its switch (t 2821, camera 6).
Scoring leaves out the reference observations of "16" that both outside models call person 14.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"C:\Users\iantw\git\data_engine\experiments\reid_tracking")
import common  # noqa: E402

from data_engine.config import RECIPE  # noqa: E402

OUT = Path(r"C:\data_engine_data\_scratch\reid_check")
MODEL = OUT / "golden_own_clean"
LO, HI = 2250, 3100
ws, scene = common.open_golden()
assert "reid_check" in str(ws.root)
picked, slot_of = common.slots(scene)
person = np.load(OUT / "person.npy")
round_dir = ws.path("rounds", "r008")
with np.load(round_dir / "solution.npz") as solution:
    identity_of = [solution[f"identity_{camera.camera}"] for camera in scene.cameras]
t_of = np.concatenate([camera.t[picked[picked[:, 0] == camera.index, 1]] for camera in scene.cameras])
cam_of = picked[:, 0]
mine = np.flatnonzero((person == 14) | (person == 16))

if sys.argv[1] == "train":
    import torch

    from data_engine.reid_finetune import model as recording

    torch.cuda.set_per_process_memory_fraction(0.35)
    exclude = {}
    for camera in scene.cameras:
        ident = identity_of[camera.index]
        rows = np.flatnonzero(np.isin(ident, (48, 337)) & (camera.t >= LO) & (camera.t < HI))
        exclude[camera.index] = rows
    print("rows left out per camera:", {k: len(v) for k, v in exclude.items()}, flush=True)
    info = recording.train_workspace(ws, scene, RECIPE["reid_finetune"], round_dir=round_dir, out_dir=MODEL, exclude=exclude,
                                     log=lambda line: print(line, flush=True))
    print(json.dumps({k: v for k, v in info.items() if k != "recipe"}, indent=1))
elif sys.argv[1] == "embed":
    import torch

    from data_engine.reid_finetune import crops, train
    from data_engine.reid_finetune.context import FrameContext
    from data_engine.reid_finetune.model import embed_crops

    torch.cuda.set_per_process_memory_fraction(0.3)
    images, others, ok = crops.cut(ws, scene, FrameContext(scene, None), picked[mine], log=lambda line: print(line, flush=True))
    np.savez(OUT / "p14_16_crops.npz", ok=ok)
    for name, path in (("clean", MODEL / "model.pt"), ("own", ws.path("reid_finetune", "model.pt"))):
        net = train.base_model(ws, "cuda")
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=False)
        net.cuda().eval()
        vectors = np.zeros((len(mine), common.DIM), np.float32)
        vectors[ok] = embed_crops(net, images[ok], others[ok], batch=128, half=True)
        np.save(OUT / f"p14_16_{name}.npy", vectors)
        print(name, "embedded", int(ok.sum()), flush=True)
else:
    drop = set(np.load(OUT / "suspect_slots_ref16.npy").tolist())  # reference "16" that the outside models call 14
    keep = np.array([s not in drop for s in mine])
    print("reference observations of 16 left out as mislabelled:", int((~keep).sum()), "at t", sorted(t_of[mine[~keep]].tolist()))
    groups = {"14 rack, min 2-3, cam 6": (person[mine] == 14) & (t_of[mine] >= 1200) & (t_of[mine] < 2380) & (cam_of[mine] == 6),
              "14 wall, min 4, cam 6": (person[mine] == 14) & (t_of[mine] >= 2401) & (t_of[mine] <= 2801) & (cam_of[mine] == 6),
              "16 wall, min 5-9, cam 6": (person[mine] == 16) & (t_of[mine] >= 3100) & (cam_of[mine] == 6),
              "16, min 5-9, cam 5": (person[mine] == 16) & (t_of[mine] >= 3100) & (cam_of[mine] == 5)}
    for name in ("own", "clean"):
        vectors = np.load(OUT / f"p14_16_{name}.npy")
        good = np.abs(vectors).sum(axis=1) > 0
        means = {}
        for label, mask in groups.items():
            v = vectors[mask & keep & good].sum(axis=0)
            means[label] = v / max(float(np.linalg.norm(v)), 1e-12)
        print("==", "engine-trained model as it was" if name == "own" else "retrained without the hand-over stretch (t 2250..3100)")
        labels = list(groups)
        for a in labels:
            print(f"  {a:>26} ({int((groups[a] & keep & good).sum()):4d}) " + " | ".join(f"{float(means[a] @ means[b]):6.3f}" for b in labels))

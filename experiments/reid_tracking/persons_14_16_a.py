"""Did the engine's own tracks teach golden's engine-trained re-id model that reference persons 14 and 16 are one?"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, r"C:\Users\iantw\git\data_engine\experiments\reid_tracking")
import common  # noqa: E402

from data_engine.config import RECIPE  # noqa: E402
from data_engine.reid_finetune import sample as sampling  # noqa: E402

OUT = Path(r"C:\data_engine_data\_scratch\reid_check")
SHOW = Path(sys.argv[1])
A, B = 14, 16

ws, scene = common.open_golden()
print("workspace", ws.root if hasattr(ws, "root") else ws)
picked, slot_of = common.slots(scene)
person = np.load(OUT / "person.npy")
round_dir = ws.path("rounds", "r008")
with np.load(round_dir / "solution.npz") as solution:
    identity_of = [solution[f"identity_{camera.camera}"] for camera in scene.cameras]

# reference observations of the two people: when, in which engine identities
for who in (A, B):
    slots = np.flatnonzero(person == who)
    cam, row = picked[slots, 0], picked[slots, 1]
    t = np.array([scene.cameras[c].t[r] for c, r in zip(cam, row)])
    ident = np.array([identity_of[c][r] for c, r in zip(cam, row)])
    print(f"person {who}: {len(slots)} labelled observations, sync t {t.min()}..{t.max()}, cameras {sorted(set(cam.tolist()))}")
    print("   engine identities:", dict(Counter(ident.tolist()).most_common()))

sample = sampling.from_round(scene, round_dir, RECIPE["reid_finetune"])
print("sample", sample.counts())
train_slot = np.array([slot_of[c][r] for c, r in sample.picked[:, :2]])
train_person = np.where(train_slot >= 0, person[np.maximum(train_slot, 0)], -1)

# every identity that holds reference observations of A or B
labelled = np.flatnonzero(person >= 0)
ident_all = np.array([identity_of[c][r] for c, r in picked[labelled]])
holds = {}
for who in (A, B):
    ids, counts = np.unique(ident_all[person[labelled] == who], return_counts=True)
    holds[who] = [int(i) for i, c in zip(ids, counts) if i >= 0]
print("identities holding", A, holds[A], "| holding", B, holds[B])

# what else those identities hold (labelled observations of any person), and their training crops
with np.load(round_dir / "tracks3d.npz") as tracks:
    track_identity, track_t = tracks["identity"], tracks["t"]
for ident in sorted(set(holds[A]) | set(holds[B])):
    people = Counter(person[labelled[ident_all == ident]].tolist())
    mine = np.flatnonzero(sample.picked[:, 2] == ident)
    tt = track_t[track_identity == ident]
    print(f"identity {ident}: labelled observations by person {dict(people)}; 3D track t {tt.min() if len(tt) else None}..{tt.max() if len(tt) else None} "
          f"({len(tt)} instants); training crops {len(mine)}, of them labelled {dict(Counter(train_person[mine].tolist()))}")

# known different between the identities of A and of B?
position = {int(i): k for k, i in enumerate(sample.ids)}
for a in holds[A]:
    for b in holds[B]:
        if a == b:
            print(f"  identity {a} holds BOTH people")
        elif a in position and b in position:
            common_t = np.intersect1d(track_t[track_identity == a], track_t[track_identity == b])
            print(f"  identities {a} ({A}) / {b} ({B}): known different = {bool(sample.different[position[a], position[b]])}, "
                  f"common instants {len(common_t)}" + (f" (t {common_t.min()}..{common_t.max()})" if len(common_t) else ""))
        else:
            print(f"  identities {a} / {b}: not both in the training sample ({a in position}, {b in position})")

# montage of the training crops of those identities (and how each is labelled by the reference)
import cv2  # noqa: E402

store = ws.path("evidence", "reid_crops")
tiles = []
for ident in sorted(set(holds[A]) | set(holds[B])):
    mine = np.flatnonzero(sample.picked[:, 2] == ident)
    if not len(mine):
        continue
    chosen = mine[np.linspace(0, len(mine) - 1, min(len(mine), 16)).astype(int)]
    row_images = []
    for k in chosen:
        c, r = int(sample.picked[k, 0]), int(sample.picked[k, 1])
        name = scene.cameras[c].camera
        rows = np.load(store / f"{name}.rows.npy")
        images = np.load(store / f"{name}.images.npy", mmap_mode="r")
        at = int(np.searchsorted(rows, r))
        if at >= len(rows) or rows[at] != r:
            continue
        image = np.ascontiguousarray(np.asarray(images[at]))
        if image.ndim == 3 and image.shape[0] == 3:
            image = np.ascontiguousarray(image.transpose(1, 2, 0))
        image = cv2.resize(image, (96, 288))
        cv2.putText(image, f"ref {train_person[k]}", (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(image, f"t{int(sample.picked[k, 3])} c{c}", (2, 282), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        row_images.append(image)
    if row_images:
        strip = np.concatenate(row_images, axis=1)
        label = np.zeros((24, strip.shape[1], 3), np.uint8)
        cv2.putText(label, f"engine identity {ident}: {len(mine)} training crops (ref = reference person of the crop, -1 unlabelled frame)",
                    (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(np.concatenate([label, strip], axis=0))
width = max(t.shape[1] for t in tiles)
tiles = [np.pad(t, ((0, 0), (0, width - t.shape[1]), (0, 0))) for t in tiles]
cv2.imwrite(str(SHOW), np.concatenate(tiles, axis=0))
print("montage", SHOW, np.concatenate(tiles, axis=0).shape)

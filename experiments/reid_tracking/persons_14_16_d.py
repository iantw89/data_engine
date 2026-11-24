"""Engine identities 48 and 337 on golden (round 8): every TRAINING crop between t0 and t1, by camera, to look for a switch."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"C:\Users\iantw\git\data_engine\experiments\reid_tracking")
import common  # noqa: E402

from data_engine.config import RECIPE  # noqa: E402
from data_engine.reid_finetune import sample as sampling  # noqa: E402

OUT = Path(r"C:\data_engine_data\_scratch\reid_check")
SHOW, T0, T1 = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
IDENTS = [int(x) for x in sys.argv[4].split(",")]
ws, scene = common.open_golden()
picked, slot_of = common.slots(scene)
person = np.load(OUT / "person.npy")
round_dir = ws.path("rounds", "r008")
sample = sampling.from_round(scene, round_dir, RECIPE["reid_finetune"])
store = ws.path("evidence", "reid_crops")
with np.load(round_dir / "solution.npz") as solution:
    identity_of = [solution[f"identity_{camera.camera}"] for camera in scene.cameras]

# the reference person of the nearest labelled detection of the same identity and camera (within 10 sync frames)
labelled = {}
for camera in scene.cameras:
    slots = slot_of[camera.index]
    rows = np.flatnonzero((slots >= 0))
    rows = rows[person[slots[rows]] >= 0]
    labelled[camera.index] = (rows, camera.t[rows], person[slots[rows]], identity_of[camera.index][rows])

tiles = []
for ident in IDENTS:
    for camera in scene.cameras:
        mine = np.flatnonzero((sample.picked[:, 2] == ident) & (sample.picked[:, 0] == camera.index)
                              & (sample.picked[:, 3] >= T0) & (sample.picked[:, 3] < T1))
        if not len(mine):
            continue
        mine = mine[np.argsort(sample.picked[mine, 3])]
        rows_store = np.load(store / f"{camera.camera}.rows.npy")
        images = np.load(store / f"{camera.camera}.images.npy", mmap_mode="r")
        lrows, lt, lperson, lident = labelled[camera.index]
        strip, notes = [], []
        for k in mine[:32]:
            r, t = int(sample.picked[k, 1]), int(sample.picked[k, 3])
            at = int(np.searchsorted(rows_store, r))
            image = cv2.resize(np.ascontiguousarray(np.asarray(images[at])), (96, 288))
            near = np.flatnonzero((lident == ident) & (np.abs(lt - t) <= 10))
            ref = int(np.bincount(lperson[near]).argmax()) if len(near) else -1
            cv2.putText(image, f"t{t}", (2, 282), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.putText(image, f"ref {ref}", (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            strip.append(image)
            notes.append((t, ref))
        strip = np.concatenate(strip, axis=1)
        label = np.zeros((24, strip.shape[1], 3), np.uint8)
        cv2.putText(label, f"identity {ident}, camera {camera.index}: {len(mine)} training crops in t {T0}..{T1} (ref = reference person nearby in this identity)",
                    (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(np.concatenate([label, strip], axis=0))
        print(f"identity {ident} camera {camera.index}: {len(mine)} crops;", " ".join(f"{t}:{ref}" for t, ref in notes))
width = max(t.shape[1] for t in tiles)
cv2.imwrite(str(SHOW), np.concatenate([np.pad(t, ((0, 0), (0, width - t.shape[1]), (0, 0))) for t in tiles], axis=0))
print("montage", SHOW)

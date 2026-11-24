"""Reference person 14 in minute 4 on camera 6: is it person 14 or person 16? Crops from the video, and similarities."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"C:\Users\iantw\git\data_engine\experiments\reid_tracking")
import common  # noqa: E402

OUT = Path(r"C:\data_engine_data\_scratch\reid_check")
SHOW = Path(sys.argv[1])
ws, scene = common.open_golden()
picked, slot_of = common.slots(scene)
person = np.load(OUT / "person.npy")
valid = common.valid_slots()
t_of = np.concatenate([camera.t[picked[picked[:, 0] == camera.index, 1]] for camera in scene.cameras])
cam_of = picked[:, 0]
with np.load(ws.path("rounds", "r008", "solution.npz")) as solution:
    identity = np.concatenate([solution[f"identity_{camera.camera}"][picked[picked[:, 0] == camera.index, 1]] for camera in scene.cameras])


def block(who, minute, camera):
    return np.flatnonzero((person == who) & valid & (t_of // 600 == minute) & (cam_of == camera))


groups = {"14 min2 cam6": block(14, 2, 6), "14 min3 cam6": block(14, 3, 6), "14 min4 cam6": block(14, 4, 6),
          "16 min4 cam6": block(16, 4, 6), "16 min5 cam6": block(16, 5, 6), "16 min5 cam5": block(16, 5, 5)}
for name, slots in groups.items():
    ids, counts = np.unique(identity[slots], return_counts=True)
    print(f"{name}: {len(slots)} observations, t {t_of[slots].min() if len(slots) else None}..{t_of[slots].max() if len(slots) else None}, "
          f"engine identities {dict(zip(ids.tolist(), counts.tolist()))}")
for model in ("own_blank", "g0_blank", "general_blank"):
    vectors = common.embeddings(model)
    means = {}
    for name, slots in groups.items():
        v = np.asarray(vectors[np.sort(slots)], np.float32)
        v = v[np.abs(v).sum(axis=1) > 0].sum(axis=0)
        means[name] = v / max(float(np.linalg.norm(v)), 1e-12)
    names = list(groups)
    print("==", model)
    print("   " + " | ".join(f"{n:>12}" for n in names))
    for a in names:
        print(f"{a:>12} " + " | ".join(f"{float(means[a] @ means[b]):12.3f}" for b in names))

# boxes: where are the two people in camera 6 during minute 4? (labelled observations of both at the same instants)
cam6 = scene.cameras[6]
rows14 = picked[block(14, 4, 6), 1]
rows16 = picked[block(16, 4, 6), 1]
print("camera 6, minute 4: person 14 boxes (median x1,y1,x2,y2)", np.median(cam6.detections.boxes[rows14, :4], axis=0).round(0).tolist())
print("camera 6, minute 4: person 16 boxes (median x1,y1,x2,y2)", np.median(cam6.detections.boxes[rows16, :4], axis=0).round(0).tolist())
common_t = np.intersect1d(cam6.t[rows14], cam6.t[rows16])
print("instants in minute 4 where camera 6 has a labelled detection of BOTH:", len(common_t))

# crops straight from the video
from data_engine.reid_finetune import crops as cropping  # noqa: E402

tiles = []
for name, slots in groups.items():
    if not len(slots):
        continue
    chosen = np.sort(slots[np.linspace(0, len(slots) - 1, min(len(slots), 14)).astype(int)])
    camera = scene.cameras[int(cam_of[chosen[0]])]
    rows = picked[chosen, 1]
    from data_engine.reid_finetune.context import FrameContext
    if "context" not in globals():
        globals()["context"] = FrameContext(scene, ws.path("rounds", "r008", "tracks3d.npz"))
    images, _others, ok = cropping.cut(ws, scene, context, np.column_stack([np.full(len(rows), camera.index), rows]), workers=4)
    strip = []
    for image, good, slot in zip(images, ok, chosen):
        image = np.ascontiguousarray(np.asarray(image))
        if image.ndim == 3 and image.shape[0] == 3:
            image = np.ascontiguousarray(image.transpose(1, 2, 0))
        image = cv2.resize(image, (96, 288))
        cv2.putText(image, f"t{int(t_of[slot])}", (2, 282), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        strip.append(image)
    strip = np.concatenate(strip, axis=1)
    label = np.zeros((24, strip.shape[1], 3), np.uint8)
    cv2.putText(label, f"reference person / minute / camera: {name}  ({len(slots)} labelled observations)", (4, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    tiles.append(np.concatenate([label, strip], axis=0))
width = max(t.shape[1] for t in tiles)
cv2.imwrite(str(SHOW), np.concatenate([np.pad(t, ((0, 0), (0, width - t.shape[1]), (0, 0))) for t in tiles], axis=0))
print("montage", SHOW)

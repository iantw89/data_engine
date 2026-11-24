"""Around the hand-over (person 14 leaves the brick wall, person 16 arrives): which detections of engine identity 337
(person 16's track) and which reference labels look like the OTHER person? Judged by vectors that did not come from
the engine's tracks: the generic model and g0, against prototypes taken far from the hand-over."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"C:\Users\iantw\git\data_engine\experiments\reid_tracking")
import common  # noqa: E402

from data_engine.config import RECIPE  # noqa: E402
from data_engine.reid_finetune import sample as sampling  # noqa: E402

OUT = Path(r"C:\data_engine_data\_scratch\reid_check")
ws, scene = common.open_golden()
picked, slot_of = common.slots(scene)
person = np.load(OUT / "person.npy")
valid = common.valid_slots()
t_of = np.concatenate([camera.t[picked[picked[:, 0] == camera.index, 1]] for camera in scene.cameras])
cam_of = picked[:, 0]
round_dir = ws.path("rounds", "r008")
with np.load(round_dir / "solution.npz") as solution:
    identity = np.concatenate([solution[f"identity_{camera.camera}"][picked[picked[:, 0] == camera.index, 1]] for camera in scene.cameras])
sample = sampling.from_round(scene, round_dir, RECIPE["reid_finetune"])
train_slots = np.array([slot_of[c][r] for c, r in sample.picked[:, :2]])
in_training = np.zeros(len(picked), bool)
in_training[train_slots[train_slots >= 0]] = True


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


suspects = {}
for model in ("g0_blank", "general_blank"):
    vectors = common.embeddings(model)

    def proto(slots):
        v = np.asarray(vectors[np.sort(slots)], np.float32)
        return unit(v[np.abs(v).sum(axis=1) > 0].sum(axis=0))

    p14 = proto(np.flatnonzero((person == 14) & valid & (t_of < 2200)))          # at the rack, long before
    p16 = proto(np.flatnonzero((person == 16) & valid & (t_of > 3300)))          # long after
    print(f"== {model}: prototypes 14 (t<2200) ~ 16 (t>3300): {float(p14 @ p16):.3f}")
    window = np.flatnonzero(valid & (t_of >= 2250) & (t_of < 3100) & ((identity == 337) | (identity == 48) | (person == 14) | (person == 16)))
    v = np.asarray(vectors[window], np.float32)
    norm = np.maximum(np.linalg.norm(v, axis=1), 1e-12)
    s14, s16 = (v @ p14) / norm, (v @ p16) / norm
    looks14 = s14 - s16
    for name, mask in (("engine identity 337 (person 16's track)", identity[window] == 337),
                       ("engine identity 48 (person 14's track)", identity[window] == 48),
                       ("reference person 16", person[window] == 16), ("reference person 14", person[window] == 14)):
        rows = window[mask]
        d = looks14[mask]
        want14 = "48" in name or "person 14" in name.split("(")[0]
        wrong = d < -0.15 if want14 else d > 0.15
        print(f"  {name}: {len(rows)} detections in t 2250..3100; look like the OTHER person (margin 0.15): {int(wrong.sum())}"
              f"; of them in the training sample: {int(in_training[rows[wrong]].sum())}")
        for camera in range(len(scene.cameras)):
            mine = wrong & (cam_of[rows] == camera)
            if mine.any():
                ts = np.sort(t_of[rows[mine]])
                runs = np.split(ts, np.flatnonzero(np.diff(ts) > 10) + 1)
                print(f"     camera {camera}: {int(mine.sum())} detections, runs " + ", ".join(f"{r[0]}..{r[-1]} ({len(r)})" for r in runs[:12]))
        suspects.setdefault(name, {})[model] = set(rows[wrong].tolist())
print()
for name, by_model in suspects.items():
    both = by_model["g0_blank"] & by_model["general_blank"]
    either = by_model["g0_blank"] | by_model["general_blank"]
    print(f"{name}: both models {len(both)}, either {len(either)}; in training (either): {int(in_training[np.array(sorted(either), int)].sum()) if either else 0}")
np.save(OUT / "suspect_slots_337.npy", np.array(sorted(suspects["engine identity 337 (person 16's track)"]["g0_blank"]
                                                       | suspects["engine identity 337 (person 16's track)"]["general_blank"]), np.int64))
np.save(OUT / "suspect_slots_ref16.npy", np.array(sorted(suspects["reference person 16"]["g0_blank"] | suspects["reference person 16"]["general_blank"]), np.int64))

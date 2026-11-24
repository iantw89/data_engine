"""Which minutes of reference persons 14 and 16 does the engine-trained model call alike, and seen from where?"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, r"C:\Users\iantw\git\data_engine\experiments\reid_tracking")
import common  # noqa: E402

OUT = Path(r"C:\data_engine_data\_scratch\reid_check")
A, B = 14, 16
ws, scene = common.open_golden()
picked, slot_of = common.slots(scene)
person = np.load(OUT / "person.npy")
valid = common.valid_slots()
t_of = np.concatenate([camera.t[picked[picked[:, 0] == camera.index, 1]] for camera in scene.cameras])
cam_of = picked[:, 0]


def blocks_of(who, by_camera):
    slots = np.flatnonzero((person == who) & valid)
    out = {}
    for s in slots:
        key = (int(t_of[s] // 600), int(cam_of[s])) if by_camera else (int(t_of[s] // 600),)
        out.setdefault(key, []).append(s)
    return {k: np.array(v) for k, v in out.items() if len(v) >= 5}


for name in ("own_blank", "g0_blank", "general_blank"):
    vectors = common.embeddings(name)

    def mean(slots):
        take = np.sort(slots[np.linspace(0, len(slots) - 1, min(len(slots), 60)).astype(int)])
        v = np.asarray(vectors[take], np.float32)
        v = v[np.abs(v).sum(axis=1) > 0]
        if not len(v):
            return None
        v = v.sum(axis=0)
        return v / max(float(np.linalg.norm(v)), 1e-12)

    print("==", name)
    for by_camera in (False, True):
        a, b = blocks_of(A, by_camera), blocks_of(B, by_camera)
        rows = []
        for ka, sa in sorted(a.items()):
            for kb, sb in sorted(b.items()):
                va, vb = mean(sa), mean(sb)
                if va is None or vb is None:
                    continue
                rows.append((float(va @ vb), ka, kb, len(sa), len(sb)))
        rows.sort(reverse=True)
        sims = np.array([r[0] for r in rows])
        print(f"  {'per minute and camera' if by_camera else 'per minute'}: {len(rows)} pairs of blocks; "
              f"similarity median {np.median(sims):.3f}, at least 0.9: {(sims >= .9).sum()}, at least 0.95: {(sims >= .95).sum()}")
        for sim, ka, kb, na, nb in rows[:8]:
            if by_camera:
                print(f"     {sim:.3f}  person {A} minute {ka[0]} camera {ka[1]} ({na} obs)  ~  person {B} minute {kb[0]} camera {kb[1]} ({nb} obs)")
            else:
                ca = Counter(cam_of[a[ka]].tolist())
                cb = Counter(cam_of[b[kb]].tolist())
                print(f"     {sim:.3f}  person {A} minute {ka[0]} cameras {dict(ca)}  ~  person {B} minute {kb[0]} cameras {dict(cb)}")
        if by_camera:
            same = np.array([r[0] for r in rows if r[1][1] == r[2][1]])
            other = np.array([r[0] for r in rows if r[1][1] != r[2][1]])
            print(f"     same camera: median {np.median(same):.3f} (n {len(same)}, max {same.max():.3f}); "
                  f"different cameras: median {np.median(other):.3f} (n {len(other)}, max {other.max():.3f})")
# the same for a control: person 14 against itself across minutes, per camera
vectors = common.embeddings("own_blank")

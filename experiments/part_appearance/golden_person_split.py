"""Hold-out by person on golden: lists of detections a model must NOT be trained on.

    python experiments/part_appearance/golden_person_split.py

Writes <scratch>/golden_exclude_train_even.npz and ..._odd.npz (rows per camera). "train_even" excludes every
detection whose reference person has an odd number and every detection without a reference person, so a model
trained with ``finetune_reid.py golden --half 0 --exclude ...train_even.npz`` has never seen the odd-numbered people
(and is tested on them, in the other half of the recording). The reference decides only who is left out: the
training labels stay the engine's own.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

_, scene = common.open_workspace("golden")
reference = common.golden_reference(scene)
for parity, name in ((0, "even"), (1, "odd")):
    out = {}
    for camera in scene.cameras:
        store = common.CropStore(common.SCRATCH / "crops" / "golden", camera.camera)
        person = reference.person[camera.index][store.rows]
        out[camera.camera] = store.rows[(person < 0) | (person % 2 != parity)]
    np.savez(common.SCRATCH / f"golden_exclude_train_{name}.npz", **out)
    print(name, {k: len(v) for k, v in out.items()})

"""Forward against backward Autofit tracking on the golden reference (truth known, no reviewer answers involved).

    python experiments/autofit/backward.py <forward labels.npz> <backward labels.npz>

Scores each pass alone and the two together: "both" labels a detection by the pair (forward id, backward id),
i.e. a track is cut wherever either pass changes track. Engine interpreter, PYTHONPATH=src.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data_engine.evaluation import load_reference, score  # noqa: E402
from data_engine.solve.scene import load_scene  # noqa: E402
from data_engine.workspace import Workspace  # noqa: E402

GOLDEN = "golden_20250505071549_20250505080000@first600s"
STORE = Path(r"C:\Users\iantw\git\data_management\data\labels")

ws = Workspace(GOLDEN)
scene = load_scene(ws, joint_peak=0.3, rays=False)
reference = load_reference(scene, STORE, GOLDEN.split("@")[0])
forward, backward = dict(np.load(sys.argv[1])), dict(np.load(sys.argv[2]))


def per_camera(source):
    out = []
    for camera in scene.cameras:
        ids = source.get(f"raw_{camera.camera}")
        full = np.full(len(camera.kept), -1, np.int64)
        if ids is not None:
            full[:min(len(ids), len(full))] = ids[:len(full)]
        out.append(full)
    return out


f, b = per_camera(forward), per_camera(backward)
both = []
pairs: dict[tuple[int, int], int] = {}
for x, y in zip(f, b):
    combined = np.full(len(x), -1, np.int64)
    ok = np.flatnonzero((x >= 0) & (y >= 0))
    for row in ok:
        combined[row] = pairs.setdefault((int(x[row]), int(y[row])), len(pairs))
    both.append(combined)
agree = disagree = 0
# Where the two passes differ: detections whose backward track is not the main backward partner of their
# forward track.
counts: dict[int, dict[int, int]] = {}
for x, y in zip(f, b):
    ok = (x >= 0) & (y >= 0)
    for fx, by in zip(x[ok], y[ok]):
        counts.setdefault(int(fx), {}).setdefault(int(by), 0)
        counts[int(fx)][int(by)] += 1
for fx, partners in counts.items():
    top = max(partners.values())
    agree += top
    disagree += sum(partners.values()) - top
print(f"detections tracked by both passes: {agree + disagree}; outside the main backward partner of their forward track: "
      f"{disagree} ({disagree / max(agree + disagree, 1):.2%})")
print(f"{'labelling':30s} coverage  impure obs  mixed labels  labels")
for name, labels in (("forward", f), ("backward", b), ("both (cut where either cuts)", both)):
    s = score(scene, reference, labels)
    print(f"{name:30s} " + "  ".join(f"{key}={value}" for key, value in s.items() if not isinstance(value, (dict, list))))

"""The kinematic activity prelabeler (de2.activity_kin) on synthetic COCO-17 skeletons.

Principles: repetitive stationary exercise yields one bout per set with its reps counted; posture decides the class
guess; no motion, travel (walking) or too few cycles yields nothing; a long gap is never bridged; the result is a
function of its input only."""
import re

import numpy as np
import pytest

from de2 import activity_kin as ak
from de2 import config

HZ = config.SYNC_HZ
THIGH, SHIN, TORSO, UPPER, FORE = 0.45, 0.45, 0.5, 0.3, 0.27


def pose(knee=175.0, incline=5.0, arm=0.0, elbow=175.0, root=(0.0, 0.0)):
    """One COCO-17 pose (17, 3), metres, z up. knee / elbow: joint angles (180 straight); incline: torso from
    vertical, leaning towards +x; arm: shoulder flexion in the sagittal plane (0 hanging, 180 overhead)."""
    j = np.zeros((17, 3))
    x0, y0 = root
    for side, dy in ((0, 0.12), (1, -0.12)):
        ankle = np.array([x0, y0 + dy, 0.08])
        d = np.sqrt(THIGH ** 2 + SHIN ** 2 - 2 * THIGH * SHIN * np.cos(np.radians(knee)))
        hip = ankle + [0, 0, d]
        # knee in front of the hip-ankle line
        a = np.arccos(np.clip((SHIN ** 2 + d ** 2 - THIGH ** 2) / (2 * SHIN * d), -1, 1))
        kneep = ankle + SHIN * np.array([np.sin(a), 0, np.cos(a)])
        j[15 + side], j[13 + side], j[11 + side] = ankle, kneep, hip
    hipc = j[[11, 12]].mean(axis=0)
    inc = np.radians(incline)
    up = np.array([np.sin(inc), 0, np.cos(inc)])
    shc = hipc + TORSO * up
    for side, dy in ((0, 0.2), (1, -0.2)):
        sh = shc + [0, dy, 0]
        p1 = np.radians(arm)
        el = sh + UPPER * np.array([np.sin(p1), 0, -np.cos(p1)])
        p2 = np.radians(arm + 180 - elbow)
        wr = el + FORE * np.array([np.sin(p2), 0, -np.cos(p2)])
        j[5 + side], j[7 + side], j[9 + side] = sh, el, wr
    head = shc + 0.25 * up
    j[0:5] = head + np.array([[0.08, 0, 0], [0.08, 0.03, 0.02], [0.08, -0.03, 0.02], [0, 0.07, 0], [0, -0.07, 0]])
    return j


def series(params, seed=0, noise=0.015):
    """params: list of dicts (one per instant) for pose(); returns (t, joints) with triangulation-like noise."""
    rng = np.random.default_rng(seed)
    j = np.stack([pose(**p) for p in params])
    j = j + rng.normal(0, noise, j.shape)
    return np.arange(len(j), dtype=np.int64) + 1000, j.astype(np.float32)


def cyclic(n_cycles, period_s, rest_s, still, moving):
    """Rest, n cycles from `still` to `moving` and back ((1 - cos) / 2 profile), rest."""
    out = [dict(still)] * int(rest_s * HZ)
    n = int(period_s * HZ)
    for _ in range(n_cycles):
        for i in range(n):
            a = (1 - np.cos(2 * np.pi * i / n)) / 2
            out.append({k: still[k] + a * (moving[k] - still[k]) if isinstance(still[k], float) else still[k]
                        for k in still})
    return out + [dict(still)] * int(rest_s * HZ)


SQUAT = (dict(knee=172.0, incline=8.0, arm=20.0, elbow=30.0), dict(knee=75.0, incline=40.0, arm=20.0, elbow=30.0))
PRESS = (dict(knee=175.0, incline=5.0, arm=20.0, elbow=30.0), dict(knee=175.0, incline=5.0, arm=178.0, elbow=178.0))
PUSH = (dict(knee=175.0, incline=5.0, arm=20.0, elbow=30.0), dict(knee=145.0, incline=5.0, arm=178.0, elbow=178.0))
CURL = (dict(knee=175.0, incline=5.0, arm=0.0, elbow=170.0), dict(knee=175.0, incline=5.0, arm=0.0, elbow=40.0))


def run(n_cycles, kind, period=3.0, rest=4.0, seed=0):
    t, j = series(cyclic(n_cycles, period, rest, *kind), seed=seed)
    return ak.bouts(t, j)


@pytest.mark.parametrize("kind,cls", [(SQUAT, "squat"), (PRESS, "overhead_press"), (PUSH, "push_press"),
                                      (CURL, "curl")])
def test_a_set_is_one_bout_of_its_class_with_its_reps(kind, cls):
    out = run(5, kind)
    assert len(out) == 1, out
    b = out[0]
    assert b.cls == cls, b.features
    assert abs(b.n_reps - 5) <= 1
    assert not b.low_confidence
    assert all(r0 < r1 for r0, r1 in b.reps) and all(b.reps[i][1] <= b.reps[i + 1][0] for i in range(b.n_reps - 1))
    assert b.t0 >= 1000 and b.signal in ak.SIGNALS and b.cls in ak.CLASSES + (ak.OTHER,)


def test_standing_still_proposes_nothing():
    t, j = series([dict(SQUAT[0])] * 600)
    assert ak.bouts(t, j) == []


def test_walking_proposes_nothing():
    """Legs cycle at about 1 s while the root travels at 1.2 m/s: not a candidate."""
    params = []
    for i in range(600):
        ph = 2 * np.pi * i / HZ
        params.append(dict(knee=150.0 + 25 * np.sin(ph), incline=5.0, arm=15 * np.sin(ph), elbow=170.0,
                           root=(1.2 * i / HZ, 0.0)))
    t, j = series(params)
    assert ak.bouts(t, j) == []


def test_too_few_cycles_never_make_a_confident_bout():
    assert all(b.low_confidence for b in run(2, SQUAT))
    assert run(1, SQUAT) == []


def test_short_gaps_are_bridged_long_gaps_split():
    t, j = series(cyclic(5, 3.0, 4.0, *SQUAT))
    short = j.copy()
    short[100:104] = np.nan  # 0.4 s unmeasured inside the set
    out = ak.bouts(t, short)
    assert len(out) == 1 and abs(out[0].n_reps - 5) <= 1
    # a long absence: two sets either side of a 20 s gap never join, and no bout covers the gap
    t1, j1 = series(cyclic(4, 3.0, 4.0, *SQUAT), seed=1)
    t2 = t1[-1] + 200 + np.arange(len(t1))
    out = ak.bouts(np.r_[t1, t2], np.r_[j1, j1])
    assert len(out) == 2
    assert all(not (b.t0 <= t1[-1] + 100 <= b.t1) for b in out)


def test_nan_everywhere_or_empty_is_nothing():
    t, j = series([dict(SQUAT[0])] * 300)
    assert ak.bouts(t, np.full_like(j, np.nan)) == []
    assert ak.bouts(t[:0], j[:0]) == []


def test_deterministic_and_input_unchanged():
    t, j = series(cyclic(5, 3.0, 4.0, *SQUAT))
    before = j.copy()
    a, b = ak.bouts(t, j), ak.bouts(t, j)
    assert [vars(x) for x in a] == [vars(x) for x in b]
    assert np.array_equal(before, j, equal_nan=True)


def test_anchor_is_first_and_last_member_detection():
    dets = np.array([[-1, -1], [5, -1], [-1, 9], [7, 3], [-1, -1]])
    t = np.arange(10, 15)
    assert ak.anchor(dets, t, 10, 14) == (5, 3)
    assert ak.anchor(dets, t, 10, 10) == (None, None)


def test_module_is_dormant():
    """Nothing in de2 imports the prelabeler: it changes no existing flow."""
    from pathlib import Path
    src = Path(ak.__file__).resolve().parent
    imports = re.compile(r"^\s*(from\s+\S*activity_kin\s+import|import\s+\S*activity_kin"
                         r"|from\s+\S+\s+import\s+.*\bactivity_kin\b)", re.M)
    users = [p for p in src.rglob("*.py") if p.name != "activity_kin.py" and imports.search(p.read_text("utf-8"))]
    assert users == []

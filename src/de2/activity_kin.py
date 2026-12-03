"""Kinematic activity prelabeler: candidate rep bouts with a class guess from an identity's 3D joints.

DORMANT and for two uses only: a census of how much of each exercise the recordings hold, and first prelabels a person
reviews. It is not the activity model: recognition and rep counting are a joint task inside unified_perception that
reads image features (initiative decision 2026-12-03); models that read 3D joints serve prelabels and reference only.
Nothing imports this module; it has no command, stage or page. What it proposes is a machine guess, never a label.

Method (thresholds: ``config.ACTIVITY_KIN_*``):

1. Split the series where joints are unmeasured for longer than ``ACTIVITY_KIN_MAX_GAP_S``; bridge shorter gaps
   linearly, for analysis only.
2. Per instant derive a few signals: hip height and shoulder height above the feet, knee angle, hip (torso-thigh)
   angle, torso incline from vertical, elbow angle, wrist height relative to the shoulders, wrist-to-wrist distance,
   and the root's horizontal speed.
3. Slide a window; a window is a candidate when the root stays put horizontally and a signal's autocorrelation peaks
   at a period of 1-8 s with enough amplitude. Candidate windows join into bouts; the driving signal is the one most
   often periodic. Reps are the excursions of the driving signal away from its rest side (a hysteresis cycle counter),
   bounded by the rest extremes around them. A bout needs ``ACTIVITY_KIN_MIN_CYCLES`` reps; ``LOW_CYCLES`` reps are
   kept flagged low confidence.
4. The class guess is a rule on posture and on which signals cycle (``classify``): lying + wrists cycling above the
   shoulders -> bench_press; wrists fixed overhead while the shoulders cycle -> pull_up; bent over + elbows cycling ->
   row; wrists from below the hips to the shoulders -> clean / hang_clean (lowest wrist below / above the knees);
   knees and hips cycling deep -> squat (wrists ending overhead: other, e.g. thruster); hips hinging with straight arms
   low -> deadlift; wrists from shoulders to overhead -> overhead_press, with a knee dip -> push_press; elbows cycling
   with the body still -> curl; anything else periodic and stationary -> other.

Limits, honestly: 10 Hz and noisy triangulation blur fast lifts (a clean's catch lasts a few instants) and the wrists
are the noisiest joints; the rules are first guesses checked by eye on a small sample, not measured classifiers.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from . import config

CLASSES = ("squat", "deadlift", "bench_press", "overhead_press", "push_press", "clean", "hang_clean", "row",
           "pull_up", "curl")
OTHER = "other"

# COCO-17
SH, EL, WR, HIP, KN, AN = (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)

# which side of each signal a person rests on between reps (a rep is an excursion away from it)
REST_HIGH = {"hip_height": True, "shoulder_height": True, "knee_angle": True, "hip_angle": True, "elbow_angle": True,
             "wrist_height": False, "wrist_spread": False, "torso_incline": False}
SIGNALS = tuple(REST_HIGH)


@dataclass
class Bout:
    t0: int  # first sync instant of the bout (inclusive)
    t1: int  # last sync instant (inclusive)
    cls: str  # one of CLASSES or OTHER
    score: float  # mean autocorrelation peak of the driving signal over the bout's windows (0..1)
    signal: str  # the driving signal
    reps: list = field(default_factory=list)  # [(t0, t1)] per rep, sync instants
    low_confidence: bool = False  # fewer than ACTIVITY_KIN_MIN_CYCLES reps
    period_s: float = 0.0
    features: dict = field(default_factory=dict)  # posture and amplitude summary the class rule read

    @property
    def n_reps(self) -> int:
        return len(self.reps)


# ----------------------------------------------------------------------------------------------- signals
def _mid(j: np.ndarray, pair) -> np.ndarray:
    """Mean of a left/right joint pair, either side when one is missing: (n, 3)."""
    a, b = j[:, pair[0]], j[:, pair[1]]
    out = np.where(np.isfinite(a), a, b)
    both = np.isfinite(a[:, 0]) & np.isfinite(b[:, 0])
    out[both] = (a[both] + b[both]) / 2
    return out


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle at b (degrees) between b->a and b->c, per row; NaN where unmeasured."""
    u, v = a - b, c - b
    nu, nv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.einsum("ij,ij->i", u, v) / (nu * nv)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _side_mean(j: np.ndarray, fn) -> np.ndarray:
    """nanmean over the two sides of a per-side measure fn(side index 0/1) -> (n,)."""
    s = np.stack([fn(0), fn(1)], axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # both sides unmeasured -> NaN, which is meant
        return np.nanmean(s, axis=1)


def signals(joints: np.ndarray) -> dict:
    """Per-instant signals of (n, 17, 3) joints (metres, z up): {name: (n,)} plus 'root_xy' (n, 2), 'knee_z',
    'wrist_rel_hip'."""
    j = np.asarray(joints, np.float64)
    sh, hip, wr, kn = _mid(j, SH), _mid(j, HIP), _mid(j, WR), _mid(j, KN)
    feet = _mid(j, AN)[:, 2]
    floor = np.nanmedian(feet) if np.isfinite(feet).any() else 0.0  # the feet stay on the floor in most lifts
    up = sh - hip
    with np.errstate(invalid="ignore", divide="ignore"):
        incline = np.degrees(np.arccos(np.clip(up[:, 2] / np.linalg.norm(up, axis=1), -1, 1)))
    out = {
        "hip_height": hip[:, 2] - floor,
        "shoulder_height": sh[:, 2] - floor,
        "knee_angle": _side_mean(j, lambda s: _angle(j[:, HIP[s]], j[:, KN[s]], j[:, AN[s]])),
        "hip_angle": _side_mean(j, lambda s: _angle(j[:, SH[s]], j[:, HIP[s]], j[:, KN[s]])),
        "elbow_angle": _side_mean(j, lambda s: _angle(j[:, SH[s]], j[:, EL[s]], j[:, WR[s]])),
        "wrist_height": wr[:, 2] - sh[:, 2],  # relative to the shoulders
        "wrist_spread": np.linalg.norm(j[:, WR[0]] - j[:, WR[1]], axis=1),
        "torso_incline": incline,
        "root_xy": hip[:, :2],
        "knee_z": kn[:, 2] - floor,
        "wrist_rel_hip": wr[:, 2] - hip[:, 2],
        "wrist_abs": wr[:, 2] - floor,
    }
    return out


def _bridge(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly fill interior NaN runs of at most max_gap samples (analysis only)."""
    x = x.copy()
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return x
    idx = np.flatnonzero(ok)
    filled = np.interp(np.arange(len(x)), idx, x[idx])
    bad = ~ok
    i = 0
    while i < len(x):
        if bad[i]:
            k = i
            while k < len(x) and bad[k]:
                k += 1
            if i > 0 and k < len(x) and k - i <= max_gap:
                x[i:k] = filled[i:k]
            i = k
        else:
            i += 1
    return x


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x
    k = np.ones(n) / n
    xp = np.pad(x, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(xp, k, mode="valid")


def segments(t: np.ndarray, joints: np.ndarray) -> list:
    """[(dense instants (m,), joints on that grid (m, 17, 3))]: runs of the series split where the hips or shoulders
    are unmeasured (or the identity absent) for more than ACTIVITY_KIN_MAX_GAP_S."""
    t = np.asarray(t, np.int64)
    if not len(t):
        return []
    ok = np.isfinite(_mid(joints, HIP)[:, 2]) & np.isfinite(_mid(joints, SH)[:, 2])
    tk, jk = t[ok], np.asarray(joints, np.float64)[ok]
    if not len(tk):
        return []
    max_gap = int(round(config.ACTIVITY_KIN_MAX_GAP_S * config.SYNC_HZ))
    cuts = np.flatnonzero(np.diff(tk) > max_gap + 1) + 1
    out = []
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(tk)]):
        grid = np.arange(tk[a], tk[b - 1] + 1)
        dense = np.full((len(grid), 17, 3), np.nan)
        dense[tk[a:b] - tk[a]] = jk[a:b]
        out.append((grid, dense))
    return out


# ----------------------------------------------------------------------------------------------- periodicity
def _acf_peak(x: np.ndarray, lo: int, hi: int):
    """(best lag, its normalised autocorrelation) for lags lo..hi that are local maxima, or (0, 0.0)."""
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2 * lo:
        return 0, 0.0
    tt = np.arange(n)
    x = x - np.polyval(np.polyfit(tt, x, 1), tt)  # linear detrend: a drift is not a cycle
    var = float(np.dot(x, x)) / n
    if var <= 1e-12:
        return 0, 0.0
    hi = min(hi, int(n * 2 / 3))
    if hi <= lo:
        return 0, 0.0
    acf = np.array([np.dot(x[:-k], x[k:]) / (n - k) / var for k in range(1, hi + 2)])  # acf[k-1] = lag k
    best, val = 0, 0.0
    for k in range(lo, hi + 1):
        a = acf[k - 1]
        if a > val and a >= acf[k - 2] and a >= acf[k]:
            if acf[:k - 1].min() < a - 0.3:  # it dipped first: a cycle, not slow wander
                best, val = k, float(a)
    return best, val


def _amplitude(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.percentile(x, 90) - np.percentile(x, 10)) if len(x) >= 5 else 0.0


def _stationary(xy: np.ndarray) -> bool:
    ok = np.isfinite(xy[:, 0])
    if ok.sum() < 5:
        return False
    p = xy[ok]
    med = np.median(p, axis=0)
    if np.linalg.norm(p - med, axis=1).max() > config.ACTIVITY_KIN_MAX_TRAVEL_M:
        return False
    lag = int(config.SYNC_HZ)
    if len(p) <= lag:
        return True
    speed = np.linalg.norm(p[lag:] - p[:-lag], axis=1) * config.SYNC_HZ / lag
    return float(np.median(speed)) <= config.ACTIVITY_KIN_MAX_SPEED_MPS


def _windows(sig: dict) -> list:
    """[(start, stop, best signal, acf, lag)] of periodic, stationary windows on one dense segment."""
    hz = config.SYNC_HZ
    w, step = int(config.ACTIVITY_KIN_WINDOW_S * hz), max(1, int(config.ACTIVITY_KIN_STEP_S * hz))
    lo, hi = int(config.ACTIVITY_KIN_PERIOD_MIN_S * hz), int(config.ACTIVITY_KIN_PERIOD_MAX_S * hz)
    n = len(sig["hip_height"])
    starts = list(range(0, max(1, n - w + 1), step)) if n >= w else ([0] if n >= 3 * lo else [])
    out = []
    for s in starts:
        e = min(n, s + w)
        if not _stationary(sig["root_xy"][s:e]):
            continue
        best = None
        for name in SIGNALS:
            x = sig[name][s:e]
            if np.isfinite(x).mean() < 0.8 or _amplitude(x) < config.ACTIVITY_KIN_MIN_AMPLITUDE[name]:
                continue
            lag, a = _acf_peak(x, lo, hi)
            if lag and a >= config.ACTIVITY_KIN_ACF_MIN and (best is None or a > best[3]):
                best = (s, e, name, a, lag)
        if best:
            out.append(best)
    return out


def _cycles(x: np.ndarray, rest_high: bool, period: int) -> list:
    """Reps as (start, end) sample indices: excursions of x away from its rest side, found with hysteresis around the
    mid-range (thresholds at a quarter of the robust amplitude), bounded by the rest extremes around each excursion."""
    ok = np.isfinite(x)
    if ok.sum() < 5:
        return []
    y = x if rest_high else -x  # rest side is high
    yy = y[ok]
    med, amp = (np.percentile(yy, 90) + np.percentile(yy, 10)) / 2, _amplitude(y)  # mid-range: rest may dominate
    hi_t, lo_t = med + 0.25 * amp, med - 0.25 * amp
    events = []  # [(kind 'rest'|'away', index of the extreme)]
    state, ext = None, None
    for i in range(len(y)):
        v = y[i]
        if not np.isfinite(v):
            continue
        if state == "rest":
            if v > y[ext]:
                ext = i
            if v < lo_t:
                events.append(("rest", ext))
                state, ext = "away", i
        elif state == "away":
            if v < y[ext]:
                ext = i
            if v > hi_t:
                events.append(("away", ext))
                state, ext = "rest", i
        else:
            if v > hi_t:
                state, ext = "rest", i
            elif v < lo_t:
                state, ext = "away", i
    if state is not None:
        events.append((state, ext))
    reps = []
    min_sep = max(1, int(0.4 * period))
    for k, (kind, i) in enumerate(events):
        if kind != "away":
            continue
        prev = events[k - 1][1] if k > 0 else None
        nxt = events[k + 1][1] if k + 1 < len(events) else None
        if prev is None or nxt is None:  # a rep needs its rest on both sides (no half reps at the edges)
            continue
        if nxt - prev < min_sep:
            continue
        reps.append((prev, nxt))
    return reps


# ----------------------------------------------------------------------------------------------- class rule
def features(sig: dict, s: int, e: int) -> dict:
    """Posture and amplitude summary of samples s..e (what classify reads)."""
    def q(name, p):
        x = sig[name][s:e]
        x = x[np.isfinite(x)]
        return float(np.percentile(x, p)) if len(x) else float("nan")
    f = {f"amp_{n}": _amplitude(sig[n][s:e]) for n in SIGNALS}
    f.update(incline=q("torso_incline", 50), hip_h=q("hip_height", 50), wrist_rel_sh_max=q("wrist_height", 95),
             wrist_rel_sh_min=q("wrist_height", 5), wrist_rel_sh_med=q("wrist_height", 50),
             wrist_rel_hip_min=q("wrist_rel_hip", 5), wrist_rel_hip_max=q("wrist_rel_hip", 95),
             wrist_abs_min=q("wrist_abs", 5), knee_z=q("knee_z", 50), elbow_med=q("elbow_angle", 50),
             amp_wrist_abs=_amplitude(sig["wrist_abs"][s:e]))
    return f


def classify(f: dict) -> str:
    """The class guess of a periodic stationary bout from its features (rules in the module docstring)."""
    over = config.ACTIVITY_KIN_OVERHEAD_M
    amp = config.ACTIVITY_KIN_MIN_AMPLITUDE
    knee_cycles = f["amp_knee_angle"] >= amp["knee_angle"]
    hips_cycle = f["amp_hip_height"] >= amp["hip_height"]
    wrists_cycle = f["amp_wrist_abs"] >= amp["wrist_height"]
    if f["incline"] >= config.ACTIVITY_KIN_SUPINE_DEG and f["hip_h"] <= config.ACTIVITY_KIN_SUPINE_HIP_M:
        # lying: wrists pressing up and down (wrist height is measured along z, so 'above the shoulders' = up)
        if wrists_cycle and f["wrist_rel_sh_max"] >= over:
            return "bench_press"
        return OTHER
    if f["wrist_rel_sh_min"] >= over and f["amp_wrist_abs"] < amp["wrist_height"] \
            and f["amp_shoulder_height"] >= amp["shoulder_height"]:
        return "pull_up"
    if config.ACTIVITY_KIN_INCLINED_DEG <= f["incline"] < config.ACTIVITY_KIN_SUPINE_DEG \
            and f["amp_torso_incline"] < amp["torso_incline"] and not hips_cycle \
            and f["amp_elbow_angle"] >= amp["elbow_angle"]:
        return "row"
    if f["incline"] >= config.ACTIVITY_KIN_SUPINE_DEG:
        return OTHER  # bent far over or on the floor (burpees, push-ups, ...)
    # wrists travel from below the hips to the shoulders each cycle: the clean family
    if f["wrist_rel_hip_min"] <= 0.0 and f["wrist_rel_sh_max"] >= -0.2 and f["amp_wrist_abs"] >= 0.5 \
            and (knee_cycles or f["amp_hip_angle"] >= amp["hip_angle"]):  # the hips drive it (a curl's do not)
        if f["wrist_rel_sh_max"] >= over + 0.15:
            return OTHER  # the bar ends overhead: snatch, swing, wall ball
        return "clean" if f["wrist_abs_min"] <= f["knee_z"] + 0.05 else "hang_clean"
    if knee_cycles and hips_cycle and f["amp_hip_height"] >= 0.2:
        if f["wrist_rel_sh_max"] >= over:
            return OTHER  # wrists end overhead: thruster, wall ball
        if f["wrist_rel_sh_med"] >= -0.3:
            return "squat"
        if f["amp_hip_angle"] >= amp["hip_angle"] and f["wrist_rel_hip_max"] <= 0.1:
            return "deadlift"
        return OTHER
    if f["amp_hip_angle"] >= amp["hip_angle"] and f["wrist_rel_hip_max"] <= 0.1 and f["elbow_med"] >= 140:
        return "deadlift"
    if f["wrist_rel_sh_max"] >= over and f["wrist_rel_sh_min"] <= over and f["amp_wrist_height"] >= amp["wrist_height"]:
        return "push_press" if (f["amp_knee_angle"] >= 15 or f["amp_hip_height"] >= 0.06) else "overhead_press"
    if f["amp_elbow_angle"] >= amp["elbow_angle"] and f["amp_hip_height"] < 0.08 \
            and f["incline"] < config.ACTIVITY_KIN_INCLINED_DEG and f["wrist_rel_sh_max"] < over:
        return "curl"
    return OTHER


# ----------------------------------------------------------------------------------------------- core
def bouts(t: np.ndarray, joints: np.ndarray) -> list:
    """Candidate rep bouts of one identity: t (n,) sync instants, joints (n, 17, 3) metres (NaN unmeasured).
    Deterministic; pure (reads nothing else)."""
    hz = config.SYNC_HZ
    max_gap = int(round(config.ACTIVITY_KIN_MAX_GAP_S * hz))
    smooth = max(1, int(round(config.ACTIVITY_KIN_SMOOTH_S * hz)))
    merge = int(config.ACTIVITY_KIN_MERGE_GAP_S * hz)
    out = []
    for grid, dense in segments(t, joints):
        raw = signals(dense)
        sig = {}
        for k, v in raw.items():
            if v.ndim == 1:
                sig[k] = _smooth(_bridge(v, max_gap), smooth)
            else:
                sig[k] = np.stack([_bridge(v[:, c], max_gap) for c in range(v.shape[1])], axis=1)
        wins = _windows(sig)
        groups: list = []
        for w in wins:
            if groups and w[0] <= groups[-1][-1][1] + merge:
                groups[-1].append(w)
            else:
                groups.append([w])
        for g in groups:
            s, e = g[0][0], max(w[1] for w in g)
            names = [w[2] for w in g]
            driver = max(SIGNALS, key=lambda n: (names.count(n), sum(w[3] for w in g if w[2] == n)))
            mine = [w for w in g if w[2] == driver]
            period = int(np.median([w[4] for w in mine]))
            reps = _cycles(sig[driver][s:e], REST_HIGH[driver], period)
            if len(reps) < config.ACTIVITY_KIN_LOW_CYCLES:
                continue
            rs, re_ = s + reps[0][0], s + reps[-1][1]
            f = features(sig, rs, re_ + 1)
            out.append(Bout(t0=int(grid[rs]), t1=int(grid[re_]), cls=classify(f),
                            score=round(float(np.mean([w[3] for w in mine])), 3), signal=driver,
                            reps=[(int(grid[s + a]), int(grid[s + b])) for a, b in reps],
                            low_confidence=len(reps) < config.ACTIVITY_KIN_MIN_CYCLES,
                            period_s=period / hz, features={k: round(v, 3) for k, v in f.items()}))
    return out


def anchor(dets: np.ndarray, t: np.ndarray, t0: int, t1: int):
    """(first, last) member detection id of instants t0..t1 (Positions.dets): the durable anchor of a bout."""
    sel = (t >= t0) & (t <= t1)
    if not (dets[sel] >= 0).any():
        return None, None
    first_row = next(r for r in dets[sel] if (r >= 0).any())
    last_row = next(r for r in dets[sel][::-1] if (r >= 0).any())
    return int(first_row[first_row >= 0].min()), int(last_row[last_row >= 0].min())


def candidates(state, identity: int) -> list:
    """Candidate bouts of an identity as the State has it now, each with its anchor detections:
    [(Bout, first det id, last det id)]. Reads Geometry positions; writes nothing of its own."""
    from .geometry3d import Geometry
    p = Geometry.of(state).positions(int(identity))
    return [(b, *anchor(p.dets, p.t, b.t0, b.t1)) for b in bouts(p.t, p.joints)]

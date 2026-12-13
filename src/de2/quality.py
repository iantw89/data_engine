"""The 3D row of the Person page: per instant, how well the person's cameras agree (docs/REDESIGN.md 12.5.3).

A measurement over time, never a verdict: it does not say whether a person is right (a swap all cameras make together
is green). Computed from the same inputs and gates as the positions the export publishes
(``Geometry._views_of`` / ``_solve``), so the page and the export cannot drift.

Per instant and camera with a member detection (``Geometry.quality_rows``, memoised by member row like the positions):
the joints the triangulator used, the joints usable, and the leave-one-out distance. ``classify`` turns them into:

- a cell that MISMATCHES (where >= 2 other cameras were used): leave-one-out > QUALITY_LOO_INSTANT, or used share
  < QUALITY_EXCLUDED_SHARE of >= QUALITY_MIN_JOINTS usable joints;
- NEEDS ACTION ("a camera doesn't match"): the cell's tracklet in this person is a suspect (median leave-one-out >
  QUALITY_LOO_TRACKLET over >= QUALITY_MIN_INSTANTS measured instants, or excluded at >= QUALITY_EXCLUDED_TRACKLET_SHARE
  of >= QUALITY_MIN_INSTANTS judged cells); every other mismatch is "not used here (the others agree)": shown faintly,
  never listed, never selects;
- the 3D row's kind per instant: one camera only / a camera doesn't match / the cameras don't meet (2+ cameras, no 3D)
  / only 2 cameras (2 used, and a camera has the person's place in view but does not see them: sight MISSED) / the
  cameras agree.

Exactness (the system table, src/de2/README.md "Derived state and caches"): the per-row values are keyed by the row of
member detections' content keys (memo, on disk, beside the positions memo; another calibration empties the folder;
another QUALITY_MEMO_FORMAT removes the shards); a person's classified result is kept by CONTENT (members, bad_pose
bits, tracklet of each member, cameras, thresholds, VERSION) in the registry's ``quality.person``. Nothing is keyed by
an identity id. Cold rows are computed in the background (``prepare``: one thread per person, no State lock held while
computing, yielding to answers, on the activity board); the page shows "calculating" until then. Rows are memoised a
block at a time (``config.QUALITY_MEMO_BLOCK``) and one computation runs per person: asking for a newer version of the
person (after an answer and its re-checks) stops the older one at its next block, and so does a change that leaves
the person other than what it computes (also when nobody asks again: gone, or now under another number); the newer one
reuses the rows it memoised.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from . import config

VERSION = 1  # of the classification below (with QUALITY_MEMO_FORMAT for the rows)

# the 3D row's kinds (codes in the reply)
AGREE, TWO, MISMATCH, NOMEET, ONE = 1, 2, 3, 4, 5
# camera row states added to sight's codes (sight.SEEN 1, OUT 2, MISSED 3, UNKNOWN 0)
CAM_MISMATCH, CAM_QUIET = 4, 5

_lock = threading.Lock()


def _thresholds() -> tuple:
    return (config.QUALITY_LOO_INSTANT, config.QUALITY_LOO_TRACKLET, config.QUALITY_EXCLUDED_SHARE,
            config.QUALITY_EXCLUDED_TRACKLET_SHARE, config.QUALITY_MIN_JOINTS, config.QUALITY_MIN_INSTANTS,
            config.QUALITY_BRIDGE)


@dataclass
class Result:
    """A person's classified 3D row, for exactly the members it was computed from."""
    key: bytes
    t: np.ndarray  # (n,) instants
    dets: np.ndarray  # (n, C) member detection per camera (-1 none)
    tl: np.ndarray  # (n, C) tracklet of each member (-1 none)
    action: np.ndarray  # (n, C) bool: a camera doesn't match (its tracklet is a suspect)
    quiet: np.ndarray  # (n, C) bool: not used here, the others agree
    present: np.ndarray  # (n,) cameras with a member
    suspects: list  # [(camera, tracklet)] in camera, tracklet order


def classify(tl: np.ndarray, present: np.ndarray, used: np.ndarray, conf: np.ndarray, loo: np.ndarray):
    """(action (n, C), quiet (n, C), suspects) from the per-cell values (module docstring). `present` (n, C): members
    that give rays (not bad_pose)."""
    used_any = used > 0
    others = used_any.sum(axis=1, keepdims=True) - used_any
    judged = present & (others >= 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        excluded = judged & (conf >= config.QUALITY_MIN_JOINTS) & (used < config.QUALITY_EXCLUDED_SHARE * conf)
        far = judged & np.isfinite(loo) & (loo > config.QUALITY_LOO_INSTANT)
    mis = far | excluded
    suspects = set()
    cells = np.argwhere(present & (tl >= 0))
    if len(cells):
        cam, row = cells[:, 1], cells[:, 0]
        key = np.stack([cam, tl[row, cam]], axis=1)
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        vals = loo[row, cam]
        meas = np.isfinite(vals)
        exc_judged = judged[row, cam] & (conf[row, cam] >= config.QUALITY_MIN_JOINTS)
        exc = excluded[row, cam]
        for k in range(len(uniq)):
            m = inv == k
            v = vals[m & meas]
            if len(v) >= config.QUALITY_MIN_INSTANTS and float(np.median(v)) > config.QUALITY_LOO_TRACKLET:
                suspects.add((int(uniq[k, 0]), int(uniq[k, 1])))
                continue
            j = m & exc_judged
            if j.sum() >= config.QUALITY_MIN_INSTANTS and exc[j].mean() >= config.QUALITY_EXCLUDED_TRACKLET_SHARE:
                suspects.add((int(uniq[k, 0]), int(uniq[k, 1])))
    action = np.zeros(mis.shape, bool)
    for c, t in suspects:
        action[:, c] |= mis[:, c] & (tl[:, c] == t)
    return action, mis & ~action, sorted(suspects)


def _cache(st):
    return st.derived.content_cache("quality.person", config.QUALITY_CACHE_PEOPLE)


def _warming(st) -> dict:
    return st.derived.object("quality.warming", dict)  # key -> [done, total] of the threads running (bookkeeping)


def _latest(st) -> dict:
    return st.derived.object("quality.latest", dict)  # identity -> the content key last asked for (bookkeeping)


class Superseded(Exception):
    """The person changed since this computation started: a newer one is computing the person as it is."""


def compute(st, g, rows, progress=None) -> Result:
    """The classified row of `rows` (``Geometry.person_rows``), computing missing memo rows (no State lock held)."""
    ck, t, table, key, tl = rows
    full = (ck, _thresholds(), VERSION)
    cache = _cache(st)
    r = cache.get(full)
    if r is not None:
        return r
    used, conf, loo = g.quality_rows(table, key, progress)
    present = key >= 0
    action, quiet, suspects = classify(tl, present, used, conf, loo)
    r = Result(full, t, table, tl, action, quiet, (table >= 0).sum(axis=1), suspects)
    cache.put(full, r)
    return r


def ready(st, g, identity: int):
    """(result or None, rows): the person's classified row when it is already known for the person as it is now
    (no computation beyond the memo's lookup); KeyError: no such person."""
    rows = g.person_rows(identity)
    r = _cache(st).get((rows[0], _thresholds(), VERSION))
    if r is None and len(rows[1]) and g.quality_known(rows[3]) == len(rows[1]):
        r = compute(st, g, rows)  # every row memoised: classifying is quick
    return r, rows


def prepare(st, identity: int, rows=None) -> dict:
    """Start computing a person's 3D row in the background unless it is known or already being computed. Returns
    {done, total} of the work for that content (total 0: nothing to do or no geometry)."""
    from .geometry3d import Geometry
    g = Geometry.maybe(st)
    if g is None:
        return {"done": 0, "total": 0}
    if rows is None:
        try:
            rows = g.person_rows(identity)
        except KeyError:
            return {"done": 0, "total": 0}
    full = (rows[0], _thresholds(), VERSION)
    if _cache(st).get(full) is not None:
        return {"done": len(rows[1]), "total": len(rows[1])}
    running, latest = _warming(st), _latest(st)
    with _lock:
        latest[int(identity)] = full  # an older version of this person still computing stops at its next block
        if full in running:
            done, total = running[full]
            return {"done": done, "total": total}
        known = g.quality_known(rows[3])
        running[full] = [known, len(rows[1])]

    def run():
        from . import activity, edits
        seen = [st.epoch()]

        def changed() -> bool:
            """The person is no longer what this computes (changed, gone, or now under another number)."""
            now = st.epoch()
            if now == seen[0]:
                return False
            ids, seen[0] = st.changed_since(seen[0]), now
            if ids is not None and int(identity) not in ids:
                return False
            try:
                return g.person_rows(identity)[0] != rows[0]
            except KeyError:
                return True
        try:
            with activity.task(st, "activity.quality", {"identity": int(identity)}, total=len(rows[1])) as task:
                def progress(done):
                    with _lock:
                        newer = latest.get(int(identity)) != full
                    if newer or changed():
                        raise Superseded()  # its finished blocks are memoised: the newer version reuses them
                    with _lock:
                        running[full][0] = known + int(done)
                    task.step(known + int(done))
                    edits.pause_for_answers(st)  # between blocks, never holding the State's lock
                compute(st, g, rows, progress)
        except Superseded:
            pass
        except Exception:  # the person or the recording changed meanwhile: the next read starts it again
            import logging
            logging.getLogger(__name__).exception("3D row of person %s not computed", identity)
        finally:
            with _lock:
                running.pop(full, None)
    threading.Thread(target=run, name="de2-quality", daemon=True).start()
    return {"done": known, "total": len(rows[1])}


def _bridged_runs(t: np.ndarray, mask: np.ndarray) -> list:
    """[[t0, t1], ...] of the instants where mask holds, gaps of at most QUALITY_BRIDGE instants bridged."""
    tt = t[mask]
    if not len(tt):
        return []
    brk = np.flatnonzero(np.diff(tt) > config.QUALITY_BRIDGE + 1) + 1
    starts = np.concatenate([[0], brk])
    ends = np.concatenate([brk - 1, [len(tt) - 1]])
    return [[int(tt[a]), int(tt[b])] for a, b in zip(starts, ends)]


def row(r: Result, p, code: np.ndarray, cameras: list) -> dict:
    """The 3D row for positions `p` (the same members as `r`) and sight's camera codes (sight.codes): {kinds: runs
    [t0, t1, kind], cameras: [{camera, runs: [[t0, t1, CAM_MISMATCH | CAM_QUIET, tracklet]]}] (only where the camera saw
    the person), stretches: the action stretches [{kind: mismatch, camera, c, tracklet, t0, t1}] and the too-few-views
    ones [{kind: two | one, t0, t1}] in time order}."""
    from .sight import MISSED, runs
    n = len(r.t)
    measured = np.isfinite(p.root[:, 0])
    kind = np.full(n, AGREE, np.int8)
    kind[(p.n_views == 2) & (code == MISSED).any(axis=1)] = TWO
    kind[measured & r.action.any(axis=1)] = MISMATCH
    kind[~measured & (r.present >= 2)] = NOMEET
    kind[r.present <= 1] = ONE
    t = r.t.astype(np.int64)
    cams = []
    for c, name in enumerate(cameras):
        state = np.where(r.action[:, c], CAM_MISMATCH, np.where(r.quiet[:, c], CAM_QUIET, 0)).astype(np.int64)
        comp = state * (1 << 40) + np.where(state > 0, r.tl[:, c] + 1, 0)
        out = [[a, b, int(k >> 40), int(k & ((1 << 40) - 1)) - 1] for a, b, k in runs(t, comp) if k >> 40]
        cams.append({"camera": name, "runs": out})
    stretches = []
    for c, tl in r.suspects:
        for a, b in _bridged_runs(t, r.action[:, c] & (r.tl[:, c] == tl)):
            stretches.append({"kind": "mismatch", "camera": cameras[c], "c": c, "tracklet": tl, "t0": a, "t1": b})
    for k, name in ((TWO, "two"), (ONE, "one")):
        for a, b, _ in (x for x in runs(t, (kind == k).astype(np.int8)) if x[2] == 1):
            stretches.append({"kind": name, "t0": a, "t1": b})
    stretches.sort(key=lambda s: (s["t0"], s["kind"]))
    return {"kinds": runs(t, kind), "cameras": cams, "stretches": stretches}


def person(st, identity: int, have: str | None = None) -> dict:
    """A person's 3D row (``GET edit/quality?identity=&have=``). While it is being computed: {identity, state:
    computing, done, total} (the page asks again); then {identity, state: ready, key, kinds, cameras, stretches}, the
    ``key`` naming exactly what it was computed from (``have`` equal to it: {identity, key, same: true}). {state:
    unavailable, reason} without geometry. KeyError: no such person."""
    import hashlib

    from . import sight
    from .geometry3d import Geometry
    st.identity_summary(identity)  # KeyError when gone
    g = Geometry.maybe(st)
    if g is None:
        return {"identity": int(identity), "state": "unavailable", "reason": "sight.no_geometry"}
    r, rows = ready(st, g, identity)
    p = g.positions(identity)
    if r is None or not (np.array_equal(r.t, p.t) and np.array_equal(r.dets, p.dets)):
        # not known yet, or the person changed between the two reads (the next read has both)
        return {"identity": int(identity), "state": "computing", **prepare(st, identity, rows)}
    m = sight.Sight.of(st).model(g)
    h = hashlib.blake2b(repr((r.key, m.key)).encode(), digest_size=12)
    h.update(np.ascontiguousarray(p.root).tobytes())
    key = h.hexdigest()
    if have == key:
        return {"identity": int(identity), "key": key, "same": True}
    code = sight.codes(m, p.dets >= 0, p.root.astype(np.float64))
    return {"identity": int(identity), "state": "ready", "key": key, **row(r, p, code, list(st.cameras))}

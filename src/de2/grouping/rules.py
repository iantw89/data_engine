"""The machine rules ("proposers") of the first grouping. Each is a pure function of measured inputs (and, for the 3D
rules, of the groups as they stand) and returns ``Candidates``: links between two anchor detections with the rule, a
score in (0, 1] and the measurements behind it. Nothing here writes; ``grouping.commit`` decides and commits.

One sentence per rule (what a person is told):

* ``autofit`` - "both Autofit passes tracked them as one person for {common} instants ({seconds} s)".
* ``geometry`` - "their poses triangulate within tolerance at {n2} of {n} common instants".
* ``colocated`` - "measured {median_m} m apart (median) at {instants} common instants".
* ``handoff`` - "one ends where the other begins: {distance_m} m apart, {gap_s} s later".
* ``attach`` - "the person's 3D pose, projected into this camera, matches the detections at {n_match} of {n_compared}
  instants".
* ``continuation`` - "the only one to continue within reach: {distance_m} m from where the other was last seen,
  {gap_s} s later" (or "... at the same spot, nobody else there in between").
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .. import config
from ..geometry3d import BODY, INCH, one_pose
from .partition import combined_ids

SENTENCES = {
    "autofit": "both Autofit passes tracked them as one person for {common} instants ({seconds} s)",
    "geometry": "their poses triangulate within tolerance at {n2} of {n} common instants",
    "colocated": "measured {median_m} m apart (median) at {instants} common instants",
    "handoff": "one ends where the other begins: {distance_m} m apart, {gap_s} s later",
    "attach": "the person's 3D pose projected into this camera matches the detections at {n_match} of {n_compared} "
              "instants",
    "continuation": "the only one to continue within reach: {distance_m} m from where the other was last seen, "
                    "{gap_s} s later ({how})",
}

# What each rule's link rests on: True = agreement at the SAME instants (both trackers together, triangulation,
# measured at one place, a projected pose matching) - the two tracklets are one person while both are seen; False = a
# join across time (one ends where / when another begins). Read by de2.reid_train (only simultaneous links may make a
# training part; owner: "a machine join is never feedback - only measured geometry and human answers are") through
# ``simultaneous(rule)``, which also knows the recovery's rules and the import rules of the two recordings imported
# from the retired engine (REDESIGN 19.3). Every rule declares it.
SIMULTANEOUS = {"autofit": True, "geometry": True, "colocated": True, "attach": True,
                "handoff": False, "continuation": False}
# The retired engine's grouping as imported: inside an old component (same instants), between components (a join).
IMPORTED = {"import:assoc": True, "import:link": False}


def simultaneous(rule: str) -> bool | None:
    """Does a link of ``rule`` (a machine rule's name, without 'machine:') rest on simultaneous measurement? None for a
    rule nobody declared."""
    from ..recover import RULE_SIMULTANEOUS as recovered

    for table in (SIMULTANEOUS, IMPORTED, recovered):
        if rule in table:
            return bool(table[rule])
    return None


@dataclass
class Candidates:
    rule: str
    a: np.ndarray  # anchor detections
    b: np.ndarray
    ta: np.ndarray  # their tracklets
    tb: np.ndarray
    score: np.ndarray  # (0, 1]
    measures: dict = field(default_factory=dict)  # name -> array, per candidate

    def __len__(self) -> int:
        return int(len(self.a))

    def take(self, k) -> "Candidates":
        return Candidates(self.rule, self.a[k], self.b[k], self.ta[k], self.tb[k], self.score[k],
                          {n: v[k] for n, v in self.measures.items()})

    def explain(self, i: int) -> str:
        values = {n: (round(float(v[i]), 2) if np.issubdtype(np.asarray(v).dtype, np.floating) else v[i])
                  for n, v in self.measures.items()}
        try:
            return SENTENCES[self.rule].format(**values)
        except (KeyError, IndexError):
            return f"{self.rule}: {values}"


def _empty(rule: str, **measures) -> Candidates:
    z = np.zeros(0, np.int64)
    return Candidates(rule, z, z, z, z, np.zeros(0), {k: np.zeros(0, v) for k, v in measures.items()})


# --------------------------------------------------------------------------- autofit
def autofit(det: dict, tracklet_of: np.ndarray, forward: np.ndarray, backward: np.ndarray) -> Candidates:
    """Tracklets of different cameras that BOTH Autofit passes hold in one track at >= GROUP_AUTOFIT_MIN_COMMON common
    instants (the combined id; after the partition a tracklet carries at most one). Anchors: the two detections at the
    middle common instant."""
    code = combined_ids(forward, backward)
    t = np.asarray(det["t"], np.int64)
    cam = np.asarray(det["cam"], np.int64)
    d = np.flatnonzero((code >= 0) & (tracklet_of >= 0) & (t >= 0))
    if not len(d):
        return _empty("autofit", common=np.int64, seconds=np.float64)
    key = code[d] * (int(t.max()) + 1) + t[d]
    order = np.lexsort((cam[d], key))
    d, key = d[order], key[order]
    first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    cnt = np.diff(np.r_[first, len(key)])
    xs, ys = [], []
    for k in range(1, int(cnt.max(initial=1))):
        g = first[cnt > k]
        for j in range(k):
            xs.append(d[g + j])
            ys.append(d[g + k])
    if not xs:
        return _empty("autofit", common=np.int64, seconds=np.float64)
    x, y = np.concatenate(xs), np.concatenate(ys)
    ok = cam[x] != cam[y]
    x, y = x[ok], y[ok]
    tx, ty = tracklet_of[x].astype(np.int64), tracklet_of[y].astype(np.int64)
    swap = tx > ty
    x, y = np.where(swap, y, x), np.where(swap, x, y)
    tx, ty = np.minimum(tx, ty), np.maximum(tx, ty)
    pk = tx * (1 << 31) + ty
    order = np.lexsort((t[x], pk))
    pk, x, y = pk[order], x[order], y[order]
    first = np.flatnonzero(np.r_[True, pk[1:] != pk[:-1]])
    cnt = np.diff(np.r_[first, len(pk)])
    keep = cnt >= config.GROUP_AUTOFIT_MIN_COMMON
    first, cnt = first[keep], cnt[keep]
    mid = first + cnt // 2
    a, b = x[mid], y[mid]
    score = np.minimum(cnt, config.GROUP_AUTOFIT_CAP) / config.GROUP_AUTOFIT_CAP
    return Candidates("autofit", a, b, tracklet_of[a].astype(np.int64), tracklet_of[b].astype(np.int64),
                      score.astype(np.float64), {"common": cnt.astype(np.int64),
                                                 "seconds": cnt / float(config.SYNC_HZ)})


# --------------------------------------------------------------------------- geometry
def geometry(cells) -> Candidates:
    """Tracklet pairs whose two-view evidence is supported: >= GROUP_MIN_SAMPLES samples, >= GROUP_SUPPORT of them
    within 2 accept units. Score here: the pair's own share; the commit scores by the groups' pooled share."""
    n = np.maximum(cells.n, 1)
    f2 = cells.n2 / n
    keep = (cells.n >= config.GROUP_MIN_SAMPLES) & (f2 >= config.GROUP_SUPPORT)
    k = np.flatnonzero(keep)
    return Candidates("geometry", cells.anchor_a[k].astype(np.int64), cells.anchor_b[k].astype(np.int64),
                      cells.a[k].astype(np.int64), cells.b[k].astype(np.int64), f2[k].astype(np.float64),
                      {"n": cells.n[k].astype(np.int64), "n2": cells.n2[k].astype(np.int64),
                       "n1": cells.n1[k].astype(np.int64), "cell": k.astype(np.int64)})


# --------------------------------------------------------------------------- 3D rules: inputs are identity tables
@dataclass
class Tracks3D:
    """Per identity with >= 2 tracklets: measured rows (instant, root m) and summary; built by commit from the
    State's Geometry (positions)."""
    ids: np.ndarray  # (K,) identity ids
    t0: np.ndarray  # span (any member detection)
    t1: np.ndarray
    rows_id: np.ndarray  # (R,) index into ids
    rows_t: np.ndarray  # (R,) instant
    rows_root: np.ndarray  # (R, 3) metres
    rows_det: np.ndarray  # (R,) a member detection at that instant (anchor)
    rows_joints: np.ndarray | None = None  # (R, 17, 3) metres (attach)
    rows_dets: np.ndarray | None = None  # (R, C) member detection per camera


def _pairs_at_same_instant(rows_t: np.ndarray, rows_id: np.ndarray):
    """Index pairs (i, j) of rows of different identities at one instant."""
    order = np.lexsort((rows_id, rows_t))
    tt = rows_t[order]
    first = np.flatnonzero(np.r_[True, tt[1:] != tt[:-1]])
    cnt = np.diff(np.r_[first, len(tt)])
    xs, ys = [], []
    for k in range(1, int(cnt.max(initial=1))):
        g = first[cnt > k]
        for j in range(k):
            xs.append(order[g + j])
            ys.append(order[g + k])
    if not xs:
        z = np.zeros(0, np.int64)
        return z, z
    return np.concatenate(xs), np.concatenate(ys)


def colocated(tr: Tracks3D) -> Candidates:
    """Identities measured at the same place at the same time: >= GROUP_COLOCATED_MIN_INSTANTS common measured
    instants, median root distance <= GROUP_COLOCATED_M and 80th percentile <= GROUP_COLOCATED_P80_M."""
    i, j = _pairs_at_same_instant(tr.rows_t, tr.rows_id)
    if not len(i):
        return _empty("colocated", median_m=np.float64, p80_m=np.float64, instants=np.int64)
    d = np.linalg.norm(tr.rows_root[i] - tr.rows_root[j], axis=1)
    near = d < 3 * config.GROUP_COLOCATED_P80_M
    i, j, d = i[near], j[near], d[near]
    if not len(i):
        return _empty("colocated", median_m=np.float64, p80_m=np.float64, instants=np.int64)
    gi, gj = tr.rows_id[i], tr.rows_id[j]
    swap = gi > gj
    i, j = np.where(swap, j, i), np.where(swap, i, j)
    gi, gj = np.minimum(gi, gj), np.maximum(gi, gj)
    pk = gi * (1 << 31) + gj
    order = np.lexsort((d, pk))
    pk, i, j, d = pk[order], i[order], j[order], d[order]
    first = np.flatnonzero(np.r_[True, pk[1:] != pk[:-1]])
    cnt = np.diff(np.r_[first, len(pk)])
    # distances are sorted within each pair: order statistics by index
    med = d[first + (cnt - 1) // 2]
    p80 = d[first + np.minimum(cnt - 1, np.ceil(0.8 * cnt).astype(np.int64) - 1)]
    keep = (cnt >= config.GROUP_COLOCATED_MIN_INSTANTS) & (med <= config.GROUP_COLOCATED_M) & \
        (p80 <= config.GROUP_COLOCATED_P80_M)
    f = first[keep]
    mid = f + (cnt[keep] - 1) // 2
    a, b = tr.rows_det[i[mid]], tr.rows_det[j[mid]]
    score = np.clip(1.0 - med[keep] / (2 * config.GROUP_COLOCATED_M), 0.05, 1.0)
    return Candidates("colocated", a.astype(np.int64), b.astype(np.int64), np.full(len(a), -1), np.full(len(a), -1),
                      score, {"median_m": med[keep], "p80_m": p80[keep], "instants": cnt[keep].astype(np.int64)})


def _ends(tr: Tracks3D, k: int = 3, min_measured: int = 3):
    """Per identity: (first t, first root (median of the first k), first det, last t, last root, last det, n)."""
    order = np.lexsort((tr.rows_t, tr.rows_id))
    gid = tr.rows_id[order]
    first = np.flatnonzero(np.r_[True, gid[1:] != gid[:-1]])
    last = np.r_[first[1:], len(gid)] - 1
    out = {}
    for f, l in zip(first.tolist(), last.tolist()):
        n = l - f + 1
        if n < min_measured:
            continue
        head, tail = order[f:f + k], order[max(f, l - k + 1):l + 1]
        out[int(gid[f])] = (int(tr.rows_t[order[f]]), np.median(tr.rows_root[head], axis=0), int(tr.rows_det[order[f]]),
                            int(tr.rows_t[order[l]]), np.median(tr.rows_root[tail], axis=0), int(tr.rows_det[order[l]]),
                            n)
    return out


def segments(tr: Tracks3D) -> tuple[Tracks3D, np.ndarray]:
    """The identities' measured SEGMENTS as a Tracks3D of their own: an identity's measured instants split where they
    jump by more than GROUP_SEGMENT_GAP. Returns (segments, identity row of each segment). The across-time rules
    (handoff, continuation) test identity ends; an identity's segments also begin and end where it was not measured,
    so a piece that belongs in such a gap is tested where it begins and ends - which no longer depends on the order in
    which the groups grew (a rerun joins the long identities first, and the piece is then inside one's span)."""
    order = np.lexsort((tr.rows_t, tr.rows_id))
    gid = tr.rows_id[order]
    tt = tr.rows_t[order]
    brk = np.r_[True, (gid[1:] != gid[:-1]) | (np.diff(tt) > config.GROUP_SEGMENT_GAP)]
    seg_sorted = np.cumsum(brk) - 1
    seg = np.empty(len(order), np.int64)
    seg[order] = seg_sorted
    n = int(seg_sorted[-1]) + 1 if len(order) else 0
    t0 = np.full(n, np.iinfo(np.int64).max, np.int64)
    t1 = np.full(n, -1, np.int64)
    np.minimum.at(t0, seg, tr.rows_t.astype(np.int64))
    np.maximum.at(t1, seg, tr.rows_t.astype(np.int64))
    ident = gid[brk]
    return replace(tr, ids=np.arange(n), t0=t0, t1=t1, rows_id=seg), ident


def _det_identity(tr: Tracks3D) -> dict:
    return dict(zip(tr.rows_det.tolist(), tr.rows_id.tolist()))


def _union(rule: str, x: Candidates, y: Candidates, tr: Tracks3D) -> Candidates:
    """x (identity ends) plus y (segment ends) without y's links inside one identity or already in x."""
    if len(y):
        of = _det_identity(tr)
        have = set(zip(x.a.tolist(), x.b.tolist()))
        keep = np.array([of.get(int(a), -1) != of.get(int(b), -2) and (int(a), int(b)) not in have
                         for a, b in zip(y.a, y.b)], bool)
        y = y.take(np.flatnonzero(keep))
    if not len(y):
        return x
    if not len(x):
        return y
    return Candidates(rule, np.r_[x.a, y.a], np.r_[x.b, y.b], np.r_[x.ta, y.ta], np.r_[x.tb, y.tb],
                      np.r_[x.score, y.score], {n: np.r_[x.measures[n], y.measures[n]] for n in x.measures})


def handoff(tr: Tracks3D) -> Candidates:
    """``_handoff`` on the identities' ends and on their measured segments' ends (``segments``)."""
    return _union("handoff", _handoff(tr), _handoff(segments(tr)[0]), tr)


def continuation(tr: Tracks3D, n_measured_min: int | None = None, ambiguous: list | None = None) -> Candidates:
    """``_continuation`` on the identities and on their measured segments (``segments``); the segments' suspicions
    (`ambiguous`) only between different identities."""
    x = _continuation(tr, n_measured_min, ambiguous)
    seg_amb = [] if ambiguous is not None else None
    y = _continuation(segments(tr)[0], n_measured_min, seg_amb)
    if seg_amb:
        of = _det_identity(tr)
        have = {(int(o[0]), int(o[1])) for o in ambiguous}
        ambiguous.extend(o for o in seg_amb if of.get(int(o[0]), -1) != of.get(int(o[1]), -2)
                         and (int(o[0]), int(o[1])) not in have)
    return _union("continuation", x, y, tr)


def _handoff(tr: Tracks3D) -> Candidates:
    """An identity whose first measured position is within GROUP_HANDOFF_M of where another was last measured, from
    GROUP_HANDOFF_OVERLAP instants before to GROUP_HANDOFF_GAP after its end, unique both ways within
    GROUP_HANDOFF_CLEAR_M (old recover.merge_handoffs, position test)."""
    ends = _ends(tr)
    keys = sorted(ends)
    if len(keys) < 2:
        return _empty("handoff", distance_m=np.float64, gap_s=np.float64)
    first_t = np.array([ends[k][0] for k in keys])
    last_t = np.array([ends[k][3] for k in keys])
    first_r = np.array([ends[k][1] for k in keys])
    last_r = np.array([ends[k][4] for k in keys])
    order = np.argsort(first_t, kind="stable")
    succ: dict = {}
    pred: dict = {}
    for e in range(len(keys)):
        lo = np.searchsorted(first_t[order], last_t[e] - config.GROUP_HANDOFF_OVERLAP, "left")
        hi = np.searchsorted(first_t[order], last_t[e] + config.GROUP_HANDOFF_GAP, "right")
        for l in order[lo:hi].tolist():
            if l == e or first_t[l] <= first_t[e] or last_t[l] <= last_t[e]:
                continue
            dist = float(np.linalg.norm(first_r[l] - last_r[e]))
            if dist <= config.GROUP_HANDOFF_CLEAR_M:
                succ.setdefault(e, []).append((l, dist))
                pred.setdefault(l, []).append((e, dist))
    a, b, dm, gs = [], [], [], []
    for e in sorted(succ):
        opts = succ[e]
        if len(opts) != 1:
            continue
        l, dist = opts[0]
        if len(pred[l]) != 1 or dist > config.GROUP_HANDOFF_M:
            continue
        a.append(ends[keys[e]][5])
        b.append(ends[keys[l]][2])
        dm.append(dist)
        gs.append((first_t[l] - last_t[e]) / config.SYNC_HZ)
    if not a:
        return _empty("handoff", distance_m=np.float64, gap_s=np.float64)
    dm = np.array(dm)
    return Candidates("handoff", np.array(a, np.int64), np.array(b, np.int64), np.full(len(a), -1),
                      np.full(len(a), -1), np.clip(1.0 - dm / (2 * config.GROUP_HANDOFF_M), 0.05, 1.0),
                      {"distance_m": dm, "gap_s": np.array(gs, np.float64)})


def _continuation(tr: Tracks3D, n_measured_min: int | None = None, ambiguous: list | None = None) -> Candidates:
    """The unique continuation across a gap (old solve/identity.link_components, one pass; commit repeats it):
    identities with >= GROUP_CONT_MIN_MEASURED measured instants; X's successor Y begins after X ends (spans do not
    overlap); 'tight': gap <= GROUP_CONT_GAP_S and distance <= GROUP_CONT_RADIUS_M + GROUP_CONT_SPEED_MPS x gap; linked
    when Y is X's only tight successor, X is Y's only tight predecessor, and distance <= GROUP_CONT_MAX_M. Else the
    same-spot rule: within GROUP_SPOT_GAP_S exactly one start within GROUP_SPOT_CLEAR_M of where X ended (and one end
    for Y), at <= GROUP_SPOT_M, and nobody else measured within GROUP_SPOT_CLEAR_M of the spot in between. Ends are
    the median root over the first / last second measured (10 instants), as the old summaries. `ambiguous`: a list that
    receives (last det of X, first det of Y, gap s, distance m) for every tight option of an end that was NOT linked
    because it is not unique (the across-time suspicions of grouping.decide)."""
    need = config.GROUP_CONT_MIN_MEASURED if n_measured_min is None else n_measured_min
    order = np.lexsort((tr.rows_t, tr.rows_id))
    gid = tr.rows_id[order]
    first = np.flatnonzero(np.r_[True, gid[1:] != gid[:-1]])
    last = np.r_[first[1:], len(gid)] - 1
    E = []  # (k, first_t, first_root, first_det, last_t, last_root, last_det)
    for f, l in zip(first.tolist(), last.tolist()):
        if l - f + 1 < need:
            continue
        rows = order[f:l + 1]
        tt = tr.rows_t[rows]
        head, tail = rows[tt <= tt[0] + 10], rows[tt >= tt[-1] - 10]
        E.append((int(gid[f]), int(tt[0]), np.median(tr.rows_root[head], axis=0), int(tr.rows_det[rows[0]]),
                  int(tt[-1]), np.median(tr.rows_root[tail], axis=0), int(tr.rows_det[rows[-1]])))
    if len(E) < 2:
        return _empty("continuation", distance_m=np.float64, gap_s=np.float64, how=object)
    k_of = np.array([e[0] for e in E])
    f_t = np.array([e[1] for e in E])
    l_t = np.array([e[4] for e in E])
    span0, span1 = tr.t0[k_of], tr.t1[k_of]
    by_start = np.argsort(f_t, kind="stable")
    max_gap = max(config.GROUP_CONT_GAP_S, config.GROUP_SPOT_GAP_S) * config.SYNC_HZ
    succ, pred = {}, {}
    for x in range(len(E)):
        lo = np.searchsorted(f_t[by_start], l_t[x], "right")
        hi = np.searchsorted(f_t[by_start], l_t[x] + max_gap, "right")
        for y in by_start[lo:hi].tolist():
            if span0[y] <= span1[x]:
                continue  # lifetimes overlap: never one object by this rule
            gap = (f_t[y] - l_t[x]) / config.SYNC_HZ
            dist = float(np.linalg.norm(E[y][2] - E[x][5]))
            if dist > config.LINK_MAX_SPEED_MPS * gap + config.LINK_SLACK_M:
                continue
            succ.setdefault(x, []).append((y, gap, dist))
            pred.setdefault(y, []).append((x, gap, dist))

    def tight(opts):
        return [o for o in opts if o[1] <= config.GROUP_CONT_GAP_S and
                o[2] <= config.GROUP_CONT_RADIUS_M + config.GROUP_CONT_SPEED_MPS * o[1]]

    def around(opts):
        return [o for o in opts if o[1] <= config.GROUP_SPOT_GAP_S and o[2] <= config.GROUP_SPOT_CLEAR_M]

    # measured rows by time, for the "nobody else at the spot" test
    t_order = np.argsort(tr.rows_t, kind="stable")
    mt, mid_, mroot = tr.rows_t[t_order], tr.rows_id[t_order], tr.rows_root[t_order]
    a, b, dm, gs, how = [], [], [], [], []
    for x in sorted(succ):
        near = tight(succ[x])
        y = None
        if len(near) == 1 and len(tight(pred.get(near[0][0], []))) == 1 and near[0][2] <= config.GROUP_CONT_MAX_M:
            y, gap, dist = near[0]
            kind = "unique within reach"
        else:
            ar = around(succ[x])
            if len(ar) == 1 and ar[0][2] <= config.GROUP_SPOT_M and len(around(pred.get(ar[0][0], []))) == 1:
                yy, gap, dist = ar[0]
                lo, hi = np.searchsorted(mt, l_t[x], "right"), np.searchsorted(mt, f_t[yy], "left")
                spot = 0.5 * (E[x][5] + E[yy][2])
                others = (mid_[lo:hi] != k_of[x]) & (mid_[lo:hi] != k_of[yy])
                if not ((np.linalg.norm(mroot[lo:hi] - spot, axis=1) <= config.GROUP_SPOT_CLEAR_M) & others).any():
                    y, kind = yy, "same spot, nobody else there"
        if y is None:
            if ambiguous is not None and len(near) >= 1:
                ambiguous.extend((E[x][6], E[o[0]][3], o[1], o[2]) for o in near)
            continue
        a.append(E[x][6])
        b.append(E[y][3])
        dm.append(dist)
        gs.append(gap)
        how.append(kind)
    if not a:
        return _empty("continuation", distance_m=np.float64, gap_s=np.float64, how=object)
    dm = np.array(dm)
    radius = np.where(np.array(how) == "unique within reach", config.GROUP_CONT_MAX_M, config.GROUP_SPOT_M)
    return Candidates("continuation", np.array(a, np.int64), np.array(b, np.int64), np.full(len(a), -1),
                      np.full(len(a), -1), np.clip(1.0 - dm / (2 * radius), 0.05, 1.0),
                      {"distance_m": dm, "gap_s": np.array(gs), "how": np.array(how, object)})


# --------------------------------------------------------------------------- attach (vectorised propose.attach)
def attach(det: dict, kp: np.ndarray, boxes: np.ndarray, cams: list, tracklet_of: np.ndarray, alone: np.ndarray,
           tr: Tracks3D, flags: np.ndarray | None = None) -> list[dict]:
    """For each tracklet of ``alone`` (tracklets alone in their identity): the identities of ``tr`` whose measured 3D
    pose, projected into the tracklet's camera, matches its detections (propose._vote's test, ATTACH_* thresholds),
    also with the pose of up to GROUP_ATTACH_REACH instants away where the identity has none of its own (a person who
    stays put and drops to one view). Instants at which the identity has a detection of its own in that camera are
    not compared; those that are not double detections are counted in n_overlap. Returns, per tracklet with any
    comparison, ``{tracklet, candidates: [{identity, score, n_compared, n_match, n_overlap, anchor}]}`` sorted like
    propose.attach (most matches, then score, then id) - the input of propose.decisive."""
    from ..propose import _vote
    from ..state import BAD_POSE, OUT

    if tr.rows_joints is None or not len(alone) or not len(tr.ids):
        return []
    cam = np.asarray(det["cam"], np.int64)
    t = np.asarray(det["t"], np.int64)
    fl = np.zeros(len(cam), np.uint8) if flags is None else flags
    is_alone = np.zeros(int(tracklet_of.max(initial=0)) + 2, bool)
    is_alone[np.asarray(alone, np.int64)] = True
    d_all = np.flatnonzero((tracklet_of >= 0) & (t >= 0) & ((fl & (OUT | BAD_POSE)) == 0))
    d_all = d_all[is_alone[tracklet_of[d_all]]]
    usable = np.isfinite(tr.rows_joints[:, BODY, 0]).sum(axis=1) >= config.ATTACH_MIN_BODY_JOINTS
    T = int(max(t.max(initial=0), tr.rows_t.max(initial=0))) + 1
    out_votes = {}  # (tracklet, identity k) -> [n_compared, n_match, anchor (tracklet det, identity det)]
    overlap = {}
    # borrowed poses: an identity's usable pose at instants up to GROUP_ATTACH_REACH away where it has no measured row
    # of its own, the nearest first (camera-independent)
    rows = np.flatnonzero(usable)
    filled = np.unique(tr.rows_id * T + tr.rows_t)
    b_row, b_t = [], []
    for shift in sorted((s for s in range(-config.GROUP_ATTACH_REACH, config.GROUP_ATTACH_REACH + 1) if s), key=abs):
        tt = tr.rows_t[rows] + shift
        ok = (tt >= 0) & (tt < T)
        key = tr.rows_id[rows][ok] * T + tt[ok]
        fresh = np.flatnonzero(~np.isin(key, filled, assume_unique=False))
        key_f, first = np.unique(key[fresh], return_index=True)
        filled = np.union1d(filled, key_f)
        b_row.append(rows[ok][fresh][first])
        b_t.append(tt[ok][fresh][first])
    b_row = np.concatenate(b_row) if b_row else np.zeros(0, np.int64)
    b_t = np.concatenate(b_t) if b_t else np.zeros(0, np.int64)
    for c in range(len(cams)):
        g = cams[c]
        if g is None:
            continue
        dc = d_all[cam[d_all] == c]
        if not len(dc):
            continue
        # own rows where the identity has no detection in this camera (exact), then the borrowed ones
        exact_rows = rows[tr.rows_dets[rows, c] < 0] if tr.rows_dets is not None else rows
        cr, ct = np.concatenate([exact_rows, b_row]), np.concatenate([tr.rows_t[exact_rows], b_t])
        # pair every candidate pose with the alone detections of this camera at its instant
        order = np.argsort(t[dc], kind="stable")
        dc = dc[order]
        tdc = t[dc]
        lo, hi = np.searchsorted(tdc, ct, "left"), np.searchsorted(tdc, ct, "right")
        cnt = hi - lo
        sel = cnt > 0
        cr, ct, lo, cnt = cr[sel], ct[sel], lo[sel], cnt[sel]
        if not len(cr):
            continue
        rep = np.repeat(np.arange(len(cr)), cnt)
        off = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        pd = dc[np.repeat(lo, cnt) + off]
        prow = cr[rep]
        # cheap gate before the joint-by-joint vote: the pose's root, projected, must fall inside the detection's box
        # widened by half its size on every side (a pose that matches has its hips inside the box)
        ur, inv_r = np.unique(prow, return_inverse=True)
        root_px = g.project(tr.rows_root[ur] / INCH, verify=False)[inv_r]
        bx = np.asarray(boxes[pd], np.float64)
        w, h = bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1]
        inside = np.isfinite(root_px).all(axis=1) & (root_px[:, 0] >= bx[:, 0] - 0.5 * w) & \
            (root_px[:, 0] <= bx[:, 2] + 0.5 * w) & (root_px[:, 1] >= bx[:, 1] - 0.5 * h) & \
            (root_px[:, 1] <= bx[:, 3] + 0.5 * h)
        # pairs the gate drops still count as compared (and not matching) where the detection has enough joints:
        # a pose elsewhere at that instant is evidence against, as in the full vote
        out_pairs = ~inside & ((np.asarray(kp[pd], np.float32)[:, BODY, 2] >= config.JOINT_PEAK).sum(axis=1)
                               >= config.ATTACH_MIN_JOINTS)
        if out_pairs.any():
            keys = tracklet_of[pd[out_pairs]].astype(np.int64) * (1 << 31) + tr.rows_id[prow[out_pairs]]
            u, cnt_u = np.unique(keys, return_counts=True)
            for kk, x in zip(u.tolist(), cnt_u.tolist()):
                v = out_votes.setdefault(kk, [0, 0, None])
                v[0] += x
        pd, prow = pd[inside], prow[inside]
        for s in range(0, len(pd), 300_000):
            dd, rr = pd[s:s + 300_000], prow[s:s + 300_000]
            comparable, match = _vote(_G(g, kp, boxes), 0, dd, tr.rows_joints[rr])
            keys = tracklet_of[dd].astype(np.int64) * (1 << 31) + tr.rows_id[rr]
            u, inv = np.unique(keys[comparable], return_inverse=True)
            if not len(u):
                continue
            nc = np.bincount(inv, minlength=len(u))
            nm = np.bincount(inv, weights=match[comparable].astype(np.float64), minlength=len(u)).astype(np.int64)
            mi = np.flatnonzero(comparable & match)
            anchors = {}
            for i in mi.tolist():
                kk = int(keys[i])
                anchors.setdefault(kk, (int(dd[i]), int(tr.rows_det[rr[i]])))
            for kk, x, y in zip(u.tolist(), nc.tolist(), nm.tolist()):
                v = out_votes.setdefault(kk, [0, 0, None])
                v[0] += x
                v[1] += y
                if v[2] is None and kk in anchors:
                    v[2] = anchors[kk]
        # occupied instants: the identity has its own detection in this camera at the tracklet's instant
        if tr.rows_dets is not None:
            own = np.flatnonzero(tr.rows_dets[:, c] >= 0)
            lo, hi = np.searchsorted(tdc, tr.rows_t[own], "left"), np.searchsorted(tdc, tr.rows_t[own], "right")
            cnt = hi - lo
            s2 = cnt > 0
            if s2.any():
                own, lo, cnt = own[s2], lo[s2], cnt[s2]
                rep = np.repeat(np.arange(len(own)), cnt)
                off = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                x = dc[np.repeat(lo, cnt) + off]
                y = tr.rows_dets[own[rep], c]
                dbl = one_pose(np.asarray(kp[x]), np.asarray(kp[y]), np.asarray(boxes[x]), np.asarray(boxes[y]))
                keys = tracklet_of[x].astype(np.int64) * (1 << 31) + tr.rows_id[own[rep]]
                u, inv = np.unique(keys[~dbl], return_inverse=True)
                for kk, n in zip(u.tolist(), np.bincount(inv, minlength=len(u)).tolist()):
                    overlap[kk] = overlap.get(kk, 0) + n
    by_tl: dict = {}
    for kk, (nc, nm, anchor) in out_votes.items():
        tl, k = kk >> 31, kk & ((1 << 31) - 1)
        by_tl.setdefault(int(tl), []).append({"identity": int(tr.ids[k]), "score": round(nm / nc, 4) if nc else 0.0,
                                              "n_compared": int(nc), "n_match": int(nm),
                                              "n_overlap": int(overlap.get(kk, 0)),
                                              "anchor": list(anchor) if anchor else None})
    out = []
    for tl in sorted(by_tl):
        cands = sorted(by_tl[tl], key=lambda x: (-x["n_match"], -x["score"], x["identity"]))
        out.append({"tracklet": tl, "candidates": cands})
    return out


class _G:
    """The slice of a Geometry that propose._vote reads (one camera, arrays)."""

    def __init__(self, cam, kp, boxes):
        self.cams = [cam]
        self.kp = kp
        self.boxes = boxes


__all__ = ["Candidates", "Tracks3D", "SENTENCES", "autofit", "geometry", "colocated", "handoff", "continuation",
           "attach", "INCH"]

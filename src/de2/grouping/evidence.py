"""Measured evidence between tracklets, computed once per grouping (vectorised):

* ``pair_cells``: the two-view test (``geometry3d.two_view``, the old engine's pair evidence) of every simultaneous
  pair of detections of two different cameras, pooled per tracklet pair: samples, how many lie within 1 / 2 / 4
  accept units (plausible), the sum of u, and the anchor pair (the best sample). Pairs whose torso-centre rays pass
  further apart than ``GROUP_PREFILTER_IN`` are far samples without the joint-by-joint test; they are counted from the
  instants both tracklets have a detection with enough joints (the same instants the test would have used).
* ``clashes``: pairs of tracklets of ONE camera with detections at the same instant, and how many of those instants
  are not a double detection (``geometry3d.one_pose``): one camera showing two poses at once = two objects.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from .. import config
from ..geometry3d import BODY, body_rays, one_pose, room_bounds, two_view

TORSO_KP = [5, 6, 11, 12]


@dataclass
class Cells:
    """Two-view evidence per tracklet pair (a < b, different cameras)."""
    a: np.ndarray  # (K,) int64
    b: np.ndarray
    n: np.ndarray  # samples
    n1: np.ndarray  # within 1 accept unit and plausible
    n2: np.ndarray  # within 2
    n4: np.ndarray  # within 4
    sum_u: np.ndarray  # float64, implausible / far samples count TWO_VIEW_U_CLIP
    anchor_a: np.ndarray  # det of a / b of the best sample
    anchor_b: np.ndarray
    t0: np.ndarray  # first / last instant of a near sample
    t1: np.ndarray

    def __len__(self) -> int:
        return int(len(self.a))


@dataclass
class Prepared:
    """Per usable detection (in a tracklet, on the timeline, calibrated camera): rays and joint counts."""
    dets: np.ndarray  # (M,) det ids, sorted by (t, cam, det)
    t: np.ndarray
    cam: np.ndarray
    tracklet: np.ndarray
    rays: np.ndarray  # (M, 12, 3) float32
    ok: np.ndarray  # (M, 12)
    centre: np.ndarray  # (M, 3) float32 ray through the torso centre (NaN: none)
    height: np.ndarray  # (M,) box height, 1280-scale px
    enough: np.ndarray  # (M,) >= TWO_VIEW_MIN_JOINTS usable body joints


def prepare(det: dict, tracklet_of: np.ndarray, kp: np.ndarray, boxes: np.ndarray, cams: list,
            ray_cache=None) -> Prepared:
    cam_all = np.asarray(det["cam"], np.int64)
    t_all = np.asarray(det["t"], np.int64)
    calibrated = np.array([c is not None for c in cams], bool)
    use = np.flatnonzero((tracklet_of >= 0) & (t_all >= 0) & calibrated[cam_all])
    use = use[np.lexsort((use, cam_all[use], t_all[use]))]
    m = len(use)
    rays = np.zeros((m, len(BODY), 3), np.float32)
    ok = np.zeros((m, len(BODY)), bool)
    centre = np.full((m, 3), np.nan, np.float32)
    height = np.zeros(m, np.float32)
    cam_u = cam_all[use]
    if ray_cache is not None:  # the server's cache checks content keys and holds its lock (RayCache.ensure)
        ray_cache.ensure(use)

    def one(c: int):
        k = np.flatnonzero(cam_u == c)
        if not len(k):
            return
        d = use[k]
        for s in range(0, len(k), 200_000):
            kk, dd = k[s:s + 200_000], d[s:s + 200_000]
            p = np.asarray(kp[dd], np.float64)
            if ray_cache is not None:
                r = ray_cache.rays_of(dd)[:, BODY]
                o = np.isfinite(r).all(axis=-1) & (p[:, BODY, 2] >= config.JOINT_PEAK)
                r = np.nan_to_num(r)
            else:
                r, o = body_rays(cams[c], p)
            rays[kk], ok[kk] = r, o
            tor = p[:, TORSO_KP]
            conf = tor[:, :, 2] >= config.JOINT_PEAK
            cnt = conf.sum(axis=1)
            pix = np.where(conf[..., None], tor[:, :, :2], 0.0).sum(axis=1) / np.maximum(cnt, 1)[:, None]
            b = np.asarray(boxes[dd], np.float64)
            box_c = np.column_stack([0.5 * (b[:, 0] + b[:, 2]), b[:, 1] + 0.45 * (b[:, 3] - b[:, 1])])
            pix = np.where((cnt >= 2)[:, None], pix, box_c)
            centre[kk] = cams[c].rays(pix).astype(np.float32)
            height[kk] = (b[:, 3] - b[:, 1]) * cams[c].to_cvat

    with ThreadPoolExecutor(max_workers=min(8, len(cams))) as pool:
        list(pool.map(one, range(len(cams))))
    return Prepared(use, t_all[use], cam_u, np.asarray(tracklet_of, np.int64)[use], rays, ok, centre, height,
                    ok.sum(axis=1) >= config.TWO_VIEW_MIN_JOINTS)


def _cross(start_a, start_b, ts):
    """Index pairs (into the prepared arrays) of all (row of camera a, row of camera b) at the same instants."""
    ca = (start_a[ts + 1] - start_a[ts]).astype(np.int64)
    cb = (start_b[ts + 1] - start_b[ts]).astype(np.int64)
    pairs = ca * cb
    keep = pairs > 0
    ts, ca, cb, pairs = ts[keep], ca[keep], cb[keep], pairs[keep]
    if not len(ts):
        z = np.zeros(0, np.int64)
        return z, z
    first = np.concatenate(([0], np.cumsum(pairs)[:-1]))
    local = np.arange(int(pairs.sum())) - np.repeat(first, pairs)
    width = np.repeat(cb, pairs)
    return np.repeat(start_a[ts], pairs) + local // width, np.repeat(start_b[ts], pairs) + local % width


def _ray_gap(oa, ra, ob, rb):
    w = oa - ob
    b = np.einsum("ij,ij->i", ra, rb)
    d = ra @ w
    e = rb @ w
    den = np.maximum(1.0 - b * b, 1e-9)
    s = (b * e - d) / den
    t = (e - b * d) / den
    gap = np.linalg.norm((oa + s[:, None] * ra) - (ob + t[:, None] * rb), axis=1)
    return gap, (s > 1.0) & (t > 1.0)


def pair_cells(p: Prepared, cams: list, n_instants: int, chunk: int = 400_000) -> tuple[Cells, dict]:
    """Two-view evidence pooled per tracklet pair (see the module docstring)."""
    room = room_bounds(cams)
    C = len(cams)
    # per camera: positions (into p) sorted by t, and row starts per instant
    per_cam = []
    for c in range(C):
        k = np.flatnonzero(p.cam == c)  # already in t order (p is sorted by t, cam)
        start = np.searchsorted(p.t[k], np.arange(n_instants + 1)).astype(np.int64)
        per_cam.append((k, start))
    keys, us, plaus = [], [], []
    ia_all, ib_all, t_all = [], [], []
    stats = {"pairs": 0, "near": 0, "samples_near": 0}
    ts = np.arange(n_instants)
    for ca in range(C):
        if cams[ca] is None:
            continue
        for cb in range(ca + 1, C):
            if cams[cb] is None:
                continue
            ka, sa = per_cam[ca]
            kb, sb = per_cam[cb]
            xa, xb = _cross(sa, sb, ts)
            if not len(xa):
                continue
            xa, xb = ka[xa], kb[xb]
            stats["pairs"] += int(len(xa))
            oa, ob = np.asarray(cams[ca].center, np.float64), np.asarray(cams[cb].center, np.float64)
            for s in range(0, len(xa), chunk):
                pa, pb = xa[s:s + chunk], xb[s:s + chunk]
                ra, rb = p.centre[pa].astype(np.float64), p.centre[pb].astype(np.float64)
                good = np.isfinite(ra).all(axis=1) & np.isfinite(rb).all(axis=1)
                gap = np.full(len(pa), np.inf)
                front = np.zeros(len(pa), bool)
                if good.any():
                    gap[good], front[good] = _ray_gap(oa, ra[good], ob, rb[good])
                near = good & front & (gap <= config.GROUP_PREFILTER_IN) & p.enough[pa] & p.enough[pb]
                pa, pb = pa[near], pb[near]
                if not len(pa):
                    continue
                stats["near"] += int(len(pa))
                h = np.minimum(p.height[pa], p.height[pb])
                u, enough, plausible = two_view(cams[ca], cams[cb], p.rays[pa], p.rays[pb], p.ok[pa], p.ok[pb], h,
                                                room)
                pa, pb, u, plausible = pa[enough], pb[enough], u[enough], plausible[enough]
                ta, tb = p.tracklet[pa], p.tracklet[pb]
                lo, hi = np.minimum(ta, tb), np.maximum(ta, tb)
                swap = ta > tb
                keys.append(lo * (1 << 31) + hi)
                us.append(np.where(plausible, u, config.TWO_VIEW_U_CLIP).astype(np.float32))
                plaus.append(plausible)
                ia_all.append(np.where(swap, pb, pa))
                ib_all.append(np.where(swap, pa, pb))
                t_all.append(p.t[pa])
    if not keys:
        z = np.zeros(0, np.int64)
        return Cells(z, z, z, z, z, z, np.zeros(0), z, z, z, z), stats
    key = np.concatenate(keys)
    u = np.concatenate(us)
    ia, ib, tt = np.concatenate(ia_all), np.concatenate(ib_all), np.concatenate(t_all)
    stats["samples_near"] = int(len(key))
    order = np.lexsort((tt, u, key))  # per cell: best sample first (ties: earliest)
    key, u, ia, ib, tt = key[order], u[order], ia[order], ib[order], tt[order]
    first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    cnt = np.diff(np.r_[first, len(key)])
    ck = key[first]
    a, b = ck >> 31, ck & ((1 << 31) - 1)
    n1 = np.add.reduceat((u <= 1.0).astype(np.int64), first)
    n2 = np.add.reduceat((u <= 2.0).astype(np.int64), first)
    n4 = np.add.reduceat((u <= 4.0).astype(np.int64), first)
    su = np.add.reduceat(u.astype(np.float64), first)
    t0 = np.minimum.reduceat(tt, first)
    t1 = np.maximum.reduceat(tt, first)
    # far samples: instants both tracklets have a usable detection, minus the near samples counted
    common = _common_instants(p, a, b)
    far = np.maximum(common - cnt, 0)
    n = cnt + far
    su = su + far * config.TWO_VIEW_U_CLIP
    cells = Cells(a, b, n, n1, n2, n4, su, p.dets[ia[first]], p.dets[ib[first]], t0, t1)
    stats["cells"] = int(len(cells))
    return cells, stats


def alignment_check(p: Prepared, cells: Cells, cams: list, n_instants: int) -> dict:
    """A cheap self-check of the time alignment, per camera and block of GROUP_ALIGN_BLOCK_S: on the tracklet pairs
    that agree best (>= GROUP_ALIGN_MIN_SAMPLES samples, >= GROUP_ALIGN_SUPPORT within 2 units) between the camera and
    another, the camera's detection at instant t + s is paired with the partner's at t, for s in +-GROUP_ALIGN_SHIFTS:
    the median two-view residual per shift. A correctly aligned camera agrees best at shift 0; ``flag`` when another
    shift's median is below GROUP_ALIGN_FLAG x shift 0's. Nothing is corrected (it only tells)."""
    room = room_bounds(cams)
    code = p.tracklet * (1 << 31) + p.t
    order = np.argsort(code, kind="stable")
    sc = code[order]
    n = np.maximum(cells.n, 1)
    good = np.flatnonzero((cells.n >= config.GROUP_ALIGN_MIN_SAMPLES) & (cells.n2 / n >= config.GROUP_ALIGN_SUPPORT))
    shifts = np.arange(-config.GROUP_ALIGN_SHIFTS, config.GROUP_ALIGN_SHIFTS + 1)
    block = int(config.GROUP_ALIGN_BLOCK_S * config.SYNC_HZ)
    first = np.flatnonzero(np.r_[True, sc[1:] >> 31 != sc[:-1] >> 31]) if len(sc) else np.zeros(0, np.int64)
    tl_first = sc[first] >> 31
    cam_of_tl = dict(zip(tl_first.tolist(), p.cam[order[first]].tolist()))
    out: dict = {}
    rng_cells = good[np.argsort(-cells.n[good], kind="stable")]
    per: dict = {}
    for k in rng_cells.tolist():
        a, b = int(cells.a[k]), int(cells.b[k])
        for x, y in ((a, b), (b, a)):
            cx = cam_of_tl.get(x)
            if cx is None:
                continue
            blk = int(cells.t0[k] // block)
            key = (cx, blk)
            if len(per.get(key, ())) < config.GROUP_ALIGN_PAIRS:
                per.setdefault(key, []).append((x, y, int(cells.t0[k]), int(cells.t1[k])))

    def pos(tl, t):
        q = tl * (1 << 31) + t
        i = np.searchsorted(sc, q)
        ok = (i < len(sc)) & (sc[np.minimum(i, len(sc) - 1)] == q)
        return np.where(ok, order[np.minimum(i, len(sc) - 1)], -1)

    for (c, blk), items in sorted(per.items()):
        us = {int(s): [] for s in shifts}
        for x, y, t0, t1 in items:
            ts = np.arange(t0, t1 + 1)[:: max(1, (t1 - t0) // 20)]
            py = pos(np.full(len(ts), y), ts)
            for s in shifts:
                px = pos(np.full(len(ts), x), ts + s)
                ok = (px >= 0) & (py >= 0)
                if not ok.any():
                    continue
                pa, pb = px[ok], py[ok]
                cb = int(p.cam[pb[0]])
                u, enough, plaus = two_view(cams[c], cams[cb], p.rays[pa], p.rays[pb], p.ok[pa], p.ok[pb],
                                            np.minimum(p.height[pa], p.height[pb]), room)
                us[int(s)].extend(np.where(plaus, u, config.TWO_VIEW_U_CLIP)[enough].tolist())
        med = {s: (float(np.median(v)) if len(v) >= 10 else None) for s, v in us.items()}
        if med.get(0) is None:
            continue
        best = min((s for s in med if med[s] is not None), key=lambda s: (med[s], abs(s)))
        flag = best != 0 and med[best] < config.GROUP_ALIGN_FLAG * med[0]
        out.setdefault(str(int(c)), []).append({"t0": blk * block, "pairs": len(items), "best_shift": int(best),
                                                "median_u": {str(s): (round(v, 2) if v is not None else None)
                                                             for s, v in med.items()}, "flag": bool(flag)})
    return out


def _common_instants(p: Prepared, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per pair of tracklets: instants at which both have a detection with enough joints (one per instant)."""
    sel = np.flatnonzero(p.enough)
    tl, tt = p.tracklet[sel], p.t[sel]
    code = np.unique(tl * (1 << 31) + tt)  # (tracklet, instant) present
    tl_u = code >> 31
    starts = np.searchsorted(tl_u, np.arange(int(tl_u.max(initial=-1)) + 2)) if len(code) else np.zeros(1, np.int64)
    if not len(a):
        return np.zeros(0, np.int64)
    top = len(starts) - 1
    la = np.where(a < top, starts[np.minimum(a + 1, top)] - starts[np.minimum(a, top)], 0)
    lb = np.where(b < top, starts[np.minimum(b + 1, top)] - starts[np.minimum(b, top)], 0)
    short = np.where(la <= lb, a, b)
    other = np.where(la <= lb, b, a)
    ls = np.minimum(la, lb)
    out = np.zeros(len(a), np.int64)
    total = int(ls.sum())
    step = 20_000_000
    cell = np.repeat(np.arange(len(a)), ls)
    off = np.arange(total) - np.repeat(np.cumsum(ls) - ls, ls)
    for s in range(0, total, step):
        c = cell[s:s + step]
        pos = starts[short[c]] + off[s:s + step]
        t = code[pos] & ((1 << 31) - 1)
        q = other[c] * (1 << 31) + t
        hit = np.searchsorted(code, q)
        found = (hit < len(code)) & (code[np.minimum(hit, len(code) - 1)] == q)
        out += np.bincount(c[found], minlength=len(a))
    return out


def clashes(det: dict, tracklet_of: np.ndarray, kp: np.ndarray, boxes: np.ndarray, chunk: int = 2_000_000) -> dict:
    """{(tracklet a, tracklet b) a < b, one camera: [instants together, of which not a double detection]}."""
    cam = np.asarray(det["cam"], np.int64)
    t = np.asarray(det["t"], np.int64)
    use = np.flatnonzero((tracklet_of >= 0) & (t >= 0))
    key = cam[use] * (1 << 32) + t[use]
    order = np.argsort(key, kind="stable")
    use, key = use[order], key[order]
    first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    cnt = np.diff(np.r_[first, len(key)])
    xs, ys = [], []
    for k in range(1, int(cnt.max(initial=1))):
        g = first[cnt > k]
        for j in range(k):
            xs.append(use[g + j])
            ys.append(use[g + k])
    if not xs:
        return {}
    x, y = np.concatenate(xs), np.concatenate(ys)
    ta, tb = tracklet_of[x].astype(np.int64), tracklet_of[y].astype(np.int64)
    keep = ta != tb
    x, y, ta, tb = x[keep], y[keep], ta[keep], tb[keep]
    double = np.zeros(len(x), bool)
    for s in range(0, len(x), chunk):
        double[s:s + chunk] = one_pose(np.asarray(kp[x[s:s + chunk]]), np.asarray(kp[y[s:s + chunk]]),
                                       np.asarray(boxes[x[s:s + chunk]]), np.asarray(boxes[y[s:s + chunk]]))
    lo, hi = np.minimum(ta, tb), np.maximum(ta, tb)
    pk = lo * (1 << 31) + hi
    u, inv = np.unique(pk, return_inverse=True)
    together = np.bincount(inv, minlength=len(u))
    apart = np.bincount(inv, weights=(~double).astype(np.float64), minlength=len(u)).astype(np.int64)
    return {(int(k >> 31), int(k & ((1 << 31) - 1))): [int(n), int(m)] for k, n, m in zip(u, together, apart)}

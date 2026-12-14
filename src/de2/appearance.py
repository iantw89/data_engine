"""Appearance vectors per detection, taken from the old workspace's embedding caches (read-only).

The old engine embedded crops on demand into ``evidence/<dir>/<camera>.npz`` (``rows``: raw store rows of the camera,
``embedding``: float16 (n, 2048)):

* generic fast-reid model: ``appearance`` (questions) and ``appearance_links`` (link ranking, data_engine/appearance.py);
* the recording's own fine-tuned model (reid_finetune): ``appearance_cluster`` (solve/cluster_index.py) and
  ``appearance_links_recording`` (stages/solve.link_appearance).

The old engine has no dense pass in any workspace; de2's is ``de2.embed`` (``python -m de2 embed``: every clear view in
a tracklet, both models), and ``load`` prefers its vectors per model. ``build`` maps
the rows to det ids (row -> (frame, idx) of the generation-0 store -> the generation-0 det there, through
``de2.detstore``), keeps one unit vector per det and model and
writes ``cache/appearance/<model>.{det,vec}.npy``; ``load`` memory-maps them (building them first when needed).
``python -m de2 warm`` calls ``build(workspace, state.cameras, det_cam)``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

MODELS = {"recording": ("appearance_links_recording", "appearance_cluster"),
          "generic": ("appearance_links", "appearance")}


def _dir(ws) -> Path:
    return Path(ws.cache) / "appearance"


def build(ws, cameras: list, det_cam: np.ndarray) -> dict:
    """Collect the old caches into ``cache/appearance``; returns {model: number of detections with a vector}."""
    from .detstore import DetStore

    old = Path(ws.source()["old_workspace"]) / "evidence"
    ds = DetStore.of(ws)
    out_dir = _dir(ws)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts, sources = {}, {}
    for model, dirs in MODELS.items():
        dets, vecs = [], []
        for name in dirs:  # first listed wins a det embedded twice
            for c, cam in enumerate(cameras):
                p = old / name / f"{cam}.npz"
                if not p.is_file():
                    continue
                with np.load(p) as z:
                    rows, emb = z["rows"].astype(np.int64), z["embedding"]
                    sources.setdefault(model, {})[f"{name}/{cam}"] = str(z["model"]) if "model" in z.files else \
                        str(z["weights_sha256"]) if "weights_sha256" in z.files else None
                # the old caches name raw rows of the generation-0 store: (frame, idx) -> the det of generation 0
                # there (a detection replaced since has another observation: its old vector does not apply)
                try:
                    frame, idx = ds.store_keys(cam, 0, rows)
                    d = ds.find(c, frame, idx, gen=0, store=0)
                except (KeyError, OSError):  # no store named: the import's layout (camera offset + row)
                    cam_col = np.asarray(det_cam)
                    lo = int(np.searchsorted(cam_col, c)) if (np.diff(cam_col) >= 0).all() else 0
                    d = np.where(rows + lo < len(cam_col), rows + lo, -1)
                dets.append(d[d >= 0])
                vecs.append(emb[d >= 0])
        if not dets:
            counts[model] = 0
            continue
        det = np.concatenate(dets)
        vec = np.concatenate(vecs).astype(np.float32)
        det, first = np.unique(det, return_index=True)
        vec = vec[first]
        vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)
        for stem, arr in (("det", det), ("vec", vec.astype(np.float16))):
            tmp = out_dir / f"{model}.{stem}.tmp.npy"
            np.save(tmp, arr)
            os.replace(tmp, out_dir / f"{model}.{stem}.npy")
        counts[model] = int(len(det))
    (out_dir / "sources.json").write_text(json.dumps({"counts": counts, "models": sources}, indent=1), encoding="utf-8")
    return counts


def load(state) -> dict:
    """{model: (det (k,) int64, vectors (k, D))} per model: the dense pass's vectors (``de2.embed``: every clear view
    in a tracklet; lazily memory-mapped, its ranking copy when there is one; det in (camera, frame) order) where they
    exist, else the sparse cache above (det sorted, float16 memory map; built on first use)."""
    from . import embed

    out = embed.load_dense(state.ws, state.det)
    if all(m in out for m in MODELS):
        return out
    d = _dir(state.ws)
    if not (d / "sources.json").is_file():
        try:
            build(state.ws, state.cameras, state.det["cam"])
        except (FileNotFoundError, KeyError):
            return out
    for model in MODELS:
        p = d / f"{model}.det.npy"
        if model not in out and p.is_file():
            out[model] = (np.load(p), np.load(d / f"{model}.vec.npy", mmap_mode="r"))
    return out


# --------------------------------------------------------------------------- looks (clothing changes)
def _unit_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def two_groups(x: np.ndarray, w: np.ndarray, iters: int = 25):
    """Weighted spherical 2-means on unit rows: (labels, 0 = the larger side by weight; centres (2, D); separation
    1 - cos(centres); minority share) or None. The measurement of 2026-11-28 (two_means of the study)."""
    k = len(x)
    if k < 2:
        return None
    sim = x @ x.T
    i0 = int(np.argmax(w))
    seeds = [(i0, int(np.argmin(sim[i0])))]
    rng = np.random.default_rng(0)
    for _ in range(4):
        a, b = rng.choice(k, 2, replace=False)
        seeds.append((int(a), int(b)))
    best = None
    for a, b in seeds:
        c = np.stack([x[a], x[b]])
        for _ in range(iters):
            lab = np.argmax(x @ c.T, axis=1)
            new = np.stack([_unit_rows((x[lab == g] * w[lab == g, None]).sum(0)) if (lab == g).any() else c[g]
                            for g in (0, 1)])
            if np.allclose(new, c):
                break
            c = new
        lab = np.argmax(x @ c.T, axis=1)
        if lab.min() == lab.max():
            continue
        inertia = float((w * (1 - np.max(x @ c.T, axis=1))).sum())
        if best is None or inertia < best[0]:
            best = (inertia, c, lab)
    if best is None:
        return None
    _, c, lab = best
    if w[lab == 1].sum() > w[lab == 0].sum():
        lab, c = 1 - lab, c[::-1].copy()
    return lab, c, float(1.0 - c[0] @ c[1]), float(w[lab == 1].sum() / w.sum())


def _split_once(x, w, tmid, cams, ask: bool = False):
    """One look change in these tracklets (rows in time order): (before positions, after positions, misplaced
    positions) or None - see config.LOOKS_*. ``ask``: the test of a change a person is asked about (no floor on the
    smaller side's share, at most LOOKS_ASK_MAX_MISPLACED on the wrong side; config.LOOKS_ASK_MAX_MISPLACED)."""
    from . import config
    g = two_groups(x, w)
    if g is None:
        return None
    lab, _c, sep, _share = g
    n = len(lab)
    best = None  # (agreeing tracklets, cut k, label before the cut); ties: the earliest cut, label 0 first
    for first in (0, 1):
        before = np.r_[0, np.cumsum(lab == first)]
        after = np.r_[np.cumsum((lab != first)[::-1])[::-1], 0]
        agree = before + after
        k = int(np.argmax(agree))
        if best is None or agree[k] > best[0]:
            best = (int(agree[k]), k, first)
    agree, k, first = best
    expect = np.r_[np.full(k, first), np.full(n - k, 1 - first)]
    mis = np.flatnonzero(lab != expect)
    most = config.LOOKS_ASK_MAX_MISPLACED if ask else config.LOOKS_MAX_MISPLACED
    if len(mis) > most * n or sep < config.LOOKS_MIN_SEP:
        return None
    a = np.setdiff1d(np.arange(k), mis)
    b = np.setdiff1d(np.arange(k, n), mis)
    if not len(a) or not len(b) or tmid[a].max() >= tmid[b].min():
        return None  # one person never wears two looks at one instant: the looks are apart in time
    wa, wb = float(w[a].sum()), float(w[b].sum())
    if not ask and min(wa, wb) < config.LOOKS_MIN_SHARE * (wa + wb):
        return None
    for side in (a, b):
        if len(side) < config.LOOKS_MIN_TRACKLETS or len(set(cams[side].tolist())) < config.LOOKS_MIN_CAMERAS:
            return None
    return a, b, mis


def _near(t: float, marks, tol: float) -> bool:
    return any(abs(float(t) - float(m)) <= tol for m in marks)


def split_looks(tracklets, sums, counts, t0, t1, cams, said: dict | None = None, ask: bool = False) -> list[dict] | None:
    """A person's looks (a clothing change, a jacket and bag on arriving or leaving), or None for one look.

    Inputs per tracklet of the person: id, the float64 sum of its usable unit vectors, their number, the first and last
    instant of those vectors and its camera. Only tracklets with >= LOOK_MIN_VECTORS vectors take part. Their means are
    split by appearance (``two_groups``) and the split is a look change only when it is ordered in time, the two sides
    apart (never two looks at one instant; config.LOOKS_*);
    each look is split again the same way up to LOOKS_MAX looks.

    ``said``: what a person answered about this person's looks (``looks.said_looks``: {"yes": [instant], "no":
    [instant]}). A change a person confirmed is a look boundary whatever the tests say - the tracklets are first cut
    there by time, each part's core the tracklets nearer its own mean than another part's - and the tests then split
    the parts further; a split within LOOKS_SAID_TOL of a change a person said is not one is never made (the stretches
    on either side of it are still searched: one change answered no never hides another); up to
    LOOKS_MAX_SAID looks once a person confirmed one. ``ask``: the looks a person would be ASKED about - the same with
    the relaxed test of ``_split_once(ask=True)``, up to LOOKS_MAX_SAID looks, each split made on a whole stretch of
    time (its tracklets on the wrong side included: a jacket, a sweater and a shirt are three looks, not one look with
    the jacket's tracklets set aside) and each look's core the tracklets of its stretch nearer its mean than another
    look's - exactly what a yes to those changes then gives (``looks.ask``).

    Returns the looks in time order: ``[{core: tracklet ids, tracklets: tracklet ids, t0, t1, share, bound, said}]``
    - ``core`` the tracklets that make the look (its images and its mean come from them), ``tracklets`` every tracklet
    of the person whose middle instant falls in the look (the boundary is half way between two looks' cores, or the
    instant a person confirmed), ``t0``/``t1`` when the look was worn: the span of the core, where two consecutive
    looks' spans overlap (seen changed in one camera before another) both ending at the middle of the overlap,
    ``share`` the core's share of the cores' vectors, ``bound`` the instant the look begins (None for the first),
    ``said`` "yes" when a person confirmed that change (else None). Tracklets that took part but are in no core are on
    the wrong side of a change (``misplaced``, the tracklets of the look that are not in its core): never a look's
    image, and still looked at (looks.agreement).
    The one implementation of looks: the person pages (de2.looks) and the link ranking (de2.propose) both call it, with
    sums of the same stored vectors (exact in float64) and the same answers, so both see the same looks."""
    from . import config
    tracklets = np.asarray(tracklets, np.int64)
    counts = np.asarray(counts, np.int64)
    t0, t1 = np.asarray(t0, np.float64), np.asarray(t1, np.float64)
    cams = np.asarray(cams)
    tmid = (t0 + t1) / 2.0
    yes = sorted(float(b) for b in (said or {}).get("yes") or ())
    no = [float(b) for b in (said or {}).get("no") or ()]
    tol = float(config.LOOKS_SAID_TOL)
    ok = np.flatnonzero(counts >= config.LOOK_MIN_VECTORS)
    if len(ok) < config.LOOKS_MIN_PERSON_TRACKLETS:
        return None
    ok = ok[np.lexsort((tracklets[ok], tmid[ok]))]  # time order (ties by id: one order whatever the input order)
    x = _unit_rows(np.asarray(sums, np.float64)[ok])
    w = counts[ok].astype(np.float64)
    tm, cm = tmid[ok], cams[ok]
    # the changes a person confirmed: the tracklets cut there by time (a part with no tracklet is no look)
    seg = np.searchsorted(np.asarray(yes), tm, side="right") if yes else np.zeros(len(ok), np.int64)
    parts = [(np.flatnonzero(seg == j), j) for j in range(len(yes) + 1)]
    parts = [(c, j) for c, j in parts if len(c)]
    cores = [c for c, _ in parts]
    starts = [None if j == 0 or k == 0 else yes[j - 1] for k, (_c, j) in enumerate(parts)]
    most = config.LOOKS_MAX_SAID if (yes or ask) else config.LOOKS_MAX

    def blocked(bound):  # a person said there is no change there (or already put it where they saw it)
        return _near(bound, no, tol) or _near(bound, yes, tol)

    def find(part, whole):
        """The first change in ``part`` (rows, time order) not blocked by an answer: (before, after, bound) or None.
        The whole part is tried first, then each stretch of it between two changes a person said are not one: a
        "same clothes" answer about one change never hides another change in the same part (a jacket and a
        lighting change, one of them answered no). ``whole``: the part is cut whole at the change (the question);
        else the sides are the cores of the split, the part's tracklets outside the stretch joining the side next to
        them (a person said the clothes do not change between them)."""
        inner = sorted(b for b in no if tm[part].min() < b <= tm[part].max())
        cands = [part]
        if inner:
            cut = np.searchsorted(np.asarray(inner), tm[part], side="right")
            cands += [part[cut == k] for k in range(len(inner) + 1)]
        for cand in cands:
            if len(cand) < 2 * config.LOOKS_MIN_TRACKLETS:
                continue
            got = _split_once(x[cand], w[cand], tm[cand], cm[cand], ask)
            if got is None:
                continue
            a, b, _mis = got
            bound = (float(tm[cand[a]].max()) + float(tm[cand[b]].min())) / 2.0
            if blocked(bound):
                continue
            if whole:
                return part[tm[part] < bound], part[tm[part] >= bound], bound
            lo, hi = part[tm[part] < tm[cand].min()], part[tm[part] > tm[cand].max()]
            return (np.sort(np.r_[lo, cand[a]]), np.sort(np.r_[cand[b], hi]), bound)
        return None

    if ask:
        # a question is about changes in TIME: each part is split as a whole (its tracklets on the wrong side
        # included), so a jacket, then a sweater, then a shirt are found as three looks rather than the jacket's
        # tracklets being set aside as misplaced in the first split; a confirmed answer cuts the same parts
        changed = True
        while changed and len(cores) < most:
            changed = False
            for j, part in enumerate(cores):
                got = find(part, True)
                if got is None:
                    continue
                cores[j:j + 1] = [got[0], got[1]]
                starts[j:j + 1] = [starts[j], got[2]]
                changed = True
                break
    if len(cores) > 1:  # each time part's core: its tracklets nearer its own mean than another part's
        cen = _unit_rows(np.stack([(x[c] * w[c, None]).sum(0) for c in cores]))
        near = np.argmax(x @ cen.T, axis=1)
        cores = [c[near[c] == j] if (near[c] == j).any() else c for j, c in enumerate(cores)]
    if not ask:
        changed = True
        while changed and len(cores) < most:
            changed = False
            for j, core in enumerate(cores):
                got = find(core, False)
                if got is None:
                    continue
                cores[j:j + 1] = [got[0], got[1]]
                starts[j:j + 1] = [starts[j], "auto"]
                changed = True
                break
    if len(cores) < 2:
        return None
    total = float(sum(w[c].sum() for c in cores))
    # a machine's change is half way between the two looks' cores (as they end up), a person's where they put it
    for j in range(1, len(cores)):
        if starts[j] == "auto":
            starts[j] = (float(tm[cores[j - 1]].max()) + float(tm[cores[j]].min())) / 2.0
    bounds = [float(b) for b in starts[1:]]
    look_of = np.searchsorted(np.asarray(bounds), tmid, side="right")
    spans = [[int(t0[ok][c].min()), int(t1[ok][c].max())] for c in cores]
    for j in range(len(spans) - 1):  # a change seen in one camera before another: both meet at the overlap's middle
        if spans[j][1] > spans[j + 1][0]:
            spans[j][1] = spans[j + 1][0] = (spans[j][1] + spans[j + 1][0]) // 2
    out = []
    for j, c in enumerate(cores):
        ids = tracklets[ok][c]
        b = starts[j]
        out.append({"core": sorted(int(t) for t in ids),
                    "tracklets": sorted(int(t) for t in tracklets[look_of == j]),
                    "t0": spans[j][0], "t1": spans[j][1],
                    "share": round(float(w[c].sum()) / total, 4),
                    "bound": None if b is None else int(round(b)),
                    "said": "yes" if b is not None and _near(b, yes, 0.5) else None})
    return out

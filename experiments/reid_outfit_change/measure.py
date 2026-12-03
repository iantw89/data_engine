"""Clothing changes vs one pooled re-id vector per person: how often a reviewed person has two looks, and whether
keeping several looks per person (multi-prototype) costs discrimination against other people.

Read-only over de2 workspaces (state.sqlite3 opened mode=ro, arrays, the dense pass's ranking vectors). CPU only.

    .venv/Scripts/python.exe experiments/reid_outfit_change/measure.py <dataset> [<dataset> ...] [--out DIR]

Per workspace and model (recording, generic):

1. Looks per person. The tracklet means of every person (>= MIN_VEC vectors per tracklet) are split in two by the
   weighted spherical 2-means de2.looks uses for purity. The split is a *look change* when it is ordered in time: the
   tracklets of one side come before the other's (time-order agreement of the labels with one change point >= 0.9).
   It is *mixed* when the sides interleave (camera / pose / a wrong merge).
2. Attach test, leave one tracklet out. Every tracklet with >= MIN_VEC vectors is scored against every person
   (itself removed from its own person). Representations of a person:
     mean      one pooled mean (today)
     proto2    2-means prototypes when the split separates by >= SEP, else the mean; score = max over prototypes
     protoT    as proto2 but only for time-ordered splits (a look change), else the mean
     nearestT  the person's tracklet means within +-WIN s of the query, pooled; else the mean (time-local look)
     maxtl     max over the person's tracklet means (extreme multi-look upper bound on impostor inflation)
   Metrics: rank-1 and MRR of the true person; verification AUC (true score vs the best other person's score);
   impostor inflation = mean best-impostor score; all split by whether the query's person is a look-changer.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"C:\data_engine_data\_next")
OUT_FLAGS = 1 | 2 | 8 | 16
MIN_VEC = 3
MIN_PERSON_CLEAR = 50
SEP = 0.15          # 1 - cos between the two prototypes for proto2/protoT to keep two
ORDER_BAR = 0.9     # time-order agreement for a split to count as a look change
MIN_SHARE = 0.1     # minority share (by vectors) for a look change
WIN_S = 120.0


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def two_groups(x, w, iters=25):
    """de2.looks._two_groups (weighted spherical 2-means), returning (labels, centres, separation, minority share)."""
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
            new = np.stack([unit((x[lab == g] * w[lab == g, None]).sum(0)) if (lab == g).any() else c[g]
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
        lab, c = 1 - lab, c[::-1]
    return lab, c, float(1 - c[0] @ c[1]), float(w[lab == 1].sum() / w.sum())


def time_order(lab, tmid, w):
    """Best weighted agreement of the labels (in time order) with a single change point, either direction."""
    o = np.argsort(tmid)
    l, ww = lab[o], w[o]
    tot = ww.sum()
    best = 0.0
    for first in (0, 1):
        # before the cut: label == first; after: the other
        a = np.r_[0, np.cumsum(ww * (l == first))]          # agreeing weight before cut i
        b = np.r_[np.cumsum((ww * (l != first))[::-1])[::-1], 0]  # agreeing weight from i on
        best = max(best, float((a + b).max() / tot))
    return best


def load(dataset, model):
    ws = ROOT / dataset
    con = sqlite3.connect(f"file:{ws / 'state.sqlite3'}?mode=ro", uri=True)
    tl = np.array(con.execute("SELECT id, identity, rejected, camera FROM tracklets").fetchall(), dtype=object)
    ident_nclear = dict(con.execute("SELECT id, n_clear FROM identities").fetchall())
    con.close()
    tl_ident = {int(r[0]): (None if r[1] is None else int(r[1])) for r in tl if not r[2]}
    tl_cam = {int(r[0]): str(r[3]) for r in tl}
    det = np.load(ws / "arrays" / "det.npz")
    t = det["t"]
    tracklet_of = np.load(ws / "arrays" / "tracklet_of.npy")
    flags = np.load(ws / "arrays" / "flags.npy")
    dense = ws / "cache" / "appearance" / "dense"
    p = np.load(dense / "plan.npz")
    manifest = json.loads((dense / "manifest.json").read_text())
    red = (manifest.get("reduced") or {}).get(model)
    vec = np.load(dense / (red["file"] if red else f"{model}.vec.npy"), mmap_mode="r")
    d = p["det"].astype(np.int64)
    ok = np.load(dense / "done" / f"{model}.npy") if (dense / "done" / f"{model}.npy").is_file() else None
    keep = d < len(t)
    if ok is not None and ok.shape == d.shape:
        keep &= ok.astype(bool)
    rows = np.flatnonzero(keep)
    d = d[rows]
    keep2 = (flags[d] & OUT_FLAGS) == 0
    rows, d = rows[keep2], d[keep2]
    x = unit(np.asarray(vec[rows], np.float32))
    tr = tracklet_of[d].astype(np.int64)
    # per tracklet: sum, count, mid time, identity
    order = np.argsort(tr, kind="stable")
    tr_s, x_s, t_s = tr[order], x[order], t[d][order]
    first = np.flatnonzero(np.r_[True, tr_s[1:] != tr_s[:-1]])
    sums = np.add.reduceat(x_s, first, axis=0)
    cnt = np.diff(np.r_[first, len(tr_s)])
    tmid = np.array([np.median(t_s[a:a + n]) for a, n in zip(first, cnt)]) / 10.0
    ids = tr_s[first]
    ident = np.array([tl_ident.get(int(i), -1) if tl_ident.get(int(i)) is not None else -1 for i in ids])
    m = (cnt >= MIN_VEC) & (ident >= 0)
    m &= np.array([ident_nclear.get(int(i), 0) >= MIN_PERSON_CLEAR for i in ident])
    cam = np.array([tl_cam.get(int(i), "?") for i in ids])
    return dict(tracklet=ids[m], sum=sums[m].astype(np.float64), n=cnt[m], t=tmid[m], ident=ident[m], cam=cam[m])


def analyse(dataset, model):
    D = load(dataset, model)
    people = np.unique(D["ident"])
    looks = {}
    for p in people:
        sel = np.flatnonzero(D["ident"] == p)
        if len(sel) < 2:
            looks[int(p)] = dict(kind="single", sep=0.0, share=0.0, order=1.0, n_tl=len(sel))
            continue
        x, w = unit(D["sum"][sel]), D["n"][sel].astype(float)
        g = two_groups(x, w)
        if g is None:
            looks[int(p)] = dict(kind="single", sep=0.0, share=0.0, order=1.0, n_tl=len(sel))
            continue
        lab, c, sep, share = g
        order = time_order(lab, D["t"][sel], w)
        kind = "look_change" if (sep >= SEP and share >= MIN_SHARE and order >= ORDER_BAR) else \
            ("mixed" if sep >= SEP and share >= MIN_SHARE else "one_look")
        # where the change is: the time of the cut
        o = np.argsort(D["t"][sel])
        cams = D["cam"][sel]
        side = [dict(n_tl=int((lab == g).sum()), n_cam=len(set(cams[lab == g])),
                     t0=round(float(D["t"][sel][lab == g].min()) / 60, 1),
                     t1=round(float(D["t"][sel][lab == g].max()) / 60, 1)) for g in (0, 1)]
        clear = kind == "look_change" and all(x["n_tl"] >= 2 and x["n_cam"] >= 2 for x in side)
        looks[int(p)] = dict(kind=kind, sep=round(sep, 3), share=round(share, 3), order=round(order, 3),
                             n_tl=len(sel), n_vec=int(w.sum()), span_min=round(float(np.ptp(D["t"][sel])) / 60, 1),
                             clear=clear, sides=side, labels_in_time="".join("AB"[int(v)] for v in lab[o])[:120])
    # attach test: every person's representation once; the query's own person again without the query
    def reps(sel):
        S, W, T = D["sum"][sel], D["n"][sel].astype(float), D["t"][sel]
        tlm = unit(S)
        r = dict(mean=unit(S.sum(0)), tlm=tlm, S=S, T=T, two=None, ordered=False)
        g = two_groups(tlm, W) if len(sel) >= 2 else None
        if g is not None and g[2] >= SEP and g[3] >= MIN_SHARE:
            r["two"] = g[1]
            r["ordered"] = time_order(g[0], T, W) >= ORDER_BAR
        return r

    def score(r, qv, qt):
        s_mean = float(r["mean"] @ qv)
        s2 = float((r["two"] @ qv).max()) if r["two"] is not None else s_mean
        near = np.abs(r["T"] - qt) <= WIN_S
        return dict(mean=s_mean, maxtl=float((r["tlm"] @ qv).max()), proto2=s2,
                    protoT=s2 if r["ordered"] else s_mean,
                    nearestT=float(unit(r["S"][near].sum(0)) @ qv) if near.any() else s_mean)

    members = {int(p): np.flatnonzero(D["ident"] == p) for p in people}
    full = {p: reps(sel) for p, sel in members.items()}
    res = {k: dict(r1=[], rr=[], true=[], imp=[], changer=[]) for k in ("mean", "proto2", "protoT", "nearestT", "maxtl")}
    for qi in range(len(D["ident"])):
        qp, qv, qt = int(D["ident"][qi]), unit(D["sum"][qi]), D["t"][qi]
        own = members[qp][members[qp] != qi]
        if not len(own):
            continue
        sc = {p: score(full[p] if p != qp else reps(own), qv, qt) for p in members}
        for k in res:
            true = sc[qp][k]
            others = [v[k] for p, v in sc.items() if p != qp]
            if not others:
                continue
            rank = 1 + sum(v > true for v in others)
            res[k]["r1"].append(rank == 1)
            res[k]["rr"].append(1.0 / rank)
            res[k]["true"].append(true)
            res[k]["imp"].append(max(others))
            res[k]["changer"].append(looks[qp]["kind"] == "look_change")
    summary = {}
    for k, r in res.items():
        a = {kk: np.asarray(v) for kk, v in r.items()}
        out = {}
        for name, m in (("all", np.ones(len(a["r1"]), bool)), ("changers", a["changer"]), ("others", ~a["changer"])):
            if not m.any():
                continue
            out[name] = dict(n=int(m.sum()), rank1=round(float(a["r1"][m].mean()), 4),
                             mrr=round(float(a["rr"][m].mean()), 4), auc=round(auc(a["true"][m], a["imp"][m]), 4),
                             true_mean=round(float(a["true"][m].mean()), 4), imp_mean=round(float(a["imp"][m].mean()), 4),
                             margin_mean=round(float((a["true"][m] - a["imp"][m]).mean()), 4))
        summary[k] = out
    return dict(dataset=dataset, model=model, n_people=len(people), n_tracklets=int(len(D["ident"])),
                looks=looks, attach=summary)


def auc(pos, neg):
    """P(a true score beats a best-impostor score), ties half."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    allv = np.r_[pos, neg]
    ranks = allv.argsort().argsort().astype(float) + 1
    # tie-correct
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, ranks)
    ranks = (sums / counts)[inv]
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ds in a.datasets:
        for model in ("recording", "generic"):
            r = analyse(ds, model)
            (out / f"{ds}.{model}.json").write_text(json.dumps(r, indent=1))
            kinds = {}
            for v in r["looks"].values():
                kinds[v["kind"]] = kinds.get(v["kind"], 0) + 1
            print(f"\n== {ds} [{model}] people={r['n_people']} tracklets={r['n_tracklets']} looks={kinds}")
            for k, s in r["attach"].items():
                print(f"  {k:9s} " + "  ".join(f"{n}: n={v['n']} r1={v['rank1']:.3f} auc={v['auc']:.3f} "
                                             f"true={v['true_mean']:.3f} imp={v['imp_mean']:.3f}"
                                             for n, v in s.items()))
            sys.stdout.flush()


if __name__ == "__main__":
    main()

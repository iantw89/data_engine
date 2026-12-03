"""Attach test (leave one tracklet out) with the shipped rule: a person scored by the mean vs by the max over its
looks (appearance.split_looks cores). Read-only, CPU."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).parent))
import measure as m  # noqa: E402
from de2 import appearance as A  # noqa: E402


def reps(D, sel):
    mean = m.unit(D["sum"][sel].sum(0))
    L = A.split_looks(D["tracklet"][sel], D["sum"][sel], D["n"][sel], D["t"][sel], D["t"][sel], D["cam"][sel])
    if not L:
        return mean[None], 1
    pos = {int(t): i for i, t in zip(sel, D["tracklet"][sel])}
    return np.stack([m.unit(D["sum"][[pos[t] for t in l["core"]]].sum(0)) for l in L]), len(L)


for ds in sys.argv[1:]:
    D = m.load(ds, "recording")
    members = {int(p): np.flatnonzero(D["ident"] == p) for p in np.unique(D["ident"])}
    full = {p: reps(D, s) for p, s in members.items()}
    changer = {p for p, (_, n) in full.items() if n > 1}
    out = {k: {"c": [], "o": []} for k in ("mean", "looks")}
    for qi in range(len(D["ident"])):
        qp = int(D["ident"][qi]); qv = m.unit(D["sum"][qi])
        own = members[qp][members[qp] != qi]
        if not len(own) or len(members) < 2:
            continue
        sc = {}
        for p, s in members.items():
            if p == qp:
                c, _ = reps(D, own)
                mean = m.unit(D["sum"][own].sum(0))
            else:
                c, _ = full[p]
                mean = m.unit(D["sum"][s].sum(0))
            sc[p] = (float(mean @ qv), float((c @ qv).max()))
        for j, k in enumerate(("mean", "looks")):
            true = sc[qp][j]; others = [v[j] for p, v in sc.items() if p != qp]
            out[k]["c" if qp in changer else "o"].append((true > max(others), true, max(others)))
    print(ds, "people with looks:", sorted(changer))
    for k, v in out.items():
        print(" ", k, "  ".join(f"{g}: n={len(a)} r1={np.mean([x[0] for x in a]):.3f} imp={np.mean([x[2] for x in a]):.3f}"
                              for g, a in (("with looks", v["c"]), ("others", v["o"])) if a))

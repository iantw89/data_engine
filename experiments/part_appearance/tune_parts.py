"""Choices of the part-colour heuristic, compared on the TUNING half of the golden decisions only.

    python experiments/part_appearance/tune_parts.py

Varies: histogram smoothing, the share of a part's region that must be the person's own, which parts are used
(leave one out, single parts), and equal weights against fitted ones. Queries: every tuning-half decision whose
candidate covers at least 20% of the query box, plus 4,000 of the others. Prints accuracy (two candidates).
Nothing here touches the test half.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import descriptors as D  # noqa: E402
import parts  # noqa: E402
from eval_decisions import load_queries  # noqa: E402


def main() -> None:
    _, scene = common.open_workspace("golden")
    queries = [q for q in load_queries() if q["half"] == 0]
    rng = np.random.default_rng(0)
    hard = [q for q in queries if q["cover"] >= 0.2]
    easy = [q for q in queries if q["cover"] < 0.2]
    easy = [easy[i] for i in rng.choice(len(easy), 4000, replace=False)]
    sets = {"cover>=0.2": hard, "cover>=0.5": [q for q in hard if q["cover"] >= 0.5], "cover<0.2": easy}
    table = D.PartTable(scene, "golden", "occ3d")
    plain = D.PartTable(scene, "golden", "plain")

    def raw(tab, q):
        c = q["camera"]
        hq, sq = tab.hist[c][tab.slot[c][q["row"]]].astype(np.float32), tab.share[c][tab.slot[c][q["row"]]]
        cands = []
        for _, rows in q["candidates"][:2]:
            slots = tab.slot[c][np.array(rows)]
            cands.append((tab.hist[c][slots].astype(np.float32), tab.share[c][slots]))
        return hq, sq, cands

    cache = {name: [(raw(table, q), raw(plain, q)) for q in qs] for name, qs in sets.items()}

    def run(name, *, sigma=0.7, min_share=parts.MIN_SHARE, min_pixels=parts.MIN_PIXELS, weights=None, tab=0, vote=False,
            return_features=False):
        kernel = D.smooth_kernel(sigma)
        right, n, feats = 0.0, 0, []
        for item in cache[name]:
            hq, sq, cands = item[tab]
            vq = (hq.sum(axis=1) >= min_pixels) & (sq >= min_share)
            query = D.pool(hq[None], vq[None], kernel)
            pooled = [D.pool(h, (h.sum(axis=2) >= min_pixels) & (s >= min_share), kernel) for h, s in cands]
            if return_features:
                use = query[1] & pooled[0][1] & pooled[1][1]
                feats.append(np.where(use, D.part_agreement(query[0], pooled[0][0]) - D.part_agreement(query[0], pooled[1][0]), 0.0))
                continue
            s, used = (D.part_vote if vote else D.part_similarity)(query, pooled, weights=weights)
            if used:
                n += 1
                right += 1.0 if s[0] > s[1] else 0.5 if s[0] == s[1] else 0.0
        if return_features:
            return np.array(feats)
        return 100 * right / max(n, 1), n

    def line(label, **kw):
        cells = []
        for name in sets:
            acc, n = run(name, **kw)
            cells.append(f"{name} {acc:.1f} (n={n})")
        print(f"{label:38s}", " | ".join(cells), flush=True)

    print("-- smoothing over neighbouring colour bins (occ3d)")
    for sigma in (0.0, 0.5, 0.7, 1.0, 1.5):
        line(f"sigma {sigma}", sigma=sigma)
    print("-- share of the part region that must be own pixels (occ3d)")
    for share in (0.2, 0.4, 0.6, 0.8):
        line(f"min share {share}", min_share=share)
    print("-- occlusion handling")
    line("plain (keypoints found)", tab=1)
    line("occ3d", tab=0)
    print("-- parts (occ3d)")
    for part in range(parts.N_PARTS):
        w = np.ones(parts.N_PARTS)
        w[part] = 0
        line(f"without {parts.PARTS[part]}", weights=w)
    for part in range(parts.N_PARTS):
        w = np.zeros(parts.N_PARTS)
        w[part] = 1
        line(f"only {parts.PARTS[part]}", weights=w)
    # Fitted weights: logistic regression on the per-part agreement differences (true minus other), symmetrised.
    from scipy.optimize import minimize

    x = np.concatenate([run(name, return_features=True) for name in ("cover>=0.2", "cover<0.2")])
    x = np.concatenate([x, -x])
    y = np.concatenate([np.ones(len(x) // 2), np.zeros(len(x) // 2)])

    def loss(w):
        z = x @ w
        return float(np.mean(np.logaddexp(0, z) - y * z) + 1e-4 * (w ** 2).sum())

    fit = minimize(loss, np.ones(parts.N_PARTS), method="L-BFGS-B", bounds=[(0, None)] * parts.N_PARTS).x
    print("fitted weights (sum of weighted differences, not a weighted mean):", dict(zip(parts.PARTS, np.round(fit, 2))))
    print("-- per-decision pixel vote instead of agreement")
    line("vote", vote=True)


if __name__ == "__main__":
    main()

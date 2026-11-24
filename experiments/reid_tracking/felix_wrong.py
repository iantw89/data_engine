"""Where do felix's "known other" pairs that look alike come from? (diagnosis for felix_joins.py)"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from felix_check import OUT, open_felix


def main() -> None:
    from data_engine.tasks import cluster

    ws, index = open_felix()
    T = len(index)
    v = index.vectors.astype(np.float32)
    means = np.stack([v[index.crops_of(k)].sum(axis=0) for k in range(T)])
    means /= np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)
    sim = means @ means.T
    state = cluster.state_of(ws, index)
    root = np.array([state.find(k) for k in range(T)])
    groups = {r: np.flatnonzero(root == r) for r in np.unique(root)}
    coexist = index.coexist
    explicit = np.zeros((T, T), bool)  # the owner's own "not this person": the two tracks named
    for pair in state.apart:
        a, b = tuple(pair)
        explicit[a, b] = explicit[b, a] = True
    ruled = np.zeros((T, T), bool)
    for pair in state.apart:
        a, b = tuple(pair)
        if root[a] != root[b]:
            ruled[np.ix_(groups[root[a]], groups[root[b]])] = True
            ruled[np.ix_(groups[root[b]], groups[root[a]])] = True
    group_coexist = np.zeros((T, T), bool)
    for r, members in groups.items():
        others = coexist[members].any(axis=0)
        for s, other_members in groups.items():
            if s != r and others[other_members].any():
                group_coexist[np.ix_(members, other_members)] = True
    group_coexist |= group_coexist.T
    upper = np.triu(np.ones((T, T), bool), 1) & ~coexist
    different_root = root[:, None] != root[None, :]
    report = {"joins said but held (the two were tracked at the same time, or called different)": len(state.held),
              "held": [[int(a), int(b), round(float(sim[a, b]), 3), bool(coexist[a, b])] for a, b in state.held][:40]}
    kinds = {"named by the owner (the two tracks themselves)": upper & different_root & explicit,
             "ruled out through the person (another track of the person was named)": upper & different_root & ruled & ~explicit,
             "only: tracked at the time of another track of the person": upper & different_root & group_coexist & ~ruled}
    for name, mask in kinds.items():
        s = sim[mask]
        report[name] = {"pairs": int(mask.sum()), "similarity 50/90/99/max": [round(float(x), 3) for x in np.percentile(s, [50, 90, 99, 100])] if len(s) else None,
                        "at 0.9 or more": int((s >= 0.9).sum()), "at 0.8 or more": int((s >= 0.8).sum())}
    high = upper & different_root & (ruled | group_coexist) & (sim >= 0.9)
    by_people = Counter((int(min(root[a], root[b])), int(max(root[a], root[b]))) for a, b in zip(*np.nonzero(high)))
    report["pairs of people behind the look-alike pairs at 0.9 or more"] = [
        {"people": list(key), "tracks": [int(len(groups[key[0]])), int(len(groups[key[1]]))], "pairs": count,
         "named by the owner": bool(explicit[np.ix_(groups[key[0]], groups[key[1]])].any()),
         "tracks of the two coexisting": int(coexist[np.ix_(groups[key[0]], groups[key[1]])].sum())}
        for key, count in by_people.most_common(15)]
    report["people pairs behind them"] = len(by_people)
    # direct coexistence: how alike are two tracks that are tracked at the same time?
    direct = np.triu(coexist, 1)
    report["tracked at the same time (direct)"] = {"pairs": int(direct.sum()),
                                                   "similarity 50/90/99/max": [round(float(x), 3) for x in np.percentile(sim[direct], [50, 90, 99, 100])],
                                                   "at 0.8 or more": int((sim[direct] >= 0.8).sum())}
    (OUT / "felix_wrong.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

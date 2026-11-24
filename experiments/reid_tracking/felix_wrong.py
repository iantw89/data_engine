"""Where do felix's pairs of different people that look alike come from? (diagnosis for felix_joins.py)

    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\reid_check\\felix_site.json
    python experiments/reid_tracking/felix_wrong.py

Three kinds of "known other": named by the owner (the two tracks themselves), ruled out through the person, and
only tracked at the time of another track of the person. And the joins the owner said but that were held because the
two people are tracked at the same time (``State.held``): those people are left out of ``felix_joins.py``.
"""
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
    ruled = np.zeros((T, T), bool)
    for pair in state.apart:
        a, b = tuple(pair)
        explicit[a, b] = explicit[b, a] = True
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
    contested = np.zeros((T, T), bool)
    for a, b in state.held:
        if root[a] != root[b]:
            contested[np.ix_(groups[root[a]], groups[root[b]])] = True
            contested[np.ix_(groups[root[b]], groups[root[a]])] = True
    upper = np.triu(np.ones((T, T), bool), 1) & ~coexist
    different_root = root[:, None] != root[None, :]
    report = {"joins said but held (the two were tracked at the same time, or called different)": len(state.held),
              "pairs of people with a held join": len({(int(min(root[a], root[b])), int(max(root[a], root[b]))) for a, b in state.held if root[a] != root[b]}),
              "held joins inside one person by now": int(sum(root[a] == root[b] for a, b in state.held))}
    kinds = {"named by the owner (the two tracks themselves)": upper & different_root & explicit,
             "ruled out through the person (another track of the person was named)": upper & different_root & ruled & ~explicit,
             "only: tracked at the time of another track of the person": upper & different_root & group_coexist & ~ruled}
    for name, mask in kinds.items():
        for label, m in (("all", mask), ("without the people with a held join", mask & ~contested)):
            s = sim[m]
            report[f"{name}; {label}"] = {"pairs": int(m.sum()),
                                          "similarity 50/90/99/max": [round(float(x), 3) for x in np.percentile(s, [50, 90, 99, 100])] if len(s) else None,
                                          "at 0.95 or more": int((s >= 0.95).sum()), "at 0.9 or more": int((s >= 0.9).sum()),
                                          "at 0.8 or more": int((s >= 0.8).sum())}
    for label, extra in (("all", np.ones((T, T), bool)), ("without the people with a held join", ~contested)):
        high = upper & different_root & (ruled | group_coexist) & (sim >= 0.9) & extra
        by_people = Counter((int(min(root[a], root[b])), int(max(root[a], root[b]))) for a, b in zip(*np.nonzero(high)))
        report[f"look-alike pairs at 0.9 or more; {label}"] = {
            "pairs": int(high.sum()), "pairs of people": len(by_people),
            "by pair of people": [{"people": list(key), "tracks": [int(len(groups[key[0]])), int(len(groups[key[1]]))], "pairs": count,
                                   "named by the owner": bool(explicit[np.ix_(groups[key[0]], groups[key[1]])].any()),
                                   "tracks of the two tracked at the same time": int(coexist[np.ix_(groups[key[0]], groups[key[1]])].sum())}
                                  for key, count in by_people.most_common(15)]}
    direct = np.triu(coexist, 1)
    report["tracked at the same time (the two tracks themselves)"] = {
        "pairs": int(direct.sum()), "similarity 50/90/99/max": [round(float(x), 3) for x in np.percentile(sim[direct], [50, 90, 99, 100])],
        "at 0.9 or more": int((sim[direct] >= 0.9).sum()), "at 0.8 or more": int((sim[direct] >= 0.8).sum())}
    (OUT / "felix_wrong.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

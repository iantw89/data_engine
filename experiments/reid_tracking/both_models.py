"""A join that needs BOTH models: the recording's own model and the generic one.

    python experiments/reid_tracking/both_models.py golden     (DATA_ENGINE_CONFIG: any site file with the live data root)
    python experiments/reid_tracking/both_models.py felix      (DATA_ENGINE_CONFIG: reid_check/felix_site.json)

The recording's model is only taught to separate people who are tracked at the same time; a join across a gap
decides about the other pairs. On golden the engine-trained model's only wrong joins at 0.95 are one pair of people
(reference persons 14 and 16 - whose tracks do overlap for 5 s: look-alikes, or one person labelled twice; not
established). The generic model was not trained on the recording's tracks; it is merely weaker.
So: recording's model at ``a`` or more AND generic model at ``g`` or more. Right / wrong pairs for a grid.
"""
from __future__ import annotations

import json
import sys

import numpy as np

OUT_NAME = "both_models_{}.json"


def grid(own: np.ndarray, generic: np.ndarray, same: np.ndarray, other: np.ndarray, merges=None) -> list[dict]:
    rows = []
    for a in (0.95, 0.9, 0.85):
        for g in (None, 0.5, 0.6, 0.7, 0.8):
            fired = (own >= a) & ((generic >= g) if g is not None else True)
            row = {"recording's model at least": a, "generic at least": g, "right": int((fired & same).sum()), "wrong": int((fired & other).sum()),
                   "recall": round(float((fired & same).sum() / max(same.sum(), 1)), 3)}
            if merges is not None:
                row["joins of the owner"] = merges(fired)
            rows.append(row)
    return rows


def golden() -> None:
    import common
    import tracklets as tr
    from data_engine.evaluation import load_reference

    out = common.SCRATCH.parent / "reid_check"
    ws, scene = common.open_golden()
    picked, slot_of = common.slots(scene)
    person, valid = np.load(out / "person.npy"), common.valid_slots()
    reference = load_reference(scene, common.LABELS, common.GOLDEN.split("@")[0])
    t_of = np.concatenate([camera.t[picked[picked[:, 0] == camera.index, 1]] for camera in scene.cameras])
    report = {}

    def means(name, groups):
        vectors = common.embeddings(name)
        found = []
        for s in groups:
            s = s[person[s] >= 0]
            v = np.asarray(vectors[np.sort(s[np.linspace(0, len(s) - 1, min(len(s), 60)).astype(int)])], np.float32).sum(axis=0)
            found.append(v / max(float(np.linalg.norm(v)), 1e-12))
        return np.stack(found)

    # person-minutes
    slots = np.flatnonzero((person >= 0) & valid)
    key = person[slots].astype(np.int64) * 1000 + t_of[slots] // 600
    order = np.argsort(key, kind="stable")
    slots, key = slots[order], key[order]
    blocks = [slots[b] for b in np.split(np.arange(len(slots)), np.flatnonzero(np.diff(key)) + 1) if len(b) >= 5]
    who = np.array([int(person[b[0]]) for b in blocks])
    segment = np.array([int(t_of[b[0]] // 600) for b in blocks])
    usable = np.triu(np.ones((len(blocks), len(blocks)), bool), 1) & (segment[:, None] != segment[None, :])
    same = usable & (who[:, None] == who[None, :])
    own, generic = means("own_blank", blocks), means("general_blank", blocks)
    report["person-minutes, whole recording"] = grid(own @ own.T, generic @ generic.T, same, usable & ~same)
    # tracklets
    units = []
    for camera in scene.cameras:
        with np.load(tr.directory("adopted/full") / f"{camera.camera}.npz") as data:
            unit = data["tracklet"]
        label = reference.person[camera.index]
        rows = np.flatnonzero((unit >= 0) & (slot_of[camera.index] >= 0) & (camera.t >= 0))
        rows = rows[valid[slot_of[camera.index][rows]]]
        order = rows[np.argsort(unit[rows], kind="stable")]
        for block in np.split(order, np.flatnonzero(np.diff(unit[order])) + 1):
            labelled = label[block][label[block] >= 0]
            if len(labelled) < 5:
                continue
            people, counts = np.unique(labelled, return_counts=True)
            if counts.max() < 0.9 * len(labelled):
                continue
            units.append((slot_of[camera.index][block], int(people[np.argmax(counts)]), int(camera.t[block].min()), int(camera.t[block].max())))
    who = np.array([u[1] for u in units])
    first, last = np.array([u[2] for u in units]), np.array([u[3] for u in units])
    usable = np.triu(np.ones((len(units), len(units)), bool), 1) & ((first[:, None] - last[None, :] >= 100) | (first[None, :] - last[:, None] >= 100))
    same = usable & (who[:, None] == who[None, :])
    own, generic = means("own_blank", [u[0] for u in units]), means("general_blank", [u[0] for u in units])
    report["tracklets, whole recording"] = grid(own @ own.T, generic @ generic.T, same, usable & ~same)
    (out / OUT_NAME.format("golden")).write_text(json.dumps(report, indent=1), encoding="utf-8")
    show(report)


def felix() -> None:
    from felix_check import OUT, open_felix

    from data_engine.tasks import cluster

    ws, index = open_felix()
    with np.load(OUT / "felix_vectors.npz") as data:
        generic_vectors = data["generic_blank"].astype(np.float32)
    T = len(index)

    def track_sim(v):
        m = np.stack([v[index.crops_of(k)].sum(axis=0) for k in range(T)])
        m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
        return m @ m.T

    own, generic = track_sim(index.vectors.astype(np.float32)), track_sim(generic_vectors)
    state = cluster.state_of(ws, index)
    root = np.array([state.find(k) for k in range(T)])
    groups = {r: np.flatnonzero(root == r) for r in np.unique(root)}
    coexist = index.coexist
    known = np.zeros((T, T), bool)
    contested = np.zeros((T, T), bool)
    for r, members in groups.items():
        others = coexist[members].any(axis=0)
        for s, other_members in groups.items():
            if s != r and others[other_members].any():
                known[np.ix_(members, other_members)] = known[np.ix_(other_members, members)] = True
    for pair in state.apart:
        a, b = tuple(pair)
        if root[a] != root[b]:
            known[np.ix_(groups[root[a]], groups[root[b]])] = known[np.ix_(groups[root[b]], groups[root[a]])] = True
    for a, b in state.held:
        if root[a] != root[b]:
            contested[np.ix_(groups[root[a]], groups[root[b]])] = contested[np.ix_(groups[root[b]], groups[root[a]])] = True
    upper = np.triu(np.ones((T, T), bool), 1) & ~coexist
    same = upper & (root[:, None] == root[None, :])
    other = upper & (root[:, None] != root[None, :]) & known & ~contested

    def merges(mask):
        parent = list(range(T))

        def find(k):
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k
        for a, b in zip(*np.nonzero(mask & same)):
            parent[find(int(a))] = find(int(b))
        return T - len({find(k) for k in range(T)})

    report = {"felix, pairs of tracks never tracked at the same time": grid(own, generic, same, other, merges),
              "same pairs": int(same.sum()), "known other pairs": int(other.sum()), "joins the owner made": int(sum(len(m) - 1 for m in groups.values()))}
    (OUT / OUT_NAME.format("felix")).write_text(json.dumps(report, indent=1), encoding="utf-8")
    show(report)


def show(report: dict) -> None:
    for key, value in report.items():
        print(key if isinstance(value, list) else f"{key}: {value}")
        for row in value if isinstance(value, list) else []:
            print("   ", json.dumps(row))


if __name__ == "__main__":
    {"golden": golden, "felix": felix}[sys.argv[1]]()

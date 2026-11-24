"""Which people does golden's engine-trained model confuse, and did the engine's own tracks teach it to?

    python experiments/reid_tracking/golden_own_wrong.py

The model of ``golden_own.py`` was trained on round 8's identities. Where that round put two people into one identity
(a mixed track), the model was told they are one person. This lists the pairs of people behind the model's wrong
pairs of person-minutes at similarity 0.9 or more, and for each pair how many reference observations of both lie in
one identity of round 8 (the live workspace's solution, read only).
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

import common

OUT = common.SCRATCH.parent / "reid_check"


def main() -> None:
    ws, scene = common.open_golden()
    picked, slot_of = common.slots(scene)
    person = np.load(OUT / "person.npy")
    valid = common.valid_slots()
    t_of = np.concatenate([camera.t[picked[picked[:, 0] == camera.index, 1]] for camera in scene.cameras])
    with np.load(ws.path("rounds", "r008", "solution.npz")) as solution:
        identity = np.concatenate([solution[f"identity_{camera.camera}"][picked[picked[:, 0] == camera.index, 1]] for camera in scene.cameras])
    labelled = np.flatnonzero((person >= 0) & (identity >= 0))
    shared = Counter()  # (person a, person b) -> the smaller of the two people's observations in one identity, summed
    mixed = []
    for ident in np.unique(identity[labelled]):
        people, counts = np.unique(person[labelled[identity[labelled] == ident]], return_counts=True)
        if (counts >= 3).sum() >= 2:
            mixed.append({"identity": int(ident), "people": {int(p): int(c) for p, c in zip(people, counts) if c >= 3}})
        for i in range(len(people)):
            for j in range(i + 1, len(people)):
                shared[(int(people[i]), int(people[j]))] += int(min(counts[i], counts[j]))
    slots = np.flatnonzero((person >= 0) & valid)
    key = person[slots].astype(np.int64) * 1000 + t_of[slots] // 600
    order = np.argsort(key, kind="stable")
    slots, key = slots[order], key[order]
    blocks = [slots[b] for b in np.split(np.arange(len(slots)), np.flatnonzero(np.diff(key)) + 1) if len(b) >= 5]
    who = np.array([int(person[b[0]]) for b in blocks])
    segment = np.array([int(t_of[b[0]] // 600) for b in blocks])
    report = {"identities of round 8 with 3 or more observations of two people": mixed}
    for name in ("own_blank", "g0_blank", "general_blank"):
        vectors = common.embeddings(name)
        means = []
        for b in blocks:
            v = np.asarray(vectors[np.sort(b[np.linspace(0, len(b) - 1, min(len(b), 60)).astype(int)])], np.float32).sum(axis=0)
            means.append(v / max(float(np.linalg.norm(v)), 1e-12))
        sim = np.stack(means) @ np.stack(means).T
        usable = np.triu(np.ones((len(blocks), len(blocks)), bool), 1) & (segment[:, None] != segment[None, :]) & (who[:, None] != who[None, :])
        entry = {}
        for threshold in (0.95, 0.9):
            pairs = Counter((int(min(who[a], who[b])), int(max(who[a], who[b]))) for a, b in zip(*np.nonzero(usable & (sim >= threshold))))
            entry[f"wrong pairs at {threshold} or more"] = {
                "pairs": int(sum(pairs.values())), "pairs of people": len(pairs),
                "by pair of people": [{"people": list(k), "pairs": c, "observations of both in one identity of round 8": shared.get(k, 0)}
                                      for k, c in pairs.most_common()]}
        report[name] = entry
    (OUT / "golden_own_wrong.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

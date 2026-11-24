"""Joining and cutting by appearance on golden, against the reference (2026-11-23 check; CPU).

    python experiments/reid_tracking/golden_joins.py joins
    python experiments/reid_tracking/golden_joins.py cuts

``joins``: would a similarity threshold join the right units across a gap? Two kinds of unit:
  * the adopted tracker's tracklets (one camera; 5 or more reference observations, 90% of them one person) - what
    the engine has before a solve; pairs whose times do not overlap and are 10 s or more apart;
  * a reference person's minute (all cameras; the mean of that person's observations in a 60 s segment) - a clean,
    long track; pairs of different segments.
A unit's vector is the mean of its detections' vectors. Reported per embedding set, for the whole recording and
for the second half only (t >= 3054: frames the fine-tuned model "g0" has not seen - the PEOPLE it has seen, with
the reference's identities): AUC, precision and recall by threshold, and the recall at the threshold above the most
alike pair of different people - chosen on half of the people and tried on the other half.

``cuts``: does a unit that mixes two people look like it? For every raw tracker id and every tracklet of the adopted
tracker with 6 or more embedded detections: the lowest similarity between the mean of what comes before and the
mean of what comes after a point in time (3 or more detections on each side). Mixed (reference): 3 or more
observations of a person who is not the unit's majority. Reported: AUC (a pure unit scores higher than a mixed one),
and at the thresholds that flag 1% / 5% of the pure units, how many mixed ones are caught.
"""
from __future__ import annotations

import json
import sys

import numpy as np

import common
import tracklets as tr
from data_engine.reid import roc_auc

OUT = common.SCRATCH.parent / "reid_check"
SETS = tuple(name for name in ("general_blank", "g0_blank", "own_blank")  # own_blank: golden_own.py (labelled detections only)
             if (common.SCRATCH / "emb" / f"{name}.npy").is_file())


def load():
    ws, scene = common.open_golden()
    picked, slot_of = common.slots(scene)
    return scene, picked, slot_of, np.load(OUT / "person.npy"), common.valid_slots()


def unit_mean(vectors, slots: np.ndarray) -> np.ndarray:
    v = np.asarray(vectors[np.sort(slots)], np.float32).sum(axis=0)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def operating(sim: np.ndarray, same: np.ndarray, usable: np.ndarray, who: np.ndarray, rng) -> dict:
    """``usable``: pairs (upper triangle) that may be joined at all; ``who``: person of each unit."""
    pos, neg = sim[usable & same], sim[usable & ~same]
    result = {"same_pairs": int(len(pos)), "other_pairs": int(len(neg)), "auc": round(float(roc_auc(pos.astype(np.float64), neg.astype(np.float64))), 4)}
    result["by threshold"] = [{"threshold": th, "right": int((pos >= th).sum()), "wrong": int((neg >= th).sum()),
                               "precision": round(float((pos >= th).sum() / max((pos >= th).sum() + (neg >= th).sum(), 1)), 4),
                               "recall": round(float((pos >= th).mean()), 3)} for th in (0.95, 0.9, 0.85, 0.8, 0.7, 0.6)]
    top = float(neg.max())
    result["no wrong join: threshold / recall"] = [round(top, 3), round(float((pos > top).mean()), 3), int((pos > top).sum())]
    people = np.unique(who)
    wrong = right = total = bad_splits = 0
    for _ in range(300):
        train = rng.choice(people, len(people) // 2, replace=False)
        in_train = np.isin(who, train)
        a, b = in_train[:, None] & in_train[None, :], ~in_train[:, None] & ~in_train[None, :]
        if not (usable & ~same & a).any() or not (usable & same & b).any():
            continue
        th = float(sim[usable & ~same & a].max())
        w, r = int((sim[usable & ~same & b] > th).sum()), int((sim[usable & same & b] > th).sum())
        wrong, right, total, bad_splits = wrong + w, right + r, total + int((usable & same & b).sum()), bad_splits + int(w > 0)
    result["threshold from half of the people, tried on the other half (300 splits)"] = {
        "recall": round(right / max(total, 1), 3), "wrong joins per 1000 joins": round(1000 * wrong / max(wrong + right, 1), 2),
        "splits with a wrong join": round(bad_splits / 300, 3)}
    return result


def joins() -> None:
    from data_engine.evaluation import load_reference

    scene, picked, slot_of, person, valid = load()
    reference = load_reference(scene, common.LABELS, common.GOLDEN.split("@")[0])
    rng = np.random.default_rng(0)
    report = {}
    # --- the adopted tracker's tracklets
    units = []  # (camera, slots, person, first t, last t)
    for camera in scene.cameras:
        with np.load(tr.directory("adopted/full") / f"{camera.camera}.npz") as data:
            unit = data["tracklet"]
        who = reference.person[camera.index]
        rows = np.flatnonzero((unit >= 0) & (slot_of[camera.index] >= 0) & (camera.t >= 0))
        rows = rows[valid[slot_of[camera.index][rows]]]
        order = rows[np.argsort(unit[rows], kind="stable")]
        for block in np.split(order, np.flatnonzero(np.diff(unit[order])) + 1):
            labelled = who[block][who[block] >= 0]
            if len(labelled) < 5:
                continue
            people, counts = np.unique(labelled, return_counts=True)
            if counts.max() < 0.9 * len(labelled):
                continue
            units.append((camera.index, slot_of[camera.index][block], int(people[np.argmax(counts)]),
                          int(camera.t[block].min()), int(camera.t[block].max())))
    who = np.array([u[2] for u in units])
    first, last = np.array([u[3] for u in units]), np.array([u[4] for u in units])
    apart = (first[:, None] - last[None, :] >= 100) | (first[None, :] - last[:, None] >= 100)
    upper = np.triu(np.ones((len(units), len(units)), bool), 1)
    same = who[:, None] == who[None, :]
    for name in SETS:
        vectors = common.embeddings(name)
        if name == "own_blank":  # vectors for the reference-labelled detections only
            held = [u[1][person[u[1]] >= 0] for u in units]
        else:
            held = [u[1] for u in units]
        means = np.stack([unit_mean(vectors, s[np.linspace(0, len(s) - 1, min(len(s), 40)).astype(int)]) for s in held])
        sim = means @ means.T
        for scope, inside in (("whole recording", np.ones(len(units), bool)), ("second half", first >= common.HALF)):
            usable = upper & apart & inside[:, None] & inside[None, :]
            report[f"tracklets, {name}, {scope}"] = {"units": int(inside.sum()), **operating(sim, same, usable, who, rng)}
            print(f"tracklets, {name}, {scope}", json.dumps(report[f"tracklets, {name}, {scope}"]), flush=True)
    # --- a reference person's minute
    t_of = np.concatenate([camera.t[picked[picked[:, 0] == camera.index, 1]] for camera in scene.cameras])
    slots = np.flatnonzero((person >= 0) & valid)
    key = person[slots].astype(np.int64) * 1000 + t_of[slots] // 600
    order = np.argsort(key, kind="stable")
    slots, key = slots[order], key[order]
    blocks = [slots[b] for b in np.split(np.arange(len(slots)), np.flatnonzero(np.diff(key)) + 1) if len(b) >= 5]
    who = np.array([int(person[b[0]]) for b in blocks])
    segment = np.array([int(t_of[b[0]] // 600) for b in blocks])
    upper = np.triu(np.ones((len(blocks), len(blocks)), bool), 1)
    same = who[:, None] == who[None, :]
    for name in SETS:
        vectors = common.embeddings(name)
        means = np.stack([unit_mean(vectors, b[np.linspace(0, len(b) - 1, min(len(b), 60)).astype(int)]) for b in blocks])
        sim = means @ means.T
        for scope, inside in (("whole recording", np.ones(len(blocks), bool)), ("second half", segment * 600 >= common.HALF)):
            usable = upper & (segment[:, None] != segment[None, :]) & inside[:, None] & inside[None, :]
            report[f"person-minutes, {name}, {scope}"] = {"units": int(inside.sum()), **operating(sim, same, usable, who, rng)}
            print(f"person-minutes, {name}, {scope}", json.dumps(report[f"person-minutes, {name}, {scope}"]), flush=True)
    (OUT / "golden_joins.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


def cuts() -> None:
    from data_engine.evaluation import load_reference

    scene, picked, slot_of, person, valid = load()
    reference = load_reference(scene, common.LABELS, common.GOLDEN.split("@")[0])
    report = {}
    sets = [name for name in SETS if name != "own_blank"]  # needs a vector for every detection of a unit
    for level in ("tracker", "tracklet"):
        units = []  # (slots in time order, mixed, first t)
        for camera in scene.cameras:
            with np.load(tr.directory("adopted/full") / f"{camera.camera}.npz") as data:
                unit = data[level]
            who = reference.person[camera.index]
            rows = np.flatnonzero((unit >= 0) & (slot_of[camera.index] >= 0) & (camera.t >= 0))
            rows = rows[valid[slot_of[camera.index][rows]]]
            order = rows[np.lexsort((camera.t[rows], unit[rows]))]
            for block in np.split(order, np.flatnonzero(np.diff(unit[order])) + 1):
                labelled = who[block][who[block] >= 0]
                if len(block) < 6 or len(labelled) < 3:
                    continue
                counts = np.sort(np.unique(labelled, return_counts=True)[1])[:-1]
                units.append((slot_of[camera.index][block], bool((counts >= 3).any()), int(camera.t[block].min())))
        mixed = np.array([u[1] for u in units])
        first = np.array([u[2] for u in units])
        for name in sets:
            vectors = common.embeddings(name)
            lowest = np.zeros(len(units))
            for k, (slots, _, _) in enumerate(units):
                chosen = slots[np.linspace(0, len(slots) - 1, min(len(slots), 80)).astype(int)]
                v = np.asarray(vectors[np.sort(chosen)], np.float32)[np.argsort(np.argsort(chosen))]
                total = v.cumsum(axis=0)
                best = 1.0
                for cut in range(3, len(v) - 2):
                    left, right = total[cut - 1], total[-1] - total[cut - 1]
                    best = min(best, float(left @ right / max(np.linalg.norm(left) * np.linalg.norm(right), 1e-12)))
                lowest[k] = best
            for scope, inside in (("whole recording", np.ones(len(units), bool)), ("second half", first >= common.HALF)):
                pure, bad = lowest[inside & ~mixed], lowest[inside & mixed]
                entry = {"units": int(inside.sum()), "mixed": int(len(bad)),
                         "auc (a pure unit scores higher)": round(float(roc_auc(pure.astype(np.float64), bad.astype(np.float64))), 4) if len(bad) else None,
                         "pure units: 1% / 5% / median": [round(float(x), 3) for x in np.percentile(pure, [1, 5, 50])],
                         "mixed units: 25% / median / 75%": [round(float(x), 3) for x in np.percentile(bad, [25, 50, 75])] if len(bad) else None}
                for share in (1, 5, 10):
                    th = float(np.percentile(pure, share))
                    entry[f"flagging {share}% of the pure units ({int((pure < th).sum())}): mixed caught"] = int((bad < th).sum())
                entry["mixed units below every pure unit"] = int((bad < pure.min()).sum()) if len(bad) else 0
                report[f"{level}, {name}, {scope}"] = entry
                print(f"{level}, {name}, {scope}", json.dumps(entry), flush=True)
    (OUT / "golden_cuts.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"joins": joins, "cuts": cuts}[sys.argv[1]]()

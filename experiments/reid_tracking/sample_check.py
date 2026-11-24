"""Is "the fine-tuned model is not better" a small-sample artefact? Golden, with intervals (2026-11-23 check; CPU).

    python experiments/reid_tracking/sample_check.py tracklets   # the tracklet comparison of REPORT.md, bootstrapped
    python experiments/reid_tracking/sample_check.py gaps        # re-identification across gaps of a minute and more

``tracklets``: mixed tracklets and impure observations of the variants REPORT.md compared (both scored windows
summed), with a block bootstrap - over the 17 people (a tracklet belongs to its majority person) and over 30 s blocks
of time (a tracklet belongs to the block of its middle) - of each variant and of the paired differences.

``gaps``: the question a tracker does not ask. Every person's reference observations in one camera, cut into 10 s
chunks (3 or more observations with a vector); a chunk's vector is the mean. For a query chunk, the gallery is every
chunk at least 60 s away in time (any camera): is a chunk of the same person the most alike (rank 1), and how
well are same-person chunks ranked above the others (AUC)? Reported for the whole recording and for the second
half only (queries and gallery at t >= 3054: the half the fine-tuned model "g0" has not seen), with a bootstrap
over people.
"""
from __future__ import annotations

import json
import sys

import numpy as np

import common
import tracklets as tr

OUT = common.SCRATCH.parent / "reid_check"
BLOCK = 300  # sync instants (30 s)
PAIRS = (("adopted", None), ("general_blank", "default"), ("g0_blank", "default"),
         ("general_blank", "prox0.1_app0.7"), ("g0_blank", "prox0.1_app0.7"))


def name_of(features: str, setting: str | None, window: str) -> str:
    if features == "adopted" or setting == "default":
        return f"{features}/{window}"
    return f"{features}/{window}/{setting}"


def tracklet_units(scene, reference, name: str, window: str):
    """Per tracklet of the variant that holds reference observations: (majority person, time block, mixed, impure)."""
    rows = []
    for camera in scene.cameras:
        with np.load(tr.directory(name) / f"{camera.camera}.npz") as data:
            unit = data["tracklet"]
        person = reference.person[camera.index]
        use = np.flatnonzero((person >= 0) & tr.in_window(camera, window) & (unit >= 0))
        order = use[np.argsort(unit[use], kind="stable")]
        for block in np.split(order, np.flatnonzero(np.diff(unit[order])) + 1):
            if not len(block):
                continue
            people, counts = np.unique(person[block], return_counts=True)
            minor = np.sort(counts)[:-1]
            rows.append((int(people[np.argmax(counts)]), int(np.median(camera.t[block])) // BLOCK,
                         int((minor >= 3).any()), int(minor.sum())))
    return np.array(rows, np.int64).reshape(-1, 4)


def tracklets_bootstrap() -> None:
    from data_engine.evaluation import load_reference

    ws, scene = common.open_golden()
    reference = load_reference(scene, common.LABELS, common.GOLDEN.split("@")[0])
    units = {}
    for features, setting in PAIRS:
        parts = [tracklet_units(scene, reference, name_of(features, setting, window), window) for window in ("first", "second")]
        parts[1][:, 1] += 1000  # the windows are scored separately: their time blocks stay apart
        units[f"{features} {setting or ''}".strip()] = np.concatenate(parts)
    people = np.unique(np.concatenate([u[:, 0] for u in units.values()]))
    blocks = np.unique(np.concatenate([u[:, 1] for u in units.values()]))
    rng = np.random.default_rng(0)
    report = {"people": int(len(people)), "time_blocks_of_30_s": int(len(blocks))}
    for by, column, values in (("people", 0, people), ("time blocks", 1, blocks)):
        # totals per resampling unit, then draws are weighted sums
        totals = {name: np.array([[u[u[:, column] == v, 2].sum(), u[u[:, column] == v, 3].sum()] for v in values])
                  for name, u in units.items()}
        draws = rng.integers(0, len(values), (10000, len(values)))
        boot = {name: t[draws].sum(axis=1) for name, t in totals.items()}  # (draws, 2)
        section = {}
        for name, t in totals.items():
            section[name] = {"mixed": [int(t[:, 0].sum())] + [int(x) for x in np.percentile(boot[name][:, 0], [2.5, 97.5])],
                             "impure": [int(t[:, 1].sum())] + [int(x) for x in np.percentile(boot[name][:, 1], [2.5, 97.5])]}
        for a, b in (("general_blank prox0.1_app0.7", "adopted"), ("g0_blank prox0.1_app0.7", "adopted"),
                     ("g0_blank prox0.1_app0.7", "general_blank prox0.1_app0.7"), ("g0_blank default", "general_blank default"),
                     ("general_blank default", "adopted")):
            diff = boot[a] - boot[b]
            point = totals[a].sum(axis=0) - totals[b].sum(axis=0)
            section[f"{a} minus {b}"] = {
                "mixed": [int(point[0])] + [int(x) for x in np.percentile(diff[:, 0], [2.5, 97.5])] + [f"below 0 in {float((diff[:, 0] < 0).mean()):.3f} of draws"],
                "impure": [int(point[1])] + [int(x) for x in np.percentile(diff[:, 1], [2.5, 97.5])] + [f"below 0 in {float((diff[:, 1] < 0).mean()):.3f} of draws"]}
        # how concentrated the impure observations are
        t = totals["adopted"][:, 1]
        section["share of the adopted variant's impure observations in its worst unit / worst three"] = [
            round(float(np.sort(t)[-1] / max(1, t.sum())), 3), round(float(np.sort(t)[-3:].sum() / max(1, t.sum())), 3)]
        report[f"bootstrap over {by}"] = section
    (OUT / "sample_tracklets.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


def gaps() -> None:
    ws, scene = common.open_golden()
    picked, slot_of = common.slots(scene)
    person = np.load(OUT / "person.npy")
    valid = common.valid_slots()
    t_of = np.concatenate([camera.t[picked[picked[:, 0] == camera.index, 1]] for camera in scene.cameras])
    report = {}
    rng = np.random.default_rng(0)
    for scope, lowest in (("whole recording", 0), ("second half only", common.HALF)):
        chunks, table = {}, {}
        for name in ("general_blank", "g0_blank", "general_plain", "own_blank"):
            if not (common.SCRATCH / "emb" / f"{name}.npy").is_file():  # own_blank: golden_own.py
                continue
            vectors = common.embeddings(name)
            slots = np.flatnonzero((person >= 0) & valid & (t_of >= lowest))
            slots = slots[np.abs(np.asarray(vectors[slots, :8], np.float32)).sum(axis=1) > 0]  # the plain set is partial
            key = person[slots].astype(np.int64) * 10_000_000 + picked[slots, 0] * 1_000_000 + t_of[slots] // 100
            order = np.argsort(key, kind="stable")
            slots, key = slots[order], key[order]
            means, who, when = [], [], []
            for block in np.split(np.arange(len(slots)), np.flatnonzero(np.diff(key)) + 1):
                if len(block) < 3:
                    continue
                v = np.asarray(vectors[slots[block]], np.float32).sum(axis=0)
                means.append(v / max(float(np.linalg.norm(v)), 1e-12))
                who.append(int(person[slots[block[0]]]))
                when.append(int(np.median(t_of[slots[block]])))
            means, who, when = np.stack(means), np.array(who), np.array(when)
            sim = means @ means.T
            far = np.abs(when[:, None] - when[None, :]) >= 600
            same = who[:, None] == who[None, :]
            per_person: dict[int, list] = {}
            for q in range(len(who)):
                positive, negative = sim[q][far[q] & same[q]], sim[q][far[q] & ~same[q]]
                if not len(positive) or not len(negative):
                    continue
                from data_engine.reid import roc_auc
                per_person.setdefault(int(who[q]), []).append(
                    (float(positive.max() > negative.max()), float(roc_auc(positive.astype(np.float64), negative.astype(np.float64)))))
            table[name] = per_person
            chunks[name] = int(len(who))
        section = {"chunks": chunks}
        for column, label in ((0, "rank 1 is the same person"), (1, "auc")):
            for name, per_person in table.items():
                people = sorted(per_person)
                draws = rng.integers(0, len(people), (4000, len(people)))
                mean_of = lambda chosen: float(np.mean([v[column] for p in chosen for v in per_person[people[p]]]))  # noqa: E731
                boot = np.array([mean_of(draw) for draw in draws[:2000]])
                section.setdefault(label, {})[name] = [round(mean_of(range(len(people))), 4)] + [round(float(x), 4) for x in np.percentile(boot, [2.5, 97.5])] \
                    + [f"{len(people)} people, {sum(len(v) for v in per_person.values())} queries"]
            # paired: the same people drawn for both models
            for first, second in (("g0_blank", "general_blank"), ("own_blank", "general_blank"), ("g0_blank", "own_blank")):
                if first not in table or second not in table:
                    continue
                a, b = table[first], table[second]
                people = sorted(set(a) & set(b))
                draws = rng.integers(0, len(people), (2000, len(people)))
                diff = np.array([np.mean([v[column] for p in draw for v in a[people[p]]]) - np.mean([v[column] for p in draw for v in b[people[p]]])
                                 for draw in draws])
                point = np.mean([v[column] for p in people for v in a[p]]) - np.mean([v[column] for p in people for v in b[p]])
                section[label][f"{first} minus {second}"] = [round(float(point), 4)] + [round(float(x), 4) for x in np.percentile(diff, [2.5, 97.5])] \
                    + [f"the first better in {float((diff > 0).mean()):.3f} of draws"]
        report[scope] = section
        print(scope, json.dumps(section, indent=1), flush=True)
    (OUT / "sample_gaps.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"tracklets": tracklets_bootstrap, "gaps": gaps}[sys.argv[1]]()

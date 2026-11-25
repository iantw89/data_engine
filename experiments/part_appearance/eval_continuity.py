"""Evaluation 2 (golden): where does a single-camera tracklet change person?

    python experiments/part_appearance/eval_continuity.py [--ids tracklet|tracker] [--k 3] [--reach 20] [--only kpr]

Tracklets are the engine's single-camera tracklets (``tracklet`` in ``tracklets/<camera>.npz``: BoT-SORT ids, cut at
gaps and jumps; ``--ids tracker``: the raw tracker ids, which also join detections across long gaps), on the
labelled frames (2 Hz). Truth: the golden reference person of each detection. A *change* is a place where the
reference person changes and both runs are at least 3 detections (1.5 s) long; the true boundary is anywhere
between the last labelled detection of the first person and the first labelled detection of the second.

Two measurements on the test half (changes after 300 s; thresholds are set on the first 300 s):

A. Localisation - the engine's continuity question: a stretch known to change person once. The stretch is the
   change with up to ``reach`` detections (10 s) of each run, cut to random lengths so that the change is not in
   the middle (seeded). Guess 1 ("window"): the boundary with the highest change score (``k`` detections either
   side). Guess 2 ("ends"): every detection is compared with the two ends of the stretch and the best split is
   taken (``change.segment_guess``). Reported: guesses on the true boundary, within 0.5 s, within 1 s, and what a
   blind guess would get.
B. Detection - every boundary of every tracklet. A guess is a change score above a threshold. Reported: changes
   found (a score above the threshold within 1 s of the change) at the thresholds that give 1 and 5 false alarms
   per 1,000 boundaries deep inside one-person runs on the tuning half, and the false alarms on the test half.

Methods as in ``eval_decisions.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import change  # noqa: E402
import common  # noqa: E402
import descriptors as D  # noqa: E402

HALF, MIN_RUN, NEAR = 3000, 3, 2
SCALE = {"embedding": 1 / 0.25, "parts": 1 / 0.4}  # typical distance between two people: puts the two kinds on one scale


def tracklets(ws, scene, reference, which: str) -> list[dict]:
    out = []
    for camera in scene.cameras:
        store = common.CropStore(common.SCRATCH / "crops" / "golden", camera.camera)
        if which == "tracker":
            with np.load(ws.path("tracklets", f"{camera.camera}.npz")) as data:
                ids = data["tracker"]
        else:
            ids = camera.raw_tracklet
        rows = store.rows[(ids[store.rows] >= 0) & (camera.t[store.rows] >= 0)]
        for tid in np.unique(ids[rows]):
            mine = rows[ids[rows] == tid]
            mine = mine[np.argsort(camera.t[mine], kind="stable")]
            if len(mine) < 2 * MIN_RUN:
                continue
            out.append({"camera": camera.index, "rows": mine, "t": camera.t[mine], "person": reference.person[camera.index][mine]})
    return out


def runs(person: np.ndarray) -> list[tuple[int, int, int]]:
    """(start, end exclusive, person) of maximal runs; unlabelled detections (-1) join the run before them."""
    filled = person.copy()
    last = -1
    for i, p in enumerate(filled):
        if p < 0:
            filled[i] = last
        else:
            last = p
    out, start = [], 0
    for i in range(1, len(filled) + 1):
        if i == len(filled) or filled[i] != filled[start]:
            out.append((start, i, int(filled[start])))
            start = i
    return out


def find_changes(items: list[dict], reach: int, k: int, seed: int = 0) -> tuple[list[dict], np.ndarray]:
    rng = np.random.default_rng(seed)
    changes, clean = [], []
    for index, item in enumerate(items):
        found = runs(item["person"])
        for (a0, a1, pa), (b0, b1, pb) in zip(found[:-1], found[1:]):
            if pa >= 0 and pb >= 0 and a1 - a0 >= MIN_RUN and b1 - b0 >= MIN_RUN:
                labelled = np.flatnonzero(item["person"][a0:a1] >= 0)
                lo = a0 + int(labelled[-1]) + 1
                left = min(a1 - a0, int(rng.integers(MIN_RUN, reach + 1)))
                right = min(b1 - b0, int(rng.integers(MIN_RUN, reach + 1)))
                changes.append({"item": index, "lo": lo, "hi": a1, "span": (a1 - left, a1 + right), "runs": (a1 - a0, b1 - b0),
                                "half": int(item["t"][a1] >= HALF)})
        for start, end, p in found:
            if p >= 0 and end - start >= 2 * k + 2:
                # clean: every detection of both windows carries this person's reference label (an unlabelled
                # detection may be somebody the reference does not know: such boundaries are not judged)
                clean += [(index, b, int(item["t"][b] >= HALF)) for b in range(start + k, end - k + 1)
                          if (item["person"][b - k:b + k] == p).all()]
    return changes, np.array(clean)


def error(guess: int, c: dict) -> int:
    return 0 if c["lo"] <= guess <= c["hi"] else min(abs(guess - c["lo"]), abs(guess - c["hi"]))


def build_scorers(scene) -> dict[str, object]:
    scorers = {"reid": change.EmbeddingScorer(D.EmbeddingTable(scene, common.GOLDEN_EMBEDDINGS))}
    for suffix, directory in common.embedding_dirs(scene, "golden"):
        for key in ("own", "noother", "pool_noother") if not suffix else ("plain", "noother"):
            scorers[("fr_" if not suffix else f"{suffix}:") + key] = change.EmbeddingScorer(D.EmbeddingTable(scene, directory, key))
    scorers["parts_plain"] = change.PartScorer(D.PartTable(scene, "golden", "plain"))
    scorers["parts_occ3d"] = change.PartScorer(D.PartTable(scene, "golden", "occ3d"))
    for variant in D.KprTable.available(scene, "golden"):  # KPR (kpr_embed.py): its own comparison, and plain cosines
        table = D.KprTable(scene, "golden", variant)
        scorers[f"kpr_{variant}"] = change.KprScorer(table)
        for kind in ("fg", "cat"):
            scorers[f"kpr_{variant}_{kind}"] = change.EmbeddingScorer(D.KprVectors(table, kind))
    return scorers


def main() -> None:
    options = {sys.argv[i][2:]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
    which, k, reach = options.get("ids", "tracklet"), int(options.get("k", 3)), int(options.get("reach", 20))
    ws, scene = common.open_workspace("golden")
    reference = common.golden_reference(scene)
    items = tracklets(ws, scene, reference, which)
    scorers = build_scorers(scene)
    if "only" in options:  # e.g. --only kpr: just the methods whose name contains this (plus reid and parts_occ3d)
        scorers = {name: s for name, s in scorers.items() if options["only"] in name or name in ("reid", "parts_occ3d")}
    pairs = [(a, "parts_occ3d") for a in scorers if not a.startswith("parts") and (a in ("reid", "fr_noother", "kpr_posneg") or ":" in a)]
    scores = {name: [change.boundary_scores(s, item["camera"], item["rows"], k) for item in items] for name, s in scorers.items()}
    for a, b in pairs:
        scores[f"{a} + {b}"] = [np.where(np.isfinite(x) & np.isfinite(y), x * SCALE["embedding"] + y * SCALE["parts"], np.nan)
                                for x, y in zip(scores[a], scores[b])]
    changes, clean = find_changes(items, reach, k)
    print(f"{which}: {len(items)} tracklets with at least {2 * MIN_RUN} labelled detections; changes {len(changes)} "
          f"(tuning {sum(1 for c in changes if not c['half'])}, test {sum(1 for c in changes if c['half'])}); "
          f"boundaries deep inside one-person runs: tuning {int((clean[:, 2] == 0).sum())}, test {int((clean[:, 2] == 1).sum())}; "
          f"k = {k}, reach = {reach}")

    print("\nA. Localisation inside a stretch known to change person once: guess on the boundary / within 0.5 s / within 1 s")
    print("| method | window, test | ends, test | window, tuning | ends, tuning |")
    print("|---|---|---|---|---|")
    segmenters = {name: ([scorers[name]], [1.0]) for name in scorers}
    for a, b in pairs:
        segmenters[f"{a} + {b}"] = ([scorers[a], scorers[b]], [SCALE["embedding"], SCALE["parts"]])
    cells = {name: [] for name in scores}
    blind_cells = []
    for half in (1, 0):
        mine = [c for c in changes if c["half"] == half]
        blind = np.mean([[np.mean([error(b, c) <= tol for b in range(c["span"][0] + 1, c["span"][1])]) for tol in (0, 1, 2)] for c in mine], axis=0)
        blind_cells.append(f"{100 * blind[0]:.0f} / {100 * blind[1]:.0f} / {100 * blind[2]:.0f}% (n = {len(mine)})")
        for name, per_item in scores.items():
            window, ends = [], []
            for c in mine:
                a, b = c["span"]
                item = items[c["item"]]
                s = change.fill(per_item[c["item"]])[a + 1:b]
                window.append(error(int(np.argmax(s)) + a + 1, c))
                used, weights = segmenters[name]
                ends.append(error(change.segment_guess(used, weights, item["camera"], item["rows"][a:b]) + a, c))
            for errors in (np.array(window), np.array(ends)):
                cells[name].append(f"{100 * np.mean(errors == 0):.0f} / {100 * np.mean(errors <= 1):.0f} / {100 * np.mean(errors <= 2):.0f}%")
    print(f"| blind guess | {blind_cells[0]} | | {blind_cells[1]} | |")
    for name, values in cells.items():
        print(f"| {name} | " + " | ".join(values) + " |")

    print("\nB. Detection over every boundary (thresholds from the tuning half)")
    print("| method | false alarms per 1,000 clean boundaries (tuning -> test) | changes found, test | changes found, tuning |")
    print("|---|---|---|---|")
    for name, per_item in scores.items():
        value = np.array([change.fill(per_item[i])[b] for i, b, _ in clean])
        for target in (0.001, 0.005):
            tune = np.sort(value[clean[:, 2] == 0])
            threshold = float(tune[min(len(tune) - 1, int(np.ceil(len(tune) * (1 - target))))])
            false_test = float(np.mean(value[clean[:, 2] == 1] > threshold))
            found = {0: [], 1: []}
            for c in changes:
                s = change.fill(per_item[c["item"]])
                found[c["half"]].append(bool((s[max(1, c["lo"] - NEAR):min(len(s), c["hi"] + NEAR + 1)] > threshold).any()))
            print(f"| {name} | {1000 * target:.0f} -> {1000 * false_test:.1f} | {sum(found[1])} / {len(found[1])} "
                  f"({100 * np.mean(found[1]):.0f}%) | {sum(found[0])} / {len(found[0])} ({100 * np.mean(found[0]):.0f}%) |")
    print("\nAUC of the change score: true changes (best score within 1 s) against clean boundaries, test half")
    for name, per_item in scores.items():
        value = np.array([change.fill(per_item[i])[b] for i, b, h in clean if h == 1])
        positive = np.array([change.fill(per_item[c["item"]])[max(1, c["lo"] - NEAR):c["hi"] + NEAR + 1].max() for c in changes if c["half"] == 1])
        value[~np.isfinite(value)] = -9
        positive[~np.isfinite(positive)] = -9
        print(f"  {name}: {common.auc(positive, value):.4f}")


if __name__ == "__main__":
    main()

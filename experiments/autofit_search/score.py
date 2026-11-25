"""Scores of an Autofit run on golden against the reference (experiments/autofit_search). Not a script: ``sweep.py`` uses it.

Two windows: ``dev`` (sync t < 3054, where settings are chosen) and ``test`` (t >= 3054, tracker started there). Per
window a run has a forward pass and, usually, a backward pass.

A. **The tracker's own identities** - the forward pass's raw ids as a labelling of the kept detections:
   ``time_recall`` / ``time_precision``: over all pairs of reference observations of the window, at any two moments
   and in any cameras: of the pairs of one person, the share that carry one id; of the pairs that carry one id, the
   share that are one person. (A person in two ids of equal size has recall 0.5; an unlabelled observation counts
   against recall.) ``impure``: observations that are not their id's majority person. ``mixed``: ids with three or
   more such observations. ``fragments``: ids per person (majority). ``coverage``.
B. **What the engine takes today**, from the ids of both passes together (``autofit_hints.combine``: two detections
   share an id only when both passes have them in one track; forward alone where there is no backward pass):
   ``links_right`` / ``links_wrong``: simultaneous pieces of different cameras the engine's rule would link (same single
   id on five or more common instants, share >= 0.95, conflicting <= 0.1), among the pieces of golden's adopted
   solution; ``pieces``: the tracklets cut wherever the id changes; ``mixed_pieces`` / ``impure_pieces``: pieces that
   still mix people after the cuts, and the observations concerned.
   Also for the combined ids: ``both_time_recall``, ``both_impure`` (as in A).
"""
from __future__ import annotations

import importlib.util
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reid_tracking"))
import common  # noqa: E402

from data_engine.autofit_hints import combine  # noqa: E402
from data_engine.evaluation import load_reference  # noqa: E402

ROUND = "r008"
HALF = common.HALF
WINDOWS = {"dev": (0, HALF), "test": (HALF, 10 ** 9), "all": (0, 10 ** 9)}


def _evaluate_module():
    spec = importlib.util.spec_from_file_location("autofit_evaluate", common.REPO / "experiments" / "autofit" / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Golden:
    def __init__(self):
        self.ev = _evaluate_module()
        self.ws, self.scene = common.open_golden()
        self.reference = load_reference(self.scene, common.LABELS, common.GOLDEN.split("@")[0])
        with np.load(self.ws.path("rounds", ROUND, "solution.npz")) as solution:
            self.atom = [solution[f"atom_{camera.camera}"] for camera in self.scene.cameras]
        atoms = self.ev.Units(self.scene, self.reference, self.atom, min_rows=1, min_share=1.0)
        self.usable = np.array(sorted(a for a, who in atoms.truth.items() if who is not None))
        self.atom_truth = np.full(int(max(int(a.max()) for a in self.atom)) + 2, -1, np.int64)
        for a in self.usable:
            self.atom_truth[a] = atoms.truth[int(a)]
        self.masks = {name: [(camera.t >= lo) & (camera.t < hi) for camera in self.scene.cameras]
                      for name, (lo, hi) in WINDOWS.items()}
        # reference observations per window: (camera, row, person, t)
        self.obs = {}
        for name in WINDOWS:
            parts = []
            for camera in self.scene.cameras:
                rows = np.flatnonzero((self.reference.person[camera.index] >= 0) & self.masks[name][camera.index])
                parts.append(np.column_stack([np.full(len(rows), camera.index), rows,
                                              self.reference.person[camera.index][rows], camera.t[rows]]))
            self.obs[name] = np.concatenate(parts).astype(np.int64)

    def load(self, path: Path) -> list[np.ndarray]:
        with np.load(path) as labels:
            return [np.where(camera.kept, labels[f"raw_{camera.camera}"], -1).astype(np.int64) for camera in self.scene.cameras]

    # ---------------------------------------------------------------- A: identities
    def identities(self, ids: list[np.ndarray], window: str, prefix: str = "") -> dict:
        obs = self.obs[window]
        label = np.array([ids[c][r] for c, r in obs[:, :2]], np.int64) if len(obs) else np.zeros(0, np.int64)
        person = obs[:, 2]
        covered = label >= 0
        confusion: dict[int, Counter] = defaultdict(Counter)
        for l, p in zip(label[covered], person[covered]):
            confusion[int(l)][int(p)] += 1
        impure = mixed = 0
        fragments: Counter = Counter()
        same_id_pairs = same_id_same_person = 0
        per_person = defaultdict(lambda: {"n": 0, "sq": 0, "impure": 0, "fragments": 0})
        for l, counts in confusion.items():
            (major, _), *minor = counts.most_common()
            wrong = sum(n for _, n in minor)
            impure += wrong
            mixed += any(n >= 3 for _, n in minor)
            fragments[major] += 1
            per_person[major]["fragments"] += 1
            for p, n in minor:
                per_person[p]["impure"] += n
            total = sum(counts.values())
            same_id_pairs += total * (total - 1) // 2
            for p, n in counts.items():
                same_id_same_person += n * (n - 1) // 2
                per_person[p]["sq"] += n * (n - 1) // 2
        same_person_pairs = 0
        for p, n in Counter(person.tolist()).items():
            per_person[p]["n"] = n
            same_person_pairs += n * (n - 1) // 2
        return {prefix + "coverage": round(float(covered.mean()), 4) if len(obs) else None,
                prefix + "ids": len(confusion), prefix + "impure": int(impure), prefix + "mixed": int(mixed),
                prefix + "fragments": round(float(np.mean(list(fragments.values()))), 3) if fragments else None,
                prefix + "time_recall": round(same_id_same_person / max(1, same_person_pairs), 5),
                prefix + "time_precision": round(same_id_same_person / max(1, same_id_pairs), 5),
                prefix + "per_person": {int(p): v for p, v in per_person.items()}}

    # ---------------------------------------------------------------- B: what the engine takes
    def engine_use(self, ids: list[np.ndarray], window: str) -> dict:
        ev, scene = self.ev, self.scene
        lo, hi = WINDOWS[window]
        inside = [np.where(self.masks[window][camera.index], ids[camera.index], -1) for camera in scene.cameras]
        atoms_in = [np.where(self.masks[window][camera.index], self.atom[camera.index], -1) for camera in scene.cameras]
        pairs = ev.pair_evidence(scene, atoms_in, inside, inside, self.usable, 10 ** 9)
        same = self.atom_truth[pairs["a"]] == self.atom_truth[pairs["b"]]
        fired = ev.rule_mask(pairs, "raw", 0.95, 5, 0.1)
        pieces = mixed = impure = 0
        for camera in scene.cameras:
            use = (camera.raw_tracklet >= 0) & (inside[camera.index] >= 0)
            key = camera.raw_tracklet[use].astype(np.int64) * 10_000_000 + inside[camera.index][use]
            person = self.reference.person[camera.index][use]
            pieces += len(np.unique(key))
            order = np.argsort(key, kind="stable")
            key, person = key[order], person[order]
            for block in np.split(person, np.flatnonzero(np.diff(key)) + 1):
                block = block[block >= 0]
                if len(block):
                    counts = np.sort(np.unique(block, return_counts=True)[1])[:-1]
                    impure += int(counts.sum())
                    mixed += int((counts >= 3).any())
        return {"link_pairs": int(len(same)), "links_possible": int(same.sum()), "links_right": int((fired & same).sum()),
                "links_wrong": int((fired & ~same).sum()), "pieces": int(pieces), "mixed_pieces": int(mixed),
                "impure_pieces": int(impure)}

    def score(self, forward: Path | None, backward: Path | None, window: str) -> dict:
        f = self.load(forward) if forward is not None and forward.is_file() else None
        b = self.load(backward) if backward is not None and backward.is_file() else None
        if f is None:
            return {}
        row = self.identities(f, window)
        both = f if b is None else combine(f, b)
        row.update(self.engine_use(both, window))
        row["passes"] = 1 if b is None else 2
        if b is not None:
            more = self.identities(both, window, prefix="both_")
            row.update({k: v for k, v in more.items() if k != "both_per_person"})
            back = self.identities(b, window, prefix="back_")
            row.update({k: back[k] for k in ("back_impure", "back_time_recall", "back_time_precision", "back_fragments")})
        return row

"""Choices of the change score (window length, a gap at the boundary, contrast with each side's own spread),
compared on the TUNING half of the golden tracklets only.

    python experiments/part_appearance/tune_change.py

Prints, per choice and method: changes found at 1 and 5 false alarms per 1,000 clean boundaries (thresholds and
changes of the tuning half, so in-sample) and the AUC. Nothing here touches the test half.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import change  # noqa: E402
import common  # noqa: E402
import eval_continuity as E  # noqa: E402


def main() -> None:
    ws, scene = common.open_workspace("golden")
    reference = common.golden_reference(scene)
    items = E.tracklets(ws, scene, reference, "tracklet")
    scorers = E.build_scorers(scene)
    names = [n for n in ("reid", "fr_own", "parts_occ3d") if n in scorers]
    for k, gap, contrast in ((3, 0, False), (5, 0, False), (8, 0, False), (3, 1, False), (5, 1, False), (5, 0, True), (8, 0, True),
                             (5, 1, True), (8, 1, True), (10, 1, True)):
        changes, clean = E.find_changes(items, 20, max(k + gap, 3))
        tune = clean[clean[:, 2] == 0]
        mine = [c for c in changes if c["half"] == 0]
        line = [f"k {k} gap {gap} contrast {int(contrast)} (changes {len(mine)}, clean {len(tune)})"]
        for name in names:
            per_item = {i: change.fill(change.boundary_scores(scorers[name], items[i]["camera"], items[i]["rows"], k, gap=gap, contrast=contrast))
                        for i in sorted(set(tune[:, 0]) | {c["item"] for c in mine})}
            value = np.array([per_item[i][b] for i, b, _ in tune])
            value[~np.isfinite(value)] = -9
            positive = np.array([per_item[c["item"]][max(1, c["lo"] - E.NEAR):c["hi"] + E.NEAR + 1].max() for c in mine])
            positive[~np.isfinite(positive)] = -9
            found = []
            for target in (0.001, 0.005):
                threshold = np.sort(value)[int(np.ceil(len(value) * (1 - target))) - 1]
                found.append(int((positive > threshold).sum()))
            line.append(f"{name}: {found[0]} / {found[1]} of {len(mine)}, AUC {common.auc(positive, value):.4f}")
        print(" | ".join(line), flush=True)


if __name__ == "__main__":
    main()

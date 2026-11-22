"""Measurement 1b (felix): how far is "80% of the head in person-long tracks", and which open questions stand between?

    python experiments/head_first/head_gap.py

The owner expects 20-30 people in the hour. "Person-long" is read as: an identity among the 30 that hold the most head
detections (an upper bound: a person split into two large identities takes two of the 30 places). For the latest round
(r019): the head detections outside those 30 identities, the open unknowns that name their identities, and how many
re-identification answers would bring the head to 80% if every answer joined one such identity to one of the 30
(an optimistic count: of the head re-identification questions answered so far, about half were answered "same").

Writes <scratch>/report_head_gap.txt. Read-only on the workspace (database through a copy).
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402


def main() -> None:
    table = common.detection_table("felix")
    final = common.round_view("felix", common.round_dirs("felix")[-1], table)
    head = table["clear"] & final["multi"]
    h = int(head.sum())
    per_identity = Counter(final["identity"][head & (final["identity"] >= 0)].tolist())
    ranked = [i for i, _ in per_identity.most_common()]
    top = set(ranked[:30])
    inside = sum(per_identity[i] for i in top)
    target = int(np.ceil(0.8 * h))
    lines = ["# The gap to 80% of the head in person-long tracks (felix, r019)", "",
             f"Head detections: {h:,}; in the 30 largest identities: {inside:,} ({100 * inside / h:.1f}%); "
             f"80% is {target:,}: {max(0, target - inside):,} head detections short.",
             f"Identities holding head detections: {len(per_identity)}; outside the 30: {len(per_identity) - 30}, "
             f"holding {h - inside:,} head detections (median {int(np.median([per_identity[i] for i in ranked[30:]]))} each).", ""]
    spans = {}
    for i in ranked:
        sel = final["identity"] == i
        spans[i] = float(final["span_s"][sel][0]) if sel.any() else 0.0
    lines.append("Identities outside the 30 by span: " + ", ".join(
        f"{label} {sum(1 for i in ranked[30:] if lo <= spans[i] < hi)} ({sum(per_identity[i] for i in ranked[30:] if lo <= spans[i] < hi):,} head det.)"
        for label, lo, hi in (("< 60 s", 0, 60), ("60-300 s", 60, 300), ("300-1200 s", 300, 1200), (">= 1200 s", 1200, 1e9))))
    db = common.database_copy("felix")
    index = common.KeyIndex("felix", table)
    named = defaultdict(set)
    stake_of = {}
    for kind, subject, detail, severity in db.execute("select kind, subject, detail, severity from unknowns where status='open'"):
        detail = json.loads(detail)
        keys = detail.get("reference_keys") or []
        ids = set()
        for key in keys:
            k = index(key)
            if k >= 0 and final["identity"][k] >= 0:
                ids.add(int(final["identity"][k]))
        for i in ids:
            named[i].add(kind)
        if kind == "identity_link" and ids:
            stake_of[subject] = max(per_identity.get(i, 0) for i in ids if i not in top) if ids - top else 0
    outside = [i for i in ranked[30:]]
    lines.append("")
    lines.append("Open unknowns naming the identities outside the 30 (head detections of those identities):")
    c = Counter()
    for i in outside:
        c[",".join(sorted(named.get(i, set()))) or "(none)"] += per_identity[i]
    for key, k in c.most_common():
        lines.append(f"  {key}: {k:,}")
    gains = sorted((v for v in stake_of.values() if v > 0), reverse=True)
    cumulative = np.cumsum(gains)
    need = int(np.searchsorted(cumulative, max(0, target - inside)) + 1) if len(gains) and cumulative[-1] >= target - inside else None
    lines.append("")
    lines.append(f"Open re-identification questions about identities outside the 30: {len(gains)}; if every one were answered "
                 f"'same' with one of the 30, the largest {need} would reach 80%" if need else
                 f"Open re-identification questions about identities outside the 30: {len(gains)}; together they hold "
                 f"{int(cumulative[-1]) if len(gains) else 0:,} head detections - not enough for 80% even if all joined one of the 30.")
    for k in (10, 20, 40, 80):
        if len(gains) >= k:
            lines.append(f"  the largest {k}: {int(cumulative[k - 1]):,} head detections (+{100 * cumulative[k - 1] / h:.1f} points)")
    common.write_report("report_head_gap.txt", lines)


if __name__ == "__main__":
    main()

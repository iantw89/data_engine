"""Tables and uncertainty for the Autofit search (experiments/autofit_search).

    python experiments/autofit_search/analyze.py delta BATCH [--window dev] [--base default]
    python experiments/autofit_search/analyze.py boot BATCH NAME_A NAME_B [--window test]

``delta``: every configuration of a batch against a base configuration. ``boot``: the difference B - A of the
identity scores with a 95% interval from resampling the reference people (2,000 draws; 17 people, so wide).
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import sweep

SHOWN = ("time_recall", "time_precision", "impure", "mixed", "fragments", "ids", "both_time_recall", "both_impure",
         "links_right", "links_wrong", "pieces", "mixed_pieces", "impure_pieces")


def scores(name: str, label: str, window: str) -> dict | None:
    spec = sweep.batch(name)[label]
    path = sweep.RUNS / sweep.key_of(spec) / "scores.json"
    return json.loads(path.read_text(encoding="utf-8")).get(window) if path.is_file() else None


def delta(name: str, window: str, base: str) -> None:
    b = scores(name, base, window)
    print(f"\n{name}, window {window}; first row = {base}, the others as differences from it")
    print("| configuration | " + " | ".join(SHOWN) + " |")
    print("|---|" + "---|" * len(SHOWN))
    print(f"| {base} | " + " | ".join(str(b.get(c)) for c in SHOWN) + " |")
    for label in sweep.batch(name):
        r = scores(name, label, window)
        if r is None or label == base:
            continue
        cells = []
        for c in SHOWN:
            if r.get(c) is None or b.get(c) is None:
                cells.append("-")
            else:
                d = r[c] - b[c]
                cells.append(f"{d:+.4f}" if isinstance(d, float) else f"{d:+d}")
        print(f"| {label} | " + " | ".join(cells) + " |")


def identity_stats(per_person: dict, people: list) -> tuple[float, float]:
    """(time recall, impure observations) of a set of people (with repetition)."""
    sq = sum(per_person[p]["sq"] for p in people if p in per_person)
    pairs = sum(per_person[p]["n"] * (per_person[p]["n"] - 1) // 2 for p in people if p in per_person)
    return sq / max(1, pairs), float(sum(per_person[p]["impure"] for p in people if p in per_person))


def boot(name: str, a: str, b: str, window: str, draws: int = 2000) -> None:
    ra, rb = scores(name, a, window), scores(name, b, window)
    pa, pb = ra["per_person"], rb["per_person"]
    people = sorted(set(pa) | set(pb))
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(draws):
        sample = [people[i] for i in rng.integers(0, len(people), len(people))]
        (r1, i1), (r2, i2) = identity_stats(pa, sample), identity_stats(pb, sample)
        diffs.append((r2 - r1, i2 - i1))
    diffs = np.array(diffs)
    (r1, i1), (r2, i2) = identity_stats(pa, people), identity_stats(pb, people)
    lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)
    print(f"{window}: {b} minus {a}: time recall {r2 - r1:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}]; impure {i2 - i1:+.0f} "
          f"[{lo[1]:+.0f}, {hi[1]:+.0f}]  ({len(people)} people)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["delta", "boot"])
    parser.add_argument("batch")
    parser.add_argument("names", nargs="*")
    parser.add_argument("--window", default="dev")
    parser.add_argument("--base", default="default")
    args = parser.parse_args()
    if args.command == "delta":
        delta(args.batch, args.window, args.base)
    else:
        boot(args.batch, args.names[0], args.names[1], args.window)

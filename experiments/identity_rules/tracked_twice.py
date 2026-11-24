"""One person tracked twice: what the pairs look like, and what joining them by place would do (2026-11-23).

    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\identity_rules\\golden_site.json
    python experiments/identity_rules/tracked_twice.py golden
    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\identity_rules\\felix_site.json
    python experiments/identity_rules/tracked_twice.py felix

For every pair of tracks tracked at the same time and NOT measured apart (``overlap.py``): how they overlap - at
the ends of the tracks (a hand-over) or one inside the other, whether a camera holds a detection of each (a double
detection) and from when, and how far apart they are measured. golden: is the pair one person (reference), and
what a rule "measured within ``near_m`` at 5 or more common instants: one person" would do to the identity scores.
This is a measurement for a proposal; nothing here changes the solve.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from overlap import FELIX, GOLDEN, LABELS, OUT, Tracks, all_pairs, open_workspace  # noqa: E402


def shape(tracks: Tracks, pair: dict) -> dict:
    where = {int(identity): k for k, identity in enumerate(tracks.ids)}
    a, b = tracks.of(where[pair["a"]]), tracks.of(where[pair["b"]])
    span_a, span_b = (int(tracks.t[a][0]), int(tracks.t[a][-1])), (int(tracks.t[b][0]), int(tracks.t[b][-1]))
    inside = (span_a[0] <= span_b[0] and span_b[1] <= span_a[1]) or (span_b[0] <= span_a[0] and span_a[1] <= span_b[1])
    return {"span_a": span_a, "span_b": span_b, "seconds_together": round(pair["common"] / 10.0, 1),
            "how": "one inside the other" if inside else "ends overlap (a hand-over)",
            "share_of_the_shorter": round(pair["common"] / max(1, min(span_a[1] - span_a[0], span_b[1] - span_b[0]) + 1), 3)}


def golden(near_m: float = 0.5) -> None:
    from data_engine.evaluation import load_reference, score

    ws, scene = open_workspace(GOLDEN)
    round_dir = ws.latest_round_file("solution.npz").parent
    reference = load_reference(scene, LABELS, GOLDEN.split("@")[0])
    with np.load(round_dir / "solution.npz") as solution:
        identity_of = [solution[f"identity_{camera.camera}"].astype(np.int64) for camera in scene.cameras]
    votes: dict[int, Counter] = {}
    for camera in scene.cameras:
        who = reference.person[camera.index]
        rows = np.flatnonzero((who >= 0) & (identity_of[camera.index] >= 0))
        for identity, person in zip(identity_of[camera.index][rows], who[rows]):
            votes.setdefault(int(identity), Counter())[int(person)] += 1
    person = {identity: count.most_common(1)[0][0] for identity, count in votes.items()}
    tracks = Tracks(round_dir)
    pairs = [pair for pair in all_pairs(tracks, scene) if pair["common"] >= 5]
    report = {"round": round_dir.name, "near_m": near_m, "pairs": []}
    join = []
    for pair in pairs:
        apart = pair["measured"] >= 5 and pair["dist_m"] is not None and pair["dist_m"] > 0.5
        if apart:
            continue
        truth = None if pair["a"] not in person or pair["b"] not in person else person[pair["a"]] == person[pair["b"]]
        near = pair["measured"] >= 5 and pair["dist_m"] is not None and pair["dist_m"] <= near_m
        report["pairs"].append({**{key: pair[key] for key in ("a", "b", "common", "shared", "shared_iou", "measured", "dist_m",
                                                               "dist_p90_m", "cameras_a", "cameras_b")},
                                **shape(tracks, pair), "one_person": truth, "measured_near": near})
        if near:
            join.append((pair["a"], pair["b"]))
    report["not_measured_apart"] = len(report["pairs"])
    report["measured_near"] = {"pairs": len(join), "one_person": sum(1 for p in report["pairs"] if p["measured_near"] and p["one_person"]),
                               "two_people": sum(1 for p in report["pairs"] if p["measured_near"] and p["one_person"] is False)}
    report["not_measured_together"] = dict(Counter(
        {True: "one person", False: "two people", None: "unlabelled"}[p["one_person"]] for p in report["pairs"] if not p["measured_near"]))
    distances = sorted(pair["dist_m"] for pair in pairs if pair["measured"] >= 5 and pair["dist_m"] is not None
                       and pair["a"] in person and pair["b"] in person and person[pair["a"]] != person[pair["b"]])
    report["two_people_closest_m"] = distances[:5]
    before = score(scene, reference, identity_of)
    parent = {}

    def find(k):
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for a, b in join:
        parent[find(b)] = find(a)
    merged = [np.array([find(int(i)) if i >= 0 else -1 for i in identity], np.int64) for identity in identity_of]
    after = score(scene, reference, merged)
    keys = ("labels", "extra_fragments", "impure_observations", "mixed_labels", "coverage", "largest_fragment_share_mean")
    report["identity_scores"] = {"before": {key: before[key] for key in keys}, "joined_by_place": {key: after[key] for key in keys}}
    (OUT / "tracked_twice_golden.json").write_text(json.dumps(report, indent=1, default=int), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "pairs"}, indent=1, default=int))
    for entry in report["pairs"]:
        print(json.dumps(entry, default=int))


def felix() -> None:
    from data_engine.solve.cluster_index import ClusterIndex
    from data_engine.tasks import cluster

    ws, scene = open_workspace(FELIX)
    round_dir = ws.latest_round_file("solution.npz").parent
    index = ClusterIndex.load(round_dir)
    assert index.overlap is not None, "retime the index first (felix_held.py)"
    state = cluster.state_of(ws, index, machine=False)
    tracks = Tracks(round_dir)
    where = {int(identity): k for k, identity in enumerate(tracks.ids)}
    from overlap import describe

    report = {"round": round_dir.name, "pairs": []}
    for i, j in zip(*np.nonzero(np.triu(index.twice(), 1))):
        pair = describe(tracks, scene, where[int(index.track[i])], where[int(index.track[j])])
        said = ("one person (the owner joined them)" if state.find(int(i)) == state.find(int(j)) else
                "different (the owner)" if state._between(state.apart, state.members(int(i)), state.members(int(j))) else "not judged")
        report["pairs"].append({**{key: pair[key] for key in ("a", "b", "common", "shared", "shared_iou", "measured", "dist_m")},
                                **shape(tracks, pair), "owner": said,
                                "measured_near": bool(pair["measured"] >= 5 and pair["dist_m"] is not None and pair["dist_m"] <= 0.5)})
    report["possibly_tracked_twice"] = len(report["pairs"])
    report["by_owner"] = dict(Counter(p["owner"] for p in report["pairs"]))
    report["measured_near_by_owner"] = dict(Counter(p["owner"] for p in report["pairs"] if p["measured_near"]))
    report["by_how"] = dict(Counter(f"{p['how']} | {p['owner']}" for p in report["pairs"]))
    report["seconds_together"] = {name: float(np.round(np.quantile([p["seconds_together"] for p in report["pairs"]], q), 1))
                                  for name, q in (("median", 0.5), ("p90", 0.9), ("max", 1.0))}
    (OUT / "tracked_twice_felix.json").write_text(json.dumps(report, indent=1, default=int), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "pairs"}, indent=1, default=int))
    for entry in sorted(report["pairs"], key=lambda p: -p["common"])[:25]:
        print(json.dumps(entry, default=int))


if __name__ == "__main__":
    {"golden": golden, "felix": felix}[sys.argv[1]]()

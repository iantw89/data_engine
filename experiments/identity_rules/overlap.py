"""Two tracks at the same time: which cameras saw them, and where they were (2026-11-23).

    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\identity_rules\\golden_site.json
    python experiments/identity_rules/overlap.py golden
    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\identity_rules\\felix_site.json
    python experiments/identity_rules/overlap.py felix

The owner: "overlapping tracks can be legitimate if the cameras that saw the tracks aren't the same. That would mean
a flaw in the tracklet merging logic, not an impossibility of simultaneous tracks."

A *track* is an identity of a round's solution (what Build people shows). For every pair of tracks with common
instants (both have a row of ``tracks3d.npz`` at that sync index):

    common            instants both are tracked at
    shared            of them, instants at which ONE camera holds a detection of each (two boxes in one image)
    shared_iou        median IoU of those two boxes (a double detection of one person has a high IoU)
    disjoint          common - shared: instants at which no camera holds both
    measured, dist_m  instants at which both have a 3D position, and the median distance between them

golden: the reference says whether the two tracks are one person (majority person of each track's detections).
felix: the owner's Build-people joins that were held because the two groups are tracked at the same time.

Works on scratch copies only (the site file's data root); writes ``C:/data_engine_data/_scratch/identity_rules``.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

OUT = Path("C:/data_engine_data/_scratch/identity_rules")
GOLDEN = "golden_20250505071549_20250505080000@first600s"
FELIX = "felix_20251223173052_20251223183103"
LABELS = Path(r"C:\Users\iantw\git\data_management\data\labels")
INCH = 0.0254


def open_workspace(name: str):
    from data_engine.config import RECIPE
    from data_engine.solve.scene import load_scene
    from data_engine.workspace import Workspace

    ws = Workspace(name)
    assert str(OUT).replace("/", "\\").lower() in str(ws.root).lower(), ws.root  # a scratch copy, never the live workspace
    return ws, load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1, y1 = np.maximum(a[:, 0], b[:, 0]), np.maximum(a[:, 1], b[:, 1])
    x2, y2 = np.minimum(a[:, 2], b[:, 2]), np.minimum(a[:, 3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return inter / np.maximum(area, 1e-9)


class Tracks:
    """The 3D tracks of a round, one row per (identity, sync index)."""

    def __init__(self, round_dir: Path):
        with np.load(Path(round_dir) / "tracks3d.npz") as data:
            identity, t = data["identity"].astype(np.int64), data["t"].astype(np.int64)
            rows, root = data["rows"].astype(np.int64), data["root"].astype(np.float64)
        ok = identity >= 0
        identity, t, rows, root = identity[ok], t[ok], rows[ok], root[ok]
        order = np.lexsort((t, identity))
        identity, t, rows, root = identity[order], t[order], rows[order], root[order]
        # an identity can hold two components at one instant (a person confirmed "tracked twice"): one row each
        first = np.ones(len(t), bool)
        first[1:] = (identity[1:] != identity[:-1]) | (t[1:] != t[:-1])
        self.twice = int((~first).sum())
        group = np.cumsum(first) - 1
        merged_rows = np.full((int(first.sum()), rows.shape[1]), -1, np.int64)
        np.maximum.at(merged_rows, group, rows)
        self.identity, self.t, self.rows, self.root = identity[first], t[first], merged_rows, root[first]
        self.ids, self.start = np.unique(self.identity, return_index=True)
        self.stop = np.append(self.start[1:], len(self.t))
        self.T = int(self.t.max()) + 1

    def of(self, k: int) -> slice:
        return slice(int(self.start[k]), int(self.stop[k]))

    def presence(self) -> np.ndarray:
        found = np.zeros((len(self.ids), self.T), np.float32)
        found[np.searchsorted(self.ids, self.identity), self.t] = 1.0
        return found


def describe(tracks: Tracks, scene, i: int, j: int) -> dict:
    a, b = tracks.of(i), tracks.of(j)
    _, ia, ib = np.intersect1d(tracks.t[a], tracks.t[b], return_indices=True)
    rows_a, rows_b = tracks.rows[a][ia], tracks.rows[b][ib]
    both = (rows_a >= 0) & (rows_b >= 0)  # (n, C): the camera holds a detection of each
    shared = both.any(axis=1)
    values = []
    for c in np.flatnonzero(both.any(axis=0)):
        boxes = scene.cameras[c].detections.boxes
        values.append(iou(boxes[rows_a[both[:, c], c], :4], boxes[rows_b[both[:, c], c], :4]))
    values = np.concatenate(values) if values else np.zeros(0)
    root_a, root_b = tracks.root[a][ia], tracks.root[b][ib]
    measured = np.isfinite(root_a[:, 0]) & np.isfinite(root_b[:, 0])
    distance = np.linalg.norm(root_a - root_b, axis=1) * INCH
    apart = measured & ~shared
    return {
        "a": int(tracks.ids[i]), "b": int(tracks.ids[j]), "common": int(len(ia)), "shared": int(shared.sum()),
        "disjoint": int((~shared).sum()),
        "shared_iou": round(float(np.median(values)), 3) if len(values) else None,
        "shared_iou_high": int((values >= 0.5).sum()), "shared_pairs": int(len(values)),
        "measured": int(measured.sum()),
        "dist_m": round(float(np.median(distance[measured])), 3) if measured.any() else None,
        "dist_p90_m": round(float(np.quantile(distance[measured], 0.9)), 3) if measured.any() else None,
        "dist_disjoint_m": round(float(np.median(distance[apart])), 3) if apart.any() else None,
        "cameras_a": [int(c) for c in np.flatnonzero((rows_a >= 0).any(axis=0))],
        "cameras_b": [int(c) for c in np.flatnonzero((rows_b >= 0).any(axis=0))],
        "t": [int(tracks.t[a][ia[0]]), int(tracks.t[a][ia[-1]])],
    }


def all_pairs(tracks: Tracks, scene, min_common: int = 1) -> list[dict]:
    presence = tracks.presence()
    common = presence @ presence.T
    found = []
    for i, j in zip(*np.nonzero(np.triu(common >= min_common, 1))):
        found.append(describe(tracks, scene, int(i), int(j)))
    return found


def kind(pair: dict, *, shared_min: int = 1) -> str:
    """One camera holds both (at ``shared_min`` instants or more) / never one camera."""
    if pair["shared"] >= shared_min:
        return "one camera holds both" if (pair["shared_iou"] or 0) < 0.5 else "one camera holds both, boxes coincide"
    return "cameras disjoint"


def place(pair: dict) -> str:
    if pair["measured"] < 5 or pair["dist_m"] is None:
        return "not measured together"
    d = pair["dist_m"]
    return "within 0.5 m" if d <= 0.5 else "0.5 to 1 m" if d <= 1.0 else "1 to 2 m" if d <= 2.0 else "over 2 m"


def table(pairs: list[dict], label) -> dict:
    counts: dict[str, Counter] = {}
    for pair in pairs:
        counts.setdefault(f"{kind(pair)} | {place(pair)}", Counter())[label(pair)] += 1
    return {key: dict(value) for key, value in sorted(counts.items())}


def golden() -> None:
    from data_engine.evaluation import load_reference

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
    purity = {identity: count.most_common(1)[0][1] / sum(count.values()) for identity, count in votes.items()}
    tracks = Tracks(round_dir)
    pairs = all_pairs(tracks, scene)
    for pair in pairs:
        pa, pb = person.get(pair["a"]), person.get(pair["b"])
        pair["person_a"], pair["person_b"] = pa, pb
        pair["purity"] = [round(purity.get(pair["a"], 0), 3), round(purity.get(pair["b"], 0), 3)]
        pair["truth"] = "unlabelled" if pa is None or pb is None else "same person" if pa == pb else "two people"
    report = {"round": round_dir.name, "tracks": int(len(tracks.ids)), "people": int(len(set(person.values()))),
              "pairs_with_a_common_instant": len(pairs), "instants_tracked_twice_in_one_identity": tracks.twice}
    for least in (1, 5):
        chosen = [pair for pair in pairs if pair["common"] >= least]
        report[f"common>={least}"] = {"pairs": len(chosen), "by_truth": dict(Counter(pair["truth"] for pair in chosen)),
                                      "table": table(chosen, lambda pair: pair["truth"])}
    report["same_person_pairs"] = [pair for pair in pairs if pair["truth"] == "same person"]
    report["two_people_disjoint_close"] = [pair for pair in pairs if pair["truth"] == "two people" and pair["shared"] == 0
                                           and pair["dist_m"] is not None and pair["dist_m"] <= 1.0 and pair["common"] >= 5]
    (OUT / "overlap_golden.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if not isinstance(value, list)}, indent=1))
    print("same person:", *(json.dumps(pair) for pair in report["same_person_pairs"]), sep="\n")


def felix() -> None:
    from data_engine.solve.cluster_index import ClusterIndex
    from data_engine.tasks import cluster

    ws, scene = open_workspace(FELIX)
    round_dir = ws.latest_round_file("solution.npz").parent
    index = ClusterIndex.load(round_dir)
    state = cluster.state_of(ws, index)
    tracks = Tracks(round_dir)
    where = {int(identity): k for k, identity in enumerate(tracks.ids)}
    root = np.array([state.find(k) for k in range(len(index))])
    groups = {int(r): np.flatnonzero(root == r) for r in np.unique(root)}
    held_groups = sorted({tuple(sorted((int(root[a]), int(root[b])))) for a, b in state.held if root[a] != root[b]})
    report = {"round": round_dir.name, "tracks_in_index": int(len(index)), "held_joins": len(state.held),
              "held_pairs_of_people": len(held_groups), "index_pairs_coexisting": int(index.coexist.sum() // 2)}
    people = []
    for ra, rb in held_groups:
        members_a, members_b = groups[ra], groups[rb]
        pairs = []
        for i in members_a:
            for j in members_b:
                if index.coexist[i, j]:
                    pairs.append(describe(tracks, scene, where[int(index.track[i])], where[int(index.track[j])]))
        entry = {"people": [int(index.track[ra]), int(index.track[rb])], "tracks": [int(len(members_a)), int(len(members_b))],
                 "track_pairs": int(len(members_a) * len(members_b)), "coexisting_pairs": pairs,
                 "common": int(sum(pair["common"] for pair in pairs)), "shared": int(sum(pair["shared"] for pair in pairs)),
                 "shared_iou_high": int(sum(pair["shared_iou_high"] for pair in pairs)),
                 "shared_pairs": int(sum(pair["shared_pairs"] for pair in pairs))}
        distances = [(pair["dist_m"], pair["measured"]) for pair in pairs if pair["dist_m"] is not None and pair["measured"] >= 5]
        entry["dist_m_worst"] = max((d for d, _ in distances), default=None)
        entry["dist_m_best"] = min((d for d, _ in distances), default=None)
        entry["kind"] = ("cameras disjoint" if entry["shared"] == 0 else
                         "one camera holds both, boxes coincide" if entry["shared_iou_high"] >= 0.5 * entry["shared_pairs"]
                         else "one camera holds both")
        entry["place"] = ("not measured together" if entry["dist_m_worst"] is None else
                          "within 0.5 m" if entry["dist_m_worst"] <= 0.5 else
                          "0.5 to 1 m" if entry["dist_m_worst"] <= 1.0 else "over 1 m")
        people.append(entry)
    report["by_kind_and_place"] = dict(Counter(f"{entry['kind']} | {entry['place']}" for entry in people))
    report["held_joins_by_kind_and_place"] = dict(Counter(
        next(f"{entry['kind']} | {entry['place']}" for entry in people
             if tuple(sorted((int(root[a]), int(root[b])))) == tuple(sorted((int(np.flatnonzero(index.track == entry['people'][0])[0]),
                                                                         int(np.flatnonzero(index.track == entry['people'][1])[0])))))
        for a, b in state.held if root[a] != root[b]))
    report["people"] = people
    # every coexisting pair of the index, whoever they are: how many are of each kind
    every = [describe(tracks, scene, where[int(index.track[i])], where[int(index.track[j])])
             for i, j in zip(*np.nonzero(np.triu(index.coexist, 1)))]
    report["all_coexisting_pairs"] = table(every, lambda pair: "pairs")
    (OUT / "overlap_felix.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "people"}, indent=1))
    for entry in people:
        print(json.dumps({key: value for key, value in entry.items() if key != "coexisting_pairs"}),
              [(p["a"], p["b"], p["common"], p["shared"], p["shared_iou"], p["dist_m"]) for p in entry["coexisting_pairs"]][:6])


if __name__ == "__main__":
    {"golden": golden, "felix": felix}[sys.argv[1]]()

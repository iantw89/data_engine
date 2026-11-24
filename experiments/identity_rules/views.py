"""Does "apart in a view" tell one person tracked twice from two people where the 3D test cannot? (2026-11-23)

    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\identity_rules\\golden_site.json
    python experiments/identity_rules/views.py golden
    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\identity_rules\\felix_site.json
    python experiments/identity_rules/views.py felix

``solve/same_time.measure`` over all tracks of the round; for every pair tracked at the same time: the 3D
distance, the gap in a view in body heights, and the truth (golden: the reference; felix: the owner's answers -
joined into one person, or said to be different).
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

from overlap import FELIX, GOLDEN, LABELS, OUT, open_workspace  # noqa: E402

BINS = (0.1, 0.2, 0.3, 0.5, 1.0)


def bin_of(value) -> str:
    if value is None or not np.isfinite(value):
        return "no sample"
    for edge in BINS:
        if value <= edge:
            return f"<= {edge}"
    return f"> {BINS[-1]}"


def measure(ws, scene, round_dir, ids):
    from data_engine.config import RECIPE
    from data_engine.solve import same_time

    with np.load(round_dir / "tracks3d.npz") as tracks:
        identity, t, rows, root = tracks["identity"], tracks["t"], tracks["rows"], tracks["root"]
    return same_time.measure(scene, identity, t, rows, root, ids, coexist_frames=RECIPE["reid_finetune"]["coexist_frames"],
                             min_common=RECIPE["temporal"]["apart_min_common"], apart_m=RECIPE["temporal"]["apart_m"],
                             apart_heights=1e9)


def report(found, ids, truth, name: str) -> None:
    rows, table = [], {}
    for i, j in zip(*np.nonzero(np.triu(found.overlap, 1))):
        d, h = float(found.distance[i, j]), float(found.heights[i, j])
        said = truth(int(i), int(j))
        measured = "3D: apart" if np.isfinite(d) and d > 0.5 else "3D: within 0.5 m" if np.isfinite(d) else "3D: not measured"
        table.setdefault(f"{measured} | view gap {bin_of(h)}", Counter())[said] += 1
        rows.append({"a": int(ids[i]), "b": int(ids[j]), "distance_m": None if not np.isfinite(d) else round(d, 3),
                     "heights": None if not np.isfinite(h) else round(h, 3), "truth": said})
    out = {"pairs_tracked_at_the_same_time": len(rows), "table": {key: dict(value) for key, value in sorted(table.items())}}
    for least in (0.2, 0.3, 0.5, 1.0):
        chosen = [row for row in rows if not (row["distance_m"] is not None and row["distance_m"] > 0.5)]
        apart = [row for row in chosen if row["heights"] is not None and row["heights"] > least]
        out[f"not_measured_apart_view_gap>{least}"] = {"called_two_people": len(apart), **dict(Counter(row["truth"] for row in apart)),
                                                       "left_unknown": dict(Counter(row["truth"] for row in chosen if row not in apart))}
    out["rows"] = rows
    (OUT / f"views_{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({key: value for key, value in out.items() if key != "rows"}, indent=1))
    for row in rows:
        if row["truth"].startswith("one person") and not (row["distance_m"] is not None and row["distance_m"] > 0.5):
            print(row)


def golden() -> None:
    from data_engine.evaluation import load_reference

    ws, scene = open_workspace(GOLDEN)
    round_dir = ws.latest_round_file("solution.npz").parent
    reference = load_reference(scene, LABELS, GOLDEN.split("@")[0])
    with np.load(round_dir / "solution.npz") as solution:
        identity_of = [solution[f"identity_{camera.camera}"].astype(np.int64) for camera in scene.cameras]
    with np.load(round_dir / "tracks3d.npz") as tracks:
        ids = np.unique(tracks["identity"][tracks["identity"] >= 0])
    votes: dict[int, Counter] = {}
    for camera in scene.cameras:
        who = reference.person[camera.index]
        rows = np.flatnonzero((who >= 0) & (identity_of[camera.index] >= 0))
        for identity, person in zip(identity_of[camera.index][rows], who[rows]):
            votes.setdefault(int(identity), Counter())[int(person)] += 1
    person = {identity: count.most_common(1)[0][0] for identity, count in votes.items()}
    found = measure(ws, scene, round_dir, ids)

    def truth(i: int, j: int) -> str:
        a, b = person.get(int(ids[i])), person.get(int(ids[j]))
        return "unlabelled" if a is None or b is None else "one person" if a == b else "two people"

    report(found, ids, truth, "golden")


def felix() -> None:
    from data_engine.solve.cluster_index import ClusterIndex
    from data_engine.tasks import cluster

    ws, scene = open_workspace(FELIX)
    round_dir = ws.latest_round_file("solution.npz").parent
    index = ClusterIndex.load(round_dir)
    state = cluster.state_of(ws, index, machine=False)
    ids = index.track
    found = measure(ws, scene, round_dir, ids)

    def truth(i: int, j: int) -> str:
        if state.find(i) == state.find(j):
            return "one person (the owner joined them)"
        if state._between(state.apart, state.members(i), state.members(j)):
            return "two people (the owner)"
        if any((a in (i, j) or b in (i, j)) and {state.find(a), state.find(b)} == {state.find(i), state.find(j)} for a, b in state.held):
            return "one person, said by the owner; join held"
        return "not judged"

    report(found, ids, truth, "felix")


if __name__ == "__main__":
    {"golden": golden, "felix": felix}[sys.argv[1]]()

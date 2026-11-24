"""An Autofit configuration on felix, against what the owner answered (experiments/autofit_search).

    python experiments/autofit_search/felix.py run NAME SPEC.json [--passes f,b] [--t-end N]
    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\reid_check\\felix_site.json
    python experiments/autofit_search/felix.py score NAME...

``run`` tracks felix with the configuration (the workers only read the scratch copy of felix: detections, tracklets, sync
table, calibration; everything is written under ``C:\\data_engine_data\\_scratch\\autofit_search\\felix``).
``score`` needs the scratch copy of felix that the "reid-check" fork made (round 22's files and a read-only backup of
the database): the tracks of the Build-people index of round 22 (196 tracks) and the people the owner built from
them. Felix has no reference; the questions are:

* **joined by a human, joined by Autofit?** Pairs of tracks the owner built into one person (never tracked at the
  same time): the share that carry a common Autofit id (five or more detections of each).
* **kept apart by a human, joined by Autofit?** Pairs of tracks that are known to be different people (ruled out
  by the owner against the person, or tracked at the same time as a track of the other's person): how many carry a
  common Autofit id.
* per person built from two or more tracks: the chance that two of the person's detections carry one Autofit id.
* how many Autofit ids a track is cut into (ids with five or more of its detections).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import sweep  # noqa: E402

FELIX = "felix_20251223173052_20251223183103"
LIVE = f"C:/data_engine_data/_scratch/reid_check/felix_root/{FELIX}"  # the scratch copy the reid-check fork made (only read)
OUT = sweep.OUT / "felix"
MIN = 5


def run(name: str, spec_path: str, passes: list[str], t_end: str | None) -> None:
    sweep.die_with_me()
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    (OUT / name).mkdir(parents=True, exist_ok=True)
    for p in passes:
        extra = (["--reverse"] if p == "b" else []) + (["--t-end", t_end] if t_end else [])
        target = OUT / name / sweep.key_of(spec) / p
        if (target / "labels.npz").is_file():
            continue
        while sweep.free_commit_gb() < sweep.FLOOR_GB + 2:
            import time
            time.sleep(15)
        _, code, seconds = sweep.run_one(spec, p, threads=2, workspace=LIVE, root=OUT / name, extra=extra,
                                         emb=Path("C:/data_engine_data/_scratch/autofit_search/felix_emb"))
        print(f"{name} {p}: exit {code} in {seconds:.0f} s", flush=True)


def truth():
    from data_engine.solve.cluster_index import ClusterIndex
    from data_engine.tasks import cluster
    from data_engine.workspace import Workspace

    ws = Workspace(FELIX)
    assert "_scratch" in str(ws.root).replace("\\", "/"), ws.root  # the scratch copy, never the live workspace
    index = ClusterIndex.load(ws.path("rounds", "r022"))
    state = cluster.state_of(ws, index)
    T = len(index)
    root = np.array([state.find(k) for k in range(T)])
    groups = {int(r): np.flatnonzero(root == r) for r in np.unique(root)}
    different = np.zeros((T, T), bool)
    for r, members in groups.items():
        others = index.coexist[members].any(axis=0)
        for s, other_members in groups.items():
            if s != r and others[other_members].any():
                different[np.ix_(members, other_members)] = True
    for pair in state.apart:
        a, b = tuple(pair)
        if root[a] != root[b]:
            different[np.ix_(groups[int(root[a])], groups[int(root[b])])] = True
    different |= different.T
    with np.load(ws.path("rounds", "r022", "solution.npz")) as solution:
        cameras = [str(c) for c in solution["cameras"]] if "cameras" in solution.files else index.cameras
        identity = {camera: solution[f"identity_{camera}"] for camera in cameras}
    ws.db.close()
    return index, root, groups, different, identity


def score(names: list[str]) -> None:
    from data_engine.autofit_hints import combine

    index, root, groups, different, identity = truth()
    T = len(index)
    position = {int(identity_id): k for k, identity_id in enumerate(index.track)}
    cameras = list(identity)
    # rows of every index track, per camera
    track_of_row = {}
    for camera in cameras:
        ids = identity[camera]
        table = np.full(len(ids), -1, np.int64)
        for identity_id, k in position.items():
            table[ids == identity_id] = k
        track_of_row[camera] = table
    same = np.zeros((T, T), bool)
    for members in groups.values():
        if len(members) > 1:
            same[np.ix_(members, members)] = True
    same &= ~np.eye(T, dtype=bool) & ~index.coexist
    rows = []
    for name in names:
        for directory in sorted((OUT / name).iterdir()):
            if not (directory / "f" / "labels.npz").is_file():
                continue
            with np.load(directory / "f" / "labels.npz") as labels:
                forward = [labels[f"raw_{camera}"].astype(np.int64) for camera in cameras]
                fed = [labels[f"t_{camera}"] for camera in cameras]
            t_max = max(int(t.max()) for t in fed)
            passes = {"forward": forward}
            if (directory / "b" / "labels.npz").is_file():
                with np.load(directory / "b" / "labels.npz") as labels:
                    backward = [labels[f"raw_{camera}"].astype(np.int64) for camera in cameras]
                passes["both"] = combine(forward, backward)
            for which, ids in passes.items():
                counts = [Counter() for _ in range(T)]
                seen = np.zeros(T, np.int64)
                for c, camera in enumerate(cameras):
                    n = min(len(ids[c]), len(track_of_row[camera]))
                    use = (track_of_row[camera][:n] >= 0) & (fed[c][:n] >= 0)
                    seen += np.bincount(track_of_row[camera][:n][use], minlength=T)
                    use &= ids[c][:n] >= 0
                    for k, a in zip(track_of_row[camera][:n][use], ids[c][:n][use]):
                        counts[int(k)][int(a)] += 1
                strong = [{a for a, n in counter.items() if n >= MIN} for counter in counts]
                inside = seen >= MIN  # tracks the run has reached (a run may cover part of the recording)
                share = np.zeros((T, T), bool)
                for a in range(T):
                    for b in range(a + 1, T):
                        if strong[a] & strong[b]:
                            share[a, b] = share[b, a] = True
                both_in = inside[:, None] & inside[None, :]
                upper = np.triu(np.ones((T, T), bool), 1) & both_in
                person_chance = []
                for members in groups.values():
                    members = [k for k in members if inside[k]]
                    if len(members) < 2:
                        continue
                    total = Counter()
                    for k in members:
                        total.update(counts[k])
                    n = sum(seen[k] for k in members)
                    person_chance.append((sum(v * v for v in total.values()) / max(1, n * n), n))
                weights = np.array([n for _, n in person_chance], float)
                rows.append({"name": name, "key": directory.name, "ids": which, "frames": t_max + 1,
                             "tracks_reached": int(inside.sum()),
                             "human_same_pairs": int((same & upper).sum()), "of_them_joined": int((same & upper & share).sum()),
                             "human_different_pairs": int((different & upper).sum()),
                             "of_them_joined_wrongly": int((different & upper & share).sum()),
                             "unjudged_pairs_joined": int((~same & ~different & upper & share).sum()),
                             "person_one_id_chance": round(float((np.array([c for c, _ in person_chance]) * weights).sum()
                                                                 / max(1.0, weights.sum())), 4),
                             "ids_per_track": round(float(np.mean([len(strong[k]) for k in range(T) if inside[k]])), 3),
                             "tracker_ids": int(len({a for s in strong for a in s}))})
    (OUT / "scores.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    header = list(rows[0]) if rows else []
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(str(r[h]) for h in header) + " |")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        passes = sys.argv[sys.argv.index("--passes") + 1].split(",") if "--passes" in sys.argv else ["f", "b"]
        t_end = sys.argv[sys.argv.index("--t-end") + 1] if "--t-end" in sys.argv else None
        run(sys.argv[2], sys.argv[3], passes, t_end)
    else:
        score(sys.argv[2:])

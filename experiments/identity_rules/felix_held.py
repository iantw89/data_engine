"""The owner's Build-people joins on felix that were held for "tracked at the same time", before and after the
index knows which tracks are measured apart (2026-11-23).

    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\identity_rules\\felix_site.json
    python experiments/identity_rules/felix_held.py

On the scratch copy: the state of Build people with the round's index as it was written (``coexist`` = tracked at
the same time), then ``cluster_index.retime`` (nothing embedded) and the state again. Also what the three earlier
"different" answers the join-rule report pointed at look like in the database copy (track pairs 5196/5681,
7490/9051, 3760/4047), and what the training sample of the recording's model loses in negatives.
"""
from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from overlap import FELIX, OUT, open_workspace  # noqa: E402

PAIRS = ((5196, 5681), (7490, 9051), (3760, 4047))


def people(state, index) -> dict:
    groups = [members for members in state.groups().values()]
    sizes = sorted((len(members) for members in groups), reverse=True)
    root = np.array([state.find(k) for k in range(len(index))])
    held = sorted({tuple(sorted((int(root[a]), int(root[b])))) for a, b in state.held if root[a] != root[b]})
    return {"groups": len(groups), "groups_of_2_or_more": sum(1 for size in sizes if size > 1), "largest": sizes[:5],
            "held_joins": len(state.held), "held_pairs_of_people": len(held),
            "held_people": [[int(index.track[a]), int(index.track[b])] for a, b in held]}


def main() -> None:
    from data_engine.config import RECIPE
    from data_engine.reid_finetune import sample
    from data_engine.solve import cluster_index
    from data_engine.solve.cluster_index import ClusterIndex
    from data_engine.tasks import cluster

    ws, scene = open_workspace(FELIX)
    round_dir = ws.latest_round_file("solution.npz").parent
    keep = round_dir / "cluster_index.before_retime.npz"
    if not keep.is_file():
        shutil.copy2(round_dir / cluster_index.FILE, keep)
        shutil.copy2(round_dir / cluster_index.META, round_dir / "cluster_index.before_retime.json")
    else:  # start again from the index as it was written
        shutil.copy2(keep, round_dir / cluster_index.FILE)
        shutil.copy2(round_dir / "cluster_index.before_retime.json", round_dir / cluster_index.META)
    report: dict = {}
    index = ClusterIndex.load(round_dir)
    cluster._INDEX_CACHE.clear()
    before = cluster.state_of(ws, index, machine=False)
    report["before"] = {"pairs_held_apart_for_time": int(index.coexist.sum() // 2), **people(before, index)}
    cluster_index.retime(ws, scene, round_dir)
    cluster._INDEX_CACHE.clear()
    index = ClusterIndex.load(round_dir)
    after = cluster.state_of(ws, index, machine=False)
    report["after"] = {"pairs_tracked_at_the_same_time": int(index.same_time().sum() // 2),
                       "pairs_seen_apart": int(index.coexist.sum() // 2),
                       "pairs_possibly_tracked_twice": int(index.twice().sum() // 2), **people(after, index)}
    released = [pair for pair in report["before"]["held_people"] if pair not in report["after"]["held_people"]]
    report["released_pairs_of_people"] = len(released)
    # what still stands against the held ones
    still = []
    position = index.position()
    for a, b in after.held:
        first, second = after.members(a), after.members(b)
        worst = [(float(index.distance[i, j]), int(index.track[i]), int(index.track[j])) for i in first for j in second if index.coexist[i, j]]
        said = [(int(index.track[i]), int(index.track[j])) for i in first for j in second if frozenset((i, j)) in after.apart]
        still.append({"join": [int(index.track[a]), int(index.track[b])],
                      "measured_apart": [{"tracks": [x, y], "metres": round(d, 2)} for d, x, y in sorted(worst, reverse=True)[:3]],
                      "pairs_measured_apart": len(worst), "a_reviewer_also_said_different": said[:3]})
    report["still_held"] = still
    # the next screens: how many candidates are now offered with the note "tracked at the same time"
    screen = cluster.next_screen(after)
    report["next_screen_same_time_tiles"] = None if screen is None else sum(1 for c in screen["candidates"] if c.get("same_time"))

    # the training sample: negatives before and after
    with np.load(round_dir / "solution.npz") as solution:
        identity_of = [solution[f"identity_{camera.camera}"].astype(np.int64) for camera in scene.cameras]
    with np.load(round_dir / "tracks3d.npz") as tracks:
        identity, t, root, rows = tracks["identity"].astype(np.int64), tracks["t"].astype(np.int64), tracks["root"], tracks["rows"]
    old = sample.choose(scene, identity_of, identity, t, RECIPE["reid_finetune"])
    new = sample.choose(scene, identity_of, identity, t, RECIPE["reid_finetune"], track_root=root, track_rows=rows)
    report["training_sample"] = {"identities": int(len(new.ids)), "negatives_before": int(old.different.sum() // 2),
                                 "negatives_now": int(new.different.sum() // 2),
                                 "same_time_pairs_now_unknown": int((new.overlap & ~new.different).sum() // 2)}

    # the three pairs
    db = ws.db
    answers = []
    for a, b in PAIRS:
        entry = {"tracks": [a, b], "in_index": [a in position, b in position]}
        if a in position and b in position:
            i, j = position[a], position[b]
            entry["one_person_in_build_people"] = bool(after.find(i) == after.find(j))
            entry["a_different_stands"] = bool(frozenset((i, j)) in after.apart)
            entry["tracked_at_the_same_time"] = bool(index.same_time()[i, j])
        found = []
        for row in db.constraints(active_only=False):
            if row["kind"] not in ("same", "different", "duplicate", "split") or not row["a"] or not row["b"]:
                continue
            first, second = index.tracks_of_keys(ws, row["a"]), index.tracks_of_keys(ws, row["b"])
            tracks_a, tracks_b = {int(index.track[k]) for k in first}, {int(index.track[k]) for k in second}
            if (a in tracks_a and b in tracks_b) or (b in tracks_a and a in tracks_b):
                found.append({"id": row["id"], "kind": row["kind"], "source": row["source"], "round": row["round"],
                              "active": bool(row["active"]), "superseded_by": row.get("superseded_by"),
                              "task": row.get("task_id"), "task_type": row["detail"].get("task_type")})
        entry["constraints"] = found
        answers.append(entry)
    report["three_pairs"] = answers
    statuses = Counter((task["type"], task["status"]) for status in ("answered", "skipped", "open") for task in db.tasks(status=status))
    report["tasks_not_applied_yet"] = {f"{kind}:{status}": count for (kind, status), count in sorted(statuses.items())}
    (OUT / "felix_held.json").write_text(json.dumps(report, indent=1, default=int), encoding="utf-8")
    print(json.dumps(report, indent=1, default=int))


if __name__ == "__main__":
    main()

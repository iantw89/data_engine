"""Step 5: the root cause behind the owner's example - single-camera tracklets that hop between the same few
people and back while they overlap in the image - counted recording-wide, and how much answered work sits on them.

    .venv\\Scripts\\python.exe experiments\\answer_generalisation\\alternation.py  > <scratch>\\alternation.txt

An *alternating stretch* of a 2D tracklet: at least MIN_CHANGES changes of label between consecutive labelled
detections, each at most GAP_S after the previous change, in which at least one label COMES BACK after another
one (A, B, A). The "comes back" condition is what separates a tracker hopping between people from a track that
merely breaks into fragments (a fragment's label never returns).

  golden  label = the reference person (truth), and for comparison the identity of the engine's solution: does
          the solution's own labelling find the stretches the reference shows?
  felix   label = identity in round 19 (no truth). Stretches, their detections, the people in them, and the
          answered questions with an image inside one (2 s margin) - by type, with the reviewer's seconds; then
          the questions per stretch, and per *scene* (stretches of any camera that overlap in time and share an
          identity): the unit one "who stands where during this interval" decision would cover.

Also printed for felix: churn of the unknown ledger between rounds (how many open questions a full round
closes and opens), as the measure of how stale a queue gets while the estimate moves.
Read-only on the workspaces.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np

from common import FELIX, GOLDEN, SCRATCH, database

from data_engine.config import RECIPE  # noqa: E402
from data_engine.solve.scene import load_scene  # noqa: E402
from data_engine.workspace import Workspace  # noqa: E402

from golden import STORE, latest_solution  # noqa: E402

GAP_S, MIN_CHANGES, FPS = 5.0, 3, 10.0


def stretches(scene, label) -> list[dict]:
    out = []
    for camera in scene.cameras:
        who = label[camera.index]
        ok = np.flatnonzero((camera.raw_tracklet >= 0) & (camera.t >= 0) & camera.kept & (who >= 0))
        order = ok[np.lexsort((camera.t[ok], camera.raw_tracklet[ok]))]
        if not len(order):
            continue
        for part in np.split(order, np.flatnonzero(np.diff(camera.raw_tracklet[order])) + 1):
            p, t = who[part], camera.t[part]
            change = np.flatnonzero(p[:-1] != p[1:])
            if len(change) < MIN_CHANGES:
                continue
            groups, current = [], [change[0]]
            for c in change[1:]:
                if t[c] - t[current[-1]] <= GAP_S * FPS:
                    current.append(c)
                else:
                    groups.append(current)
                    current = [c]
            groups.append(current)
            for g in groups:
                if len(g) < MIN_CHANGES:
                    continue
                lo, hi = g[0], g[-1] + 1
                runs = [int(p[lo])] + [int(p[c + 1]) for c in g]
                if len(set(runs)) == len(runs):
                    continue  # nobody comes back: fragments, not hopping
                out.append({"camera": camera.camera, "tracklet": int(camera.raw_tracklet[part[0]]), "t": [int(t[lo]), int(t[hi])],
                            "changes": len(g), "people": sorted(set(runs)), "detections": int(hi - lo + 1),
                            "rows": [int(part[lo]), int(part[hi])]})
    return out


def describe(found: list[dict], name: str) -> None:
    seconds = sum((x["t"][1] - x["t"][0]) / FPS for x in found)
    print(f"-- {name}: {len(found)} alternating stretches, {sum(x['changes'] for x in found)} changes, "
          f"{sum(x['detections'] for x in found)} detections, {seconds:.0f} camera-seconds; people per stretch "
          f"{dict(sorted(Counter(len(x['people']) for x in found).items()))}; changes per stretch median "
          f"{int(np.median([x['changes'] for x in found])) if found else 0}; per camera "
          f"{dict(sorted(Counter(x['camera'] for x in found).items()))}")


def scenes(found: list[dict]) -> list[list[int]]:
    parent = list(range(len(found)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(found):
        for j in range(i):
            b = found[j]
            if a["t"][0] <= b["t"][1] + 100 and b["t"][0] <= a["t"][1] + 100 and set(a["people"]) & set(b["people"]):
                parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i in range(len(found)):
        groups[find(i)].append(i)
    return list(groups.values())


def main() -> None:
    from data_engine.evaluation import load_reference

    print("== golden")
    ws = Workspace(GOLDEN.name)
    scene = load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"])
    reference = load_reference(scene, STORE, GOLDEN.name.split("@")[0])
    solution = latest_solution(GOLDEN)
    truth = stretches(scene, reference.person)
    describe(truth, "reference person (truth)")
    engine = stretches(scene, [solution[f"identity_{c.camera}"] for c in scene.cameras])
    describe(engine, "identity of the engine's solution")
    hit = sum(1 for a in truth if any(b["camera"] == a["camera"] and b["tracklet"] == a["tracklet"] and
                                      b["t"][0] <= a["t"][1] and a["t"][0] <= b["t"][1] for b in engine))
    back = sum(1 for b in engine if any(b["camera"] == a["camera"] and b["tracklet"] == a["tracklet"] and
                                        b["t"][0] <= a["t"][1] and a["t"][0] <= b["t"][1] for a in truth))
    print(f"   true stretches the solution's labelling also shows: {hit} of {len(truth)}; solution stretches that are true: {back} of {len(engine)}")
    # inside a true stretch: are the solution's labels right detection by detection?
    votes = defaultdict(Counter)
    for camera in scene.cameras:
        who, ident = reference.person[camera.index], solution[f"identity_{camera.camera}"]
        use = (who >= 0) & (ident >= 0)
        for i, p in zip(ident[use], who[use]):
            votes[int(i)][int(p)] += 1
    person_of = {i: c.most_common(1)[0][0] for i, c in votes.items()}
    index = {c.camera: c for c in scene.cameras}
    inside = Counter()
    for x in truth:
        camera = index[x["camera"]]
        rows = np.flatnonzero((camera.raw_tracklet == x["tracklet"]) & (camera.t >= x["t"][0]) & (camera.t <= x["t"][1]))
        who, ident = reference.person[camera.index][rows], solution[f"identity_{camera.camera}"][rows]
        for p, i in zip(who, ident):
            if p < 0:
                continue
            inside["labelled detections"] += 1
            inside["no identity" if i < 0 else "right person" if person_of.get(int(i)) == p else "WRONG person"] += 1
    print(f"   inside the true stretches the solution (which cuts tracklets at Autofit's changes and lets geometry "
          f"decide) labels: {dict(inside)}")

    print("\n== felix (labels of round 19; no truth)")
    ws = Workspace(FELIX.name)
    scene = load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"])
    solution = latest_solution(FELIX)
    found = stretches(scene, [solution[f"identity_{c.camera}"] for c in scene.cameras])
    describe(found, "identity of round 19")
    (SCRATCH / "felix_alternating_stretches.json").write_text(json.dumps(found), encoding="utf-8")
    table = json.loads((SCRATCH / "tasks.json").read_text(encoding="utf-8"))
    by_tracklet = defaultdict(list)
    for n, x in enumerate(found):
        by_tracklet[(x["camera"], x["tracklet"])].append(n)
    total, touched, seconds = Counter(), Counter(), Counter()
    per_stretch = defaultdict(set)
    for task in table:
        total[task["type"]] += 1
        hits = set()
        for group in task["groups"].values():
            for key, tracklet, sync in zip(group["keys"], group["tracklet"], group["sync"]):
                for n in by_tracklet.get((key.split("/")[0], tracklet), ()):
                    if found[n]["t"][0] - 20 <= sync <= found[n]["t"][1] + 20:
                        hits.add(n)
        if hits:
            touched[task["type"]] += 1
            seconds[task["type"]] += task["seconds"] or 0
            for n in hits:
                per_stretch[n].add(task["id"])
    print("   answered questions with an image inside an alternating stretch (2 s margin):")
    for kind in sorted(total):
        print(f"     {kind:18s} {touched[kind]:3d} of {total[kind]:3d}  ({seconds[kind] / 60:.1f} min)")
    print(f"     all                {sum(touched.values()):3d} of {sum(total.values()):3d}  ({sum(seconds.values()) / 60:.1f} min)")
    sizes = Counter(min(len(v), 5) for v in per_stretch.values())
    print(f"   stretches touched by a question: {len(per_stretch)} of {len(found)}; questions per touched stretch 1/2/3/4/5+: "
          f"{sizes[1]}/{sizes[2]}/{sizes[3]}/{sizes[4]}/{sizes[5]}")
    grouped = scenes(found)
    tasks_per_scene = [len(set().union(*[per_stretch.get(n, set()) for n in g])) for g in grouped]
    with_tasks = [n for n in tasks_per_scene if n]
    sizes = Counter(min(n, 5) for n in with_tasks)
    print(f"   scenes (stretches overlapping in time within 10 s that share an identity): {len(grouped)}; stretches per scene "
          f"median {int(np.median([len(g) for g in grouped]))}, largest {max(len(g) for g in grouped)}; scenes with an answered "
          f"question: {len(with_tasks)}; questions per such scene 1/2/3/4/5+: {sizes[1]}/{sizes[2]}/{sizes[3]}/{sizes[4]}/{sizes[5]}; "
          f"questions beyond the first of a scene: {sum(n - 1 for n in with_tasks)}")
    big = sorted(zip(tasks_per_scene, grouped), key=lambda x: -x[0])[:6]
    for n, g in big:
        t0, t1 = min(found[i]["t"][0] for i in g) / FPS, max(found[i]["t"][1] for i in g) / FPS
        people = sorted(set().union(*[found[i]["people"] for i in g]))
        print(f"     scene {t0:7.1f}-{t1:7.1f} s: {len(g)} stretches in {sorted({found[i]['camera'] for i in g})}, "
              f"{len(people)} identities, {n} answered questions")

    print("\n== felix: churn of the unknown ledger per round (questions a round closes and opens)")
    db = database()
    for round_number in (18, 19):
        before = db.execute("select kind, count(*) n from unknowns where opened_round < ? and (closed_round is null or closed_round >= ?) "
                            "group by kind", (round_number, round_number)).fetchall()
        closed = dict(db.execute("select kind, count(*) from unknowns where closed_round = ? group by kind", (round_number,)).fetchall())
        opened = dict(db.execute("select kind, count(*) from unknowns where opened_round = ? group by kind", (round_number,)).fetchall())
        answered = dict(db.execute("select u.kind, count(*) from unknowns u join task_unknowns tu on tu.unknown_id = u.id join tasks t "
                                   "on t.id = tu.task_id where t.applied_round = ? group by u.kind", (round_number,)).fetchall())
        print(f"   round {round_number}:")
        for r in before:
            kind = r["kind"]
            print(f"     {kind:16s} open before {r['n']:4d}; answered by a person {answered.get(kind, 0):3d}; closed in the round "
                  f"{closed.get(kind, 0):4d}; newly opened {opened.get(kind, 0):4d}")
    row = db.execute("select count(*) from unknowns u where status='open' and exists (select 1 from tasks t where t.subject=u.subject "
                     "and t.status='applied')").fetchone()[0]
    print(f"   open unknowns of round 19 whose question was already answered AND applied: {row}")
    for r in db.execute("select u.kind, count(*) n from unknowns u where status='open' and exists (select 1 from tasks t where "
                        "t.subject=u.subject and t.status='applied') group by u.kind"):
        print(f"     {r['kind']:16s} {r['n']}")


if __name__ == "__main__":
    main()

"""Hit rates of the suspicion kinds (2026-11-23). Reads scratch copies only.

    set DATA_ENGINE_CONFIG=<site file of a scratch data root that holds copies of felix and golden>
    python experiments/inconsistencies/measure.py felix   -> <data root>/../measure_felix.json
    python experiments/inconsistencies/measure.py golden  -> <data root>/../measure_golden.json

felix: no reference. What is known: three "different" answers the owner confirmed were mistakes (tracks 5196/5681,
7490/9051, 3760/4047), and the crops the owner flagged as someone else. golden: the reference - a track's person is
the reference person most of its labelled index crops show.
"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

FELIX = "felix_20251223173052_20251223183103"
GOLDEN = "golden_20250505071549_20250505080000@first600s"
LABELS = Path(r"C:\Users\iantw\git\data_management\data\labels")
KNOWN = [(5196, 5681), (7490, 9051), (3760, 4047)]


def common(ws):
    from data_engine.tasks import cluster, inconsistency

    index = cluster.load_index(ws)
    tick = time.time()
    state = cluster.state_of(ws, index)
    state_s = time.time() - tick
    tick = time.time()
    items = inconsistency.detect(ws, index, state)
    detect_s = time.time() - tick
    found = inconsistency.statements(ws, index)
    tick = time.time()
    inconsistency.found(ws, index)
    first_s = time.time() - tick
    tick = time.time()
    inconsistency.found(ws, index)
    cached_s = time.time() - tick
    report = {"tracks": len(index), "crops": len(index.crop_key), "statements": dict(collections.Counter(s.kind for s in found)),
              "items": dict(collections.Counter(item["kind"] for item in items)),
              "seconds": {"build_people_state": round(state_s, 2), "detect": round(detect_s, 2), "list_first": round(first_s, 2),
                          "list_again": round(cached_s, 4)}}
    return index, state, items, {s.sid: s for s in found}, report


def pair_table(index, same: np.ndarray, known: np.ndarray) -> dict:
    """What the appearance rule says about every pair of tracks whose truth is known: how many answers of each kind
    it would call wrong, were a person to give them. ``same``: (T, T) the pair is one person; ``known``: (T, T)."""
    from data_engine.tasks import inconsistency

    settings = inconsistency.recipe()
    table = collections.Counter()
    T = len(index)
    for a in range(T):
        for b in range(a + 1, T):
            if not known[a, b] or index.coexist[a, b]:
                continue
            item = inconsistency.Statement("x", "same", "same", ["a"], ["b"], ta=[a], tb=[b])
            own, generic, counts = inconsistency._sums(index)
            item.crops = int(min(counts[a], counts[b]))
            item.own = inconsistency._cosine(own[a], own[b])
            item.generic = inconsistency._cosine(generic[a], generic[b]) if generic is not None else None
            look = inconsistency.looks(item, settings) or "nothing strong"
            table[("one person" if same[a, b] else "two people", f"looks {look}")] += 1
    return {f"{truth}: {look}": n for (truth, look), n in sorted(table.items())}


def felix() -> dict:
    from data_engine.tasks import inconsistency
    from data_engine.workspace import Workspace

    ws = Workspace(FELIX)
    index, state, items, by_id, report = common(ws)
    settings = inconsistency.recipe()
    rank = {}
    for a, b in KNOWN:
        where = [n for n, item in enumerate(items) if item["kind"] == "clash" and set(item["tracks"]) == {a, b}]
        suspect = by_id[items[where[0]]["suspect"]] if where else None
        rank[f"{a}/{b}"] = {"position_in_list": where[0] + 1 if where else None,
                            "suspect_is_the_different": bool(suspect and suspect.kind == "different"),
                            "looks": items[where[0]]["looks"] if where else None}
    report["known_mistakes"] = rank
    table = collections.Counter()
    for s in by_id.values():
        if s.own is None or s.flag:
            continue
        table[(s.kind, inconsistency.looks(s, settings) or "nothing strong")] += 1
    report["answers_by_what_appearance_says"] = {f"{kind}: looks {look}": n for (kind, look), n in sorted(table.items())}
    report["clash_suspects"] = [
        {"tracks": item["tracks"], "answer": by_id[item["suspect"]].kind, "from": by_id[item["suspect"]].task_type,
         "own": None if by_id[item["suspect"]].own is None else round(by_id[item["suspect"]].own, 3),
         "generic": None if by_id[item["suspect"]].generic is None else round(by_id[item["suspect"]].generic, 3),
         "tracked_at_same_time": by_id[item["suspect"]].coexist, "clashes_with": item["clashes"], "looks": item["looks"]}
        for item in items if item["kind"] == "clash"]
    scores = inconsistency.crop_scores(index)
    flagged = set()
    for s in by_id.values():
        if s.flag == "other_person" and len(s.a) == 1:
            flagged.add(s.a[0])
    where = {key: n for n, key in enumerate(index.crop_key)}
    marked = np.zeros(len(scores), bool)
    marked[[where[key] for key in flagged if key in where]] = True
    counts = np.bincount(index.crop_track, minlength=len(index))
    usable = ~np.isnan(scores) & (counts[index.crop_track] >= int(settings["crop_min_crops"]))
    report["odd_crop"] = {"crops_flagged_by_the_owner_in_index": int(marked.sum()), "by_threshold": {
        str(limit): {"raised": int((usable & (scores <= limit)).sum()), "of_them_flagged_by_the_owner": int((usable & marked & (scores <= limit)).sum())}
        for limit in (0.1, 0.2, 0.25, 0.3, 0.4, 0.5)}}
    split = inconsistency.split_scores(index)
    report["two_people"] = {"tracks_scored": int((~np.isnan(split[:, 0])).sum()),
                            "by_threshold": {str(limit): int((split[:, 0] <= limit).sum()) for limit in (0.3, 0.4, 0.45, 0.5, 0.6, 0.7)},
                            "listed": [{"track": item["track"], "score": item["score"]} for item in items if item["kind"] == "two_people"]}
    report["same_time"] = [{"people": [len(p) for p in item["people"]], "overlap_s": item["overlap_s"], "looks": item["looks"]}
                           for item in items if item["kind"] == "same_time"]
    report["held_joins_in_state"] = len(state.held)
    # pairs of tracks as the owner built them: one group -> one person; called different by the owner -> two people
    T = len(index)
    root = np.array([state.find(k) for k in range(T)])
    same = root[:, None] == root[None, :]
    apart = np.zeros((T, T), bool)
    for pair in state.apart:
        if len(pair) == 2:
            a, b = tuple(pair)
            apart[a, b] = apart[b, a] = True
    report["pairs_of_tracks_by_what_the_owner_built"] = pair_table(index, same, same | apart)
    return report


def golden() -> dict:
    from data_engine.evaluation import load_reference
    from data_engine.solve.scene import load_scene
    from data_engine.tasks import inconsistency
    from data_engine.workspace import Workspace

    ws = Workspace(GOLDEN)
    index, state, items, by_id, report = common(ws)
    settings = inconsistency.recipe()
    from data_engine.config import RECIPE

    scene = load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)
    reference = load_reference(scene, LABELS, GOLDEN.split("@")[0])
    camera_of = {camera.camera: camera.index for camera in scene.cameras}
    # the reference labels every fifth frame and the index's crops lie on others: a crop's person is that of the
    # nearest labelled detection of its own tracklet, at most a second away
    nearest = []
    for camera in scene.cameras:
        labels = reference.person[camera.index]
        rows = np.flatnonzero((labels >= 0) & (camera.raw_tracklet >= 0) & (camera.t >= 0))
        order = rows[np.lexsort((camera.t[rows], camera.raw_tracklet[rows]))]
        nearest.append((order, camera.raw_tracklet[order].astype(np.int64) * 1_000_000 + camera.t[order]))
    who = np.full(len(index.crop_key), -1)
    for n, (c, r) in enumerate(zip(index.crop_camera, index.crop_row)):
        camera = scene.cameras[camera_of[index.cameras[int(c)]]]
        order, keys = nearest[camera.index]
        tracklet, t = int(camera.raw_tracklet[int(r)]), int(camera.t[int(r)])
        if tracklet < 0 or t < 0 or not len(order):
            continue
        at = int(np.searchsorted(keys, tracklet * 1_000_000 + t))
        best = None
        for j in (at - 1, at):
            if 0 <= j < len(order) and int(camera.raw_tracklet[order[j]]) == tracklet and abs(int(camera.t[order[j]]) - t) <= 10:
                if best is None or abs(int(camera.t[order[j]]) - t) < abs(int(camera.t[order[best]]) - t):
                    best = j
        if best is not None:
            who[n] = int(reference.person[camera.index][order[best]])
    T = len(index)
    person, mixed, labelled = np.full(T, -1), np.zeros(T, bool), np.zeros(T, int)
    for k in range(T):
        labels = who[index.crops_of(k)]
        labels = labels[labels >= 0]
        labelled[k] = len(labels)
        if len(labels):
            people, counts = np.unique(labels, return_counts=True)
            person[k] = int(people[np.argmax(counts)])
            mixed[k] = bool(len(labels) - counts.max() >= max(2, 0.1 * len(labels)))
    report["tracks_labelled"] = int((person >= 0).sum())
    report["tracks_mixed_by_reference"] = int(mixed.sum())
    split = inconsistency.split_scores(index)
    scored = ~np.isnan(split[:, 0]) & (person >= 0)
    report["two_people"] = {"tracks_scored": int(scored.sum()), "mixed_among_them": int((scored & mixed).sum()),
                            "lowest": [{"track": int(index.track[k]), "score": round(float(split[k, 0]), 3), "mixed": bool(mixed[k]),
                                        "labelled_crops": int(labelled[k])} for k in np.argsort(np.where(scored, split[:, 0], 9))[:8]],
                            "by_threshold": {str(limit): {"raised": int((scored & (split[:, 0] <= limit)).sum()),
                                                          "mixed": int((scored & mixed & (split[:, 0] <= limit)).sum())}
                                             for limit in (0.3, 0.45, 0.6, 0.7, 0.8)}}
    scores = inconsistency.crop_scores(index)
    counts = np.bincount(index.crop_track, minlength=T)
    known = (who >= 0) & ~np.isnan(scores) & (counts[index.crop_track] >= int(settings["crop_min_crops"]))
    wrong = known & (who != person[index.crop_track])
    report["odd_crop"] = {"crops_labelled": int(known.sum()), "of_them_not_the_tracks_person": int(wrong.sum()), "by_threshold": {
        str(limit): {"raised": int((known & (scores <= limit)).sum()), "not_the_tracks_person": int((wrong & (scores <= limit)).sum())}
        for limit in (0.1, 0.2, 0.25, 0.3, 0.4, 0.5)}}
    judged = []
    for item in items:
        if item["kind"] not in ("clash", "appearance") or not item.get("suspect"):
            continue
        s = by_id[item["suspect"]]
        people = sorted({int(person[k]) for k in s.ta + s.tb})
        truly_same = len(people) == 1
        judged.append({"kind": item["kind"], "answer": s.kind, "tracks": item["tracks"], "reference_people": people,
                       "suspect_is_wrong_by_reference": (s.kind == "same") != truly_same if -1 not in people else None, "looks": item["looks"]})
    report["answers_suspected"] = judged
    table = collections.Counter()
    for s in by_id.values():
        if s.own is None or s.flag or not s.ta or not s.tb:
            continue
        people = {int(person[k]) for k in s.ta + s.tb}
        if -1 in people:
            continue
        right = (s.kind == "same") == (len(people) == 1)
        table[(s.kind, inconsistency.looks(s, settings) or "nothing strong", "right" if right else "WRONG by reference")] += 1
    report["answers_by_what_appearance_says"] = {f"{kind}: looks {look}: {verdict}": n for (kind, look, verdict), n in sorted(table.items())}
    known = (person[:, None] >= 0) & (person[None, :] >= 0)
    report["pairs_of_tracks_by_reference"] = pair_table(index, person[:, None] == person[None, :], known)
    return report


if __name__ == "__main__":
    from data_engine.config import load_site

    name = sys.argv[1]
    result = felix() if name == "felix" else golden()
    target = Path(load_site().data_root).parent / f"measure_{name}.json"
    target.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))

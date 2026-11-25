"""The join rule's own procedure on finer units of golden than its 27 tracks (2026-11-23).

    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\reid_join\\golden_site.json
    python experiments/reid_join/golden_units.py          -> reid_join/golden_units.json

Units cut with the reference: a person's minute (never two units of one minute), and the adopted tracker's
tracklets with a clear majority person (never two tracklets less than 10 s apart). On them the rule itself runs
(``reid_join.propose``: complete linkage, the most alike pair of groups first), with the vectors of
``experiments/reid_tracking``: the engine-trained model of golden (``own_blank``) and the generic model
(``general_blank``), up to 24 detections per unit spread over its time - every labelled detection, not only clear
views. An idealisation: the units are pure by construction, and there are no tracks to say who is at the same time
as whom beyond the unit's own minute.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from replay_golden import GOLDEN, HALF, OUT, open_golden, reference_of  # noqa: E402

EMB = Path("C:/data_engine_data/_scratch/reid_tracking/emb")
GRID = ((0.95, 0.7), (0.95, 0.0), (0.95, 0.6), (0.95, 0.65), (0.95, 0.75), (0.95, 0.8), (0.93, 0.7), (0.97, 0.7), (0.93, 0.75), (0.9, 0.7), (0.9, 0.0))


def main() -> None:
    from data_engine.config import RECIPE
    from data_engine.solve.cluster_index import ClusterIndex
    from data_engine.tasks import cluster, reid_join

    ws, scene = open_golden()
    picked, slot_of, n = [], [], 0
    for camera in scene.cameras:
        rows = np.flatnonzero(camera.kept)
        table = np.full(len(camera.kept), -1, np.int64)
        table[rows] = n + np.arange(len(rows))
        slot_of.append(table)
        picked.append(np.column_stack([np.full(len(rows), camera.index), rows]))
        n += len(rows)
    picked = np.concatenate(picked)
    assert np.array_equal(picked, np.load(EMB / "picked.npy")), "the copy's slots are not the experiment's"
    person = np.load(OUT.parent / "reid_check" / "person.npy")
    own, generic = np.load(EMB / "own_blank.npy", mmap_mode="r"), np.load(EMB / "general_blank.npy", mmap_mode="r")
    t_of = np.concatenate([camera.t[picked[picked[:, 0] == camera.index, 1]] for camera in scene.cameras])
    has = (person >= 0) & np.load(EMB / "valid.npy")
    assert all(bool(np.any(own[s])) for s in np.flatnonzero(has)[::997]), "own_blank holds the labelled slots"

    def unit(v: np.ndarray) -> np.ndarray:
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

    def index_of(blocks, first, last, coexist, per_unit=24) -> ClusterIndex:
        crop_track, slots = [], []
        for k, block in enumerate(blocks):
            block = block[np.argsort(t_of[block], kind="stable")]
            take = block if len(block) <= per_unit else block[np.linspace(0, len(block) - 1, per_unit).astype(int)]
            crop_track += [k] * len(take)
            slots += take.tolist()
        slots = np.array(slots)
        sizes = np.array([len(b) for b in blocks])
        return ClusterIndex(round=0, weights_sha256="own", cameras=[c.camera for c in scene.cameras], track=np.arange(len(blocks)),
                            first=np.array(first), last=np.array(last), detections=sizes, head=sizes, coexist=coexist,
                            crop_track=np.array(crop_track), crop_camera=picked[slots, 0], crop_row=picked[slots, 1],
                            crop_t=t_of[slots], crop_key=[f"{c}/{r}/0" for c, r in picked[slots]],
                            vectors=unit(np.asarray(own[slots], np.float32)), generic=unit(np.asarray(generic[slots], np.float32)))

    def evaluate(index, who, second) -> dict:
        T = len(index)
        usable = np.triu(np.ones((T, T), bool), 1) & ~index.coexist
        same = usable & (who[:, None] == who[None, :])
        found = reid_join.sims(index)
        rows = []
        for recording, generic_min in GRID:
            settings = {**RECIPE["reid_join"], "recording_min": recording, "generic_min": generic_min}
            proposal = reid_join.propose(index, cluster.State(index), settings, dataset_id=GOLDEN, audit=False)
            people_of = [sorted({int(who[k]) for k in join.a + join.b}) for join in proposal.made]
            wrong = [people for people in people_of if len(people) > 1]
            groups = cluster.State(index, machine=[(join.a[0], join.b[0]) for join in proposal.made]).groups()
            late = [people for join, people in zip(proposal.made, people_of) if all(second[k] for k in join.a + join.b)]
            passing = reid_join.passes(found, index, settings)
            rows.append({"recording_min": recording, "generic_min": generic_min, "joins": len(proposal.made),
                         "right": len(people_of) - len(wrong), "wrong": len(wrong), "wrong_people": wrong[:6],
                         "groups_that_mix_people": sum(1 for m in groups.values() if len({int(who[k]) for k in m}) > 1),
                         "groups_after": len(groups),
                         "second_half_only": {"joins": len(late), "wrong": sum(len(people) > 1 for people in late)},
                         "pairs_passing_alone": {"same": int((passing & same).sum()), "other": int((passing & usable & ~same).sum())}})
        other = usable & ~same
        alike = sorted(((float(found.own[i, j]), float(found.generic[i, j]), int(who[i]), int(who[j])) for i, j in zip(*np.nonzero(other & (found.own >= 0.9)))),
                       reverse=True)
        return {"units": T, "people": int(len(set(who.tolist()))), "joins_needed": T - int(len(set(who.tolist()))),
                "same_pairs": int(same.sum()), "other_pairs": int(other.sum()), "rows": rows,
                # pairs of units of DIFFERENT people that the recording's model puts at 0.9 or more: what the generic model says
                "different_people_at_0.9_or_more_by_the_recordings_model": {
                    "pairs": len(alike), "people": sorted({tuple(sorted(item[2:])) for item in alike}),
                    "highest_generic": round(max((item[1] for item in alike), default=float("nan")), 4),
                    "generic_of_those_at_0.95_or_more": sorted((round(item[1], 3) for item in alike if item[0] >= 0.95), reverse=True)[:12]}}

    report = {}
    # one person's minute
    slots = np.flatnonzero(has)
    key = person[slots].astype(np.int64) * 1000 + t_of[slots] // 600
    order = np.argsort(key, kind="stable")
    slots, key = slots[order], key[order]
    blocks = [slots[b] for b in np.split(np.arange(len(slots)), np.flatnonzero(np.diff(key)) + 1) if len(b) >= 5]
    who = np.array([int(person[b[0]]) for b in blocks])
    minute = np.array([int(t_of[b[0]] // 600) for b in blocks])
    together = minute[:, None] == minute[None, :]
    np.fill_diagonal(together, False)
    report["person_minutes"] = evaluate(index_of(blocks, minute * 600, minute * 600 + 599, together), who, minute * 600 >= HALF)
    # the adopted tracker's tracklets with a clear majority person
    reference = reference_of(scene)
    blocks, who, first, last = [], [], [], []
    for camera in scene.cameras:
        tracklet, label = camera.raw_tracklet, reference.person[camera.index]
        rows = np.flatnonzero((tracklet >= 0) & (slot_of[camera.index] >= 0) & (camera.t >= 0))
        rows = rows[has[slot_of[camera.index][rows]]]
        order = rows[np.argsort(tracklet[rows], kind="stable")]
        for block in np.split(order, np.flatnonzero(np.diff(tracklet[order])) + 1):
            labelled = label[block][label[block] >= 0]
            if len(labelled) < 5:
                continue
            people, counts = np.unique(labelled, return_counts=True)
            if counts.max() < 0.9 * len(labelled):
                continue
            blocks.append(slot_of[camera.index][block])
            who.append(int(people[np.argmax(counts)]))
            first.append(int(camera.t[block].min()))
            last.append(int(camera.t[block].max()))
    first_a, last_a = np.array(first), np.array(last)
    near = ~((first_a[:, None] - last_a[None, :] >= 100) | (first_a[None, :] - last_a[:, None] >= 100))
    np.fill_diagonal(near, False)
    report["tracklets"] = evaluate(index_of(blocks, first, last, near), np.array(who), first_a >= HALF)
    (OUT / "golden_units.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for name, value in report.items():
        print(f"== {name}: {value['units']} units of {value['people']} people, {value['joins_needed']} joins needed; "
              f"pairs: {value['same_pairs']} same, {value['other_pairs']} other")
        for row in value["rows"]:
            print("   ", json.dumps(row))
        print("   ", json.dumps(value["different_people_at_0.9_or_more_by_the_recordings_model"]))


if __name__ == "__main__":
    main()

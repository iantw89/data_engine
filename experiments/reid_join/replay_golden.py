"""The join rule on golden, against the reference (2026-11-23).

    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\reid_join\\golden_site.json     (a scratch copy; recovery held)
    python -m data_engine.cli cluster-index golden_20250505071549_20250505080000@first600s
    python experiments/reid_join/replay_golden.py replay     -> reid_join/golden_replay.json
    python experiments/reid_join/replay_golden.py round      a real round with the rule on: review, adopt, autofit, solve
    python experiments/reid_join/replay_golden.py contradict a reviewer's "different" against one of its joins, and a round

The copy holds golden's round 8 (no human answer in it) and the model the ENGINE trained on round 8's tracks
(``experiments/reid_tracking/golden_own.py``; never shown the reference) - not g0. Truth: a track's person is the
reference person most of its labelled detections show. The rule is ``data_engine.tasks.reid_join``; ``round`` and
``contradict`` switch it on for their own process only, with no warm-up (golden has no Build-people answers to warm
up on) and no audit sample, to see what the engine does with its joins.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

OUT = Path("C:/data_engine_data/_scratch/reid_join")
GOLDEN = "golden_20250505071549_20250505080000@first600s"
LABELS = Path(r"C:\Users\iantw\git\data_management\data\labels")
HALF = 3054  # the second half starts here (experiments/reid_tracking/common.py)


def open_golden():
    from data_engine.config import RECIPE
    from data_engine.solve.scene import load_scene
    from data_engine.workspace import Workspace

    ws = Workspace(GOLDEN)
    assert "_scratch/reid_join" in Path(ws.root).as_posix(), ws.root  # the scratch copy, never the live workspace
    return ws, load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"], rays=False)


def reference_of(scene):
    from data_engine.evaluation import load_reference

    return load_reference(scene, LABELS, GOLDEN.split("@")[0])


def identities(ws, scene):
    with np.load(ws.latest_round_file("solution.npz")) as data:
        return [data[f"identity_{camera.camera}"].astype(np.int64) for camera in scene.cameras]


def people_of_tracks(scene, reference, identity, tracks) -> dict[int, dict]:
    """Per track (identity): the reference person most of its labelled detections show, and how pure it is."""
    found = {}
    for track in tracks:
        labels = np.concatenate([reference.person[camera.index][identity[camera.index] == int(track)] for camera in scene.cameras])
        labels = labels[labels >= 0]
        if not len(labels):
            found[int(track)] = {"person": -1, "labelled": 0, "share": 0.0}
            continue
        people, counts = np.unique(labels, return_counts=True)
        found[int(track)] = {"person": int(people[np.argmax(counts)]), "labelled": int(len(labels)),
                             "share": round(float(counts.max() / len(labels)), 4)}
    return found


def scores(scene, reference, labels, restrict=None) -> dict:
    from data_engine.evaluation import Reference, cross_camera_pairs, score

    if restrict is not None:
        person = [np.where(camera.t >= restrict, reference.person[camera.index], -1) for camera in scene.cameras]
        reference = Reference(person, reference.labelled_frames, reference.observations, reference.matched, reference.people)
    s, p = score(scene, reference, labels), cross_camera_pairs(scene, reference, labels)
    per = s["per_person"]
    return {"identities": s["labels"], "mixed_identities": s["mixed_labels"], "impure": s["impure_observations"],
            "fragments_per_person": round(float(np.mean([v["fragments"] for v in per.values()])), 2),
            "pair_precision": p["precision"], "pair_recall": p["recall"], "wrong_pairs": p["wrong_pairs"], "coverage": s["coverage"]}


def replay() -> None:
    from data_engine.config import RECIPE
    from data_engine.tasks import cluster, reid_join

    ws, scene = open_golden()
    index = cluster.load_index(ws)
    assert index is not None and index.generic is not None, "build the index first (data-engine cluster-index)"
    reference = reference_of(scene)
    who = people_of_tracks(scene, reference, identities(ws, scene), index.track)
    person = np.array([who[int(t)]["person"] for t in index.track])
    found = reid_join.sims(index)
    base = {**RECIPE["reid_join"], "enabled": True}
    T = len(index)
    human = cluster.state_of(ws, index, machine=False)
    upper = np.triu(np.ones((T, T), bool), 1) & ~index.coexist
    same = upper & (person[:, None] == person[None, :]) & (person[:, None] >= 0)
    other = upper & (person[:, None] != person[None, :]) & (person[:, None] >= 0) & (person[None, :] >= 0)
    report = {"tracks": T, "crops": int(len(index.crop_key)), "people_in_the_reference": int(len(set(person[person >= 0].tolist()))),
              "tracks_by_person": {str(p): [int(index.track[k]) for k in np.flatnonzero(person == p)] for p in sorted(set(person.tolist()))},
              "least_pure_tracks": sorted(({"track": t, **v} for t, v in who.items()), key=lambda item: item["share"])[:5],
              "joins_needed": int(T - len(set(person.tolist()))),
              "pairs_never_at_the_same_time": {"same_person": int(same.sum()), "other": int(other.sum())},
              "human_answers_in_the_copy": {"groups_of_two_or_more": sum(1 for m in human.groups().values() if len(m) > 1),
                                            "different_pairs": len(human.apart)}}

    def label(join) -> str:
        people = {int(person[k]) for k in join.a + join.b}
        return "unlabelled" if -1 in people else "right" if len(people) == 1 else "wrong"

    def run(settings) -> dict:
        proposal = reid_join.propose(index, human, settings, dataset_id=GOLDEN, audit=False)
        counts = {"right": 0, "wrong": 0, "unlabelled": 0}
        for join in proposal.made:
            counts[label(join)] += 1
        second = [join for join in proposal.made if min(int(index.first[k]) for k in join.a + join.b) >= HALF]
        return {"joins": len(proposal.made), **counts, "of_needed": report["joins_needed"],
                "second_half_only": {"joins": len(second), "wrong": sum(label(j) == "wrong" for j in second)},
                "pairs_passing_alone": {"same": int((reid_join.passes(found, index, settings) & same).sum()),
                                        "other": int((reid_join.passes(found, index, settings) & other).sum())},
                "made": [{"a": [int(index.track[k]) for k in j.a], "b": [int(index.track[k]) for k in j.b], "recording": round(j.recording, 4),
                          "generic": round(j.generic, 4), "label": label(j), "people": sorted({int(person[k]) for k in j.a + j.b})}
                         for j in proposal.made]}

    report["candidate_rule"] = run(base)
    report["recording_model_alone"] = run({**base, "generic_min": 0.0})
    grid = []
    for recording in (0.93, 0.94, 0.95, 0.96, 0.97):
        for generic in (0.0, 0.6, 0.65, 0.7, 0.75, 0.8):
            for min_crops in (4, 8, 12):
                if min_crops != 4 and (recording, generic) != (0.95, 0.7):
                    continue
                cell = run({**base, "recording_min": recording, "generic_min": generic, "min_crops": min_crops})
                grid.append({"recording_min": recording, "generic_min": generic, "min_crops": min_crops,
                             **{key: cell[key] for key in ("joins", "right", "wrong", "unlabelled")},
                             "pairs_passing_alone": cell["pairs_passing_alone"]})
    report["grid"] = grid
    # the most alike pairs of different people, by each model
    worst = sorted(((float(found.own[i, j]), float(found.generic[i, j]), int(index.track[i]), int(index.track[j]), int(person[i]), int(person[j]))
                    for i, j in zip(*np.nonzero(other))), reverse=True)[:8]
    report["most_alike_pairs_of_different_people"] = [
        {"recording": round(a, 4), "generic": round(g, 4), "tracks": [x, y], "people": [p, q]} for a, g, x, y, p, q in worst]
    (OUT / "golden_replay.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for key, value in report.items():
        if key == "grid":
            print("== grid")
            for row in value:
                print("   ", json.dumps(row))
        else:
            print(f"== {key}\n   ", json.dumps(value)[:1800])


def _switch_on() -> None:
    from data_engine.config import RECIPE

    RECIPE["reid_join"].update({"enabled": True, "warmup": 0, "audit_share": 0.0, "audit_share_near": 0.0})


def _state(ws, scene, reference) -> dict:
    from data_engine.tasks import reid_join

    identity = identities(ws, scene)
    solve = json.loads(ws.latest_round_file("solve.json").read_text(encoding="utf-8"))
    event = next((e for e in solve.get("events") or [] if e.get("step") == "identity"), {})
    info = reid_join.summary(ws.db, ws)
    return {"round_dir": ws.latest_round_file("solution.npz").parent.name,
            "identities_in_solution": int(len(np.unique(np.concatenate([i[i >= 0] for i in identity])))),
            "all": scores(scene, reference, identity), "second_half": scores(scene, reference, identity, HALF),
            "machine_links_in_the_solve": event.get("machine_links"), "machine_links_held": event.get("machine_links_held"),
            "human_links_held": len(event.get("human_links_held") or []),
            "open_questions": {row["kind"]: int(row["n"]) for row in ws.db.query(
                "SELECT kind, COUNT(*) AS n FROM unknowns WHERE status = 'open' GROUP BY kind")},
            "rule": {key: info[key] for key in ("state", "joined", "withdrawn", "confirmed", "rejected", "suspended_by")}}


def round_(name: str = "round") -> None:
    from data_engine.engine import Engine
    from data_engine.tasks import reid_join

    _switch_on()
    ws, scene = open_golden()
    reference = reference_of(scene)
    out = {"before": _state(ws, scene, reference)}
    started = time.time()
    result = Engine(ws).advance(until="solve", force=("autofit", "solve"))
    out["advance"] = {"seconds": round(time.time() - started, 1), "stages_run": result.get("stages_run"), "stopped": result.get("stopped")}
    ws.db.close()
    ws, scene = open_golden()
    out["after"] = _state(ws, scene, reference_of(scene))
    out["joins_recorded"] = [{"id": c["id"], "active": bool(c["active"]), "round": c["round"], "tracks": c["detail"].get("tracks"),
                              "similarity": c["detail"].get("similarity"), "revoked": c["detail"].get("revoked")}
                             for c in reid_join.joins(ws.db, active_only=False)]
    (OUT / f"golden_{name}.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))


def contradict() -> None:
    """A reviewer says two tracks the rule joined are different people; the next round has to undo the join."""
    from data_engine.tasks import reid_join

    ws, _scene = open_golden()
    made = reid_join.joins(ws.db)
    assert made, "run 'round' first"
    target = made[0]
    note = "experiments/reid_join/replay_golden.py contradict"
    if not any(c["detail"].get("note") == note for c in ws.db.constraints("different")):
        said = ws.db.add_constraint("different", target["a"][:2], target["b"][:2], source="human", round_number=ws.db.current_round(),
                                    detail={"task_type": "person_review", "note": note})
        print(f"a reviewer's 'different' (constraint {said}) against the rule's join {target['id']} of tracks {target['detail'].get('tracks')}")
    ws.db.close()
    round_("contradict")


if __name__ == "__main__":
    {"replay": replay, "round": round_, "contradict": contradict}[sys.argv[1]]()

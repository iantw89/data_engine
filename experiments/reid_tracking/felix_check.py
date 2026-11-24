"""Generic model against the recording's fine-tuned model on felix, judged by what the owner answered (2026-11-23).

    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\reid_check\\felix_site.json
    python experiments/reid_tracking/felix_check.py embed      # GPU: the index's crops with the generic model
    python experiments/reid_tracking/felix_check.py analyse

Works on a scratch copy of felix (the round's files, and a backup of the live database taken read-only); the live
workspace is not opened. The crops are those of the Build-people index of round 22 (3,795 clear views of 196 tracks),
read from the kept crop store; the index holds their vectors of the recording's model (trained 2026-11-22 on the
tracks of round 19: positives are crops of one track, negatives only tracks known to be other people).

Truth: the people as built by the owner's answers (applied same / different, and the Build people screens answered
since - all of those after the model was trained). For a track k of a person built from two or more tracks:
  relevant   the person's other tracks;
  negatives  tracks known to be someone else that the model was not trained to push away from k: a track that is
             tracked at the same time as ANOTHER track of the person (not k itself), or that the owner ruled out
             against the person. Tracks tracked at the same time as k itself are left out (never offered, and the
             fine-tune trained on exactly those pairs).
Measures per query track, then averaged: AUC (a relevant track ranks above a negative), and whether the most alike
track is a relevant one. Intervals: bootstrap over people.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

OUT = Path("C:/data_engine_data/_scratch/reid_check")
FELIX = "felix_20251223173052_20251223183103"
CROPS = Path("C:/data_engine_data/_scratch/cluster_build/data_root") / FELIX / "evidence" / "reid_crops"  # a copy of the live store
SETS = ("tuned_index", "tuned_blank", "generic_blank", "generic_plain")


def open_felix():
    from data_engine.solve.cluster_index import ClusterIndex
    from data_engine.workspace import Workspace

    ws = Workspace(FELIX)
    assert str(OUT) in str(ws.root), ws.root  # the scratch copy, never the live workspace
    index = ClusterIndex.load(ws.path("rounds", "r022"))
    return ws, index


def embed() -> None:
    import torch

    from data_engine.reid_finetune import train
    from data_engine.reid_finetune.model import CropStore, embed_crops

    ws, index = open_felix()
    store = CropStore(CROPS)
    n = len(index.crop_row)
    images = np.zeros((n, 384, 128, 3), np.uint8)
    others = np.zeros((n, 384, 128), np.uint8)
    valid = np.zeros(n, bool)
    for c, camera in enumerate(index.cameras):
        mine = np.flatnonzero(index.crop_camera == c)
        assert not len(store.missing(camera, index.crop_row[mine])), camera
        images[mine], others[mine], valid[mine] = store.get(camera, index.crop_row[mine])
    assert valid.all()
    generic = train.base_model(ws, "cuda").eval()
    tuned = train.base_model(ws, "cuda")
    tuned.load_state_dict(torch.load(ws.path("reid_finetune", "model.pt"), map_location="cpu", weights_only=True), strict=False)
    tuned.cuda().eval()
    found = {"tuned_blank": embed_crops(tuned, images, others, batch=256, half=False),
             "tuned_blank_half": embed_crops(tuned, images, others, batch=512, half=True),
             "generic_blank": embed_crops(generic, images, others, batch=256, half=False),
             "generic_plain": embed_crops(generic, images, None, batch=256, half=False)}
    held = index.vectors.astype(np.float32)
    report = {"crops": int(n)}
    for name in ("tuned_blank", "tuned_blank_half"):
        v = found[name].astype(np.float32)
        report[name + " against the index's vectors"] = {
            "largest_difference": float(np.abs(v - held).max()),
            "lowest_cosine": float(((v * held).sum(1) / (np.linalg.norm(v, axis=1) * np.linalg.norm(held, axis=1))).min())}
    np.savez(OUT / "felix_vectors.npz", **found)
    (OUT / "felix_embed.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    from data_engine.reid import roc_auc

    return float(roc_auc(np.asarray(positive, np.float64), np.asarray(negative, np.float64)))


def analyse() -> None:
    from data_engine.tasks import cluster

    ws, index = open_felix()
    with np.load(OUT / "felix_vectors.npz") as data:
        vectors = {name: data[name].astype(np.float32) for name in data.files}
    vectors["tuned_index"] = index.vectors.astype(np.float32)
    T = len(index)

    def track_means(v: np.ndarray) -> np.ndarray:
        means = np.stack([v[index.crops_of(k)].sum(axis=0) for k in range(T)])
        return means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)

    sim = {name: track_means(vectors[name]) @ track_means(vectors[name]).T for name in SETS}

    # the people as built: everything, and from the answers applied before the Build people screens only
    full = cluster.state_of(ws, index)
    same_c, different_c = [], []
    for row in ws.db.constraints():
        if row.get("source") != "human" or not row["a"] or not row["b"]:
            continue
        if row["kind"] in cluster.SAME_KINDS:
            tracks = index.tracks_of_keys(ws, list(row["a"]) + list(row["b"]))
            same_c += [(tracks[0], other) for other in tracks[1:]]
        elif row["kind"] in cluster.DIFFERENT_KINDS:
            first, second = index.tracks_of_keys(ws, row["a"]), index.tracks_of_keys(ws, row["b"])
            different_c += [(a, b) for a in first for b in second if a != b]
    earlier = cluster.State(index, same_c, different_c, [])
    root = np.array([full.find(k) for k in range(T)])
    root_earlier = np.array([earlier.find(k) for k in range(T)])
    groups = {r: np.flatnonzero(root == r) for r in np.unique(root)}
    people = {r: members for r, members in groups.items() if len(members) >= 2}
    apart_screens = {pair for pair in full.apart if pair not in earlier.apart}
    coexist = index.coexist

    # people the owner called the same although they are tracked at the same time (a held join): not a known other
    contested: dict[int, set] = {}
    for a, b in full.held:
        if root[a] != root[b]:
            contested.setdefault(int(root[a]), set()).update(int(j) for j in groups[root[b]])
            contested.setdefault(int(root[b]), set()).update(int(j) for j in groups[root[a]])
    queries = []  # (person, track, relevant, negatives by kind, relevant joined before the screens)
    for r, members in people.items():
        ruled_out = set()
        for pair in full.apart:
            a, b = tuple(pair)
            for mine, other in ((a, b), (b, a)):
                if root[mine] == r and root[other] != r:
                    ruled_out.update(int(j) for j in groups[root[other]])
        ruled_screens = set()
        for pair in apart_screens:
            a, b = tuple(pair)
            for mine, other in ((a, b), (b, a)):
                if root[mine] == r and root[other] != r:
                    ruled_screens.update(int(j) for j in groups[root[other]])
        doubtful = contested.get(int(r), set())
        for k in members:
            relevant = members[members != k]
            near = np.flatnonzero(coexist[members].any(axis=0) & ~coexist[k] & (root != r))  # at the time of another track of the person
            near = near[~np.isin(near, list(doubtful))]
            ruled = np.array(sorted(j for j in ruled_out if not coexist[k, j] and j not in doubtful), np.int64)
            ruled_new = np.array(sorted(j for j in ruled_screens if not coexist[k, j] and j not in doubtful), np.int64)
            queries.append({"person": int(r), "track": int(k), "relevant": relevant,
                            "relevant_earlier": relevant[root_earlier[relevant] == root_earlier[k]],
                            "relevant_screens": relevant[root_earlier[relevant] != root_earlier[k]],
                            "coexists_with_person": near, "ruled_out": ruled, "ruled_out_on_screens": ruled_new,
                            "known_other": np.union1d(near, ruled)})

    def per_query(name: str, relevant_key: str, negative_key: str) -> dict[int, list[tuple[float, float]]]:
        """person -> [(AUC, most alike is relevant)] over the person's query tracks that have both kinds."""
        found: dict[int, list] = {}
        for q in queries:
            relevant, negative = q[relevant_key], q[negative_key]
            if not len(relevant) or not len(negative):
                continue
            s = sim[name][q["track"]]
            found.setdefault(q["person"], []).append((auc(s[relevant], s[negative]), float(s[relevant].max() > s[negative].max())))
        return found

    rng = np.random.default_rng(0)

    def summary(relevant_key: str, negative_key: str) -> dict:
        tables = {name: per_query(name, relevant_key, negative_key) for name in SETS}
        persons = sorted(tables["tuned_index"])
        if not persons:
            return {}
        draws = rng.integers(0, len(persons), (4000, len(persons)))

        def mean_of(table, chosen, column):
            values = [value[column] for p in chosen for value in table[persons[p]]]
            return float(np.mean(values))

        out = {"people": len(persons), "query_tracks": int(sum(len(tables["tuned_index"][p]) for p in persons)),
               "relevant_pairs": int(sum(len(q[relevant_key]) for q in queries if len(q[relevant_key]) and len(q[negative_key]))),
               "negative_pairs": int(sum(len(q[negative_key]) for q in queries if len(q[relevant_key]) and len(q[negative_key])))}
        for column, label in ((0, "auc"), (1, "most_alike_is_relevant")):
            point = {name: mean_of(tables[name], range(len(persons)), column) for name in SETS}
            boot = {name: np.array([mean_of(tables[name], draw, column) for draw in draws[:1000]]) for name in SETS}
            out[label] = {name: [round(point[name], 4), round(float(np.percentile(boot[name], 2.5)), 4),
                                 round(float(np.percentile(boot[name], 97.5)), 4)] for name in SETS}
            for other in ("generic_blank", "generic_plain"):
                diff = boot["tuned_index"] - boot[other]
                out[label][f"tuned_index minus {other}"] = [round(point["tuned_index"] - point[other], 4),
                                                             round(float(np.percentile(diff, 2.5)), 4),
                                                             round(float(np.percentile(diff, 97.5)), 4),
                                                             f"tuned better in {float((diff > 0).mean()):.3f} of draws"]
        return out

    report = {"tracks": T, "people_built_from_2_or_more_tracks": len(people),
              "tracks_in_them": int(sum(len(m) for m in people.values())),
              "same_pairs_from_earlier_answers": int(sum(len(q["relevant_earlier"]) for q in queries) // 2),
              "same_pairs_from_build_people_screens": int(sum(len(q["relevant_screens"]) for q in queries) // 2),
              "ruled_out_pairs_all": len(full.apart), "ruled_out_pairs_on_screens": len(apart_screens),
              "joins_said_but_held": len(full.held),
              "all relevant, against every known other person": summary("relevant", "known_other"),
              "all relevant, against tracks at the time of another track of the person": summary("relevant", "coexists_with_person"),
              "all relevant, against tracks ruled out on Build people screens (offered by the tuned model)": summary("relevant", "ruled_out_on_screens"),
              "relevant joined by earlier answers (asked with the generic model), against every known other": summary("relevant_earlier", "known_other"),
              "relevant joined on Build people screens (offered by the tuned model), against every known other": summary("relevant_screens", "known_other")}

    # the screens as they were answered: do the tracks ruled in rank above the tracks ruled out?
    rows = []
    for task in sorted(ws.db.tasks(status="answered", task_type=cluster.TASK_TYPE), key=lambda task: task["id"]):
        screen = cluster.screen_of(ws, index, task)
        if not screen or screen.get("restart") or not screen.get("anchor"):
            continue
        anchor = [int(k) for k in screen["anchor"]]
        inside = [int(c[0]) for c in screen.get("in") or [] if c]
        outside = [int(c[0]) for c in screen.get("out") or [] if c]
        if not inside or not outside:
            continue
        entry = {"task": task["id"], "in": len(inside), "out": len(outside)}
        for name in SETS:
            s = sim[name][anchor[0]]
            entry[name] = auc(s[inside], s[outside])
        rows.append(entry)
    if rows:
        draws = rng.integers(0, len(rows), (4000, len(rows)))
        screens = {"screens_with_both_in_and_out": len(rows), "tracks_ruled_in": int(sum(r["in"] for r in rows)),
                   "tracks_ruled_out": int(sum(r["out"] for r in rows))}
        for name in SETS:
            values = np.array([r[name] for r in rows])
            screens[name] = [round(float(values.mean()), 4)] + [round(float(x), 4) for x in np.percentile(values[draws].mean(axis=1), [2.5, 97.5])]
        diff = np.array([r["tuned_index"] - r["generic_blank"] for r in rows])
        screens["tuned_index minus generic_blank"] = [round(float(diff.mean()), 4)] + [round(float(x), 4) for x in np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])]
        report["within a screen: ruled in above ruled out (first anchor track; candidates were chosen by the tuned model)"] = screens

    # similarity of track pairs, plainly
    upper = np.triu(np.ones((T, T), bool), 1)
    same_pair = (root[:, None] == root[None, :]) & upper
    co = coexist & upper & ~same_pair
    plain = {}
    for name in SETS:
        s = sim[name]
        plain[name] = {"same person, other track: 5% / median": [round(float(x), 3) for x in np.percentile(s[same_pair], [5, 50])],
                       "tracked at the same time: median / 95%": [round(float(x), 3) for x in np.percentile(s[co], [50, 95])],
                       "auc same over coexisting (trained on by the tuned model)": round(auc(s[same_pair], s[co]), 4)}
    report["track pairs"] = {"same": int(same_pair.sum()), "coexisting": int(co.sum()), **plain}
    (OUT / "felix_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"embed": embed, "analyse": analyse}[sys.argv[1]]()

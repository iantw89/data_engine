"""Operating points of an automatic join of two tracks across a gap on felix, against the owner's answers.

    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\reid_check\\felix_site.json
    python experiments/reid_tracking/felix_joins.py          (after felix_check.py embed)

Pairs: every two tracks of the Build-people index that are never tracked at the same time. Label: same person (the
owner built them into one person), known other (ruled out by the owner, or one is tracked at the same time as a
track of the other's person), or never judged (left out of precision, counted). Scores: similarity of the tracks'
mean vectors (the recording's tuned model / the generic model), and that plus the motion evidence of
``solve/link_ranking.py`` (gap and distance between the nearest ends of the two tracks), both as log-likelihood
ratios with the recipe's slopes, not clipped. Also: do crops the owner flagged as "someone else" look unlike the
rest of their track (the question a cut inside a track asks).
"""
from __future__ import annotations

import json

import numpy as np

from felix_check import OUT, auc, open_felix


def main() -> None:
    from data_engine.config import RECIPE
    from data_engine.solve.link_ranking import motion_evidence
    from data_engine.tasks import cluster

    ws, index = open_felix()
    with np.load(OUT / "felix_vectors.npz") as data:
        generic = data["generic_blank"].astype(np.float32)
    T = len(index)

    def track_sim(v: np.ndarray) -> np.ndarray:
        means = np.stack([v[index.crops_of(k)].sum(axis=0) for k in range(T)])
        means /= np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)
        return means @ means.T

    sim = {"tuned": track_sim(index.vectors.astype(np.float32)), "generic": track_sim(generic)}
    state = cluster.state_of(ws, index)
    root = np.array([state.find(k) for k in range(T)])
    groups = {r: np.flatnonzero(root == r) for r in np.unique(root)}
    coexist = index.coexist
    group_coexist = np.zeros((T, T), bool)
    ruled = np.zeros((T, T), bool)
    for r, members in groups.items():
        others = coexist[members].any(axis=0)  # tracked at the time of some track of this person
        for s, other_members in groups.items():
            if s != r and others[other_members].any():
                group_coexist[np.ix_(members, other_members)] = True
    for pair in state.apart:
        a, b = tuple(pair)
        if root[a] != root[b]:
            ruled[np.ix_(groups[root[a]], groups[root[b]])] = True
            ruled[np.ix_(groups[root[b]], groups[root[a]])] = True
    # People the owner called the same on a screen although they are tracked at the same time (or were called
    # different elsewhere): the join was held, the two stay two "people" here. Not a known other: left out.
    contested = np.zeros((T, T), bool)
    for a, b in state.held:
        if root[a] != root[b]:
            contested[np.ix_(groups[root[a]], groups[root[b]])] = True
            contested[np.ix_(groups[root[b]], groups[root[a]])] = True
    upper = np.triu(np.ones((T, T), bool), 1) & ~coexist
    same = upper & (root[:, None] == root[None, :])
    other = upper & (root[:, None] != root[None, :]) & (group_coexist | group_coexist.T | ruled) & ~contested
    unknown = upper & ~same & ~other & ~contested

    # motion: the nearest ends of the two tracks
    with np.load(ws.path("rounds", "r022", "tracks3d.npz")) as data:
        identity, t, where = data["identity"], data["t"], data["root"][:, :2].astype(np.float64)
    samples = {}
    for ident, k in index.position().items():
        mine = np.flatnonzero((identity == ident) & np.isfinite(where).all(axis=1))
        mine = mine[np.argsort(t[mine], kind="stable")]
        samples[k] = (t[mine].astype(np.int64), where[mine])
    spread = float(np.nanpercentile(where, 99) - np.nanpercentile(where, 1))
    to_m = 0.0254 if spread > 60 else 1.0  # inches when the room is hundreds of units wide
    motion = np.zeros((T, T))
    gap_s = np.full((T, T), np.nan)
    for a in range(T):
        ta, xa = samples.get(a, (np.zeros(0, np.int64), None))
        for b in range(a + 1, T):
            tb, xb = samples.get(b, (np.zeros(0, np.int64), None))
            if not upper[a, b] or not len(ta) or not len(tb):
                continue
            at = np.searchsorted(tb, ta)
            best, best_d = None, 10 ** 9
            for shift in (-1, 0):
                j = np.clip(at + shift, 0, len(tb) - 1)
                d = np.abs(tb[j] - ta)
                i = int(np.argmin(d))
                if d[i] < best_d:
                    best, best_d = (i, int(j[i])), int(d[i])
            gap_s[a, b] = best_d / 10.0
            motion[a, b] = motion_evidence(best_d / 10.0, float(np.linalg.norm(xa[best[0]] - xb[best[1]])) * to_m,
                                           RECIPE["link_ranking"])
    slope_t, mid_t = RECIPE["link_ranking"]["recording_model"]["appearance"]["cross_camera"]
    slope_g, mid_g = RECIPE["link_ranking"]["appearance"]["cross_camera"]
    scores = {"tuned similarity": sim["tuned"], "generic similarity": sim["generic"],
              "tuned + motion (log-likelihood ratio)": slope_t * (sim["tuned"] - mid_t) + motion,
              "generic + motion (log-likelihood ratio)": slope_g * (sim["generic"] - mid_g) + motion,
              "motion alone (log-likelihood ratio)": motion}
    report = {"tracks": T, "pairs_never_at_the_same_time": int(upper.sum()), "same_person": int(same.sum()),
              "known_other": int(other.sum()), "never_judged": int(unknown.sum()),
              "joins_said_but_held": len(state.held),
              "pairs_between_people_with_a_held_join (left out)": int((upper & contested).sum()),
              "of them with tuned similarity 0.9 or more": int((sim["tuned"][upper & contested] >= 0.9).sum()),
              "joins_the_owner_made": int(sum(len(m) - 1 for m in groups.values())),
              "gap_seconds_same_person_25_50_75": [round(float(x), 1) for x in np.nanpercentile(gap_s[same], [25, 50, 75])],
              "track_units": "inches" if to_m != 1.0 else "metres", "room_spread_units": round(spread, 1)}
    rng = np.random.default_rng(0)
    people = np.array(sorted(groups))

    def merges(mask: np.ndarray) -> int:
        """Joins of the owner that the same-person pairs of ``mask`` make by themselves."""
        parent = list(range(T))

        def find(k):
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k
        for a, b in zip(*np.nonzero(mask & same)):
            parent[find(int(a))] = find(int(b))
        return T - len({find(k) for k in range(T)})

    def label(a: int, b: int) -> str:
        a, b = min(a, b), max(a, b)
        return "right" if same[a, b] else "wrong" if other[a, b] else "never judged"

    for name, s in scores.items():
        pos, neg = s[same], s[other]
        entry = {"auc same over known other": round(auc(pos, neg), 4)}
        top = float(neg.max())
        made = int((pos > top).sum())
        entry["no wrong join among the labelled pairs"] = {
            "threshold (above the most alike known other)": round(top, 3), "same-person pairs joined": made,
            "recall": round(made / len(pos), 3), "joins of the owner made by them": merges(s > top),
            "never-judged pairs it would also join": int((s[unknown] > top).sum()),
            "95% upper bound on the share of wrong joins (0 wrong of n: 3/n)": round(3 / max(made, 1), 4),
            "95% upper bound on the share of known-other pairs accepted (3/N)": round(3 / len(neg), 5)}
        grid = np.array([0.97, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5]) if "similarity" in name else np.quantile(pos, [0.9, 0.75, 0.5, 0.25, 0.1])
        entry["by threshold"] = [
            {"threshold": round(float(threshold), 3), "right": int((pos >= threshold).sum()), "wrong": int((neg >= threshold).sum()),
             "precision": round(float((pos >= threshold).sum() / max((pos >= threshold).sum() + (neg >= threshold).sum(), 1)), 4),
             "recall": round(float((pos >= threshold).mean()), 3), "joins of the owner": merges(s >= threshold),
             "never_judged_joined": int((s[unknown] >= threshold).sum())} for threshold in grid]
        # the threshold chosen on half of the people, tried on the other half
        wrong = right = splits_wrong = total_pos = splits = 0
        for _ in range(500):
            train = set(rng.choice(people, len(people) // 2, replace=False).tolist())
            in_train = np.array([r in train for r in root])
            both_train, both_test = in_train[:, None] & in_train[None, :], ~in_train[:, None] & ~in_train[None, :]
            if not (other & both_train).any():
                continue
            threshold = float(s[other & both_train].max())
            w, r = int((s[other & both_test] > threshold).sum()), int((s[same & both_test] > threshold).sum())
            wrong, right, total_pos, splits = wrong + w, right + r, total_pos + int((same & both_test).sum()), splits + 1
            splits_wrong += int(w > 0)
        entry["threshold from half of the people, tried on the other half (500 splits)"] = {
            "recall": round(right / max(total_pos, 1), 3), "wrong joins per 1000 joins": round(1000 * wrong / max(wrong + right, 1), 2),
            "splits with a wrong join": round(splits_wrong / max(splits, 1), 3)}
        # each is the other's most alike track, ahead of the next by a margin
        s_sym = np.where(upper, s, -np.inf)
        s_sym = np.maximum(s_sym, s_sym.T)
        order = np.argsort(-s_sym, axis=1)
        best, second = order[:, 0], order[:, 1]
        rules = []
        for margin in ((0.0, 0.05, 0.1, 0.2) if "similarity" in name else (0.0, 1.0, 2.0, 4.0)):
            fired = [(a, int(best[a])) for a in range(T)
                     if best[best[a]] == a and a < best[a] and np.isfinite(s_sym[a, best[a]])
                     and s_sym[a, best[a]] - max(s_sym[a, second[a]], s_sym[best[a], second[best[a]]]) >= margin]
            rules.append({"margin": margin, **{key: sum(label(a, b) == key for a, b in fired) for key in ("right", "wrong", "never judged")}})
        entry["each is the other's most alike, ahead of the next by a margin"] = rules
        report[name] = entry

    # What a rule would do, start to end: join the two groups whose LEAST alike pair of tracks is the most alike
    # (complete linkage), never two groups tracked at the same time, until no pair of groups reaches the threshold.
    def agglomerate(s: np.ndarray, threshold: float) -> dict:
        members = {k: [k] for k in range(T)}
        counts = {"right": 0, "wrong": 0, "held by the owner's own answers": 0, "never judged": 0}
        while True:
            best, pick = threshold, None
            keys = list(members)
            for i, a in enumerate(keys):
                for b in keys[i + 1:]:
                    block = s[np.ix_(members[a], members[b])]
                    low = float(block.min())
                    if low >= best and not coexist[np.ix_(members[a], members[b])].any():
                        best, pick = low, (a, b)
            if pick is None:
                break
            a, b = pick
            cross = [(min(i, j), max(i, j)) for i in members[a] for j in members[b]]
            if any(root[i] != root[j] and (group_coexist[i, j] or group_coexist[j, i] or ruled[i, j]) and not contested[i, j] for i, j in cross):
                counts["wrong"] += 1
            elif all(root[i] == root[j] for i, j in cross):
                counts["right"] += 1
            elif any(contested[i, j] for i, j in cross):
                counts["held by the owner's own answers"] += 1
            else:
                counts["never judged"] += 1
            members[a] += members.pop(b)
        return counts

    for name in ("tuned similarity", "generic similarity"):
        report[name]["joining groups, least alike pair of tracks at the threshold or more"] = [
            {"threshold": threshold, **agglomerate(scores[name], threshold)} for threshold in (0.95, 0.9, 0.85, 0.8, 0.7)]

    # a flagged crop: does it look unlike the rest of its track?
    flagged = set()
    for task in ws.db.tasks(status="answered", task_type=cluster.TASK_TYPE):
        for key, flags in ((task.get("answer") or {}).get("images") or {}).items():
            if isinstance(flags, dict) and flags.get("exclude"):
                flagged.add(key)
    is_flagged = np.array([key in flagged for key in index.crop_key])
    result = {"crops_flagged_someone_else": int(len(flagged)), "of_them_in_the_index": int(is_flagged.sum())}
    for name, v in (("tuned", index.vectors.astype(np.float32)), ("generic", generic)):
        to_rest = np.full(len(v), np.nan)
        for k in range(T):
            mine = index.crops_of(k)
            total = v[mine].sum(axis=0)
            for i in mine:
                if len(mine) > 1:
                    rest = total - v[i]
                    to_rest[i] = float(v[i] @ rest / max(float(np.linalg.norm(rest)), 1e-12))
        ok = ~np.isnan(to_rest)
        if (is_flagged & ok).sum() >= 3:
            low = float(np.min(to_rest[ok & ~is_flagged]))
            result[name] = {
                "auc: an unflagged crop is more like the rest of its track than a flagged one":
                    round(auc(to_rest[ok & ~is_flagged], to_rest[ok & is_flagged]), 4),
                "flagged: similarity to the rest of the track 25/50/75%": [round(float(x), 3) for x in np.percentile(to_rest[ok & is_flagged], [25, 50, 75])],
                "unflagged 1/5/25/50%": [round(float(x), 3) for x in np.percentile(to_rest[ok & ~is_flagged], [1, 5, 25, 50])],
                "flagged crops below every unflagged crop": int((to_rest[ok & is_flagged] < low).sum()),
                "at the unflagged 1% point: flagged caught": int((to_rest[ok & is_flagged] < np.percentile(to_rest[ok & ~is_flagged], 1)).sum())}
    report["crops the owner flagged as someone else"] = result
    (OUT / "felix_joins.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for key, value in report.items():
        if not isinstance(value, dict) or "by threshold" not in value:
            print(key, json.dumps(value))
            continue
        print("\n==", key, "AUC", value["auc same over known other"])
        print("  zero wrong:", json.dumps(value["no wrong join among the labelled pairs"]))
        for row in value["by threshold"]:
            print("   ", json.dumps(row))
        print("  half/half:", json.dumps(value["threshold from half of the people, tried on the other half (500 splits)"]))
        print("  mutual:", json.dumps(value["each is the other's most alike, ahead of the next by a margin"]))
        for row in value.get("joining groups, least alike pair of tracks at the threshold or more", []):
            print("   groups:", json.dumps(row))


if __name__ == "__main__":
    main()

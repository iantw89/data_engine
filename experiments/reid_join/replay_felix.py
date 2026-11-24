"""The join rule replayed on felix against what the owner did on the Build-people screens (2026-11-23).

    set DATA_ENGINE_CONFIG=C:\\data_engine_data\\_scratch\\reid_join\\felix_site.json
    python -m data_engine.cli cluster-index felix_20251223173052_20251223183103     (the index with generic vectors)
    python experiments/reid_join/replay_felix.py replay      -> reid_join/felix_replay.json
    python experiments/reid_join/replay_felix.py engine      (review + adopt on the scratch database, as a round does)

Works on a scratch copy of felix (the round's files, the crop store and a read-only backup of the live database);
the live workspace is not opened. The rule itself is ``data_engine.tasks.reid_join`` - nothing is reimplemented.

Truth: the people as the owner built them (applied answers and the 87 screens answered since; nothing of the rule).
A join of two groups of tracks is
  right         every pair of their tracks is in one of the owner's people;
  wrong         some pair is known to be two people: ruled out by the owner on a screen, or their people are tracked
                at the same time (and the owner did not call them the same);
  held          the owner called the two people the same, but they are tracked at the same time (the 69 held joins);
  never judged  nothing known.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

OUT = Path("C:/data_engine_data/_scratch/reid_join")
FELIX = "felix_20251223173052_20251223183103"


def open_felix():
    from data_engine.tasks import cluster
    from data_engine.workspace import Workspace

    ws = Workspace(FELIX)
    assert "_scratch/reid_join" in Path(ws.root).as_posix(), ws.root  # the scratch copy, never the live workspace
    index = cluster.load_index(ws)
    assert index is not None and index.generic is not None, "build the index first (data-engine cluster-index)"
    return ws, index


def applied(ws, index):
    """What reviewers' APPLIED answers say (the state of round 22, before any Build-people screen)."""
    from data_engine.tasks import cluster

    same, different = [], []
    for row in ws.db.constraints():
        if row.get("source") != "human" or not row["a"] or not row["b"]:
            continue
        if row["kind"] in cluster.SAME_KINDS:
            tracks = index.tracks_of_keys(ws, list(row["a"]) + list(row["b"]))
            same += [(tracks[0], other) for other in tracks[1:]]
        elif row["kind"] in cluster.DIFFERENT_KINDS:
            first, second = index.tracks_of_keys(ws, row["a"]), index.tracks_of_keys(ws, row["b"])
            different += [(a, b) for a in first for b in second if a != b]
    return same, different


class Truth:
    def __init__(self, index, owner):
        T = len(index)
        self.root = np.array([owner.find(k) for k in range(T)])
        self.groups = {int(r): np.flatnonzero(self.root == r) for r in np.unique(self.root)}
        coexist = index.coexist
        self.known = np.zeros((T, T), bool)
        self.contested = np.zeros((T, T), bool)
        for r, members in self.groups.items():
            others = coexist[members].any(axis=0)
            for s, other in self.groups.items():
                if s != r and others[other].any():
                    self.known[np.ix_(members, other)] = self.known[np.ix_(other, members)] = True
        for pair in owner.apart:
            if len(pair) == 2:
                a, b = tuple(pair)
                if self.root[a] != self.root[b]:
                    self.known[np.ix_(self.groups[int(self.root[a])], self.groups[int(self.root[b])])] = True
                    self.known[np.ix_(self.groups[int(self.root[b])], self.groups[int(self.root[a])])] = True
        for a, b in owner.held:
            if self.root[a] != self.root[b]:
                self.contested[np.ix_(self.groups[int(self.root[a])], self.groups[int(self.root[b])])] = True
                self.contested[np.ix_(self.groups[int(self.root[b])], self.groups[int(self.root[a])])] = True
        self.joins = int(sum(len(m) - 1 for m in self.groups.values()))
        # the people as the owner SAID they are: with the joins that were said and held (two of the owner's people
        # called the same, but tracked at the same time somewhere)
        parent = list(range(T))

        def find(k):
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k
        for k in range(T):
            parent[find(k)] = find(int(self.root[k]))
        for a, b in owner.held:
            parent[find(int(a))] = find(int(b))
        self.said = np.array([find(k) for k in range(T)])

    def answer(self, a, b) -> str:
        """What a reviewer who answers as the owner did says about two groups on a screen."""
        cross = [(i, j) for i in a for j in b]
        if all(self.said[i] == self.said[j] for i, j in cross):
            return "in"
        if any(self.said[i] != self.said[j] and self.known[i, j] for i, j in cross):
            return "out"
        return "unsure"

    def label(self, a, b) -> str:
        cross = [(i, j) for i in a for j in b]
        if any(self.root[i] != self.root[j] and self.known[i, j] and not self.contested[i, j] for i, j in cross):
            return "wrong"
        if all(self.root[i] == self.root[j] for i, j in cross):
            return "right"
        if any(self.contested[i, j] for i, j in cross):
            return "held"
        return "never judged"

    def made_of_owner(self, pairs) -> int:
        """Joins of the owner that these joins make by themselves (pairs inside one of the owner's people only)."""
        parent = list(range(len(self.root)))

        def find(k):
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k
        for a, b in pairs:
            if self.root[a] == self.root[b]:
                parent[find(int(a))] = find(int(b))
        return len(self.root) - len({find(k) for k in range(len(self.root))})


def tally(truth: Truth, joins) -> dict:
    counts = {"right": 0, "wrong": 0, "held": 0, "never judged": 0}
    for join in joins:
        counts[truth.label(join.a, join.b)] += 1
    return counts


def simulate(index, truth: Truth, same, different, machine=(), audits=()) -> dict:
    """The screens a reviewer who answers as the owner did would see until nobody is left to build."""
    from data_engine.tasks import cluster

    state = cluster.State(index, same, different, machine=machine, audits=audits)
    screens = tiles = ruled_in = 0
    while screens < 2000:
        screen = cluster.next_screen(state)
        if screen is None:
            break
        answer = {"anchor": screen["anchor"], "in": [], "out": [], "unsure": []}
        for candidate in screen["candidates"]:
            tracks = candidate["tracks"]
            said = truth.answer(screen["anchor"], tracks)
            if said == "in":
                answer["in"].append(tracks)  # (a decoy too: the owner did call people the same who are tracked together)
                ruled_in += 1
            elif said == "out" or candidate["decoy"]:
                answer["out"].append(tracks)
            else:
                answer["unsure"].append(tracks)
            tiles += 1
        state.apply(answer)
        screens += 1
    groups = state.groups()
    return {"screens": screens, "tiles_shown": tiles, "tiles_ruled_in": ruled_in,
            "people_of_two_or_more_tracks": sum(1 for members in groups.values() if len(members) > 1),
            "joins_in_the_end": len(index) - len(groups), "joins_said_and_held": len(state.held)}


def replay() -> None:
    from data_engine.config import RECIPE
    from data_engine.tasks import cluster, reid_join

    ws, index = open_felix()
    T = len(index)
    found = reid_join.sims(index)
    owner = cluster.state_of(ws, index, machine=False)
    truth = Truth(index, owner)
    same, different = applied(ws, index)
    before = cluster.State(index, same, different)
    base = {**RECIPE["reid_join"], "enabled": True}
    report = {"tracks": T, "crops": int(len(index.crop_key)), "people_as_the_owner_said": int(len(np.unique(truth.said))), "owner": {
        "people_of_two_or_more_tracks": sum(1 for m in truth.groups.values() if len(m) > 1), "joins": truth.joins,
        "ruled_out_pairs": len([p for p in owner.apart if len(p) == 2]), "joins_held": len(owner.held),
        "left_undecided_pairs": len(owner.unsure | owner.revisit), "screens_answered": len([t for t in ws.db.tasks(status="answered", task_type="cluster")])},
        "before_the_screens": {"groups_of_two_or_more": sum(1 for m in before.groups().values() if len(m) > 1),
                               "different_pairs": len(before.apart)}}

    def run(state, settings, audit, label="") -> dict:
        proposal = reid_join.propose(index, state, settings, dataset_id=FELIX, audit=audit)
        pairs = [(join.a[0], join.b[0]) for join in proposal.made]
        return {"joins": len(proposal.made), **tally(truth, proposal.made),
                "joins_of_the_owner_made": truth.made_of_owner(pairs), "of": truth.joins,
                "left_to_people_as_audit": len(proposal.audits), "audit": tally(truth, proposal.audits),
                "near_a_threshold": sum(1 for join in proposal.made + proposal.audits if join.near),
                "least_alike_join": {"recording": round(min((j.recording for j in proposal.made), default=float("nan")), 4),
                                     "generic": round(min((j.generic for j in proposal.made), default=float("nan")), 4)},
                "rejected_pairs_it_would_join": len(proposal.rejected)}, proposal

    # A. from the state before the screens: what the rule does alone
    report["A_before_the_screens_no_audit"], no_audit = run(before, base, False)
    report["A_before_the_screens_with_audit"], with_audit = run(before, base, True)
    report["A_joins_between_people_the_owner_called_the_same_but_could_not_join"] = [
        {"a": [int(index.track[k]) for k in join.a], "b": [int(index.track[k]) for k in join.b], "recording": round(join.recording, 4),
         "generic": round(join.generic, 4), "label": truth.label(join.a, join.b)}
        for join in no_audit.made if truth.label(join.a, join.b) != "right"]
    # screens a reviewer answering as the owner did would need
    machine = [(join.a[0], join.b[0]) for join in no_audit.made]
    audited = [(join.a[0], join.b[0]) for join in with_audit.made]
    asked = [k for join in with_audit.audits for k in join.a + join.b]
    report["screens"] = {"without_the_rule": simulate(index, truth, same, different),
                         "with_the_rule_no_audit": simulate(index, truth, same, different, machine),
                         "with_the_rule_and_its_audit": simulate(index, truth, same, different, audited, asked)}
    # B. the grid
    grid = []
    for min_crops in (4, 6, 8, 12):
        for recording in (0.93, 0.94, 0.95, 0.96, 0.97):
            for generic in (0.0, 0.6, 0.65, 0.7, 0.75, 0.8):
                if min_crops != 4 and (recording, generic) not in ((0.95, 0.7), (0.95, 0.0), (0.93, 0.7)):
                    continue
                found_now, _ = run(before, {**base, "recording_min": recording, "generic_min": generic, "min_crops": min_crops}, False)
                grid.append({"recording_min": recording, "generic_min": generic, "min_crops": min_crops,
                             **{key: found_now[key] for key in ("joins", "right", "wrong", "held", "never judged", "joins_of_the_owner_made")}})
    report["grid_before_the_screens_no_audit"] = grid
    eligible = found.crops >= 4
    report["tracks_by_clear_crops"] = {str(n): int((found.crops >= n).sum()) for n in (4, 6, 8, 12, 24)}
    # C. on top of everything the owner said: what is still loose
    report["C_on_top_of_the_owners_answers_no_audit"], on_top = run(owner, base, False)
    report["C_joins"] = [
        {"a": [int(index.track[k]) for k in join.a], "b": [int(index.track[k]) for k in join.b], "recording": round(join.recording, 4),
         "generic": round(join.generic, 4), "label": truth.label(join.a, join.b),
         "head_detections": [int(index.head[join.a].sum()), int(index.head[join.b].sum())]} for join in on_top.made]
    loose = cluster.State(index, same, different, screens=[])
    del loose, eligible
    without_undecided = cluster.state_of(ws, index, machine=False)
    without_undecided.unsure, without_undecided.revisit = set(), set()
    report["C_if_pairs_left_undecided_were_not_protected"], _ = run(without_undecided, base, False)
    # D. the warm-up and the audit as they would have gone, screen by screen
    confirmed = rejected = audits = 0
    reached, timeline = None, []
    tasks = sorted(ws.db.tasks(status="answered", task_type="cluster"), key=lambda task: (task.get("answered") or 0, task["id"]))
    for number, task in enumerate(tasks, 1):
        for entry in reid_join.judged(index, task, found, base, FELIX):
            confirmed += entry["said"] == "in"
            rejected += entry["said"] == "out"
            audits += bool(entry["audit"])
            timeline.append({"screen": number, "task": entry["task"], "said": entry["said"], "recording": entry["recording"],
                             "generic": entry["generic"], "audit": entry["audit"]})
        if reached is None and confirmed >= int(base["warmup"]):
            reached = number
    report["D_warm_up"] = {"pairs_the_rule_would_join_that_the_owner_judged": confirmed + rejected, "ruled_in": confirmed,
                           "ruled_out": rejected, "of_them_in_the_audit_sample": audits, "warmup": int(base["warmup"]),
                           "reached_on_screen": reached, "of_screens": len(tasks),
                           "error_bound_95": reid_join.bound(confirmed, rejected)}
    report["D_timeline_first_30"] = timeline[:30]
    (OUT / "felix_replay.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for key, value in report.items():
        if key in ("grid_before_the_screens_no_audit", "D_timeline_first_30", "C_joins"):
            print(f"\n== {key}")
            for row in value:
                print("   ", json.dumps(row))
        else:
            print(f"\n== {key}\n   ", json.dumps(value))


def engine() -> None:
    """The rule switched on for this process only, on the scratch database: what a round's start does."""
    from data_engine.config import RECIPE
    from data_engine.tasks import cluster, reid_join

    ws, index = open_felix()
    RECIPE["reid_join"]["enabled"] = True
    round_number = ws.db.current_round()
    out = {"before": {"people": sum(1 for m in cluster.state_of(ws, index).groups().values() if len(m) > 1),
                      "groups": len(cluster.state_of(ws, index).groups())}}
    out["review"] = reid_join.review(ws, round_number)
    state = cluster.state_of(ws, index)
    out["state_with_the_rule"] = {"machine_joins": len(state.machine), "tracks_in_audit_pairs": len(state.audits),
                                  "groups": len(state.groups())}
    out["adopt"] = reid_join.adopt(ws, round_number)
    out["adopt_again"] = reid_join.adopt(ws, round_number)
    made = reid_join.joins(ws.db)
    out["recorded"] = {"constraints": len(made), "sources": sorted({c["source"] for c in made}),
                       "keys_per_join_median": float(np.median([len(c["a"]) + len(c["b"]) for c in made])) if made else 0}
    out["summary"] = reid_join.summary(ws.db, ws)
    cluster._OVERVIEW.clear()
    overview = cluster.overview(ws)
    out["overview"] = {key: overview.get(key) for key in ("to_build", "undecided", "machine", "coverage")}
    out["overview"]["lanes"] = len(overview.get("lanes") or [])
    following = cluster.next_screen(state)
    out["next_screen"] = None if following is None else {
        "anchor": [int(index.track[k]) for k in following["anchor"]], "candidates": [
            {"tracks": [int(index.track[k]) for k in c["tracks"]], "score": c["score"], "decoy": c["decoy"],
             "in_audit_sample": bool(state.audits.intersection(c["tracks"]))} for c in following["candidates"]]}
    (OUT / "felix_engine.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    {"replay": replay, "engine": engine}[sys.argv[1]]()

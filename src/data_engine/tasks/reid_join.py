"""Tracks joined across a gap by appearance: an audited machine rule, on for recordings created from 2026-11-23.

The owner switched it on "for the next recording" (2026-11-23): ``RECIPE["reid_join"]["enabled"]`` is True, and the
rule acts in a workspace created on or after ``new_recordings_from`` (the database's ``workspace_created`` entry) or where an
operator switched it on (``data-engine reid-join DATASET --enable``; ``--disable`` switches it off). Workspaces
made before that - felix, golden - stay as they are (``enabled``). No stage reads this section of the recipe, so
the switch makes nothing stale.

The owner lifted the rule that appearance never joins (2026-11-23: "If we can safely use re-id to join or cut,
then we should do it. It's not a universal rule."). What was measured (``experiments/reid_tracking/CHECK.md``
section 3, ``experiments/reid_join/RESULTS.md``): two tracks that the recording's own model calls alike at 0.95 or
more AND the generic model at 0.7 or more were one person in every case on golden and on felix; the recording's
model alone was not safe (it is only taught to separate people who are tracked together). This rule makes that
join itself - with the thresholds of ``RECIPE["reid_join"]``, a step more careful than the measured ones - and
keeps checking it:

* **What it joins.** Two groups of tracks of the Build-people index (``solve/cluster_index.py``; a group is what
  reviewers have joined so far) when EVERY pair of their tracks passes both thresholds (complete linkage on the
  cosine of the tracks' mean vectors over their clear crops), every track has ``min_crops`` clear crops, and
  nothing speaks against it: never two groups tracked at the same time - measured apart or not: whether one
  person tracked twice can be told from appearance was not measured, so the rule leaves every such pair to
  people (``ClusterIndex.same_time``; golden: 18 of 22 such pairs that are not measured together are two people) -
  never across a reviewer's "different" -
  also not through other joins (a join that would put two tracks a reviewer separated into one person is not
  made) - never a pair a reviewer was shown and left undecided, never a track of a join that was withdrawn.
  The most alike pair of groups first, until none passes.
* **What it records.** What a reviewer's "in" on a Build-people screen records - ``same(crops of the one, crops of
  the other)``, joining linked tracks across time, not detections - with source ``machine:reid_join:v<version>``,
  never ``human``; the evidence is the detection keys of the crops compared and the two similarities.
* **Warm-up.** Nothing is joined before reviewers themselves have joined ``warmup`` pairs the rule would have
  joined, in a row and without ruling one out, on THIS recording.
* **Audit.** A share of its joins (``audit_share``; ``audit_share_near`` of those close to a threshold), chosen by
  a hash of the dataset and the pair, is not made: those pairs stay ordinary Build-people questions and are asked
  first. The reviewer is not told. Every pair the rule would join that a reviewer judges counts - "in" confirms,
  "out" rejects - whether it was sampled or not.
* **A human answer always wins.** A reviewer's "different" between tracks the rule joined (directly or through
  other joins) withdraws those joins, and so does the solve when the measured positions stand against one
  (``Links.machine_held``): the constraint is kept, inactive, with the reason. More than ``max_rejected``
  rejections SUSPEND the rule on the recording: the joins it made since the last passed audit are withdrawn and
  it joins nothing until an operator resumes it (``data-engine reid-join DATASET --resume``).
* **Where it acts.** ``cluster.state_of`` - the people on the dashboard, the lane chart and the next Build-people
  screens include its joins at once - and the start of every round (``Engine.advance``), where the joins are
  recorded so that the solve applies them like applied answers (``stages/solve.load_constraints``).

State and evidence are one row of the ``adoptions`` table. Without the recording's own model, or with an index
written before it held the generic model's vectors, the rule does nothing.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field

import numpy as np

from ..config import RECIPE

RULE = "reid_join"
SWITCH = "reid_join_switch"  # meta: {"on": bool, "by", "time"} - an operator's decision for this recording


def recipe() -> dict:
    return RECIPE["reid_join"]


def _from(settings: dict) -> float:
    """``new_recordings_from`` (a date, YYYY-MM-DD, local time) as a timestamp."""
    return time.mktime(time.strptime(str(settings["new_recordings_from"]), "%Y-%m-%d"))


def enabled(db) -> bool:
    """Is the rule on for this recording? The recipe's switch, and then: an operator's decision for this recording
    (``set_switch``), else whether the workspace was created on or after ``new_recordings_from`` (a database made
    before that date has no ``workspace_created`` entry: off)."""
    settings = recipe()
    if not settings.get("enabled"):
        return False
    switch = db.get_meta(SWITCH, None)
    if isinstance(switch, dict) and "on" in switch:
        return bool(switch["on"])
    created = db.get_meta("workspace_created", None)
    return created is not None and float(created) >= _from(settings)


def why_off(db) -> str:
    settings = recipe()
    if not settings.get("enabled"):
        return "switched off in the recipe"
    switch = db.get_meta(SWITCH, None)
    if isinstance(switch, dict) and "on" in switch:
        return f"switched off for this recording by {switch.get('by', 'an operator')}"
    return (f"this recording was created before {settings['new_recordings_from']}; the rule is on for recordings from "
            "then on (data-engine reid-join DATASET --enable switches it on here)")


def set_switch(workspace, on: bool, by: str = "operator") -> str:
    """Operator decision: the rule on or off for this recording, whatever its date. Switching it off does not
    withdraw what it joined (``revoke`` does)."""
    db = workspace.db
    db.set_meta(SWITCH, {"on": bool(on), "by": by, "time": time.time()})
    db.log(f"re-id join rule switched {'on' if on else 'off'} for this recording by {by}", stage="tasks")
    if on and not recipe().get("enabled"):
        return "switched on for this recording - but the rule is off in the recipe, so it does nothing"
    return (f"switched on for this recording: it joins once reviewers have joined {recipe()['warmup']} pairs it would "
            "have joined (the index needs the generic model's vectors: data-engine cluster-index rebuilds an old one)") if on \
        else "switched off for this recording (what it joined stays; --revoke withdraws it)"


def source(version: int | None = None) -> str:
    return f"machine:{RULE}:v{int(recipe()['version'] if version is None else version)}"


def is_join(constraint: dict) -> bool:
    return constraint.get("kind") == "same" and str(constraint.get("source", "")).startswith(f"machine:{RULE}:")


# --------------------------------------------------------------------------- similarities
@dataclass
class Sims:
    own: np.ndarray  # (T, T) cosine of the tracks' mean vectors, the recording's model
    generic: np.ndarray  # (T, T) the generic model
    crops: np.ndarray  # (T,) clear crops per track


def sims(index) -> Sims | None:
    """Track-to-track similarities of both models (kept with the index), or None without generic vectors."""
    if getattr(index, "generic", None) is None or len(index.generic) != len(index.vectors):
        return None
    held = index.__dict__.get("_reid_join_sims")
    if held is None:
        T = len(index)
        counts = np.bincount(index.crop_track, minlength=T)

        def means(vectors: np.ndarray) -> np.ndarray:
            total = np.zeros((T, vectors.shape[1]), np.float64)
            np.add.at(total, index.crop_track, vectors.astype(np.float64))
            return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)

        own, generic = means(index.vectors), means(index.generic)
        held = index.__dict__["_reid_join_sims"] = Sims(own @ own.T, generic @ generic.T, counts)
    return held


def passes(found: Sims, index, settings: dict | None = None) -> np.ndarray:
    """(T, T) bool: the two tracks alone may be joined - both thresholds, enough crops, never at the same time."""
    settings = settings or recipe()
    enough = found.crops >= int(settings["min_crops"])
    ok = (found.own >= float(settings["recording_min"])) & (found.generic >= float(settings["generic_min"]))
    ok &= enough[:, None] & enough[None, :] & ~index.same_time()
    np.fill_diagonal(ok, False)
    return ok


def would_join(found: Sims, index, a: list[int], b: list[int], settings: dict | None = None) -> bool:
    """Would the rule join these two groups of tracks, were nothing said about them? (Complete linkage.)"""
    a, b = [int(k) for k in a], [int(k) for k in b]
    if not a or not b or set(a) & set(b):
        return False
    return bool(passes(found, index, settings)[np.ix_(a, b)].all())


def audit_sample(dataset_id: str, key_a: str, key_b: str, share: float) -> bool:
    """Is this join left to people although the rule would make it? The same for every run."""
    first, second = sorted((str(key_a), str(key_b)))
    digest = hashlib.sha256(f"{dataset_id}|{RULE}|{first}|{second}".encode()).hexdigest()
    return int(digest[:12], 16) / float(16 ** 12) < float(share)


# --------------------------------------------------------------------------- what the rule would do
@dataclass
class Join:
    a: list[int]  # track positions of the one group, of the other
    b: list[int]
    recording: float  # the least alike pair of tracks across the two, by each model
    generic: float
    pair: tuple[int, int]  # that pair by the recording's model: it names the join (audit sample, evidence)
    near: bool = False  # within the recipe's margin of a threshold
    audit: bool = False  # left to people


@dataclass
class Proposal:
    made: list[Join] = field(default_factory=list)  # in the order they are made
    audits: list[Join] = field(default_factory=list)  # sampled: not made, asked
    rejected: list[tuple[int, int]] = field(default_factory=list)  # pairs it would join that a reviewer rules out
    why: str = ""  # why nothing is proposed


def _key(index, track: int) -> str:
    return index.crop_key[int(index.crops_of(int(track))[0])]


def propose(index, state, settings: dict | None = None, *, dataset_id: str = "", audit: bool = True,
            contested: set[str] | frozenset = frozenset(), already: list[tuple[int, int]] = ()) -> Proposal:
    """The joins of the rule on top of what reviewers have said (``state``: ``cluster.State`` WITHOUT machine
    joins). ``already``: pairs of tracks joined by the rule before and not merged by a solve yet - made first, never
    sampled again. ``contested``: first crop keys of tracks of withdrawn joins. Pure and deterministic."""
    settings = settings or recipe()
    found = sims(index)
    if found is None:
        return Proposal(why="the index has no vectors of the generic model")
    T = len(index)
    ok = passes(found, index, settings)
    proposal = Proposal()
    # what a reviewer ruled out although the rule would join it (alone): the rule's errors, or the reviewer's
    for pair in state.apart:
        if len(pair) == 2:
            i, j = sorted(pair)
            if ok[i, j]:
                proposal.rejected.append((int(i), int(j)))
    proposal.rejected.sort()
    bad = ~ok
    bad |= index.same_time()
    for pairs in (state.apart, state.unsure, state.revisit):
        for pair in pairs:
            if len(pair) == 2:
                i, j = tuple(pair)
                bad[i, j] = bad[j, i] = True
    for i, j in state.held:
        bad[i, j] = bad[j, i] = True
    if contested:
        out = np.array([any(index.crop_key[int(c)] in contested for c in index.crops_of(k)) for k in range(T)])
        bad |= out[:, None] | out[None, :]
    low_own, low_generic = found.own.copy(), found.generic.copy()
    members: dict[int, list[int]] = {k: [k] for k in range(T)}
    alive = np.ones(T, bool)

    def merge(a: int, b: int) -> None:
        low_own[a] = np.minimum(low_own[a], low_own[b])
        low_own[:, a] = low_own[a]
        low_generic[a] = np.minimum(low_generic[a], low_generic[b])
        low_generic[:, a] = low_generic[a]
        bad[a] |= bad[b]
        bad[:, a] = bad[a]
        alive[b] = False
        members[a] += members.pop(b)

    where = {k: k for k in range(T)}  # track -> its group's row

    def join(a: int, b: int) -> None:
        a, b = (a, b) if a < b else (b, a)
        for k in members[b]:
            where[k] = a
        merge(a, b)

    for group in state.groups().values():  # what reviewers joined: not the rule's to judge
        for k in group[1:]:
            if where[k] != where[group[0]]:
                join(where[group[0]], where[k])
    for i, j in already:
        if where[int(i)] != where[int(j)] and not bad[where[int(i)], where[int(j)]]:
            join(where[int(i)], where[int(j)])
    sampling = audit and (float(settings["audit_share"]) > 0 or float(settings["audit_share_near"]) > 0)
    near_own = float(settings["recording_min"]) + float(settings["near_recording"])
    near_generic = float(settings["generic_min"]) + float(settings["near_generic"])
    while True:
        rows = np.flatnonzero(alive)
        block = np.where(bad[np.ix_(rows, rows)], -np.inf, low_own[np.ix_(rows, rows)])
        block[np.tril_indices(len(rows))] = -np.inf
        if not len(rows) or not np.isfinite(block.max()):
            break
        best = float(block.max())
        # the most alike pair of groups; ties: the lowest tracks
        a, b = min(((int(rows[x]), int(rows[y])) for x, y in zip(*np.nonzero(block == best))),
                   key=lambda pair: (min(members[pair[0]]), min(members[pair[1]])))
        cross = found.own[np.ix_(members[a], members[b])]
        x, y = np.unravel_index(int(np.argmin(cross)), cross.shape)
        pair = (members[a][int(x)], members[b][int(y)])
        made = Join(sorted(members[a]), sorted(members[b]), float(low_own[a, b]), float(low_generic[a, b]), pair,
                    near=bool(low_own[a, b] < near_own or low_generic[a, b] < near_generic))
        if sampling and audit_sample(dataset_id, _key(index, pair[0]), _key(index, pair[1]),
                                     settings["audit_share_near"] if made.near else settings["audit_share"]):
            made.audit = True
            proposal.audits.append(made)
            bad[a, b] = bad[b, a] = True  # left to people: nothing may join the two behind their back
            continue
        proposal.made.append(made)
        join(a, b)
    return proposal


# --------------------------------------------------------------------------- state and evidence
def _row(db) -> dict:
    return db.adoption(RULE) or {"rule": RULE, "version": int(recipe()["version"]), "state": "collecting",
                                 "evidence": {}, "history": []}


def _save(db, row: dict, state: str, round_number: int | None, reason: str, **facts) -> None:
    if state != row["state"] or facts.pop("always", False):
        row["history"].append({"time": time.time(), "round": round_number, "from": row["state"], "to": state,
                               "reason": reason, **facts})
    row["state"] = state
    db.save_adoption(RULE, int(recipe()["version"]), state, row["evidence"], row["history"])


def bound(confirmed: int, rejected: int = 0) -> float | None:
    """95% upper bound on the share of wrong joins after ``rejected`` wrong among ``confirmed + rejected`` judged
    (Clopper-Pearson; 0 wrong of n: 1 - 0.05 ** (1 / n), about 3 / n)."""
    n = int(confirmed) + int(rejected)
    if n <= 0:
        return None
    if rejected <= 0:
        return round(1.0 - 0.05 ** (1.0 / n), 4)
    from math import comb

    def tail(p: float) -> float:  # P(X <= rejected) for X ~ Binomial(n, p)
        return sum(comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(int(rejected) + 1))

    low, high = rejected / n, 1.0
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if tail(middle) > 0.05 else (low, middle)
    return round(high, 4)


def joins(db, active_only: bool = True) -> list[dict]:
    return [c for c in db.constraints("same", active_only=active_only) if is_join(c)]


def _positions(index, linked_tracks) -> list[int]:
    position = index.position()
    return [position[int(i)] for i in linked_tracks or [] if int(i) in position]


def judged(index, task: dict, found: Sims, settings: dict, dataset_id: str) -> list[dict]:
    """What one answered Build-people screen says about pairs the rule would join: one entry per candidate ruled
    in or out that the rule would have joined with the screen's person (as the person stood on that screen)."""
    info, answer = task.get("payload") or {}, task.get("answer") or {}
    anchor = _positions(index, (info.get("cluster") or {}).get("anchor_tracks"))
    values = answer.get("candidates") or {}
    out = []
    for candidate in info.get("candidates") or []:
        value = values.get(str(candidate.get("id")))
        tracks = _positions(index, candidate.get("tracks"))
        if value not in ("in", "out") or candidate.get("decoy") or not would_join(found, index, anchor, tracks, settings):
            continue
        cross = found.own[np.ix_(anchor, tracks)]
        x, y = np.unravel_index(int(np.argmin(cross)), cross.shape)
        near = bool(cross.min() < float(settings["recording_min"]) + float(settings["near_recording"])
                    or found.generic[np.ix_(anchor, tracks)].min() < float(settings["generic_min"]) + float(settings["near_generic"]))
        keys = (_key(index, anchor[int(x)]), _key(index, tracks[int(y)]))
        out.append({"task": int(task["id"]), "said": value, "round": task.get("round"), "keys": list(keys),
                    "recording": round(float(cross.min()), 4),
                    "generic": round(float(found.generic[np.ix_(anchor, tracks)].min()), 4),
                    "audit": audit_sample(dataset_id, keys[0], keys[1],
                                          settings["audit_share_near"] if near else settings["audit_share"])})
    return out


def _cluster_tasks(db, index) -> list[dict]:
    from .cluster import TASK_TYPE

    tasks = [task for status in ("answered", "applied") for task in db.tasks(status=status, task_type=TASK_TYPE)
             if int(((task.get("payload") or {}).get("cluster") or {}).get("round", -1)) == index.round]
    return sorted(tasks, key=lambda task: (task.get("answered") or 0, task["id"]))


def _count(stored: dict, entries: list[dict]) -> None:
    """Add judged pairs to the stored evidence, in the order they were answered."""
    for entry in entries:
        if entry["said"] == "in":
            stored["confirmed"] = int(stored.get("confirmed", 0)) + 1
            stored["agreeing_in_a_row"] = int(stored.get("agreeing_in_a_row", 0)) + 1
            if entry["audit"]:
                stored.setdefault("audits_passed", []).append({"task": entry["task"], "round": entry["round"]})
        else:
            stored["agreeing_in_a_row"] = 0
            stored.setdefault("rejected", []).append(entry)
            if entry["audit"]:
                stored.setdefault("audits_failed", []).append({"task": entry["task"], "round": entry["round"]})


def evidence(workspace, index=None, stored: dict | None = None) -> dict:
    """The stored evidence plus what the screens answered since the last round add (read only)."""
    from . import cluster

    db = workspace.db
    stored = json.loads(json.dumps(stored if stored is not None else _row(db)["evidence"]))
    index = index if index is not None else cluster.load_index(workspace)
    found = sims(index) if index is not None else None
    if found is not None:
        done = set(stored.get("judged") or [])
        for task in _cluster_tasks(db, index):
            if task["id"] not in done:
                _count(stored, judged(index, task, found, recipe(), str(getattr(workspace, "dataset_id", ""))))
    return stored


def _tracks_of(workspace, index, constraint: dict) -> tuple[list[int], list[int]]:
    return index.tracks_of_keys(workspace, constraint["a"]), index.tracks_of_keys(workspace, constraint["b"])


def pending_edges(workspace, index) -> list[tuple[int, int, dict]]:
    """Joins the rule recorded that the index does not show as one track (no solve has applied them yet)."""
    edges = []
    for constraint in joins(workspace.db):
        a, b = _tracks_of(workspace, index, constraint)
        if a and b and not set(a) & set(b):
            edges.append((a[0], b[0], constraint))
    return edges


def _index_of_round(workspace, number: int, current):
    """The Build-people index a join was made on: the current one, or the one kept next to that round's solution."""
    if int(number) == int(current.round):
        return current
    from ..solve.cluster_index import ClusterIndex

    directory = workspace.path("rounds", f"r{int(number):03d}")
    return ClusterIndex.load(directory) if directory.is_dir() else None


def _crop_keys(index, tracks) -> list[str]:
    return [index.crop_key[int(c)] for k in tracks for c in index.crops_of(int(k))]


def withdraw(db, constraints: list[dict], reason: str, by: int | None = None) -> int:
    return sum(1 for constraint in constraints if db.revoke_machine_constraint(constraint["id"], reason, by))


def _solve_held(workspace) -> dict[int, str]:
    """Constraint ids of joins the latest solve could not apply (``Links.machine_held``), with what stood against."""
    path = workspace.latest_round_file("solve.json")
    if path is None:
        return {}
    try:
        events = json.loads(path.read_text(encoding="utf-8")).get("events") or []
    except (OSError, ValueError):
        return {}
    held = {}
    for event in events:
        if event.get("step") == "identity":
            for entry in event.get("machine_links_held") or []:
                held[int(entry["constraint"])] = ("a reviewer's 'different' stands between the two tracks" if entry.get("kind") == "different"
                                                  else "the two tracks are measured apart at the same time")
    return held


def review(workspace, round_number: int) -> dict:
    """Read what reviewers and the last solve said and decide the rule's state. Called at the start of every
    round, after the reviewers' answers became constraints and before any stage runs (``Engine.advance``)."""
    from . import cluster

    settings = recipe()
    db = workspace.db
    if not enabled(db):
        return {"state": "off"}
    row = _row(db)
    stored, state = row["evidence"], row["state"]
    index = cluster.load_index(workspace)
    found = sims(index) if index is not None else None
    if found is None:
        stored["idle"] = ("no Build-people index (the recording has no model of its own)" if index is None
                          else "the index has no vectors of the generic model (data-engine cluster-index rebuilds it)")
        _save(db, row, state, round_number, stored["idle"])
        return {"state": state, "idle": stored["idle"]}
    stored.pop("idle", None)
    dataset_id = str(getattr(workspace, "dataset_id", ""))
    human = cluster.state_of(workspace, index, machine=False)
    # 1. A human answer always wins; so does the geometry. Joins the last solve could not apply, and joins that
    #    now connect tracks a reviewer separated (or that are tracked at the same time), are withdrawn - every join
    #    of such a group, since nothing says which of them was wrong.
    #    Each join is looked at on the index it was made on: once a solve has applied a join its tracks are one
    #    track of every later index, and a reviewer's "different" between them lies inside that track.
    contested = set(stored.get("contested") or [])
    withdrawn, contradicted = [], []
    held_by_solve = _solve_held(workspace)
    by_round: dict[int, list[dict]] = {}
    for constraint in joins(db):
        by_round.setdefault(int(constraint["detail"].get("index_round", index.round)), []).append(constraint)
    for number, made in sorted(by_round.items()):
        then = _index_of_round(workspace, number, index)
        if then is None:
            continue
        said = human if then is index else cluster.state_of(workspace, then, machine=False)
        edges = []
        for constraint in made:
            a, b = _tracks_of(workspace, then, constraint)
            if constraint["id"] in held_by_solve:
                withdraw(db, [constraint], f"the solve did not apply it: {held_by_solve[constraint['id']]}")
                withdrawn.append({"constraint": constraint["id"], "why": held_by_solve[constraint["id"]], "round": round_number})
                contested.update(_crop_keys(then, a + b))
            elif a and b and not set(a) & set(b):
                edges.append((a[0], b[0], constraint))
        if not edges:
            continue
        parent = list(range(len(then)))

        def find(k: int) -> int:
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k

        for group in said.groups().values():
            for k in group[1:]:
                parent[find(k)] = find(group[0])
        for a, b, _constraint in edges:
            parent[find(a)] = find(b)
        components: dict[int, list[int]] = {}
        for k in range(len(then)):
            components.setdefault(find(k), []).append(k)
        similar = sims(then)
        for root, tracks in components.items():
            mine = [edge for edge in edges if find(edge[0]) == root]
            if not mine:
                continue
            apart = sorted(tuple(sorted(pair)) for pair in said.apart if len(pair) == 2 and all(find(k) == root for k in pair))
            # measured apart: a contradiction. (Tracked at the same time without being measured apart is none -
            # a reviewer may have joined one person tracked twice; an old index cannot tell the two apart.)
            same_time = bool(then.coexist[np.ix_(tracks, tracks)].any())
            if not apart and not same_time:
                continue
            why = ("a reviewer said two of the tracks it joined are different people" if apart
                   else "tracks it joined are measured apart at the same time from a track a reviewer put with them")
            withdraw(db, [edge[2] for edge in mine], why)
            contested.update(_crop_keys(then, tracks))
            for edge in mine:
                withdrawn.append({"constraint": edge[2]["id"], "why": why, "round": round_number})
            if apart:
                contradicted.append({"task": None, "said": "out", "round": round_number, "audit": False,
                                     "keys": [_key(then, k) for k in apart[0]], "joined": True,
                                     "recording": round(float(similar.own[apart[0]]), 4) if similar is not None else None,
                                     "generic": round(float(similar.generic[apart[0]]), 4) if similar is not None else None})
    if withdrawn:
        stored.setdefault("withdrawn", []).extend(withdrawn)
        db.log(f"re-id join rule: {len(withdrawn)} join(s) withdrawn - " + "; ".join(sorted({item['why'] for item in withdrawn})),
               level="warning", stage="tasks")
    stored["contested"] = sorted(contested)
    # 2. What reviewers said about pairs the rule would join, since the last round.
    done = set(stored.get("judged") or [])
    for task in _cluster_tasks(db, index):
        if task["id"] not in done:
            _count(stored, judged(index, task, found, settings, dataset_id))
            done.add(task["id"])
    stored["judged"] = sorted(done)
    _count(stored, contradicted)
    # 3. The state.
    since = int(stored.get("rejected_before_resume", 0))
    rejected = (stored.get("rejected") or [])[since:]
    if state in ("collecting", "adopting") and len(rejected) > int(settings["max_rejected"]):
        passed = stored.get("audits_passed") or []
        last = max((int(item["round"]) for item in passed if item.get("round") is not None), default=None)
        mine = [c for c in joins(db) if last is None or int(c["round"]) > last]
        count = withdraw(db, mine, "the rule was suspended: a reviewer ruled out a pair it would join") + len(withdrawn)
        first = (f"task #{rejected[0]['task']}" if rejected[0].get("task") is not None
                 else "a reviewer's 'different' between tracks it had joined")
        what = (f"{len(rejected)} pair(s) the rule would join were ruled out by a reviewer "
                f"(limit {int(settings['max_rejected'])}); the first: {first}, "
                f"similarity {rejected[0].get('recording')} / {rejected[0].get('generic')}")
        stored["suspended_by"] = {"round": round_number, "what": what, "withdrawn": count, "since_round": last}
        state = "suspended"
        db.log(f"RE-ID JOIN RULE SUSPENDED: {what}. {count} join(s) it made "
               + (f"after round {last} " if last is not None else "") + "are withdrawn and are questions again. It joins "
               f"nothing until an operator resumes it (data-engine reid-join {dataset_id} --resume)", level="error", stage="tasks")
    elif state == "collecting" and int(stored.get("agreeing_in_a_row", 0)) >= int(settings["warmup"]):
        state = "adopting"
        db.log(f"re-id join rule: adopting - reviewers joined {int(stored.get('agreeing_in_a_row', 0))} pairs in a row that the rule "
               f"would have joined (warm-up {settings['warmup']}); a sample of its joins stays asked as an audit", stage="tasks")
    reason = (stored.get("suspended_by") or {}).get("what", "") if state == "suspended" else \
        f"{int(stored.get('agreeing_in_a_row', 0))} confirmed in a row (warm-up {settings['warmup']})"
    _save(db, row, state, round_number, reason)
    return {"state": state, "withdrawn": len(withdrawn), "confirmed": int(stored.get("confirmed", 0)), "rejected": len(rejected)}


def live(workspace, index, human) -> Proposal:
    """What the rule adds to ``human`` (``cluster.State`` of the reviewers' answers alone) right now: for the
    screens, the lane chart and the round. Nothing unless the rule is on and adopting."""
    settings = recipe()
    if not enabled(workspace.db):
        return Proposal(why="off")
    if sims(index) is None:
        return Proposal(why="the index has no vectors of the generic model")
    row = _row(workspace.db)
    if row["state"] != "adopting":
        return Proposal(why=row["state"])
    stored = row["evidence"]
    already = [(a, b) for a, b, _constraint in pending_edges(workspace, index)]
    proposal = propose(index, human, settings, dataset_id=str(getattr(workspace, "dataset_id", "")),
                       contested=set(stored.get("contested") or []), already=already)
    # a pair it would join that a reviewer ruled out since the last round: it stops here, the next round suspends it
    now = evidence(workspace, index, stored)
    since = int(now.get("rejected_before_resume", 0))
    if len((now.get("rejected") or [])[since:]) > int(settings["max_rejected"]):
        return Proposal(rejected=proposal.rejected, why="a reviewer ruled out a pair it would join")
    return proposal


def adopt(workspace, round_number: int) -> dict:
    """Record the rule's joins as constraints, for this round's solve (state ``adopting`` only; called right after
    ``review``). Returns ``{"state", "joined", "audits"}``."""
    from . import cluster

    settings = recipe()
    result = {"state": "off", "joined": 0, "audits": 0}
    db = workspace.db
    if not enabled(db):
        return result
    row = _row(db)
    result["state"] = row["state"]
    index = cluster.load_index(workspace)
    if row["state"] != "adopting" or index is None:
        return result
    human = cluster.state_of(workspace, index, machine=False)
    proposal = live(workspace, index, human)
    count = int(settings["evidence_crops"])

    def keys(tracks: list[int]) -> list[str]:
        out = []
        for k in tracks:
            crops = index.crops_of(int(k))
            picks = crops if len(crops) <= count else crops[np.linspace(0, len(crops) - 1, count).astype(int)]
            out += [index.crop_key[int(c)] for c in picks]
        return out

    for join in proposal.made:
        db.add_constraint("same", keys(join.a), keys(join.b), source=source(), round_number=round_number, detail={
            "rule": RULE, "version": int(settings["version"]), "across_time": True,
            "similarity": {"recording": round(join.recording, 4), "generic": round(join.generic, 4)},
            "thresholds": {"recording": float(settings["recording_min"]), "generic": float(settings["generic_min"])},
            "least_alike": [_key(index, join.pair[0]), _key(index, join.pair[1])],
            "tracks": [[int(index.track[k]) for k in join.a], [int(index.track[k]) for k in join.b]],
            "index_round": int(index.round), "weights_sha256": index.weights_sha256,
            "rests_on": {"confirmed_in_a_row": int(row["evidence"].get("agreeing_in_a_row", 0)),
                         "rejected": len(row["evidence"].get("rejected") or [])}})
        result["joined"] += 1
    result["audits"] = len(proposal.audits)
    if result["joined"] or proposal.why:
        row["evidence"]["last_adopt"] = {"round": round_number, "joined": result["joined"], "audits": result["audits"],
                                         "why_nothing": proposal.why}
        db.save_adoption(RULE, int(settings["version"]), row["state"], row["evidence"], row["history"])
    if result["joined"]:
        low = min(join.recording for join in proposal.made)
        db.log(f"re-id join rule: {result['joined']} join(s) of tracks across a gap recorded ({source()}; least alike pair "
               f"{low:.3f} by the recording's model); {result['audits']} more left to people as the audit sample", stage="tasks")
    return result


def resume(workspace, by: str = "operator") -> str:
    """Operator decision: a suspended or revoked rule may start again, once the warm-up holds again."""
    db = workspace.db
    row = _row(db)
    if row["state"] not in ("suspended", "revoked"):
        return f"nothing to resume: the rule is '{row['state']}'"
    row["evidence"]["agreeing_in_a_row"] = 0
    row["evidence"]["rejected_before_resume"] = len(row["evidence"].get("rejected") or [])
    _save(db, row, "collecting", db.current_round(), f"resumed by {by}")
    db.log(f"re-id join rule resumed by {by}: it joins again once reviewers have confirmed the warm-up anew", stage="tasks")
    return "resumed: the rule joins again once reviewers have joined the warm-up's number of pairs it would have joined"


def revoke(workspace, by: str = "operator") -> str:
    """Operator decision: switch the rule off for this recording and withdraw every join it made."""
    db = workspace.db
    row = _row(db)
    count = withdraw(db, joins(db), f"revoked by {by}")
    _save(db, row, "revoked", db.current_round(), f"revoked by {by}", withdrawn=count, always=True)
    db.log(f"re-id join rule revoked by {by}: {count} join(s) withdrawn; they are questions again after the next round",
           level="warning", stage="tasks")
    return f"revoked: {count} join(s) the rule had made are withdrawn"


def summary(db, workspace=None) -> dict:
    """The rule's state and evidence for the dashboard and the command line (read only). With ``workspace``: what
    the screens answered since the last round add."""
    settings = recipe()
    row = db.adoption(RULE)
    stored = (row or {}).get("evidence") or {}
    on = enabled(db)
    if workspace is not None and on:
        try:
            stored = evidence(workspace, stored=stored)
        except Exception:  # the summary never fails a page
            pass
    state = "off" if not on else (row or {}).get("state", "collecting")
    history = (row or {}).get("history") or []
    since = int(stored.get("rejected_before_resume", 0))
    rejected = (stored.get("rejected") or [])[since:]
    made = joins(db, active_only=False)
    confirmed = int(stored.get("confirmed", 0))
    return {"rule": RULE, "version": int(settings["version"]), "source": source(), "state": state,
            "why_off": None if on else why_off(db), "new_recordings_from": str(settings["new_recordings_from"]),
            "recording_min": float(settings["recording_min"]), "generic_min": float(settings["generic_min"]),
            "warmup": int(settings["warmup"]), "audit_share": float(settings["audit_share"]),
            "audit_share_near": float(settings["audit_share_near"]), "max_rejected": int(settings["max_rejected"]),
            "confirmed": confirmed, "agreeing_in_a_row": int(stored.get("agreeing_in_a_row", 0)),
            "rejected": [{"task": item.get("task"), "recording": item.get("recording"), "generic": item.get("generic")} for item in rejected],
            "error_bound_95": bound(confirmed, len(stored.get("rejected") or [])),
            "audits": {"passed": len(stored.get("audits_passed") or []), "failed": len(stored.get("audits_failed") or [])},
            "joined": sum(1 for c in made if c["active"]), "withdrawn": sum(1 for c in made if not c["active"]),
            "idle": stored.get("idle"), "last_adopt": stored.get("last_adopt"),
            "suspended_by": stored.get("suspended_by") if state == "suspended" else None,
            "last_change": history[-1] if history else None}

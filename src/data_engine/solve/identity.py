"""Linking across time: link components that are the same person before and after a gap.

A component is one person observed continuously (by any mix of cameras). When a person is
lost by every camera - occluded, out of view - a new component starts when they are seen
again. Linking uses physics before appearance:

* a person cannot be in two places: components that overlap in time are different people
  (their cross-camera evidence was already judged by the association pass);
* a person cannot teleport: a successor must start within reach of where the predecessor
  was last measured (golden review filter: 12 m/s x elapsed + 0.5 m);
* a link is accepted only when it is the *unique* feasible continuation in both
  directions, within a short gap and a tight radius. Each accepted link removes a candidate
  from every other open end, so the pass is repeated until nothing changes - the same
  elimination recursion as in association.

Everything else is left open and reported with its remaining candidates. No linked track is
assigned by default and "new person" is never assumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .tracks3d import PersonFrames

INCH = 0.0254


@dataclass
class ComponentSummary:
    label: int
    t_first: int
    t_last: int
    n_frames: int
    n_measured: int  # frames with a 3D root
    cameras: tuple[int, ...]
    detections: int
    first_root: np.ndarray | None  # median 3D root over the first measured second, inches
    first_root_t: int | None
    last_root: np.ndarray | None
    last_root_t: int | None


def summarise(frames: PersonFrames, n_labels: int) -> list[ComponentSummary | None]:
    order = np.lexsort((frames.t, frames.label))
    label, t = frames.label[order], frames.t[order]
    boundaries = np.flatnonzero(np.diff(label)) + 1
    summaries: list[ComponentSummary | None] = [None] * n_labels
    for chunk in np.split(np.arange(len(label)), boundaries):
        if not len(chunk):
            continue
        rows = order[chunk]
        present = frames.rows[rows] >= 0
        measured = np.isfinite(frames.root[rows, 0])
        first_root = last_root = None
        first_t = last_t = None
        if measured.any():
            index = np.flatnonzero(measured)
            times = t[chunk][index]
            head, tail = index[times <= times[0] + 10], index[times >= times[-1] - 10]
            first_root = np.median(frames.root[rows[head]], axis=0)
            last_root = np.median(frames.root[rows[tail]], axis=0)
            first_t, last_t = int(times[0]), int(times[-1])
        summaries[int(label[chunk[0]])] = ComponentSummary(
            int(label[chunk[0]]), int(t[chunk[0]]), int(t[chunk[-1]]), len(chunk), int(measured.sum()),
            tuple(int(c) for c in np.flatnonzero(present.any(axis=0))), int(present.sum()),
            first_root, first_t, last_root, last_t)
    return summaries


def measured_apart(first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray], *,
                   min_common: int = 5, apart_m: float = 0.5) -> dict | None:
    """Two tracks, each (sync indices, roots in inches), measured at the same instants in different places:
    {"seconds", "distance_m", "t", "span_t"} - they are two people - or None when that cannot be said (too few
    common instants, or they are at one place: one person tracked twice)."""
    common, ia, ib = np.intersect1d(first[0], second[0], return_indices=True)
    if len(common) < min_common:
        return None
    distance = float(np.median(np.linalg.norm(first[1][ia] - second[1][ib], axis=1))) * INCH
    if distance <= apart_m:
        return None
    return {"seconds": round(len(common) / 10.0, 1), "distance_m": round(distance, 2),
            "t": int(common[len(common) // 2]), "span_t": [int(common[0]), int(common[-1])]}


@dataclass
class Links:
    linked_track: np.ndarray  # (n_labels,) linked track id per component (dense, by first appearance)
    accepted: list[dict]
    open_ends: list[dict] = field(default_factory=list)  # unexplained starts/ends with candidates
    # Human "same" answers that were NOT applied, because together with the links already made they would put
    # two tracks that are measured at the same time in different places into one linked track:
    # {"from", "to" (the components the answer joins), "x", "y" (the two tracks apart), "seconds", "distance_m",
    # "t", "span_t"}. One person cannot be in two places; which track is wrong is a question, not a guess.
    # Also held, as {"from", "to", "kind": "different"}: a "same" between tracks of which a person said, about
    # other detections, that they are different people.
    conflicts: list[dict] = field(default_factory=list)
    # Joins of an audited machine rule (``tasks/reid_join.py``) that were NOT made, for the reasons a human "same"
    # is held: {"from", "to", "constraint", "kind": "different" | "apart", ...}. Never a question: the rule
    # withdraws the join.
    machine_held: list[dict] = field(default_factory=list)


def link_components(summaries: list[ComponentSummary | None], recipe: dict, *, T: int, fps: float = 10.0,
                    edge_margin: int = 20, must_link: list[tuple[int, int]] = (),
                    cannot_link: list[tuple[int, int]] = (), min_measured: int = 5,
                    frames: PersonFrames | None = None, keep: list[dict] = (),
                    together: list[tuple[int, int]] = (), machine_link: list[tuple[int, int, int]] = ()) -> Links:
    """``keep``: links accepted by an earlier call on less information (records with "from", "to"); they are
    applied first, with their original record, so that more information only adds links.

    A human link is applied unless it would make one linked track of two tracks that are measured apart at the
    same time (``Links.conflicts``; needs ``frames``). ``together``: pairs of components a person confirmed as
    one person on images of that very time - one person tracked twice with positions that disagree."""
    temporal = recipe["temporal"]
    reach_speed, slack = temporal["max_speed_mps"], temporal["slack_m"]
    auto_gap, auto_speed, auto_radius = temporal["auto_gap_s"], temporal["auto_speed_mps"], temporal["auto_radius_m"]
    candidate_gap = temporal["candidate_gap_s"]
    auto_max = float(temporal.get("auto_max_distance_m", float("inf")))
    # "Same spot" rule (off unless same_spot_gap_s > 0): someone measured at a spot, unmeasured
    # for a while, and measured again at that spot is the same person if nobody else was
    # measured near the spot in between and no other track starts or ends there.
    spot_gap = float(temporal.get("same_spot_gap_s", 0.0))
    spot_radius = float(temporal.get("same_spot_radius_m", 0.4))
    spot_clear = float(temporal.get("same_spot_clear_m", 1.0))
    measured_t = measured_label = measured_root = None
    if spot_gap > 0 and frames is not None:
        ok = np.isfinite(frames.root[:, 0])
        order = np.argsort(frames.t[ok], kind="stable")
        measured_t = frames.t[ok][order]
        measured_label = frames.label[ok][order]
        measured_root = frames.root[ok][order].astype(np.float64)
    n = len(summaries)
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return int(x)

    forbidden = {(min(a, b), max(a, b)) for a, b in cannot_link}
    eligible = sorted((s for s in summaries if s is not None and s.n_measured >= min_measured),
                      key=lambda s: s.first_root_t)
    eligible_labels = {s.label for s in eligible}
    starts = np.array([s.first_root_t for s in eligible])
    chains: dict[int, list[ComponentSummary]] = {s.label: [s] for s in eligible}  # chain root -> members

    def chain(label: int) -> list[ComponentSummary]:
        return chains[find(label)]

    def compatible(a: int, b: int) -> bool:
        """Two chains can be one person only if none of their components overlap in time."""
        if find(a) == find(b):
            return False
        members_a, members_b = chain(a), chain(b)
        if forbidden and any((min(x.label, y.label), max(x.label, y.label)) in forbidden
                             for x in members_a for y in members_b):
            return False
        return not any(x.t_first <= y.t_last and y.t_first <= x.t_last for x in members_a for y in members_b)

    def join(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
            chains[ra].extend(chains.pop(rb))

    apart_common = int(temporal.get("apart_min_common", 5))
    apart_m = float(temporal.get("apart_m", 0.5))
    confirmed = {(min(a, b), max(a, b)) for a, b in together}
    positions: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def track(label: int) -> tuple[np.ndarray, np.ndarray]:
        if label not in positions:
            rows = np.flatnonzero((frames.label == label) & np.isfinite(frames.root[:, 0]))
            times, first = np.unique(frames.t[rows], return_index=True)
            positions[label] = (times, frames.root[rows][first].astype(np.float64))
        return positions[label]

    def clash(a: int, b: int) -> dict | None:
        """Two components of the chains of a and b that are measured at the same time in different places."""
        if frames is None:
            return None
        for x in chain(a):
            for y in chain(b):
                if x.t_first > y.t_last or y.t_first > x.t_last or (min(x.label, y.label), max(x.label, y.label)) in confirmed:
                    continue
                found = measured_apart(track(x.label), track(y.label), min_common=apart_common, apart_m=apart_m)
                if found is not None:
                    return {"x": int(x.label), "y": int(y.label), **found}
        return None

    def said_different(a: int, b: int) -> bool:
        return bool(forbidden) and any((min(x.label, y.label), max(x.label, y.label)) in forbidden
                                       for x in chain(a) for y in chain(b))

    # A person's answer joins whatever it names - also a track with too few 3D positions to be linked by motion.
    # Such a track takes no part in the machine's linking below, but it belongs to the linked track.
    for label in sorted({int(label) for pair in list(must_link) + [pair[:2] for pair in machine_link] for label in pair}):
        if label not in chains and 0 <= label < n and summaries[label] is not None and find(label) == label:
            chains[label] = [summaries[label]]

    accepted, conflicts = [], []
    for a, b in must_link:
        if find(a) in chains and find(b) in chains and find(a) != find(b):
            if said_different(a, b):
                # A person also said two detections of these tracks are different people: the tracks have to be
                # separated first. A "different" is never joined over.
                conflicts.append({"from": int(a), "to": int(b), "kind": "different"})
                continue
            found = clash(a, b)
            if found is not None:
                conflicts.append({"from": int(a), "to": int(b), **found})
                continue
            join(a, b)
            accepted.append({"from": int(a), "to": int(b), "source": "human"})
    # A machine rule's joins (tasks/reid_join.py): after every human answer, and only where nothing stands against
    # them. What a person's "different" or the measured positions contradict is not made, and not asked about.
    machine_held = []
    for a, b, constraint in machine_link:
        if find(a) in chains and find(b) in chains and find(a) != find(b):
            if said_different(a, b):
                machine_held.append({"from": int(a), "to": int(b), "constraint": int(constraint), "kind": "different"})
                continue
            found = clash(a, b)
            if found is not None:
                machine_held.append({"from": int(a), "to": int(b), "constraint": int(constraint), "kind": "apart", **found})
                continue
            join(a, b)
            accepted.append({"from": int(a), "to": int(b), "source": "machine:reid_join", "constraint": int(constraint)})
    for link in keep:
        a, b = int(link["from"]), int(link["to"])
        if a in eligible_labels and b in eligible_labels and find(a) != find(b):
            join(a, b)
            accepted.append(dict(link))

    def feasible(earlier: ComponentSummary, later: ComponentSummary) -> tuple[float, float] | None:
        """(gap seconds, distance metres) if ``later`` can be ``earlier`` continued, else None."""
        if later.first_root_t <= earlier.last_root_t or later.t_first <= earlier.t_last:
            return None
        gap = (later.first_root_t - earlier.last_root_t) / fps
        distance = float(np.linalg.norm(later.first_root - earlier.last_root)) * INCH
        return (gap, distance) if distance <= reach_speed * gap + slack else None

    def candidates():
        successors: dict[int, list[tuple[int, float, float]]] = {}
        predecessors: dict[int, list[tuple[int, float, float]]] = {}
        for earlier in eligible:
            # Only a chain's open ends are linkable: its last component ...
            if max(chain(earlier.label), key=lambda s: s.t_last) is not earlier:
                continue
            low = np.searchsorted(starts, earlier.last_root_t, side="right")
            high = np.searchsorted(starts, earlier.last_root_t + candidate_gap * fps, side="right")
            for later in eligible[low:high]:
                # ... and the first component of the later chain.
                if min(chain(later.label), key=lambda s: s.t_first) is not later:
                    continue
                reach = feasible(earlier, later)
                if reach is None or not compatible(earlier.label, later.label):
                    continue
                successors.setdefault(earlier.label, []).append((later.label, *reach))
                predecessors.setdefault(later.label, []).append((earlier.label, *reach))
        return successors, predecessors

    def tight(options):
        """Candidates a person could plausibly be within a short gap (walking pace, small radius)."""
        return [o for o in options if o[1] <= auto_gap and o[2] <= auto_radius + auto_speed * o[1]]

    by_label = {s.label: s for s in eligible}

    def spot_clear_between(earlier: ComponentSummary, later: ComponentSummary) -> bool:
        """Nobody outside the two chains was measured within ``spot_clear`` of the spot during the gap."""
        low = np.searchsorted(measured_t, earlier.last_root_t, side="right")
        high = np.searchsorted(measured_t, later.first_root_t, side="left")
        if high <= low:
            return True
        own = {s.label for s in chain(earlier.label)} | {s.label for s in chain(later.label)}
        spot = 0.5 * (earlier.last_root + later.first_root)
        near = np.linalg.norm(measured_root[low:high] - spot, axis=1) * INCH <= spot_clear
        return not (near & ~np.isin(measured_label[low:high], list(own))).any()

    while True:
        successors, predecessors = candidates()
        merged = 0
        for earlier_label, options in successors.items():
            # Unique in both directions among everything within plausible reach. The loose
            # review gate (12 m/s) admits most of the room after a few seconds, so it only
            # defines the candidate list shown to a human, not the automatic rule.
            near = tight(options)
            if len(near) != 1:
                continue
            later_label, gap, distance = near[0]
            if len(tight(predecessors.get(later_label, []))) != 1:
                continue
            if distance > auto_max:
                continue  # unique, but too far to take "the only track born nearby" for the same person
            if compatible(earlier_label, later_label):
                join(earlier_label, later_label)
                accepted.append({"from": int(earlier_label), "to": int(later_label), "gap_s": round(gap, 2),
                                 "distance_m": round(distance, 2), "source": "machine:unique_motion_continuity"})
                merged += 1
        if spot_gap > 0 and measured_t is not None and not merged:
            for earlier_label, options in successors.items():
                # Everything that starts within the clearance radius of where this track ended, in
                # the allowed gap, competes; exactly one may exist and it must be at the spot.
                around = [o for o in options if o[1] <= spot_gap and o[2] <= spot_clear]
                if len(around) != 1 or around[0][2] > spot_radius:
                    continue
                later_label, gap, distance = around[0]
                back = [o for o in predecessors.get(later_label, []) if o[1] <= spot_gap and o[2] <= spot_clear]
                if len(back) != 1 or not compatible(earlier_label, later_label):
                    continue
                if not spot_clear_between(by_label[earlier_label], by_label[later_label]):
                    continue
                join(earlier_label, later_label)
                accepted.append({"from": int(earlier_label), "to": int(later_label), "gap_s": round(gap, 2),
                                 "distance_m": round(distance, 2), "source": "machine:same_spot_nobody_else"})
                merged += 1
                break  # candidate lists change after a join: recompute
        only_gap = float(temporal.get("only_candidate_gap_s", 0.0))
        only_speed = float(temporal.get("only_candidate_speed_mps", reach_speed))
        if only_gap > 0 and not merged:
            # Elimination: of everyone who could physically have reached this start, exactly one
            # person is unaccounted for, and this start is the only place that person could be.
            def reachable(options):
                return [o for o in options if o[1] <= only_gap and o[2] <= only_speed * o[1] + slack]
            for earlier_label, options in successors.items():
                forward = reachable(options)
                if len(forward) != 1:
                    continue
                later_label, gap, distance = forward[0]
                if len(reachable(predecessors.get(later_label, []))) != 1 or not compatible(earlier_label, later_label):
                    continue
                join(earlier_label, later_label)
                accepted.append({"from": int(earlier_label), "to": int(later_label), "gap_s": round(gap, 2),
                                 "distance_m": round(distance, 2), "source": "machine:only_candidate"})
                merged += 1
                break
        if not merged:
            break

    # Open ends: starts/ends inside the recording without an accepted link, with their candidates.
    def describe(options):
        return [{"component": int(c), "gap_s": round(g, 2), "distance_m": round(d, 2)}
                for c, g, d in sorted(options, key=lambda o: o[2])]

    open_ends = []
    for summary in eligible:
        members = chain(summary.label)
        if summary.t_first > edge_margin and min(members, key=lambda s: s.t_first) is summary:
            open_ends.append({"component": summary.label, "end": "start", "t": summary.t_first,
                              "candidates": describe(predecessors.get(summary.label, []))})
        if summary.t_last < T - 1 - edge_margin and max(members, key=lambda s: s.t_last) is summary:
            open_ends.append({"component": summary.label, "end": "end", "t": summary.t_last,
                              "candidates": describe(successors.get(summary.label, []))})
    roots = np.array([find(i) for i in range(n)])
    first_seen: dict[int, int] = {}
    for summary in sorted((s for s in summaries if s is not None), key=lambda s: s.t_first):
        first_seen.setdefault(int(roots[summary.label]), len(first_seen))
    linked_track = np.array([first_seen.get(int(r), -1) for r in roots], dtype=np.int32)
    return Links(linked_track, accepted, open_ends, conflicts, machine_held)


def links_between_linked_tracks(linked_track: np.ndarray, t: np.ndarray, rows: np.ndarray, root: np.ndarray,
                             recovered: dict, recipe: dict, *, T: int) -> list[dict]:
    """Which linked tracks would the linking rule join once the recovered positions are known?

    The rule is run on whole linked tracks (each as one track), with the measured positions and again with the
    recovered ones added (``recovered``: ``identity``, ``t``, ``root``); returned are the links only the
    second run accepts, as {"from", "to", "gap_s", "distance_m", "source"} with linked track ids. This is the
    recover stage's cheap test of whether asking the solve to decide the linked tracks again can change anything; the
    solve itself links components and knows the human constraints, so it has the last word.
    """
    ids = np.unique(linked_track[linked_track >= 0])
    index = {int(who): position for position, who in enumerate(ids)}
    use = linked_track >= 0

    def run(with_recovered: bool) -> set[tuple[int, int]]:
        label = np.array([index[int(who)] for who in linked_track[use]], np.int64)
        times, members, roots = t[use].astype(np.int64), rows[use], root[use].astype(np.float64)
        if with_recovered:
            known = np.array([int(who) in index for who in recovered["identity"]], bool)
            label = np.concatenate([label, np.array([index[int(who)] for who in recovered["identity"][known]], np.int64)])
            times = np.concatenate([times, recovered["t"][known].astype(np.int64)])
            members = np.concatenate([members, np.full((int(known.sum()), rows.shape[1]), -1, rows.dtype)])
            roots = np.concatenate([roots, recovered["root"][known].astype(np.float64)])
        frames = PersonFrames(label, times, members, np.zeros((0, 17, 3), np.float32), np.zeros((0, 17), np.uint8),
                              np.zeros((0, 17), np.float32), roots)
        links = link_components(summarise(frames, len(ids)), recipe, T=T, frames=frames)
        found.update({(link["from"], link["to"]): link for link in links.accepted})
        return {(link["from"], link["to"]) for link in links.accepted}

    found: dict[tuple[int, int], dict] = {}
    before = run(False)
    after = run(True)
    return [{**found[pair], "from": int(ids[pair[0]]), "to": int(ids[pair[1]])} for pair in sorted(after - before)]

"""When is a person done? Four checks, each with an estimate, on the people as they stand now.

A *person* is a group of the people index's tracks in the live state (``cluster.state_of``: every answer given,
applied or not). Owner, 2026-11-24: a person is done when it is

``complete``  nothing is missing: no other track that could be this person is undecided (ruled in or out by a
              person, or certainly someone else: measured apart at the same time), and no question about who it
              is is open (a link at one of its starts, a held answer, two answers that contradict each other).
              *Estimate*: its clear views / (its clear views + those it may still be missing), where each
              undecided track counts with the chance it is this person - the appearance score calibrated on the
              recording's own decided pairs (``Calibration``) - times its clear views.
``pure``      nothing in it is someone else: no open question about the inside of its tracks (a swap, a
              continuity question, a double pose) and no suspected inconsistency on it (``tasks/inconsistency``).
              *Estimate*: the share of its clear views that no such question or suspicion is about.
``covered``   its timeline has no gap longer than ``gap_s`` that nothing explains. Until the solve gives each gap
              its reason (left the calibrated space, not visible), every such gap is open. *Estimate*: the share of
              its span (first to last instant) outside open gaps (a shorter gap is a brief miss, not missing).
``solved``    the last solve has it as one linked track (no join waits for a round). *Estimate*: the share of its
              clear views in its largest linked track - what the solve labels as this person already.

``whole``     it is seen from the start of the recording to its end (within ``gap_s``). Owner, 2026-11-24: someone
              who leaves the cameras' view (another room) and comes back minutes later - perhaps in other clothes -
              is two people to every check above, and nothing can tell automatically. A person seen only part of
              the time may be someone else before or after, so the checks hold *within its time* only.
              *Estimate*: the share of the recording between its first and last instant.

``done`` = all five. A person that passes the first four but not ``whole`` is *settled within its time*
(``status`` "settled_in_span"): nothing is open between its first and last instant, but whether it is also
someone seen before or after is not known. ``ranges`` tells, along its timeline, which stretches are settled (a
track no question is about, in the linked track the solve has as this person) and which are open or gaps;
``settled`` merges the settled stretches across brief misses. The *estimated completeness* of a person is the
product of the complete, pure and covered estimates (a round makes ``solved`` true by itself; ``whole`` is not
a matter of being right). Over a recording: the share of clear views in done people, in people settled within
their time, and the clear-view-weighted mean of the estimates. Nothing here decides a label or asks anything.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from ..config import RECIPE

DEFAULTS = {
    "min_chance": 0.05,  # an undecided track with at least this chance of being the person keeps it from complete
    "gap_s": 30.0,  # a gap in a person's timeline longer than this needs a reason
    "shown": 5,  # undecided tracks listed per person, likeliest first
}
COMPLETE_KINDS = ("identity_link", "identity_conflict", "answer_conflict")
PURE_KINDS = ("identity_swap", "tracklet_purity", "pose_ownership")
HZ = 10.0


def recipe() -> dict:
    return {**DEFAULTS, **(RECIPE.get("done") or {})}


# --------------------------------------------------------------------------- how likely two groups are one person
def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0, n, 1.0)


class Calibration:
    """P(same person | appearance score): a logistic fit on the recording's decided pairs of tracks - pairs a person
    joined (same group) against pairs ruled out (``State.apart``). The score is the cosine of the mean crop
    vectors of two groups. Too few decided pairs: a plain ramp (0 at 0.5, 1 at 0.9), said so in ``source``."""

    def __init__(self, index, state):
        self.means = _unit(np.stack([index.vectors[index.crops_of(k)].sum(axis=0) if len(index.crops_of(k))
                                     else np.zeros(index.vectors.shape[1], np.float32) for k in range(len(index))]))
        same, apart = [], []
        for members in state.groups().values():
            for i, a in enumerate(members):
                for b in members[i + 1:]:
                    same.append(float(self.means[a] @ self.means[b]))
        for pair in state.apart:
            if len(pair) == 2:
                a, b = tuple(pair)
                apart.append(float(self.means[a] @ self.means[b]))
        self.pairs = {"same": len(same), "apart": len(apart)}
        if len(same) >= 10 and len(apart) >= 10:
            x = np.array(same + apart)
            y = np.array([1.0] * len(same) + [0.0] * len(apart))
            self.a, self.b = _logistic(x, y)
            self.source = f"fitted on {len(same)} joined and {len(apart)} ruled-out pairs of this recording"
        else:
            self.a, self.b = None, None
            self.source = "too few decided pairs: a plain ramp of the appearance score"

    def score(self, first: list[int], second: list[int]) -> float:
        return float(_unit(self.means[first].sum(axis=0)) @ _unit(self.means[second].sum(axis=0)))

    def chance(self, score: float) -> float:
        if self.a is None:
            return float(np.clip((score - 0.5) / 0.4, 0.0, 1.0))
        return float(1.0 / (1.0 + np.exp(-(self.a * score + self.b))))


def _logistic(x: np.ndarray, y: np.ndarray, steps: int = 50) -> tuple[float, float]:
    """One feature, Newton's method, a little ridge so that separable data stays finite."""
    a, b = 0.0, 0.0
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-(a * x + b)))
        w = p * (1 - p)
        grad = np.array([np.sum((p - y) * x) + 0.01 * a, np.sum(p - y)])
        hess = np.array([[np.sum(w * x * x) + 0.01, np.sum(w * x)], [np.sum(w * x), np.sum(w) + 1e-6]])
        step = np.linalg.solve(hess, grad)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-8:
            break
    return float(a), float(b)


# --------------------------------------------------------------------------- the four checks
@dataclass
class Person:
    root: int
    members: list[int]
    head: int
    checks: dict = field(default_factory=dict)

    ranges: list = field(default_factory=list)
    settled: list = field(default_factory=list)

    @property
    def done(self) -> bool:
        return all(check["ok"] for check in self.checks.values())

    @property
    def settled_in_span(self) -> bool:
        """Nothing open between its first and last instant; whether it is also someone seen before or after is not
        known."""
        return all(check["ok"] for name, check in self.checks.items() if name != "whole")

    @property
    def status(self) -> str:
        return "done" if self.done else "settled_in_span" if self.settled_in_span else "open"

    @property
    def estimate(self) -> float:
        return float(np.prod([self.checks[name]["estimate"] for name in ("complete", "pure", "covered")]))


def _union(spans: list[tuple[int, int]]) -> list[list[int]]:
    out: list[list[int]] = []
    for first, last in sorted(spans):
        if out and first <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], last)
        else:
            out.append([first, last])
    return out


_ASSESSED: dict[str, tuple[tuple, dict]] = {}


def assess(workspace, index=None, state=None) -> dict:
    """Every person of the live state, checked: ``{"people": {root: Person}, "by_track": {position: root},
    "calibration": ..., "summary": {...}}``. Kept while nothing it is made from changes."""
    from . import cluster, inconsistency, live

    index = index if index is not None else cluster.load_index(workspace)
    if index is None:
        return {"people": {}, "by_track": {}, "summary": {"available": False}}
    db = workspace.db
    key = str(index.directory)
    signature = (live._signature(db, index), json.dumps(recipe(), sort_keys=True),
                 bool((RECIPE.get("cluster") or {}).get("replaces_reidentify")))
    held = _ASSESSED.get(key)
    if held is not None and held[0] == signature and state is None:
        return held[1]
    settings = recipe()
    state = state if state is not None else cluster.state_of(workspace, index)
    calibration = Calibration(index, state)
    groups = state.groups()
    by_track = {k: root for root, members in groups.items() for k in members}
    position = index.position()

    def tracks_of(keys) -> list[int]:
        return [k for k in set(index.tracks_of_keys(workspace, keys)) if k in by_track]

    # open questions of the ledger, by person; and the tracks each one is about, for the ranges
    identity_open: dict[int, list[dict]] = {}
    inside_open: dict[int, list[dict]] = {}
    track_issues: dict[int, set[str]] = {}
    from ..stages.tasks import not_asked, replaced_by_cluster
    replaced = replaced_by_cluster(workspace)
    for unknown in db.unknowns(status="open"):
        if unknown["kind"] not in COMPLETE_KINDS + PURE_KINDS:
            continue
        if not_asked(unknown, replaced) and unknown["kind"] == "identity_link":
            continue  # a track start Build people gathers: its undecided tracks below say whether one is missing
        table = identity_open if unknown["kind"] in COMPLETE_KINDS else inside_open
        n_head = int(((unknown.get("detail") or {}).get("head") or {}).get("n_head") or 0)
        tracks = tracks_of(live._named_keys(unknown))
        for k in tracks:
            track_issues.setdefault(k, set()).add(unknown["kind"])
        for root in {by_track[k] for k in tracks}:
            table.setdefault(root, []).append({"kind": unknown["kind"], "subject": unknown["subject"], "n_head": n_head})
    # suspected inconsistencies, by person
    suspicions: dict[int, list[dict]] = {}
    try:
        items = inconsistency.listing(workspace)
    except Exception:
        items = []
    for item in items:
        tracks = [position[t] for t in item.get("tracks") or [] if t in position]
        for root in {by_track[k] for k in tracks if k in by_track}:
            inside = [k for k in tracks if by_track.get(k) == root]
            for k in inside:
                track_issues.setdefault(k, set()).add(item["kind"])
            stake = 1 if item["kind"] == "odd_crop" else (int(index.head[inside].sum()) // 2 if item["kind"] == "two_people"
                                                          else int(min(index.head[k] for k in inside)) if inside else 0)
            suspicions.setdefault(root, []).append({"kind": item["kind"], "id": item["id"], "n_head": stake})

    recording_last = int(index.last.max()) if len(index) else 0  # the recording as the index knows it: 0 to here
    gap = float(settings["gap_s"]) * HZ
    people: dict[int, Person] = {}
    roots = list(groups)
    for root in roots:
        members = groups[root]
        head = int(index.head[members].sum())
        person = Person(root, members, head)
        # complete
        missing, undecided = 0.0, []
        for other_root in roots:
            if other_root == root:
                continue
            other = groups[other_root]
            if state.coexists(members, other) or state._between(state.apart, members, other):
                continue  # certainly someone else, or ruled out
            chance = calibration.chance(calibration.score(members, other))
            other_head = int(index.head[other].sum())
            missing += chance * other_head
            if chance >= float(settings["min_chance"]):
                undecided.append({"track": min(int(index.track[k]) for k in other), "tracks": len(other),
                                  "chance": round(chance, 3), "clear_views": other_head,
                                  "left_unsure": state._between(state.unsure, members, other)})
        undecided.sort(key=lambda item: -item["chance"])
        questions = identity_open.get(root, [])
        person.checks["complete"] = {
            "ok": not undecided and not questions,
            "estimate": round(head / (head + missing), 4) if head + missing > 0 else 1.0,
            "undecided": len(undecided), "likeliest": undecided[:int(settings["shown"])],
            "expected_missing_clear_views": int(round(missing)), "questions": questions}
        # pure
        inside, suspected = inside_open.get(root, []), suspicions.get(root, [])
        stake = min(sum(item["n_head"] for item in inside + suspected), head)
        person.checks["pure"] = {"ok": not inside and not suspected,
                                 "estimate": round(1.0 - stake / head, 4) if head else 1.0,
                                 "questions": inside, "suspicions": suspected}
        # covered
        segments = _union([(int(index.first[k]), int(index.last[k])) for k in members])
        span = segments[-1][1] - segments[0][0] + 1
        tracked = sum(b - a + 1 for a, b in segments)
        gaps = [{"from_s": round((a_end + 1) / HZ, 1), "to_s": round(b_start / HZ, 1), "seconds": round((b_start - a_end - 1) / HZ, 1),
                 "reason": None}
                for (_, a_end), (b_start, _) in zip(segments, segments[1:]) if (b_start - a_end - 1) / HZ > float(settings["gap_s"])]
        open_instants = sum(round(gap["seconds"] * HZ) for gap in gaps)  # short gaps are brief misses, not missing
        person.checks["covered"] = {"ok": not gaps, "estimate": round(1.0 - open_instants / span, 4) if span else 1.0,
                                    "tracked_share": round(tracked / span, 4) if span else 1.0, "gaps": gaps,
                                    "first_s": round(segments[0][0] / HZ, 1), "last_s": round((segments[-1][1] + 1) / HZ, 1)}
        # solved
        largest = int(max(index.head[k] for k in members)) if members else 0
        person.checks["solved"] = {"ok": len(members) == 1, "estimate": round(largest / head, 4) if head else 1.0,
                                   "identities": len(members)}
        # whole: seen from the start of the recording to its end
        first, last = segments[0][0], segments[-1][1]
        person.checks["whole"] = {"ok": first <= gap and last >= recording_last - gap,
                                  "estimate": round(span / (recording_last + 1), 4),
                                  "first_s": round(first / HZ, 1), "last_s": round((last + 1) / HZ, 1),
                                  "recording_s": round((recording_last + 1) / HZ, 1)}
        # ranges: along its timeline, which stretches are settled and which are open
        main = max(members, key=lambda k: int(index.head[k]))
        pieces = []
        for k in sorted(members, key=lambda k: int(index.first[k])):
            why = sorted(track_issues.get(k, set()))
            if k != main:
                why.append("other_identity")
            pieces.append((int(index.first[k]), int(index.last[k]), why))
        person.ranges, person.settled = _ranges(pieces, gap)
        people[root] = person
    total = int(index.head.sum())
    done_head = sum(p.head for p in people.values() if p.done)
    span_head = sum(p.head for p in people.values() if p.status == "settled_in_span")
    estimated = sum(p.head * p.estimate for p in people.values())
    summary = {"available": True, "people": len(people), "done": sum(1 for p in people.values() if p.done),
               "clear_views": total, "done_share": round(done_head / total, 4) if total else 0.0,
               "settled_in_span": sum(1 for p in people.values() if p.status == "settled_in_span"),
               "settled_in_span_share": round(span_head / total, 4) if total else 0.0,
               "estimated_share": round(estimated / total, 4) if total else 0.0,
               "by_check": {name: round(sum(p.head for p in people.values() if p.checks[name]["ok"]) / total, 4) if total else 0.0
                            for name in ("complete", "pure", "covered", "solved", "whole")},
               "calibration": {"source": calibration.source, **calibration.pairs},
               "min_chance": float(settings["min_chance"]), "gap_s": float(settings["gap_s"])}
    result = {"people": people, "by_track": by_track, "summary": summary}
    _ASSESSED[key] = (signature, result)
    return result


def _ranges(pieces: list[tuple], gap: float) -> tuple[list[dict], list[dict]]:
    """Along a person's timeline (its tracks as (first, last, reasons open)): stretches that are ``settled`` (no
    reason open), ``open`` (with its reasons) or a ``gap`` longer than ``gap`` instants; a shorter gap is a brief miss
    and joins its neighbours. Where tracks of one person overlap in time, the instant takes every reason. Returns the
    stretches and the settled ones merged across brief misses, both in seconds."""
    if not pieces:
        return [], []
    start = 0
    cuts = sorted({first for first, _, _ in pieces} | {last + 1 for _, last, _ in pieces})
    # runs of equal state between cuts; untracked runs are a gap when long, else they belong to their neighbours
    runs: list[list] = []  # [first, last, key] with key None (untracked) or a sorted tuple of reasons
    for a, b in zip(cuts, cuts[1:]):
        covering = [set(why) for first, last, why in pieces if first <= a and last >= b - 1]
        key = tuple(sorted(set().union(*covering))) if covering else None
        if runs and runs[-1][2] == key:
            runs[-1][1] = b - 1
        else:
            runs.append([a, b - 1, key])
    out: list[dict] = []
    for first, last, key in runs:
        if key is None:
            if last - first + 1 > gap:
                out.append({"from": first, "to": last, "state": "gap", "why": []})
            continue  # a brief miss
        state = "open" if key else "settled"
        if out and out[-1]["state"] == state and tuple(out[-1]["why"]) == key:
            out[-1]["to"] = last
        else:
            out.append({"from": first, "to": last, "state": state, "why": list(key)})
    seconds = lambda item: {"from_s": round((item["from"] + start) / HZ, 1), "to_s": round((item["to"] + start + 1) / HZ, 1),
                            "seconds": round((item["to"] - item["from"] + 1) / HZ, 1)}
    # brief misses are already inside their stretch, so the settled stretches are those of ``out``
    return ([{**seconds(item), "state": item["state"], "why": item["why"]} for item in out],
            [seconds(item) for item in out if item["state"] == "settled"])


def of_person(person: Person, index) -> dict:
    """A person's checks as plain data, for the person page and the board."""
    return {"done": person.done, "status": person.status, "estimate": round(person.estimate, 4),
            "clear_views": person.head, "checks": person.checks, "ranges": person.ranges, "settled": person.settled}

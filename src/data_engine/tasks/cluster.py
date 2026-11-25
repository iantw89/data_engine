"""Build a person: screens that gather the tracks of one person, a few candidates at a time.

A screen shows an *anchor* - the largest group of tracks that is not finished - and the tracks most similar to it
(the recording's own model, ``solve/cluster_index.py``) among those that can be the same person at all: never
SEEN APART from a track of the group at the same time, not called different from it by a reviewer, and not
left undecided for it already. A track that is tracked at the same time as the group without being seen apart
from it is offered like any other, and says so on its tile: it may be this person tracked twice - by cameras
whose views the association did not merge (owner, 2026-11-23; ``experiments/identity_rules/RESULTS.md``). The reviewer rules tracks in or out and leaves the rest; what was ruled in joins the
anchor at once and the next screen is about the same person, until a screen adds nothing. Then the next person.

Nothing is decided here. The generator orders and selects what is shown; every join and every "different" is a
reviewer's answer on the crops that were shown, recorded and applied by the next round like any other answer
(``tasks/apply.py``; a "same" joins linked tracks, as a re-identification answer does).

``State``        the index's tracks grouped by what reviewers have said: active human constraints, and the cluster
                 screens answered since the index was built (``screens``). In: joins the group. Out: kept apart.
                 Unmarked or "unsure": not offered to that group again in this pass. A screen with nothing ruled
                 in (or skipped) finishes its anchor for this pass. A reviewer can ask for another pass
                 (``look_again``): what was ruled in or out stays, and what was left undecided - only that - is
                 offered again (a reviewer gets to know the people of a recording as the work goes on). A join
                 between groups that are seen apart at the same time (``ClusterIndex.coexist``,
                 ``solve/same_time.py``), or that a reviewer also called different, is not made here. The solver
                 holds such an answer and asks about it where the two are measured apart in 3D (its own test);
                 where they are only apart in a view it applies the answer and asks about the two poses in the
                 one image. An index written before 2026-11-23 only knows "tracked at the same time" and holds
                 every such join, as before (``data-engine cluster-index DATASET --retime``).
``next_screen``  the next screen as track positions and scores, or None when nobody is left to build. Pure and
                 deterministic: the same state gives the same screen.
``payload``      the task for that screen (crops as panels).
``open_or_next`` what the web server calls: the open cluster task, or the next one, created on demand.

A *decoy* is one track per screen that is seen apart from the anchor at the same time - the most similar
such track - shown like any candidate. Ruling it in is recorded with the answer; it is how a reviewer's care is
measured where no other check exists. (With an index written before 2026-11-23 the decoy is any track tracked at
the same time, and ruling it in is no proof of a mistake: one person is sometimes tracked twice.)
"""
from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np

from ..config import RECIPE
from ..solve.cluster_index import ClusterIndex, latest_directory

TASK_TYPE, UI = "cluster", "cluster"
RESTARTS = "cluster_restarts"  # meta: {"round": the index's round, "after": [id of the last cluster task of a pass]}
VALUES = ("in", "out", "unsure")
SAME_KINDS, DIFFERENT_KINDS = ("same", "duplicate"), ("different", "split")


def recipe() -> dict:
    return RECIPE["cluster"]


class State:
    def __init__(self, index: ClusterIndex, same: Iterable[tuple[int, int]] = (), different: Iterable[tuple[int, int]] = (),
                 screens: Iterable[dict] = (), machine: Iterable[tuple[int, int]] = (), audits: Iterable[int] = ()):
        """``same`` / ``different``: pairs of track positions a reviewer's applied answers call one person / two.
        ``screens``: the cluster screens answered since, in order: ``{"anchor": [positions], "in": [[positions]],
        "out": [[positions]], "unsure": [[positions]], "skipped": bool}`` (one list of positions per candidate).
        ``machine``: pairs joined by the audited machine rule (``tasks/reid_join.py``), worked out on everything
        the reviewers said - they never contradict it. ``audits``: tracks of joins the rule left to people (its
        audit sample): their groups are asked about first."""
        self.index = index
        self.parent = list(range(len(index)))
        self.apart: set[frozenset] = set()
        self.unsure: set[frozenset] = set()
        self.finished: set[int] = set()  # roots
        self.held: list[tuple[int, int]] = []  # joins said but not made: the two groups are seen apart at one time
        self.avoid: set[str] = set()  # crops flagged on a screen of this pass: not shown again (keys)
        self.asked: dict[int, int] = {}  # root -> screens answered about that group
        self.passes = 1  # 2 and more: a second look, at what was left undecided before (``revisit``) and nothing else
        self.revisit: set[frozenset] = set()
        for a, b in different:
            self.apart.add(frozenset((int(a), int(b))))
        for a, b in same:
            self.join(int(a), int(b))
        self.machine: list[tuple[int, int]] = []  # joins of the machine rule that were made
        self.audits: set[int] = {int(k) for k in audits}
        for a, b in machine:
            before = len(self.held)
            if self.join(int(a), int(b)):
                self.machine.append((int(a), int(b)))
            del self.held[before:]  # not a reviewer's join: nothing is held, it is simply not made
        self.finished.clear()
        for screen in screens:
            self.apply(screen)

    # ---- groups
    def find(self, k: int) -> int:
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def groups(self) -> dict[int, list[int]]:
        found: dict[int, list[int]] = {}
        for k in range(len(self.parent)):
            found.setdefault(self.find(k), []).append(k)
        return found

    def members(self, k: int) -> list[int]:
        root = self.find(k)
        return [i for i in range(len(self.parent)) if self.find(i) == root]

    def coexists(self, a: list[int], b: list[int]) -> bool:
        """Certainly two people: a track of the one is seen apart from a track of the other at the same time."""
        return bool(self.index.coexist[np.ix_(a, b)].any())

    def twice(self, a: list[int], b: list[int]) -> bool:
        """Tracked at the same time without being seen apart: possibly one person tracked twice."""
        return bool(self.index.twice()[np.ix_(a, b)].any()) and not self.coexists(a, b)

    def _between(self, pairs: set[frozenset], a: list[int], b: list[int]) -> bool:
        if not pairs:
            return False
        inside = set(b)
        return any(frozenset((i, j)) in pairs for i in a for j in inside)

    def join(self, a: int, b: int) -> bool:
        """One person, said by a reviewer. Not made (and noted) when the two groups are seen apart at the same
        time, or a reviewer also called them different: the solver holds such a join too, and asks."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return True
        first, second = self.members(ra), self.members(rb)
        if self.coexists(first, second) or self._between(self.apart, first, second):
            self.held.append((a, b))
            return False
        root, other = (ra, rb) if ra < rb else (rb, ra)
        self.parent[other] = root
        self.asked[root] = self.asked.pop(ra, 0) + self.asked.pop(rb, 0)
        self.finished -= {ra, rb}
        return True

    def new_pass(self) -> None:
        """Another look, asked for by a reviewer: what was ruled in or out stays; what was left undecided is
        offered again, and only that."""
        self.revisit |= self.unsure
        self.unsure = set()
        self.finished.clear()
        self.passes += 1

    def undecided(self) -> int:
        """Pairs of groups that were shown together and left open, not decided since, that can be one person."""
        groups = self.groups()
        found = set()
        for pair in self.unsure | self.revisit:
            if len(pair) != 2:
                continue
            a, b = (self.find(k) for k in pair)
            if a != b and not self._between(self.apart, groups[a], groups[b]) and not self.coexists(groups[a], groups[b]):
                found.add(frozenset((a, b)))
        return len(found)

    def apply(self, screen: dict) -> None:
        if screen.get("restart"):
            self.new_pass()
            return
        anchor = [int(k) for k in screen.get("anchor") or []]
        if not anchor:
            return
        joined = False
        for candidate in screen.get("in") or []:
            if candidate:
                # with the first track of the screen's person that can take it: a track may have been taken out
                # of the person since (tasks/review.py), and a join it cannot make is not lost for the others
                target, before = int(candidate[0]), len(self.held)
                made = next((a for a in anchor if self.join(a, target) and self.find(a) == self.find(target)), None)
                if made is not None:
                    del self.held[before:]
                    if self.find(made) != self.find(anchor[0]):
                        anchor = [made] + [a for a in anchor if a != made]
                    joined = True
                else:
                    del self.held[before + 1:]
        for candidate in screen.get("out") or []:
            if candidate:
                self.apart.add(frozenset((anchor[0], int(candidate[0]))))
        for candidate in screen.get("unsure") or []:
            if candidate:
                self.unsure.add(frozenset((anchor[0], int(candidate[0]))))
        root = self.find(anchor[0])
        self.asked[root] = self.asked.get(root, 0) + 1
        if joined and not screen.get("skipped"):
            self.finished.discard(root)
        elif not self.machine or self._main(screen.get("whole") or anchor, root):
            # (where the machine rule has since joined this screen's small person into a larger one, the screen
            # was not about that larger person: it does not finish it. "whole": every track of the screen's
            # person as it stood - the anchor's crops need not come from all of them)
            self.finished.add(root)

    def _main(self, anchor: list[int], root: int) -> bool:
        members = self.members(root)
        inside = [k for k in anchor if self.find(k) == root]
        return 2 * self.weight(inside)[1] >= self.weight(members)[1]

    # ---- what can be offered
    def weight(self, members: list[int]) -> tuple[int, int]:
        return int(self.index.head[members].sum()), int(self.index.detections[members].sum())

    def candidates(self, members: list[int], groups: dict[int, list[int]]) -> tuple[list[list[int]], list[list[int]]]:
        """(groups that can be the same person and are still to be judged, groups seen apart from it at the
        same time: certainly other people)."""
        free, rivals = [], []
        for other in groups.values():
            if other[0] == members[0]:
                continue
            if self.passes > 1 and not self._between(self.revisit, members, other):
                continue  # a second look is at what was left undecided, not at tracks never offered
            if self.coexists(members, other):
                if not self._between(self.apart, members, other) and not self._between(self.unsure, members, other):
                    rivals.append(other)
            elif not self._between(self.apart, members, other) and not self._between(self.unsure, members, other):
                free.append(other)
        return free, rivals


def next_screen(state: State, settings: dict | None = None) -> dict | None:
    """``{"anchor": [positions], "candidates": [{"tracks": [positions], "score", "decoy", "same_time"}],
    "cannot_both": [(i, j)], "screen": n}`` (``cannot_both``: positions in ``candidates`` of two that are measured
    apart at the same time; ``same_time``: tracked at the time of the anchor without being seen apart from
    it), or None."""
    settings = settings or recipe()
    index, how = state.index, str(settings["score"])
    groups = state.groups()
    # the largest first - and before them the groups of a join the machine rule left to people (its audit sample)
    order = sorted((members for root, members in groups.items() if root not in state.finished),
                   key=lambda members: (not (state.audits and state.audits.intersection(members)),
                                        -state.weight(members)[0], -state.weight(members)[1], int(index.track[members[0]])))
    for members in order:
        free, rivals = state.candidates(members, groups)
        if not free:
            continue
        scored = sorted(((index.score(members, other, how), other) for other in free),
                        key=lambda item: (-item[0], int(index.track[item[1][0]])))[:int(settings["candidates"])]
        shown = [{"tracks": other, "score": round(float(value), 4), "decoy": False,
                  "same_time": state.twice(members, other)} for value, other in scored]
        number = state.asked.get(state.find(members[0]), 0) + 1
        if int(settings.get("decoys", 0)) > 0 and rivals:
            value, other = max(((index.score(members, other, how), other) for other in rivals),
                               key=lambda item: (item[0], -int(index.track[item[1][0]])))
            # where it stands among the tiles is fixed by the anchor and the screen's number, not by its score
            digest = hashlib.sha256(f"{int(index.track[members[0]])}:{number}".encode()).digest()
            shown.insert(digest[0] % (len(shown) + 1), {"tracks": other, "score": round(float(value), 4), "decoy": True})
        cannot_both = [(i, j) for i in range(len(shown)) for j in range(i + 1, len(shown))
                       if state.coexists(shown[i]["tracks"], shown[j]["tracks"])]
        return {"anchor": members, "candidates": shown, "cannot_both": cannot_both, "screen": number, "pass": state.passes}
    return None


# --------------------------------------------------------------------------- the task
def _pick(index: ClusterIndex, crops: np.ndarray, count: int) -> list[int]:
    """``count`` crops spread over time, a different camera each where there are several."""
    crops = [int(c) for c in crops]
    if len(crops) <= count:
        return crops
    chosen: list[int] = []
    for k in range(count):
        lo, hi = k * len(crops) // count, (k + 1) * len(crops) // count
        window = crops[lo:hi]
        seen = {int(index.crop_camera[c]) for c in chosen}
        fresh = [c for c in window if int(index.crop_camera[c]) not in seen]
        pool = fresh or window
        chosen.append(pool[len(pool) // 2])
    return chosen


def _clock(t: int) -> str:
    seconds = int(t) / 10.0
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def payload(workspace, index: ClusterIndex, screen: dict, settings: dict | None = None, avoid: Iterable[str] = ()) -> dict:
    """``avoid``: keys of crops a reviewer flagged on an earlier screen of this pass - other crops are shown where
    there are any (the flag itself takes effect with the next round)."""
    from ..stages.tasks import COLORS, panel, text_key
    from ..taxonomy import TASK_TYPES

    settings = settings or recipe()
    context = type("Context", (), {"workspace": workspace})()
    avoid = set(avoid)

    def usable(tracks) -> np.ndarray:
        crops = index.crops(tracks)
        clean = np.array([c for c in crops if index.crop_key[int(c)] not in avoid], np.int64)
        return clean if len(clean) else crops

    def flagged(tracks) -> int:
        return sum(1 for c in index.crops(tracks) if index.crop_key[int(c)] in avoid)

    anchor = screen["anchor"]
    look = int(screen.get("pass", 1))
    linked_tracks = [int(index.track[k]) for k in anchor]
    anchor_crops = _pick(index, usable(anchor), int(settings["anchor_crops"]))
    head, detections = int(index.head[anchor].sum()), int(index.detections[anchor].sum())
    first, last = int(index.first[anchor].min()), int(index.last[anchor].max())
    spec = TASK_TYPES[TASK_TYPE]
    task = {
        "ui": spec.ui, "question": spec.question, "time_seconds": first / 10.0,
        "title": f"Build a person: track {linked_tracks[0]}" + (f" and {len(linked_tracks) - 1} more" if len(linked_tracks) > 1 else "")
                 + (" - the undecided again" if look > 1 else ""),
        # the same texts by key and values, for the browser to say them in the reader's language (stages/tasks.text_key)
        "title_key": text_key("cluster.title", track=linked_tracks[0],
                         more=text_key("cluster.title.more", n=len(linked_tracks) - 1) if len(linked_tracks) > 1 else "",
                         again=text_key("cluster.title.again") if look > 1 else ""),
        "why_key": text_key("cluster.why"),
        "evidence_keys": {"tracks of this person so far": "cluster.ev.tracks", "its detections": "cluster.ev.detections",
                          "of them clear views seen by 2+ cameras": "cluster.ev.head", "tracked": "cluster.ev.tracked",
                          "screen for this person": "cluster.ev.screen", "pass": "cluster.ev.pass"},
        "evidence_values": {"tracked": text_key("cluster.fromTo", a=_clock(first), b=_clock(last)),
                            **({"pass": text_key("cluster.ev.pass.value", n=look)} if look > 1 else {})},
        "why": "one person's track breaks many times in an hour; these are the tracks that look most like this person "
               "and are never seen somewhere else at the same time. Rule in the ones that show this person, rule "
               "out the ones that clearly do not, and leave the rest: they stay open",
        "evidence": {"tracks of this person so far": len(linked_tracks), "its detections": detections,
                     "of them clear views seen by 2+ cameras": head, "tracked": f"{_clock(first)} to {_clock(last)}",
                     "screen for this person": int(screen["screen"]),
                     **({"pass": f"{look}: only tracks left undecided for this person before"} if look > 1 else {})},
        "reference": {"id": "A", "caption": f"{len(linked_tracks)} track{'s' if len(linked_tracks) != 1 else ''}, {_clock(first)} to {_clock(last)}",
                      "caption_key": text_key("cluster.refCaption" if len(linked_tracks) != 1 else "cluster.refCaption.1",
                                         n=len(linked_tracks), a=_clock(first), b=_clock(last)),
                      "tracks": linked_tracks, "flagged_before": flagged(anchor),
                      "panels": [panel(context, index.crop_key[c], label="A") for c in anchor_crops]},
        "candidates": [], "cannot_both": [],
        # anchor_key: the first crop of the group's first track - the same for every screen about this person
        "cluster": {"round": int(index.round), "weights_sha256": index.weights_sha256, "anchor_tracks": linked_tracks,
                    "anchor_key": index.crop_key[int(index.crops_of(int(anchor[0]))[0])],
                    "screen": int(screen["screen"]), "score": str(settings["score"]), "pass": look},
    }
    task["reference_keys"] = [index.crop_key[c] for c in anchor_crops]
    for position, candidate in enumerate(screen["candidates"]):
        cid = str(position + 1)
        tracks = candidate["tracks"]
        color = COLORS[position % len(COLORS)]
        crops = usable(tracks)
        tile = _pick(index, crops, int(settings["tile_crops"]))
        more = [c for c in _pick(index, crops, int(settings["more_crops"])) if c not in tile]
        t0, t1 = int(index.first[tracks].min()), int(index.last[tracks].max())
        entry = {
            "id": cid, "track": int(index.track[tracks[0]]), "tracks": [int(index.track[k]) for k in tracks],
            "caption": f"{_clock(t0)} to {_clock(t1)}" + (f", {len(tracks)} tracks" if len(tracks) > 1 else ""),
            "caption_key": text_key("cluster.candCaption", a=_clock(t0), b=_clock(t1),
                               more=text_key("cluster.candCaption.more", n=len(tracks)) if len(tracks) > 1 else ""),
            "score": candidate["score"], "tracked_t": [t0, t1], "detections": int(index.detections[tracks].sum()),
            # crops of it flagged on earlier screens of this pass: they are not shown again, the track is as it was
            "flagged_before": flagged(tracks),
            "panels": [panel(context, index.crop_key[c], label=cid, color=color) for c in tile],
            "keys": [index.crop_key[c] for c in tile],
            "more": [panel(context, index.crop_key[c], label=cid, color=color) for c in more]}
        if candidate.get("decoy"):
            entry["decoy"] = True
        if candidate.get("same_time"):
            # tracked while this person is tracked, never seen apart from it: perhaps the same person seen by
            # other cameras (the tile says so; the reviewer decides on the images like for any other tile)
            entry["same_time"] = True
            entry["note"] = "tracked at the same time as this person, not seen apart: may be this person tracked twice"
            entry["note_key"] = text_key("cluster.sameTime")
        task["candidates"].append(entry)
    for i, j in screen["cannot_both"]:
        task["cannot_both"].append({"ids": [str(i + 1), str(j + 1)], "why": "they are seen apart at the same time: two people"})
        task.setdefault("cannot_both_keys", []).append(text_key("cluster.cannotBoth"))
    return task


def shown_groups(task_payload: dict) -> dict[str, dict[str, list[str]]]:
    """Group id -> {"judged": keys the verdict is about (always on screen), "more": keys of the popup}."""
    def keys(panels) -> list[str]:
        return [item["highlight"][0] for item in panels or [] if item.get("highlight")]
    reference = task_payload.get("reference") or {}
    groups = {str(reference.get("id", "A")): {"judged": keys(reference.get("panels")), "more": []}}
    for candidate in task_payload.get("candidates") or []:
        groups[str(candidate["id"])] = {"judged": keys(candidate.get("panels")), "more": keys(candidate.get("more"))}
    return groups


# --------------------------------------------------------------------------- state from a workspace
def screen_of(workspace, index: ClusterIndex, task: dict) -> dict | None:
    """What an answered (or skipped) cluster task says, as track positions of this index."""
    info = task["payload"]
    answer = task.get("answer") or {}
    anchor = index.tracks_of_keys(workspace, info.get("reference_keys") or [])
    if not anchor:
        return None
    position = index.position()
    whole = [position[int(t)] for t in (info.get("cluster") or {}).get("anchor_tracks") or [] if int(t) in position]
    screen = {"anchor": anchor, "whole": whole or anchor, "in": [], "out": [], "unsure": [], "skipped": task["status"] == "skipped"}
    values = answer.get("candidates") or {}
    for candidate in info.get("candidates") or []:
        tracks = index.tracks_of_keys(workspace, candidate.get("keys") or [])
        if not tracks:
            continue
        value = values.get(str(candidate["id"])) if task["status"] != "skipped" else "unsure"
        screen[value if value in ("in", "out") else "unsure"].append(tracks)
    return screen


def state_of(workspace, index: ClusterIndex, extra_different=(), extra_same=(), machine: bool = True,
             pending: bool = True) -> State:
    """The state of a workspace: applied answers, the screens answered since, and the person reviews no round has
    applied yet (``tasks/review.py``). ``extra_*``: further pairs of track positions, to try a change out.
    ``machine``: with the joins of the audited machine rule on top (``tasks/reid_join.py``: worked out on all of
    the above, so a reviewer's answer always wins); False: what reviewers said, alone.
    An answer that a verdict on a suspected inconsistency has taken back (``tasks/inconsistency.py``) no longer
    counts, from the moment of the verdict - the round that supersedes it only makes that durable.
    Every other answer that no round has applied yet counts at once too (``tasks/live.py``: what it will record,
    and the constraints it takes back). ``pending``: False gives what the last solve had - applied constraints
    alone, no screen, review, verdict or answer since, no machine joins."""
    from . import live, reid_join, review

    db = workspace.db
    same, different = [], []
    withdrawn = live.withdrawn(db) if pending else set()
    for row in db.constraints():
        if row.get("source") != "human" or not row["a"] or not row["b"] or int(row["id"]) in withdrawn:
            continue
        if row["kind"] in SAME_KINDS:
            tracks = index.tracks_of_keys(workspace, list(row["a"]) + list(row["b"]))
            same += [(tracks[0], other) for other in tracks[1:]]
        elif row["kind"] in DIFFERENT_KINDS:
            first, second = index.tracks_of_keys(workspace, row["a"]), index.tracks_of_keys(workspace, row["b"])
            different += [(a, b) for a in first for b in second if a != b]
    if not pending:
        return State(index, same, different)
    waiting = live.pending(db)
    for a, b, _task in waiting.same:
        tracks = index.tracks_of_keys(workspace, list(a) + list(b))
        same += [(tracks[0], other) for other in tracks[1:]]
    for a, b, _task in waiting.different:
        first, second = index.tracks_of_keys(workspace, a), index.tracks_of_keys(workspace, b)
        different += [(x, y) for x in first for y in second if x != y]
    screens = []
    answered = [task for status in ("answered", "skipped") for task in db.tasks(status=status, task_type=TASK_TYPE)
                if int((task["payload"].get("cluster") or {}).get("round", -1)) == index.round]
    flagged: set[str] = set(waiting.not_person)
    restarts = sorted(_restarts(db, index))
    for task in sorted(answered, key=lambda task: task["id"]):
        while restarts and restarts[0] < task["id"]:
            screens.append({"restart": True})  # the screens after it belong to the next pass
            restarts.pop(0)
        screen = screen_of(workspace, index, task)
        if screen is not None:
            screens.append(screen)
        for key, flags in ((task.get("answer") or {}).get("images") or {}).items():
            if isinstance(flags, dict) and (flags.get("exclude") or flags.get("bad_pose")):
                flagged.add(key)
    screens += [{"restart": True} for _ in restarts]
    apart, together, marked = review.marks(workspace, index)
    state = State(index, same + together + list(extra_same), different + apart + list(extra_different), screens)
    state.avoid = flagged | marked
    if machine and reid_join.enabled(db):
        proposal = reid_join.live(workspace, index, state)
        pairs = [(a, b) for a, b, _constraint in reid_join.pending_edges(workspace, index)] if not proposal.why else []
        pairs += [(join.a[0], join.b[0]) for join in proposal.made]
        asked = [k for join in proposal.audits for k in join.a + join.b]
        if pairs or asked:
            state = State(index, same + together + list(extra_same), different + apart + list(extra_different), screens,
                          machine=pairs, audits=asked)
            state.avoid = flagged | marked
    return state


def _restarts(db, index: ClusterIndex) -> list[int]:
    held = db.get_meta(RESTARTS, None) or {}
    return [int(value) for value in held.get("after") or []] if int(held.get("round", -1)) == index.round else []


def progress(workspace) -> dict:
    """Where the building stands: the pass, and how many pairs were left undecided (for the runner's empty page)."""
    index = load_index(workspace)
    if index is None:
        return {}
    state = state_of(workspace, index)
    return {"pass": state.passes, "undecided": state.undecided()}


_OVERVIEW: dict[str, tuple[tuple, dict]] = {}
HZ = 10.0  # sync instants per second (the timeline the tracks are on)


def overview(workspace, min_seconds: float = 300.0) -> dict:
    """For the dashboard's head area: the people as built so far. The index's tracks grouped by what reviewers have
    said - applied answers and the Build people screens answered since, which no round has applied yet - so it
    moves with every screen.

    ``lanes``: the groups tracked for ``min_seconds`` or more in all, with the stretches they are tracked in
    (seconds), how many tracks they are made of, and ``built``: the person has had a screen on which nothing was
    added (finished for this pass). ``pieces``: everything else - shorter groups, and the solution's tracks without
    enough clear crops to take part. ``coverage``: head detections (``solve/head.py``) in built lanes, in lanes not
    built yet, and in tracklets. It describes what a reviewer has gathered; it is not the engine's "settled", which
    only a round measures."""
    import json

    info = available(workspace)
    index = load_index(workspace) if info.get("available") else None
    if index is None:
        return info
    db = workspace.db
    from . import reid_join

    adoption = db.adoption(reid_join.RULE) if reid_join.enabled(db) else None
    signature = (index.round, index.weights_sha256, float(min_seconds), bool(reid_join.enabled(db)),
                 (adoption or {}).get("updated"), (adoption or {}).get("state"),
                 tuple(db.query("SELECT COUNT(*) AS n, COALESCE(MAX(id), 0) AS m, COALESCE(SUM(active), 0) AS a FROM constraints")[0]),
                 # every type: an answer of any type moves the people at once (tasks/live.py)
                 tuple(tuple(row) for row in db.query("SELECT type, status, COUNT(*) AS n, COALESCE(MAX(answered), 0) AS m, "
                                                      "COALESCE(MAX(id), 0) AS i FROM tasks GROUP BY type, status ORDER BY type, status")),
                 json.dumps(db.get_meta(RESTARTS, None), sort_keys=True))
    held = _OVERVIEW.get(str(index.directory))
    if held is not None and held[0] == signature:
        return held[1]
    state = state_of(workspace, index)
    try:
        meta = json.loads((index.directory / "cluster_index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        meta = {}
    indexed_head = int(index.head.sum())
    total_head = max(int(meta.get("head_detections") or 0), indexed_head)
    from . import done as done_module

    checked = done_module.assess(workspace, index)
    lanes, tracklets, tracklet_head, tracklet_spans = [], 0, 0, []
    for group, members in state.groups().items():
        spans: list[list[int]] = []
        for first, last in sorted((int(index.first[k]), int(index.last[k])) for k in members):
            if spans and first <= spans[-1][1] + 1:
                spans[-1][1] = max(spans[-1][1], last)
            else:
                spans.append([first, last])
        tracked = sum(last - first + 1 for first, last in spans) / HZ
        head = int(index.head[members].sum())
        segments = [[round(first / HZ, 1), round((last + 1) / HZ, 1)] for first, last in spans]
        if tracked >= min_seconds:
            lanes.append({"track": min(int(index.track[k]) for k in members), "tracks": len(members), "tracked_s": round(tracked, 1),
                          "head": head, "segments": segments, "built": group in state.finished,
                          "screens": int(state.asked.get(group, 0)), **_done_of(checked, members)})
        else:
            tracklets, tracklet_head = tracklets + 1, tracklet_head + head
            tracklet_spans += segments
    lanes.sort(key=lambda lane: (-lane["tracked_s"], lane["track"]))
    now = state.groups()
    # groups that would still get a screen in this pass: not finished, and somebody left to offer
    to_build = sum(1 for group, members in now.items() if group not in state.finished and state.candidates(members, now)[0])
    built = sum(lane["head"] for lane in lanes if lane["built"])
    main = sum(lane["head"] for lane in lanes if not lane["built"])
    not_indexed = max(0, int(meta.get("identities_in_solution") or len(index)) - len(index))
    result = {
        **info, "pass": state.passes, "undecided": state.undecided(), "to_build": to_build, "min_seconds": float(min_seconds),
        "duration_s": round((int(index.last.max()) + 1) / HZ, 1) if len(index) else 0.0,
        "lanes": lanes,
        "pieces": {"with_clear_views": tracklets, "head": tracklet_head, "segments": sorted(tracklet_spans)[:600],
                   "without_clear_views": not_indexed, "head_without_clear_views": total_head - indexed_head},
        "coverage": {"head": total_head, "built": built, "main_not_built": main, "pieces": total_head - built - main},
        # when a person is done, and how complete each is estimated to be (tasks/done.py)
        "done": checked["summary"],
    }
    if state.machine or state.audits:  # joins of the audited machine rule (tasks/reid_join.py), counted, not named
        result["machine"] = {"joins": len(state.machine)}
    _OVERVIEW[str(index.directory)] = (signature, result)
    return result


def _done_of(checked: dict, members: list[int]) -> dict:
    root = checked["by_track"].get(members[0])
    person = checked["people"].get(root) if root is not None else None
    if person is None:
        return {}
    return {"done": person.done, "status": person.status, "estimate": round(person.estimate, 4),
            "settled_s": round(sum(item["seconds"] for item in person.settled), 1),
            "checks": {name: {"ok": check["ok"], "estimate": check["estimate"]} for name, check in person.checks.items()}}


def look_again(workspace, user: str = "") -> bool:
    """Start another pass over what was left undecided. Only once the current pass is through (no screen open,
    none left to make) and something was left undecided; everything ruled in or out stays as it is."""
    index = load_index(workspace)
    if index is None:
        return False
    db = workspace.db
    if any(int((task["payload"].get("cluster") or {}).get("round", -1)) == index.round
           for task in db.tasks(status="open", task_type=TASK_TYPE)):
        return False
    state = state_of(workspace, index)
    if next_screen(state) is not None or not state.undecided():
        return False
    last = db.query("SELECT MAX(id) AS id FROM tasks WHERE type = ?", (TASK_TYPE,))[0]["id"]
    db.set_meta(RESTARTS, {"round": index.round, "after": _restarts(db, index) + [int(last or 0)]})
    db.log(f"build people: pass {state.passes + 1} started{' by ' + user if user else ''}: "
           f"{state.undecided()} pairs left undecided are offered again", stage="tasks")
    return True


_INDEX_CACHE: dict[str, tuple[float, ClusterIndex]] = {}


def load_index(workspace) -> ClusterIndex | None:
    """The index of the latest solved round (kept in memory while its file does not change), or None."""
    if not recipe().get("enabled"):
        return None
    directory = latest_directory(workspace)
    if directory is None:
        return None
    stamp = (directory / "cluster_index.npz").stat().st_mtime
    held = _INDEX_CACHE.get(str(directory))
    if held is None or held[0] != stamp:
        index = ClusterIndex.load(directory)
        if index is None:
            return None
        _INDEX_CACHE[str(directory)] = held = (stamp, index)
    return held[1]


def available(workspace) -> dict:
    """For the task runner and the dashboard: can people be built, and from what (read from the index's summary)."""
    import json

    directory = latest_directory(workspace) if recipe().get("enabled") else None
    if directory is None:
        return {"available": False}
    try:
        meta = json.loads((directory / "cluster_index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"available": False}
    tracks = meta.get("tracks")
    if tracks is None:  # an index written without a summary
        index = load_index(workspace)
        tracks = len(index) if index is not None else 0
    return {"available": True, "round": int(meta.get("round", -1)), "tracks": int(tracks)}


def stale_screen(state: State, index: ClusterIndex, task: dict) -> bool:
    """An open screen that the state has overtaken since it was made (an answer of any type, given meanwhile):
    its person is no longer one group or is finished for this pass, or a candidate has joined it, been ruled out,
    left undecided or joined another candidate. A screen of an older index is stale too (``open_or_next``)."""
    info = task["payload"].get("cluster") or {}
    if int(info.get("round", -1)) != index.round:
        return True
    position = index.position()
    anchor = [position[t] for t in info.get("anchor_tracks") or [] if t in position]
    if not anchor or len({state.find(k) for k in anchor}) != 1:
        return True
    root = state.find(anchor[0])
    if root in state.finished:
        return True
    members = state.members(root)
    seen: set[int] = set()
    for candidate in task["payload"].get("candidates") or []:
        tracks = [position[t] for t in candidate.get("tracks") or [candidate.get("track")] if t in position]
        if not tracks:
            return True
        roots = {state.find(k) for k in tracks}
        if len(roots) != 1:
            return True
        other = roots.pop()
        if other == root or other in seen:
            return True
        seen.add(other)
        if candidate.get("decoy"):
            continue
        group = state.members(other)
        if (state._between(state.apart, members, group) or state._between(state.unsure, members, group)
                or state.coexists(members, group)):
            return True
    return False


def open_or_next(workspace, round_number: int | None = None) -> dict | None:
    """The open cluster task, or the next screen as a new open task; None when there is nothing (left) to build."""
    db = workspace.db
    index = load_index(workspace)
    if index is None:
        return None
    waiting = sorted(db.tasks(status="open", task_type=TASK_TYPE), key=lambda task: task["id"])
    state = state_of(workspace, index) if waiting else None
    for task in waiting:
        if not stale_screen(state, index, task):
            return task
        # a screen of an older solution (its tracks no longer exist), or one an answer given since has overtaken
        db.set_task_status(task["id"], "superseded")
    state = state if state is not None else state_of(workspace, index)
    screen = next_screen(state)
    if screen is None:
        return None
    task_payload = payload(workspace, index, screen, avoid=state.avoid)
    first_key = task_payload["cluster"]["anchor_key"]
    number = 1 + len(db.query("SELECT id FROM tasks WHERE type = ? AND subject LIKE ?", (TASK_TYPE, f"cluster:{first_key}:%")))
    head = int(index.head[screen["anchor"]].sum())
    task_id = db.add_task(TASK_TYPE, f"cluster:{first_key}:{number}", task_payload, priority=2e7 + head,
                          round_number=db.current_round() if round_number is None else round_number)
    return db.task(task_id) if task_id is not None else None

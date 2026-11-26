"""Suspected inconsistencies: places where what people said cannot all be right, or where an answer looks wrong.

Nothing here decides anything. It reads the evidence store, the Build-people index and its state, and lists
*suspicions* for a person to look at; every resolution is a new, explicit human answer (an answered task of type
``inconsistency``, applied by the next round like any other answer). The wording is never a fact: "these answers
cannot all be right", "looks like a different person".

Kinds (``RECIPE["inconsistency"]``; hit rates in ``experiments/inconsistencies/RESULTS.md``):

``clash``        a human "different" between two tracks that a chain of human "same" answers also joins. The
                 answers involved are named; where appearance points at one of them (a "different" that both
                 models call the same person, a "same" between tracks that look unlike), that one is the suspect
                 and the item is ranked up. One wrong answer often clashes with many: an item is one suspect.
``appearance``   an answer nothing contradicts yet, but that both models rate the other way (the join rule's
                 thresholds for a "different"; ``same_own_max`` / ``same_generic_max`` for a "same").
``same_time``    a join a reviewer made that Build people holds because the two people are tracked at the same
                 time (``State.held``: whatever that state calls held, minus the ones a "different" explains).
``two_people``   a track whose earlier and later crops look unlike each other (the recording's model).
``odd_crop``     a crop that looks unlike the rest of its track and that nobody has flagged.

A *statement* is one "same" or "different" a person made: an active human constraint, or what an answered task
that no round has applied yet will record (``apply.outcome``). Its identity is its content (kind and detection
keys), so it stays the same when a round turns a pending answer into a constraint.

Resolutions (``resolve``), all recorded on the crops that were shown:

``wrong``        the named statement was wrong: the opposite is recorded and supersedes it (what the statement
                 said about crops that were not shown is said again). The other answers stand.
``split``        (two_people) the track holds two people: a "split" between the crops before and after.
``other_person`` / ``not_person``  (odd_crop) as the image flags of any question.
``stands``       a person looked and the suspect is right. Nothing is recorded as evidence; the item goes, and the
                 clashes it was part of are put to the next most suspect answer.
``unsure``       not shown to this person again; others still see it. No evidence.

Until a round has applied it a resolution can be taken back (``undo``). Before that round, ``pending_marks`` gives
Build people what can take effect at once (pairs to keep apart, crops not to show); a "different" that was taken
back still stands in the evidence store until the round supersedes it.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field

import numpy as np

from ..config import RECIPE

TASK_TYPE, UI = "inconsistency", "inconsistency"
KINDS = ("clash", "appearance", "same_time", "two_people", "odd_crop")
CHOICES = ("wrong", "split", "other_person", "not_person", "stands", "unsure")
SAME_KINDS, DIFFERENT_KINDS = ("same", "duplicate"), ("different", "split")
DEFAULTS = {
    "enabled": True,
    # an answer "looks like the same person": the join rule's own thresholds (RECIPE["reid_join"]) and min_crops
    # an answer "looks like different people": both models at or below these, on min_crops or more crops a side
    "same_own_max": 0.3, "same_generic_max": 0.6, "min_crops": 6,
    # a track that may hold two people: the lowest cosine between the mean of its earlier and of its later crops
    "split_max": 0.45, "split_min_crops": 8,
    # a crop unlike the rest of its track (cosine to the mean of the track's other crops)
    "crop_max": 0.25, "crop_min_crops": 6,
    "shown": 6,  # crops of a side of a statement on the screen: an answer binds what was shown
    "kinds": list(KINDS),
}


class InconsistencyError(ValueError):
    """A resolution that cannot be taken; the message is fit to show."""


def recipe() -> dict:
    return {**DEFAULTS, **(RECIPE.get("inconsistency") or {})}


# --------------------------------------------------------------------------- statements
@dataclass
class Statement:
    sid: str
    kind: str  # "same" | "different"
    raw: str  # the constraint kind: same, duplicate, different, split
    a: list[str]
    b: list[str]
    constraint: int | None = None  # the active constraint row, or None while the answer waits for a round
    task: int | None = None
    task_type: str = ""
    by: str | None = None
    when: float | None = None
    round: int | None = None
    flag: str | None = None  # an image flag ("other_person"): about one crop, not about two tracks
    ta: list[int] = field(default_factory=list)  # track positions of ``a`` / ``b`` in the index
    tb: list[int] = field(default_factory=list)
    own: float | None = None  # how alike the two sides look: the recording's model / the generic model
    generic: float | None = None
    crops: int = 0  # clear crops of the smaller side
    coexist: bool = False  # tracks of the two sides are tracked at the same time


def statement_id(kind: str, a, b) -> str:
    sides = sorted(["|".join(sorted(a)), "|".join(sorted(b))])
    return hashlib.sha1(f"{kind}\n{sides[0]}\n{sides[1]}".encode()).hexdigest()[:14]


def _resolutions(db, statuses=("answered", "applied")) -> list[dict]:
    found = [task for status in statuses for task in db.tasks(status=status, task_type=TASK_TYPE)]
    return sorted(found, key=lambda task: task["id"])


def statements(workspace, index) -> list[Statement]:
    """Every "same" / "different" people have said that is in force: active human constraints, and what the
    answered tasks no round has applied yet will record - minus what a pending resolution takes back."""
    from .apply import outcome

    db = workspace.db
    found: dict[str, Statement] = {}

    def take(kind: str, a, b, **more) -> None:
        if not a or not b or kind not in SAME_KINDS + DIFFERENT_KINDS:
            return
        general = "same" if kind in SAME_KINDS else "different"
        sid = statement_id(general, a, b)
        if sid not in found:
            found[sid] = Statement(sid, general, kind, list(a), list(b), **more)

    for row in db.constraints():
        if row.get("source") != "human":
            continue
        detail = row.get("detail") or {}
        take(row["kind"], row["a"], row["b"], constraint=int(row["id"]), task=row.get("task_id"),
             task_type=str(detail.get("task_type") or ""), by=detail.get("answered_by"), when=row.get("created"),
             round=row.get("round"), flag=detail.get("image_flag"))
    withdrawn: set[str] = set()
    for task in sorted(db.tasks(status="answered"), key=lambda task: task["id"]):
        if task["type"] == TASK_TYPE:
            withdrawn.update(item["sid"] for item in task["payload"].get("withdraws") or [])
        try:
            recorded = outcome(task)["constraints"]
        except Exception:  # an answer the apply step cannot read says nothing here
            continue
        for row in recorded:
            take(row["kind"], row["a"], row["b"], task=int(task["id"]), task_type=task["type"], by=task.get("answered_by"),
                 when=task.get("answered"), flag=(row.get("detail") or {}).get("image_flag"))
    for sid in withdrawn:
        found.pop(sid, None)
    result = list(found.values())
    _look(workspace, index, result)
    return result


def _sums(index) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Per track: the sum of its crops' vectors by the recording's model, by the generic one (or None), the count."""
    held = index.__dict__.get("_inconsistency_sums")
    if held is None:
        T = len(index)

        def total(vectors):
            out = np.zeros((T, vectors.shape[1]), np.float64)
            np.add.at(out, index.crop_track, vectors.astype(np.float64))
            return out

        generic = getattr(index, "generic", None)
        held = index.__dict__["_inconsistency_sums"] = (
            total(index.vectors), total(generic) if generic is not None and len(generic) == len(index.vectors) else None,
            np.bincount(index.crop_track, minlength=T))
    return held


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / max(float(np.linalg.norm(a)) * float(np.linalg.norm(b)), 1e-12))


def _look(workspace, index, found: list[Statement]) -> None:
    """Fill in where a statement's two sides lie in the index and how alike they look."""
    own, generic, counts = _sums(index)
    crop_of = index.__dict__.get("_inconsistency_crop_of")
    if crop_of is None:
        crop_of = index.__dict__["_inconsistency_crop_of"] = {key: n for n, key in enumerate(index.crop_key)}
    for item in found:
        item.ta, item.tb = index.tracks_of_keys(workspace, item.a), index.tracks_of_keys(workspace, item.b)
        if not item.ta or not item.tb:
            continue
        item.coexist = bool(index.coexist[np.ix_(item.ta, item.tb)].any())
        if item.flag and len(item.a) == 1:  # one crop against (the rest of) a track
            crop = crop_of.get(item.a[0])
            if crop is None:
                continue
            rest_own, rest_generic = own[item.tb].sum(axis=0), generic[item.tb].sum(axis=0) if generic is not None else None
            if int(index.crop_track[crop]) in item.tb:
                rest_own = rest_own - index.vectors[crop]
                rest_generic = rest_generic - index.generic[crop] if rest_generic is not None else None
            item.crops = int(counts[item.tb].sum()) - (1 if int(index.crop_track[crop]) in item.tb else 0)
            if item.crops > 0:
                item.own = _cosine(index.vectors[crop].astype(np.float64), rest_own)
                item.generic = _cosine(index.generic[crop].astype(np.float64), rest_generic) if rest_generic is not None else None
            continue
        # a track named on both sides (a cut inside it, or two tracks joined since) says nothing about the two
        first, second = [k for k in item.ta if k not in item.tb], [k for k in item.tb if k not in item.ta]
        if not first and not second:
            continue
        first, second = first or item.ta, second or item.tb  # one side lies wholly in tracks of the other
        item.crops = int(min(counts[first].sum(), counts[second].sum()))
        if item.crops > 0:
            item.own = _cosine(own[first].sum(axis=0), own[second].sum(axis=0))
            item.generic = _cosine(generic[first].sum(axis=0), generic[second].sum(axis=0)) if generic is not None else None


def looks(item: Statement, settings: dict | None = None) -> str | None:
    """What appearance says about a statement, where it says something strong: "same", "different" or None."""
    settings = settings or recipe()
    if item.own is None or item.generic is None or item.crops < int(settings["min_crops"]):
        return None
    join = RECIPE.get("reid_join") or {}
    if item.own >= float(join.get("recording_min", 0.95)) and item.generic >= float(join.get("generic_min", 0.75)):
        return "same"
    if item.own <= float(settings["same_own_max"]) and item.generic <= float(settings["same_generic_max"]):
        return "different"
    return None


def suspicion(item: Statement, settings: dict | None = None) -> float:
    """How much appearance speaks against a statement, 0 (not at all) to 1; 0.5 where it says nothing."""
    if item.own is None:
        return 0.5
    value = item.own if item.kind == "different" else 1.0 - item.own
    if item.flag:
        value -= 0.2  # a flag on one crop: the crop was looked at closely
    if item.coexist:
        value += -0.3 if item.kind == "different" else 0.3  # tracked at the same time: two people, more likely
    return float(min(1.0, max(0.0, value)))


# --------------------------------------------------------------------------- the detector
def _clashes(found: list[Statement], confirmed: set[str], settings: dict) -> dict[str, dict]:
    """Suspect statement id -> {"with": [statement ids it cannot hold together with], "direct": bool}."""
    same = [item for item in found if item.kind == "same" and item.ta and item.tb]
    explicit: dict[int, list[tuple[int, Statement]]] = {}
    implied: dict[int, list[tuple[int, Statement]]] = {}
    parent: dict[int, int] = {}

    def find(k: int) -> int:
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def link(table, x: int, y: int, item: Statement) -> None:
        if x != y:
            table.setdefault(x, []).append((y, item))
            table.setdefault(y, []).append((x, item))
            parent[find(x)] = find(y)

    for item in same:
        for x in item.ta:
            for y in item.tb:
                link(explicit, x, y, item)
        for side in (item.ta, item.tb):  # shown as one person on the screen: not judged, but joined with the answer
            for x, y in zip(side, side[1:]):
                link(implied, x, y, item)

    def path(p: int, q: int) -> list[Statement] | None:
        for tables in ((explicit,), (explicit, implied)):
            previous: dict[int, tuple[int, Statement] | None] = {p: None}
            queue = [p]
            while queue and q not in previous:
                x = queue.pop(0)
                for table in tables:
                    for y, item in table.get(x, ()):
                        if y not in previous:
                            previous[y] = (x, item)
                            queue.append(y)
            if q in previous:
                out, x = [], q
                while previous[x] is not None:
                    out.append(previous[x][1])
                    x = previous[x][0]
                return out[::-1]
        return None

    suspects: dict[str, dict] = {}
    by_id = {item.sid: item for item in found}
    for item in found:
        if item.kind != "different" or not item.ta or not item.tb:
            continue
        best: list[Statement] | None = None
        for p in item.ta:
            for q in item.tb:
                if p == q or find(p) != find(q):
                    continue
                chain = path(p, q)
                if chain is not None and (best is None or len(chain) < len(best)):
                    best = chain
        if best is None:
            continue
        involved = [item] + [link for n, link in enumerate(best) if link not in best[:n]]
        open_ones = [one for one in involved if one.sid not in confirmed]
        if not open_ones:
            continue  # a person has said every one of them is right: a track holds two people (two_people's matter)
        suspect = max(open_ones, key=lambda one: (suspicion(one, settings), -len(one.a) - len(one.b), one.sid))
        entry = suspects.setdefault(suspect.sid, {"with": [], "chains": 0, "direct": False})
        entry["chains"] += 1
        entry["direct"] |= len(involved) == 2
        for other in involved:
            if other.sid != suspect.sid and other.sid not in entry["with"]:
                entry["with"].append(other.sid)
    for sid, entry in suspects.items():
        entry["with"].sort(key=lambda other: -suspicion(by_id[other], settings))
    return suspects


def split_scores(index) -> np.ndarray:
    """Per track: the lowest cosine between the mean of its earlier crops and the mean of its later ones, and
    where (``cut``: crops before); NaN for a track with too few crops. Kept with the index."""
    held = index.__dict__.get("_inconsistency_split")
    if held is None:
        T = len(index)
        held = np.full((T, 2), np.nan)
        for k in range(T):
            crops = index.crops_of(k)
            if len(crops) < 6:
                continue
            total = index.vectors[crops].astype(np.float64).cumsum(axis=0)
            best, where = 2.0, -1
            for cut in range(3, len(crops) - 2):
                value = _cosine(total[cut - 1], total[-1] - total[cut - 1])
                if value < best:
                    best, where = value, cut
            held[k] = (best, where)
        index.__dict__["_inconsistency_split"] = held
    return held


def crop_scores(index) -> np.ndarray:
    """Per crop: cosine to the mean of the other crops of its track (NaN in a track of fewer than four)."""
    held = index.__dict__.get("_inconsistency_crop")
    if held is None:
        held = np.full(len(index.crop_key), np.nan)
        vectors = index.vectors.astype(np.float64)
        for k in range(len(index)):
            crops = index.crops_of(k)
            if len(crops) < 4:
                continue
            rest = vectors[crops].sum(axis=0)[None, :] - vectors[crops]
            rest /= np.maximum(np.linalg.norm(rest, axis=1, keepdims=True), 1e-12)
            held[crops] = (rest * vectors[crops]).sum(axis=1)
        index.__dict__["_inconsistency_crop"] = held
    return held


def _judged_crops(db) -> set[str]:
    """Crops a person has already said something about on their own: flagged, not a person, bad pose."""
    found: set[str] = set()
    for row in db.constraints():
        detail = row.get("detail") or {}
        if row["kind"] in ("not_person", "bad_pose") or detail.get("image_flag"):
            found.update(row["a"] if len(row["a"]) == 1 or row["kind"] != "different" else [])
    for task in db.tasks(status="answered"):
        for key, flags in ((task.get("answer") or {}).get("images") or {}).items():
            if isinstance(flags, dict) and (flags.get("exclude") or flags.get("bad_pose")):
                found.add(key)
        if task["type"] == "person_review":
            found.update(item["key"] for item in task["payload"].get("crops") or [])
        if task["type"] == TASK_TYPE and task["payload"].get("kind") == "odd_crop":
            found.update(task["payload"].get("crop_keys") or [])
    return found


def detect(workspace, index, state=None, settings: dict | None = None) -> list[dict]:
    """Every suspicion of this workspace as plain data (no crops to draw yet), strongest first::

        {"id", "kind", "strength", "statements": [sid, ...] (the first is the suspect, where there is one),
         "suspect": sid | None, "looks": "same" | "different" | None, "clashes": n,
         "tracks": [linked track, ...], "track": linked track, "cut": n, "crop": key, "score": float}

    ``state``: the Build-people state (``cluster.state_of``), for the joins it holds; None: worked out here."""
    from . import cluster

    settings = settings or recipe()
    kinds = set(settings.get("kinds") or KINDS)
    db = workspace.db
    found = statements(workspace, index)
    by_id = {item.sid: item for item in found}
    confirmed, _ = verdicts(db)
    items: list[dict] = []
    taken: set[str] = set()

    def linked_tracks(positions) -> list[int]:
        return sorted({int(index.track[k]) for k in positions})

    if "clash" in kinds:
        merged: dict[tuple, dict] = {}
        for sid, entry in sorted(_clashes(found, confirmed, settings).items(),
                                 key=lambda pair: (-suspicion(by_id[pair[0]], settings), -len(pair[1]["with"]), pair[0])):
            suspect = by_id[sid]
            look = looks(suspect, settings)
            against = look is not None and look != suspect.kind
            taken.add(sid)
            key = (suspect.kind, tuple(linked_tracks(suspect.ta + suspect.tb)))
            if key in merged:  # another answer that says the same about the same tracks: one suspicion, both shown
                held = merged[key]
                held["statements"] = held["statements"][:held["suspects"]] + [sid] + held["statements"][held["suspects"]:]
                held["suspects"] += 1
                held["statements"] = held["statements"][:max(4, held["suspects"])]
                held["clashes"] = max(held["clashes"], len(entry["with"]))
                continue
            merged[key] = {"id": f"clash:{sid}", "kind": "clash", "suspect": sid, "suspects": 1,
                           "statements": [sid] + [other for other in entry["with"] if other != sid][:3],
                           "clashes": len(entry["with"]), "looks": look if against else None,
                           "tracks": linked_tracks(suspect.ta + suspect.tb),
                           "strength": (3.0 if against else 2.0) + min(len(entry["with"]), 20) / 100.0 + suspicion(suspect, settings) / 1000.0}
        for held in merged.values():
            held["statements"] = list(dict.fromkeys(held["statements"]))
            items.append(held)
        held_now: set[str] = set()
        if "same_time" in kinds:  # a join held for being at the same time is listed there, with what appearance says
            state = state if state is not None else cluster.state_of(workspace, index)
            for a, b in state.held:
                one, other = set(state.members(a)), set(state.members(b))
                held_now.update(item.sid for item in found if item.kind == "same" and item.ta and item.tb
                                and ((set(item.ta) & one and set(item.tb) & other) or (set(item.ta) & other and set(item.tb) & one)))
        taken |= held_now
    if "appearance" in kinds:
        for item in found:
            look = looks(item, settings)
            if item.sid in taken or item.sid in confirmed or look is None or look == item.kind:
                continue
            if item.kind == "different" and item.coexist:
                continue  # tracked at the same time: looking alike does not make them one person
            items.append({"id": f"looks:{item.sid}", "kind": "appearance", "suspect": item.sid, "statements": [item.sid],
                          "clashes": 0, "looks": look, "tracks": linked_tracks(item.ta + item.tb),
                          "strength": 1.5 + suspicion(item, settings) / 10.0})
            taken.add(item.sid)
    if "same_time" in kinds:
        state = state if state is not None else cluster.state_of(workspace, index)
        pairs: dict[tuple[int, int], dict] = {}
        for a, b in state.held:
            first, second = state.members(a), state.members(b)
            if state.find(a) == state.find(b) or state._between(state.apart, first, second):
                continue  # joined since, or held because a person called them different: a clash, listed above
            key = (min(first[0], second[0]), max(first[0], second[0]))
            entry = pairs.setdefault(key, {"first": first if first[0] <= second[0] else second,
                                           "second": second if first[0] <= second[0] else first, "said": []})
        for key, entry in pairs.items():
            one, other = set(entry["first"]), set(entry["second"])
            said = [item.sid for item in found if item.kind == "same" and item.sid not in confirmed and item.ta and item.tb
                    and ((set(item.ta) & one and set(item.tb) & other) or (set(item.ta) & other and set(item.tb) & one))]
            if not said:
                continue
            overlap = _overlap(index, entry["first"], entry["second"])
            said.sort(key=lambda sid: -suspicion(by_id[sid], settings))
            unlike = any(looks(by_id[sid], settings) == "different" for sid in said)
            items.append({"id": f"time:{by_id[said[0]].sid}", "kind": "same_time", "suspect": None, "statements": said[:4],
                          "clashes": 0, "looks": "different" if unlike else None, "tracks": linked_tracks(entry["first"] + entry["second"]),
                          "people": [linked_tracks(entry["first"]), linked_tracks(entry["second"])], "overlap_s": overlap,
                          "strength": (1.6 if unlike else 1.0) + min(overlap, 600.0) / 6000.0})
    if "two_people" in kinds:
        scores = split_scores(index)
        for k in np.flatnonzero(scores[:, 0] <= float(settings["split_max"])):
            if len(index.crops_of(int(k))) < int(settings["split_min_crops"]):
                continue
            first_key = index.crop_key[int(index.crops_of(int(k))[0])]
            items.append({"id": f"track:{first_key}", "kind": "two_people", "suspect": None, "statements": [], "clashes": 0,
                          "looks": None, "tracks": [int(index.track[k])], "track": int(index.track[k]),
                          "cut": int(scores[k, 1]), "score": round(float(scores[k, 0]), 3),
                          "strength": 0.9 - float(scores[k, 0]) / 10.0})
    if "odd_crop" in kinds:
        scores, judged = crop_scores(index), _judged_crops(db)
        counts = np.bincount(index.crop_track, minlength=len(index))
        split = split_scores(index)
        for crop in np.flatnonzero(scores <= float(settings["crop_max"])):
            k = int(index.crop_track[crop])
            key = index.crop_key[int(crop)]
            if key in judged or counts[k] < int(settings["crop_min_crops"]):
                continue
            if "two_people" in kinds and split[k, 0] <= float(settings["split_max"]):
                continue  # the whole track is listed as two people: not crop by crop as well
            items.append({"id": f"crop:{key}", "kind": "odd_crop", "suspect": None, "statements": [], "clashes": 0,
                          "looks": None, "tracks": [int(index.track[k])], "track": int(index.track[k]), "crop": key,
                          "score": round(float(scores[crop]), 3), "strength": 0.5 - float(scores[crop]) / 10.0})
    items.sort(key=lambda item: (-item["strength"], item["id"]))
    return items


def _overlap(index, first: list[int], second: list[int]) -> float:
    """Seconds during which a track of each group is tracked (from the tracks' first and last instants)."""
    total = 0
    for a in first:
        for b in second:
            if index.coexist[a, b]:
                total += max(0, min(int(index.last[a]), int(index.last[b])) - max(int(index.first[a]), int(index.first[b])) + 1)
    return round(total / 10.0, 1)


# --------------------------------------------------------------------------- what people have said about items
def verdicts(db) -> tuple[set[str], dict[str, set[str]]]:
    """(statement ids a person confirmed as right - "stands"; item id -> the users who left it as "unsure").
    A "stands" on an item without a suspect (same_time, two_people, odd_crop) is kept under the item's id."""
    confirmed: set[str] = set()
    unsure: dict[str, set[str]] = {}
    for task in _resolutions(db):
        info, choice = task["payload"], (task.get("answer") or {}).get("choice")
        if choice == "stands":
            confirmed.update(info.get("confirms") or [])
            confirmed.add(str(info.get("item")))
        elif choice == "unsure":
            unsure.setdefault(str(info.get("item")), set()).add(str(task.get("answered_by") or ""))
    return confirmed, unsure


def settled(db, index_round: int) -> set[str]:
    """Items of this round's tracks that a person has given a verdict with evidence on (a cut, an image flag):
    the tracks are as they were until the next round, the item is not."""
    return {str(task["payload"].get("item")) for task in _resolutions(db)
            if (task.get("answer") or {}).get("choice") in ("split", "other_person", "not_person")
            and int(task["payload"].get("round", -1)) == int(index_round)}


def _signature(db, index) -> tuple:
    return (index.round, index.weights_sha256, json.dumps(recipe(), sort_keys=True),
            json.dumps({name: (RECIPE.get("reid_join") or {}).get(name) for name in ("recording_min", "generic_min", "enabled")}),
            tuple(db.query("SELECT COUNT(*) AS n, COALESCE(MAX(id), 0) AS m, COALESCE(SUM(active), 0) AS a FROM constraints")[0]),
            tuple(tuple(row) for row in db.query("SELECT status, COUNT(*) AS n, COALESCE(MAX(answered), 0) AS m, COALESCE(MAX(id), 0) AS i "
                                                 "FROM tasks WHERE status IN ('answered', 'skipped') OR type IN (?, 'answer_conflict', 'continuity') "
                                                 "GROUP BY status ORDER BY status", (TASK_TYPE,))),
            json.dumps(db.get_meta("cluster_restarts", None), sort_keys=True))


_FOUND: dict[str, tuple[tuple, list[dict], dict[str, Statement]]] = {}


def found(workspace, index=None) -> tuple[list[dict], dict[str, Statement]]:
    """The suspicions of a workspace and the statements they name, kept while nothing they are made from changes."""
    from . import cluster

    index = index if index is not None else cluster.load_index(workspace)
    if index is None or not recipe().get("enabled"):
        return [], {}
    signature = _signature(workspace.db, index)
    held = _FOUND.get(str(index.directory))
    if held is None or held[0] != signature:
        items = detect(workspace, index)
        by_id = {item.sid: item for item in statements(workspace, index)}
        confirmed, _ = verdicts(workspace.db)
        done = settled(workspace.db, index.round)
        asked = _asked_contradictions(workspace.db)
        waiting = {str((task["payload"].get("asked_live") or {}).get("item")) for status in ("open", "answered")
                   for task in workspace.db.tasks(status=status, task_type="continuity")}
        items = [item for item in items if item["id"] not in confirmed and item["id"] not in done
                 and item["id"] not in waiting and not _asked_elsewhere(item, by_id, asked)]
        held = _FOUND[str(index.directory)] = (signature, items, by_id)
    return held[1], held[2]


def _asked_contradictions(db) -> list[set[int]]:
    """The pairs of constraints (a "same" and a "different") that an open "two answers contradict each other"
    question of the solve asks about (``stages/tasks.contradiction_task``)."""
    pairs = []
    for task in db.tasks(status="open", task_type="answer_conflict"):
        info = task["payload"].get("contradiction") or {}
        pair = {int(side["constraint"]) for side in (info.get("same"), info.get("different"))
                if side and side.get("constraint") is not None}
        if len(pair) == 2:
            pairs.append(pair)
    return pairs


def _asked_elsewhere(item: dict, by_id: dict[str, Statement], asked: list[set[int]]) -> bool:
    """A clash that an open contradiction question already asks (its suspect and another of its answers are that
    question's two): asked once, there - with the options a track holding two people needs. Once that question is
    answered, the answer counts at once (``tasks/live.py``) and the clash is gone or listed again as it stands."""
    if item["kind"] != "clash" or not asked:
        return False
    named = {by_id[sid].constraint for sid in item["statements"] if sid in by_id and by_id[sid].constraint is not None}
    return any(len(pair & named) == 2 for pair in asked)


def listing(workspace, user: str = "") -> list[dict]:
    """The items ``user`` is shown: all of them, without those this user left as "unsure"."""
    items, _ = found(workspace)
    _, unsure = verdicts(workspace.db)
    return [item for item in items if user not in unsure.get(item["id"], ())]


def count(workspace, user: str = "") -> int:
    try:
        return len(listing(workspace, user))
    except Exception:  # a count on a summary page never breaks the page
        return 0


# --------------------------------------------------------------------------- an item, to look at
def _spread(keys: list, count_: int) -> list:
    """``count_`` of them, evenly over the list (all of them where there are no more)."""
    if len(keys) <= count_:
        return list(keys)
    return [keys[int(round(n * (len(keys) - 1) / (count_ - 1)))] for n in range(count_)]


def _statement_view(workspace, index, item: Statement, settings: dict, viewer: str, admin: bool, letter: str) -> dict:
    from ..stages.tasks import COLORS, panel, text_key

    context = type("Context", (), {"workspace": workspace})()
    shown = int(settings["shown"])
    # keys that name no detection of the store (an answer given on a YOLO detection that RF-DETR did not match,
    # 2026-11-24: "yolo-unmatched:<camera>:<frame>:<index>") cannot be drawn: shown are the others
    a = _spread([key for key in item.a if key.count("/") == 2], shown)
    b = _spread([key for key in item.b if key.count("/") == 2], shown)
    look = looks(item, settings)

    def linked_tracks(positions) -> list[int]:
        return [int(index.track[k]) for k in positions]

    return {
        "sid": item.sid, "kind": item.kind, "raw": item.raw, "flag": item.flag, "pending": item.constraint is None,
        "task_type": item.task_type, "when": item.when, "round": item.round,
        # a labeler or validator sees their own name only; whose answer another one was stays with the admin
        "by": item.by if admin or (item.by and item.by == viewer) else None, "mine": bool(item.by) and item.by == viewer,
        "tracks": [linked_tracks(item.ta), linked_tracks(item.tb)], "coexist": item.coexist,
        "looks": look, "against": look is not None and look != item.kind,
        "own": None if item.own is None else round(item.own, 3), "generic": None if item.generic is None else round(item.generic, 3),
        "said_key": text_key("inc.said.flag" if item.flag else f"inc.said.{item.kind}"),
        "said": ("flagged an image as someone else" if item.flag else
                 "said these are the same person" if item.kind == "same" else "said these are different people"),
        "a": {"keys": a, "panels": [panel(context, key, label=letter + "1", color=COLORS[0]) for key in a], "more": len(item.a) - len(a)},
        "b": {"keys": b, "panels": [panel(context, key, label=letter + "2", color=COLORS[1]) for key in b], "more": len(item.b) - len(b)},
    }


def view(workspace, item_id: str, viewer: str = "", admin: bool = False) -> dict | None:
    """One item with everything the screen draws: the answers involved (crops of both sides, what was said, by
    whom where the viewer may know) or the track's crops, the evidence in plain words, and the ways to resolve it."""
    from ..stages.tasks import COLORS, panel, text_key
    from . import cluster

    index = cluster.load_index(workspace)
    if index is None:
        return None
    items, by_id = found(workspace, index)
    item = next((one for one in items if one["id"] == item_id), None)
    if item is None:
        return None
    settings = recipe()
    context = type("Context", (), {"workspace": workspace})()
    out = {**item, "round": int(index.round), "answers": [], "options": []}
    letters = "ABCD"
    for n, sid in enumerate(item["statements"]):
        if sid in by_id:
            out["answers"].append({**_statement_view(workspace, index, by_id[sid], settings, viewer, admin, letters[n % 4]),
                                   "suspect": sid == item.get("suspect")})

    def option(value: str, label: str, key: str, hint: str, **more) -> dict:
        return {"value": value, "label": label, "label_key": text_key(key), "hint": hint, "hint_key": text_key(key + ".hint"), **more}

    if item["kind"] in ("clash", "appearance", "same_time"):
        for answer in out["answers"]:
            wrong = ("opt.wrongSame" if answer["kind"] == "same" else "opt.wrongFlag" if answer["flag"] else "opt.wrongDifferent")
            answer["option"] = option(
                "wrong", "This answer was wrong: they are different people" if answer["kind"] == "same" else
                "This flag was wrong: it is the same person" if answer["flag"] else "This answer was wrong: they are the same person",
                f"inc.{wrong}", "The answer is taken back and the opposite is recorded for the images shown here.", statement=answer["sid"])
        strips = tracklet_strips(workspace, index, item, by_id)
        if strips:
            out["tracklets"] = [{"camera": strip["camera"], "from_s": round(strip["span_frames"][0] / 10.0, 1),
                                 "to_s": round(strip["span_frames"][1] / 10.0, 1)} for strip in strips]
            out["options"].append(option(
                "mixed_tracklet", "A tracklet here holds two people", "inc.opt.mixedTracklet",
                "Opens 'one person all the way?' on the single-camera tracks that have detections of both. Nothing "
                "is recorded until it is answered; this item waits for it.", count=len(strips)))
        out["options"].append(option("stands", "Nothing is wrong here" if item["kind"] != "same_time" else "It is one person, tracked twice",
                                     "inc.opt.stands" if item["kind"] != "same_time" else "inc.opt.standsTime",
                                     "The answer shown first is right. Nothing is recorded; this item is not shown again."))
    if item["kind"] in ("two_people", "odd_crop"):
        strips = tracklet_strips(workspace, index, item, by_id)
        if strips:
            out["tracklets"] = [{"camera": strip["camera"], "from_s": round(strip["span_frames"][0] / 10.0, 1),
                                 "to_s": round(strip["span_frames"][1] / 10.0, 1)} for strip in strips]
            out["options"].append(option(
                "mixed_tracklet", "A tracklet here holds two people", "inc.opt.mixedTracklet",
                "Opens 'one person all the way?' on the single-camera track(s) here. Nothing is recorded until it "
                "is answered; this item waits for it.", count=len(strips)))
    if item["kind"] == "two_people":
        k = index.position()[int(item["track"])]
        crops = [int(c) for c in index.crops_of(k)]
        before, after = crops[:item["cut"]], crops[item["cut"]:]
        shown = int(settings["shown"])
        before, after = _spread(before, shown), _spread(after, shown)
        out["track_view"] = {
            "track": int(item["track"]), "from_s": round(int(index.first[k]) / 10.0, 1), "to_s": round((int(index.last[k]) + 1) / 10.0, 1),
            "cut_s": round(int(index.crop_t[crops[item["cut"]]]) / 10.0, 1),
            "before": {"keys": [index.crop_key[c] for c in before],
                       "panels": [panel(context, index.crop_key[c], label="A", color=COLORS[0]) for c in before]},
            "after": {"keys": [index.crop_key[c] for c in after],
                      "panels": [panel(context, index.crop_key[c], label="B", color=COLORS[1]) for c in after]}}
        out["options"] += [
            option("split", "Two people: A and B are different", "inc.opt.split",
                   "The track is cut between the images shown as A and those shown as B."),
            option("stands", "One person", "inc.opt.standsTrack", "Nothing is recorded; this item is not shown again.")]
    elif item["kind"] == "odd_crop":
        k = index.position()[int(item["track"])]
        crops = [int(c) for c in index.crops_of(k)]
        others = [c for c in crops if index.crop_key[c] != item["crop"]]
        shown = int(settings["shown"])
        others = _spread(others, shown)
        out["crop_view"] = {
            "track": int(item["track"]),
            "crop": {"keys": [item["crop"]], "panels": [panel(context, item["crop"], label="A", color=COLORS[0])]},
            "others": {"keys": [index.crop_key[c] for c in others],
                       "panels": [panel(context, index.crop_key[c], label="B", color=COLORS[1]) for c in others]}}
        out["options"] += [
            option("other_person", "A is someone else", "inc.opt.otherPerson", "Recorded like the image flag 'someone else'."),
            option("not_person", "A is not a person", "inc.opt.notPerson", "The detection is taken out of the track."),
            option("stands", "A is the same person as B", "inc.opt.standsCrop", "Nothing is recorded; this item is not shown again.")]
    out["options"].append(option("unsure", "Not sure", "inc.opt.unsure", "Left for somebody else; not shown to you again."))
    mine = [task for task in _resolutions(workspace.db, ("answered",)) if str(task["payload"].get("item")) == item_id]
    out["marks"] = [{"task": task["id"], "choice": (task.get("answer") or {}).get("choice"), "time": task.get("answered"),
                     "mine": task.get("answered_by") == viewer,
                     "by": task.get("answered_by") if admin or task.get("answered_by") == viewer else None} for task in mine]
    return out


def _sides(index, item: dict, by_id: dict[str, Statement]) -> tuple[set[int], set[int]] | None:
    """The two groups of linked tracks an item is about: the suspect answer's two sides (a clash, an answer that
    looks wrong), or the two people of a join held for being at the same time."""
    if item["kind"] == "same_time" and item.get("people"):
        return set(item["people"][0]), set(item["people"][1])
    suspect = by_id.get(item.get("suspect") or "")
    if suspect is None or not suspect.ta or not suspect.tb:
        return None
    first, second = {int(index.track[k]) for k in suspect.ta}, {int(index.track[k]) for k in suspect.tb}
    return (first - second, second - first) if first - second and second - first else None


def tracklet_strips(workspace, index, item: dict, by_id: dict[str, Statement]) -> list[dict]:
    """Where one single-camera raw tracklet has detections in both groups of the item (``tasks/continuity.py``)."""
    from . import continuity

    if item["kind"] == "odd_crop":  # the image's own single-camera track, around it
        return continuity.around_marked(workspace, index, [item["crop"]], {int(item["track"])})
    if item["kind"] == "two_people":  # the single-camera tracks that run through the suspected change
        k = index.position()[int(item["track"])]
        crops = [int(c) for c in index.crops_of(k)]
        t = int(index.crop_t[crops[item["cut"]]])
        at: dict[str, int] = {}
        for c in sorted(crops, key=lambda c: abs(int(index.crop_t[c]) - t)):  # nearest crop per camera
            camera, frame, _ = index.crop_key[c].rsplit("/", 2)
            if camera not in at and abs(int(index.crop_t[c]) - t) <= continuity.REACH // 2:
                at[camera] = int(frame) + (t - int(index.crop_t[c]))
        return continuity.through(workspace, index, int(item["track"]), at)
    if item["kind"] not in ("clash", "appearance", "same_time"):
        return []
    sides = _sides(index, item, by_id)
    if sides is None and len(item.get("tracks") or []) == 2:  # the answer has a track on both sides: the item's two
        sides = ({int(item["tracks"][0])}, {int(item["tracks"][1])})
    strips = continuity.between(workspace, index, *sides) if sides else []
    if strips:
        return strips
    # No single-camera track holds both: the tracks the disputed answer's own images lie in, around those images -
    # was the person looked at the person of the whole stretch?
    suspect = by_id.get(item.get("suspect") or "") or next((by_id[sid] for sid in item.get("statements") or [] if sid in by_id), None)
    if suspect is None:
        return []
    found = []
    for keys, positions in ((suspect.a, suspect.ta), (suspect.b, suspect.tb)):
        drawable = [key for key in keys if key.count("/") == 2][:6]
        tracks = {int(index.track[k]) for k in positions}
        if drawable and tracks:
            found += continuity.around_marked(
                workspace, index, drawable, tracks, flag=False,
                why="the images of this answer lie in this single-camera track: if it changes person here, the answer "
                    "was given on two people")
    seen, out = set(), []
    for strip in found:
        if strip["subject"] not in seen:
            seen.add(strip["subject"])
            out.append(strip)
    return out[:3]


def ask_tracklets(workspace, user: str, item_id: str) -> list[int]:
    """The verdict "a tracklet here holds two people": the continuity questions for the item, opened now. Nothing
    else is recorded; the item is not listed while they wait (``found``)."""
    from . import cluster, continuity

    index = cluster.load_index(workspace)
    items, by_id = found(workspace, index)
    item = next((one for one in items if one["id"] == item_id), None)
    if item is None:
        raise InconsistencyError("this item is no longer listed")
    strips = tracklet_strips(workspace, index, item, by_id)
    if not strips:
        raise InconsistencyError("no single-camera track here has detections of both")
    return [continuity.open_task(workspace, strip, user=user, origin={"from": "inconsistency", "item": item_id})
            for strip in strips]


# --------------------------------------------------------------------------- resolving
def resolve(workspace, user: str, item_id: str, choice: str, *, statement: str | None = None, shown: dict | None = None) -> dict:
    """Take a person's verdict on an item. ``shown``: the keys the screen showed, per side - for a statement
    ``{"a": [...], "b": [...]}``, for a track ``{"before": [...], "after": [...]}``, for a crop ``{"others": [...]}``;
    a verdict binds those images and nothing else. Returns the answered task."""
    from . import cluster

    db = workspace.db
    index = cluster.load_index(workspace)
    if index is None:
        raise InconsistencyError("the people of this dataset are not available")
    items, by_id = found(workspace, index)
    item = next((one for one in items if one["id"] == item_id), None)
    if item is None:
        raise InconsistencyError("this item is no longer listed (it was resolved, or the answers changed): open the list again")
    if choice not in CHOICES:
        raise InconsistencyError("unknown choice")
    shown = shown or {}

    def given(name: str, allowed: list[str]) -> list[str]:
        keys = [str(key) for key in shown.get(name) or []]
        if not keys or any(key not in allowed for key in keys):
            raise InconsistencyError("the page is out of date: open the item again")
        return list(dict.fromkeys(keys))

    payload = {"ui": UI, "item": item_id, "kind": item["kind"], "round": int(index.round), "tracks": item["tracks"],
               "title": f"Suspected inconsistency ({item['kind'].replace('_', ' ')})",
               "question": "Is something wrong here, and what?", "withdraws": [], "confirms": [], "records": []}
    if choice == "wrong":
        if item["kind"] not in ("clash", "appearance", "same_time") or statement not in item["statements"] or statement not in by_id:
            raise InconsistencyError("this answer is not part of the item")
        said = by_id[statement]
        a, b = given("a", said.a), given("b", said.b)
        opposite = "different" if said.kind == "same" else "same"
        payload["withdraws"].append({"sid": said.sid, "kind": said.kind, "raw": said.raw, "constraint": said.constraint,
                                     "task": said.task, "a": said.a, "b": said.b, "flag": said.flag, "coexist": said.coexist})
        payload["records"].append({"kind": opposite, "a": a, "b": b, "why": "taken_back"})
    elif choice == "split":
        if item["kind"] != "two_people":
            raise InconsistencyError("this item is not about one track")
        all_keys = [index.crop_key[int(c)] for c in index.crops_of(index.position()[int(item["track"])])]
        before, after = given("before", all_keys), given("after", all_keys)
        if set(before) & set(after):
            raise InconsistencyError("an image cannot be on both sides of the cut")
        payload["records"].append({"kind": "split", "a": before, "b": after, "why": "two_people"})
    elif choice in ("other_person", "not_person"):
        if item["kind"] != "odd_crop":
            raise InconsistencyError("this item is not about one image")
        payload["crop_keys"] = [item["crop"]]
        if choice == "other_person":
            all_keys = [index.crop_key[int(c)] for c in index.crops_of(index.position()[int(item["track"])])]
            others = [key for key in given("others", all_keys) if key != item["crop"]]
            payload["records"].append({"kind": "different", "a": [item["crop"]], "b": others, "why": "image_flag"})
        else:
            payload["records"].append({"kind": "not_person", "a": [item["crop"]], "b": [], "why": "not_person"})
    elif choice == "stands":
        payload["confirms"] = [item["suspect"]] if item.get("suspect") else list(item["statements"]) if item["kind"] == "same_time" else []
    stamp = int(time.time() * 1000)
    task_id = db.add_task(TASK_TYPE, f"inconsistency:{item_id}:{user}:{stamp}", payload, priority=0.0, round_number=db.current_round())
    if task_id is None:
        raise InconsistencyError("the same verdict was just taken")
    db.answer_task(task_id, {"choice": choice, "statement": statement}, user)
    db.log(f"suspected inconsistency {item_id}: '{choice}' by {user}", stage="tasks")
    return db.task(task_id)


def undo(workspace, task_id: int, user: str, admin: bool) -> bool:
    """Take a verdict back before a round has applied it (one's own; the admin: anybody's)."""
    task = workspace.db.task(task_id)
    if task is None or task["type"] != TASK_TYPE or task["status"] != "answered":
        return False
    if not admin and task["answered_by"] != user:
        raise InconsistencyError("this verdict is somebody else's")
    workspace.db.set_task_status(task_id, "superseded")
    workspace.db.log(f"suspected inconsistency: verdict {task_id} taken back by {user}", stage="tasks")
    return True


def recent(workspace, viewer: str, admin: bool, limit: int = 20) -> list[dict]:
    """Verdicts no round has applied yet (they can be taken back), newest first."""
    out = []
    for task in reversed(_resolutions(workspace.db, ("answered",))):
        mine = task.get("answered_by") == viewer
        out.append({"task": task["id"], "item": task["payload"].get("item"), "kind": task["payload"].get("kind"),
                    "tracks": task["payload"].get("tracks") or [], "choice": (task.get("answer") or {}).get("choice"),
                    "time": task.get("answered"), "mine": mine, "by": task.get("answered_by") if admin or mine else None,
                    "can_undo": admin or mine})
    return out[:limit]


def apply(workspace, task: dict, round_number: int, add) -> tuple[int, bool]:
    """Turn a verdict into constraints (``tasks/apply.py`` calls it; ``add`` is its ``_add``). A statement taken
    back that is a constraint already is superseded by the new one here; one whose answer this very round applies
    later is superseded then (``settle``)."""
    from ..solve import contradiction

    info = task["payload"]
    created = 0
    withdraws = info.get("withdraws") or []
    for record in info.get("records") or []:
        if record["why"] == "taken_back":
            said = withdraws[0]
            # "the same person" joins linked tracks, as a re-identification answer does (stages/solve.py and
            # autofit_hints.py tell by the task type) - also between tracks that are tracked at the same time: the
            # crops of a verdict are not views of one moment, and one person tracked twice is an identity link
            # that the solve makes unless the two are measured apart (experiments/identity_rules/RESULTS.md)
            across = {"task_type": "reidentify", "origin_task_type": TASK_TYPE} if record["kind"] == "same" else {}
            new = add(workspace, record["kind"], record["a"], record["b"], task, round_number, withdraws=said.get("constraint"), **across,
                      withdraws_statement={"sid": said["sid"], "task": said.get("task"), "kind": said["raw"], "a": said["a"], "b": said["b"]},
                      inconsistency=info.get("item"),
                      reason=f"the answer '{said['kind']}' between these detections was looked at again and taken back")
            created += 1
            created += _supersede(workspace, said, new, record, task, round_number, add, contradiction)
        elif record["why"] == "two_people":
            add(workspace, "split", record["a"], record["b"], task, round_number, inconsistency=info.get("item"),
                reason="the track's earlier and later crops look like two people; a person confirmed it")
            created += 1
        elif record["why"] == "image_flag":
            if record["b"]:
                add(workspace, "different", record["a"], record["b"], task, round_number, image_flag="other_person",
                    inconsistency=info.get("item"))
                created += 1
        elif record["why"] == "not_person":
            add(workspace, "not_person", record["a"], None, task, round_number, problem="not_person", scope="detection",
                inconsistency=info.get("item"))
            created += 1
    return created, True


def _supersede(workspace, said: dict, new: int, record: dict, task: dict, round_number: int, add, contradiction) -> int:
    """Supersede the active constraint(s) that are the statement ``said`` by constraint ``new``; a "different"
    that covered more detections than were shown now is said again for the rest. Returns constraints created."""
    db = workspace.db
    created = 0
    general = "same" if said["kind"] == "same" else "different"
    for row in db.constraints():
        if row.get("source") != "human" or row["id"] == new or not row["a"] or not row["b"]:
            continue
        kind = "same" if row["kind"] in SAME_KINDS else "different" if row["kind"] in DIFFERENT_KINDS else None
        if kind != general or statement_id(kind, row["a"], row["b"]) != said["sid"]:
            continue
        db.supersede_constraint(row["id"], new)
        if general == "different":
            flip = set(record["a"]) <= set(row["b"]) and not set(record["a"]) <= set(row["a"])
            all_a, all_b = (row["b"], row["a"]) if flip else (row["a"], row["b"])
            for a, b in contradiction.remainder(list(all_a), list(all_b), record["a"], record["b"]):
                add(workspace, row["kind"], a, b, task, round_number, carried_from=row["id"],
                    reason="said by the answer that was taken back for other detections; not shown, so it stands")
                created += 1
    return created


def settle(workspace, task: dict, round_number: int) -> int:
    """After any answer has been applied: constraints it just recorded that a verdict has already taken back
    (the verdict was applied earlier in this round, or in an earlier one) are superseded by that verdict's
    constraint. Returns how many. Order of application does not matter with this."""
    db = workspace.db
    rows = db.constraints()
    takers = [row for row in rows if row.get("source") == "human" and (row.get("detail") or {}).get("withdraws_statement")]
    if not takers or task.get("type") == TASK_TYPE:
        return 0
    mine = [row for row in rows if row.get("task_id") == task["id"] and row.get("source") == "human" and row["a"] and row["b"]]
    done = 0
    for row in mine:
        kind = "same" if row["kind"] in SAME_KINDS else "different" if row["kind"] in DIFFERENT_KINDS else None
        if kind is None:
            continue
        sid = statement_id(kind, row["a"], row["b"])
        for taker in takers:
            if taker["detail"]["withdraws_statement"].get("sid") == sid and taker["id"] != row["id"]:
                db.supersede_constraint(row["id"], taker["id"])
                done += 1
                break
    return done


def pending_withdrawn(db) -> set[int]:
    """Constraints a verdict has taken back that no round has superseded yet. They no longer count from the moment
    of the verdict (``live.withdrawn``, which ``cluster.state_of`` leaves out)."""
    return {int(item["constraint"]) for task in _resolutions(db, ("answered",)) for item in task["payload"].get("withdraws") or []
            if item.get("constraint") is not None}


def pending_marks(workspace, index) -> tuple[list[tuple[int, int]], set[str]]:
    """What the verdicts no round has applied yet mean for Build people at once: (pairs of track positions to
    keep apart, keys of crops not to show). ``tasks/review.marks`` adds them to its own."""
    apart: list[tuple[int, int]] = []
    crops: set[str] = set()
    for task in _resolutions(workspace.db, ("answered",)):
        for record in task["payload"].get("records") or []:
            if record["kind"] in ("different",) and record["why"] == "taken_back":
                first, second = index.tracks_of_keys(workspace, record["a"]), index.tracks_of_keys(workspace, record["b"])
                apart += [(a, b) for a in first for b in second if a != b]
            elif record["why"] in ("image_flag", "not_person"):
                crops.update(record["a"])
    return apart, crops


def summary(workspace, user: str = "") -> dict:
    """For the pages that sum up the open work: how many items, by kind."""
    try:
        items = listing(workspace, user)
    except Exception:
        return {"available": False, "count": 0, "by_kind": {}}
    by_kind: dict[str, int] = {}
    for item in items:
        by_kind[item["kind"]] = by_kind.get(item["kind"], 0) + 1
    return {"available": True, "count": len(items), "by_kind": by_kind}

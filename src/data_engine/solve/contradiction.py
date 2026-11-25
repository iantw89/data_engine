"""Two human answers that contradict each other: which two, and what a person has to look at to say which is wrong.

The solver never joins over a human "different" (``solve/cluster.py``, ``solve/identity.py``): a "same" between
two tracks that a "different" also stands between is held. That is reported per pair of tracks. This module
names the two ANSWERS, from the constraint rows themselves, so that a question can show them:

    A, B   detections of the held "same" (or "one person, two poses"): A in the first track, B in the second
    C, D   detections of the standing "different" (or "split"): C in the first track, D in the second

"A is B", "C is not D", "A and C are one track" and "B and D are one track" cannot all hold. The first two are
answers; the last two are what the engine and the other answers have made of the detections. Exactly one question
per pair of tracks is asked at a time - the oldest pair of answers that is not explained yet.

*Explained*: a person has already said that A and C (or B and D) are different people - the track holds two
people. That is the answer to this contradiction; what is left is to separate the track, which other unknowns
own (``tracklet_purity``, or the solver keeps the tracklets apart at its next run). It is not asked again.

A *track* here is a person as the solution has it: the linked track a detection lies in, or its component while
that has no linked track (a single-camera tracklet). Pure: constraint rows and a lookup in, unknowns out.
"""

from __future__ import annotations

from typing import Callable, Hashable, Iterable

SAME_KINDS, DIFFERENT_KINDS = ("same", "duplicate"), ("different", "split")
SHOWN = 2  # images per group on the screen; an answer binds the detections that were shown


def _spread(keys: list[str], count: int = SHOWN) -> list[str]:
    """The first and the last (the keys of an answer are in the order they were shown)."""
    return list(keys) if len(keys) <= count else [keys[0], *keys[-(count - 1):]]


def _sides(row: dict, person: Callable[[str], Hashable | None], first: Hashable, second: Hashable):
    """The keys of a constraint row in the two tracks, as (keys in the first track, keys in the second): with the
    row's ``a`` in the first track and its ``b`` in the second, and the other way round."""
    def within(keys, who):
        return [key for key in keys if person(key) == who]
    return (within(row["a"], first), within(row["b"], second)), (within(row["b"], first), within(row["a"], second))


def find(rows: Iterable[dict], person: Callable[[str], Hashable | None],
         pairs: Iterable[tuple[Hashable, Hashable]]) -> list[dict]:
    """``rows``: the active constraints (database rows). ``person``: detection key -> the track it lies in, or None.
    ``pairs``: pairs of tracks between which the solver holds a human "same" because of a human "different".

    One entry per pair of tracks between which both answers are found; the first track is the one the oldest
    held "same" was asked about (its reference). Explained: ``{"tracks", "explained":
    True, "same": {"constraint", "a", "b"}}`` - nothing is asked. Otherwise::

        {"tracks": (first, second),
         "same": {"constraint", "kind", "task", "round", "a": A shown, "b": B shown},
         "different": {"constraint", "kind", "task", "round", "flag", "a": C shown, "b": D shown,
                       "all_a", "all_b": every key of the constraint, in the order (first track, second track)},
         "shared": {"first": A and C are the same detections, "second": B and D are}}

    Where a detection is named by both answers of a track, that detection is shown for both (A = C): nothing can
    be wrong inside the track then."""
    human = [row for row in rows if row.get("source") == "human" and row.get("active", 1)]
    sames = [row for row in human if row["kind"] in SAME_KINDS and row["a"] and row["b"]]
    differents = [row for row in human if row["kind"] in DIFFERENT_KINDS and row["a"] and row["b"]]
    lookup, where = person, {}

    def person(key: str) -> Hashable | None:  # each detection is looked up once
        if key not in where:
            where[key] = lookup(key)
        return where[key]

    found, seen = [], set()
    for first, second in pairs:
        if first is None or second is None or first == second or frozenset((first, second)) in seen:
            continue
        seen.add(frozenset((first, second)))

        def held_between(first, second) -> list:
            held = []
            for row in sames:
                keys = list(row["a"]) + list(row["b"])
                a, b = [key for key in keys if person(key) == first], [key for key in keys if person(key) == second]
                if a and b:
                    held.append((row, a, b))
            return held

        held = held_between(first, second)
        if held and person(held[0][0]["a"][0]) == second:
            # A is what the "same" was asked about (its reference), whichever way the solver reported the pair.
            first, second = second, first
            held = held_between(first, second)
        standing = []
        for row in differents:
            for (c, d), turned in zip(_sides(row, person, first, second), (False, True)):
                if c and d:
                    standing.append((row, c, d, turned))
                    break

        def said_apart(one: list[str], other: list[str]) -> bool:
            """A person said a detection of ``one`` and a detection of ``other`` are different people."""
            one, other = set(one), set(other)
            return any((set(row["a"]) & one and set(row["b"]) & other) or (set(row["a"]) & other and set(row["b"]) & one)
                       for row in differents)

        choice = None
        for same, a, b in held:
            for different, c, d, turned in standing:
                if said_apart(a, c) or said_apart(b, d):
                    continue  # explained: that track holds two people, said by a person
                choice = (same, a, b, different, c, d, turned)
                break
            if choice:
                break
        if choice is None:
            if held and standing:
                same, a, b = held[0]
                found.append({"tracks": (first, second), "explained": True,
                              "same": {"constraint": int(same["id"]), "a": _spread(a), "b": _spread(b)}})
            continue
        same, a, b, different, c, d, turned = choice
        shared_first, shared_second = [key for key in a if key in c], [key for key in b if key in d]
        a_shown = _spread(shared_first or a)
        b_shown = _spread(shared_second or b)
        c_shown = a_shown if shared_first else _spread(c)
        d_shown = b_shown if shared_second else _spread(d)
        found.append({
            "tracks": (first, second),
            "same": {"constraint": int(same["id"]), "kind": same["kind"], "task": same.get("task_id"),
                     "round": same.get("round"), "a": a_shown, "b": b_shown},
            "different": {"constraint": int(different["id"]), "kind": different["kind"], "task": different.get("task_id"),
                          "round": different.get("round"),
                          "flag": (different.get("detail") or {}).get("image_flag") == "other_person",
                          "a": c_shown, "b": d_shown,
                          "all_a": list(different["b"] if turned else different["a"]),
                          "all_b": list(different["a"] if turned else different["b"])},
            "shared": {"first": bool(shared_first), "second": bool(shared_second)}})
    return found


def remainder(all_a: list[str], all_b: list[str], shown_a: list[str], shown_b: list[str]) -> list[tuple[list[str], list[str]]]:
    """A "different" between every key of ``all_a`` and every key of ``all_b`` is withdrawn for the detections
    that were shown. What it still says about the others, as (a, b) lists: nothing a person said is dropped
    beyond what a person took back."""
    shown_a, shown_b = [key for key in all_a if key in set(shown_a)], [key for key in all_b if key in set(shown_b)]
    rest_a, rest_b = [key for key in all_a if key not in shown_a], [key for key in all_b if key not in shown_b]
    kept = []
    if rest_a and all_b:
        kept.append((rest_a, list(all_b)))
    if shown_a and rest_b:
        kept.append((shown_a, rest_b))
    return kept

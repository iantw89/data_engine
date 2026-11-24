"""Live state: answers take effect the moment they are given, and questions open and close with the state.

A round used to be the only thing that turned an answer into state and that opened and closed questions. The
owner's rule since 2026-11-24: questions are as dynamic and up to date as possible; a round is suggested, and run,
only when solving again from scratch would pay off. This module is that, between rounds:

``pending``   what every answered task that no round has applied yet will record (``apply.outcome``): its "same"
              and "different" statements, the crops it calls no person, and the constraints it takes back.
              ``cluster.state_of`` counts it at once, so Build people, the people board, person pages and the
              suspected inconsistencies follow every answer of every type, not only their own.
``refresh``   after every answer, and every half minute from the server: open questions that the live state
              already answers are closed (status ``superseded``; why, in the meta key ``live_closed``), and the
              open unknowns of the last solve that are not asked yet - held back by the round budget, or asked
              before and closed here while an answer that has since been taken back stood - are opened up to the
              budget, without the ones the state answers. Nothing here writes a constraint: a question closed here
              is answered by answers people gave, and the next round makes them durable as it always did.
``signal``    is a round worth running now? The live state against the last solve (``Signal``): people joined
              since that the solve has as separate identities (by head detections), answers it still honours that
              were taken back, questions whose shown candidates are all ruled out while the solve holds others,
              open questions about people that changed, and nothing left to ask that is not waiting for a solve.

What closes a question (``settle``):

* a re-identification ("who is this person, seen before?"): the person's tracks, as Build people and every
  answer have them now, include a track that ends before this moment - or a candidate shown is already the same
  person. Every candidate already ruled out: closed as well ("starved" where the solve holds more candidates:
  only a round can offer them, and the signal counts it);
* any question with a reference and candidates: a person has already said, about these very detections, that the
  reference is (or is not) each candidate; or that the reference is no person;
* two answers that contradict each other: one of the two has been taken back (or superseded) since.
A question about the inside of one track (a continuity strip, a swap's "who is who afterwards" by track) is never
closed by identities: the track is what it asks about. Only explicit statements about its detections close it.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from ..config import RECIPE

META_CLOSED = "live_closed"  # [{"task", "type", "subject", "kind": settled|starved, "why", "at"}], newest last
META_SIGNAL = "round_signal"
KEEP_CLOSED = 400
SAME_KINDS, DIFFERENT_KINDS = ("same", "duplicate"), ("different", "split")
# answered tasks whose effect on Build people their own module already gives at once (screens; review marks)
OWN_EFFECT = ("cluster", "person_review")
DEFAULTS = {
    "enabled": True,
    "close": True,  # close open questions the live state answers
    "top_up": True,  # open held-back questions of the last solve as the queue empties
    # a round is suggested when any of these holds (``signal``):
    "min_head_share": 0.02,  # head detections in people the solve has apart, of all head detections
    "min_withdrawn": 1,  # answers the solve honours that were taken back since
    "min_starved": 5,  # questions whose candidates are all ruled out while the solve holds more
    "min_touched_share": 0.25,  # open questions about people that changed since the solve, of the open ones
    "min_merges": 3,  # ... and only with at least this many joins the solve has not seen (else it is noise)
    "track_slack": 10,  # sync instants: a track "ends before" a moment it ends within this of
}


def recipe() -> dict:
    return {**DEFAULTS, **(RECIPE.get("live") or {})}


# --------------------------------------------------------------------------- what waits for a round
@dataclass
class Pending:
    """What the answered tasks no round has applied yet record (``apply.outcome``), all types but ``OWN_EFFECT``."""
    same: list[tuple[list[str], list[str], int]] = field(default_factory=list)  # (a, b, task id)
    different: list[tuple[list[str], list[str], int]] = field(default_factory=list)
    not_person: set[str] = field(default_factory=set)
    withdrawn: set[int] = field(default_factory=set)  # constraint ids taken back
    tasks: int = 0  # answered tasks of any type that wait for a round


_PENDING: dict[str, tuple[tuple, Pending]] = {}


def _answered_signature(db) -> tuple:
    return tuple(db.query("SELECT COUNT(*) AS n, COALESCE(MAX(id), 0) AS i, COALESCE(MAX(answered), 0) AS m, "
                          "COALESCE(SUM(id), 0) AS s FROM tasks WHERE status = 'answered'")[0])


def pending(db) -> Pending:
    """Kept while the answered tasks do not change."""
    from .apply import outcome

    signature = _answered_signature(db)
    held = _PENDING.get(str(db.path))
    if held is not None and held[0] == signature:
        return held[1]
    found = Pending()
    for task in sorted(db.tasks(status="answered"), key=lambda task: task["id"]):
        found.tasks += 1
        if task["type"] in OWN_EFFECT:
            continue
        try:
            recorded = outcome(task)["constraints"]
        except Exception:  # an answer the apply step cannot read says nothing here (it says so at the round)
            continue
        for row in recorded:
            withdraws = (row.get("detail") or {}).get("withdraws")
            if withdraws is not None:
                found.withdrawn.add(int(withdraws))
            if row["kind"] == "not_person":
                found.not_person.update(row["a"])
            elif row["a"] and row["b"] and row["kind"] in SAME_KINDS:
                found.same.append((list(row["a"]), list(row["b"]), int(task["id"])))
            elif row["a"] and row["b"] and row["kind"] in DIFFERENT_KINDS:
                found.different.append((list(row["a"]), list(row["b"]), int(task["id"])))
    _PENDING[str(db.path)] = (signature, found)
    return found


def withdrawn(db) -> set[int]:
    """Constraints an answer no round has applied yet takes back: they no longer count, from the moment of the
    answer (an inconsistency verdict, a contradiction answered, ...)."""
    from . import inconsistency

    return pending(db).withdrawn | inconsistency.pending_withdrawn(db)


# --------------------------------------------------------------------------- statements people made
class Said:
    """Every "same" / "different" in force (active human constraints not taken back, and pending answers), looked
    up by detection key, and the detections said to be no person."""

    def __init__(self, db, found: Pending | None = None):
        found = found if found is not None else pending(db)
        gone = withdrawn(db)
        self.items: list[tuple[str, frozenset, frozenset]] = []
        self.not_person: set[str] = set(found.not_person)
        for row in db.constraints():
            if row.get("source") != "human" or int(row["id"]) in gone:
                continue
            if row["kind"] == "not_person":
                self.not_person.update(row["a"])
            elif row["a"] and row["b"] and row["kind"] in SAME_KINDS + DIFFERENT_KINDS:
                self.items.append(("same" if row["kind"] in SAME_KINDS else "different", frozenset(row["a"]), frozenset(row["b"])))
        for a, b, _task in found.same:
            self.items.append(("same", frozenset(a), frozenset(b)))
        for a, b, _task in found.different:
            self.items.append(("different", frozenset(a), frozenset(b)))
        self.by_key: dict[str, list[int]] = {}
        for n, (_kind, a, b) in enumerate(self.items):
            for key in a | b:
                self.by_key.setdefault(key, []).append(n)

    def between(self, first, second) -> str | None:
        """What people said about these two sets of detections: "same", "different", or None (nothing, or both:
        a contradiction, which is the suspected inconsistencies' matter)."""
        first, second = set(first), set(second)
        kinds = set()
        for n in {n for key in first for n in self.by_key.get(key, ())}:
            kind, a, b = self.items[n]
            if (a & first and b & second) or (b & first and a & second):
                kinds.add(kind)
        return kinds.pop() if len(kinds) == 1 else None

    def no_person(self, keys) -> bool:
        keys = list(keys)
        return bool(keys) and all(key in self.not_person for key in keys)


# --------------------------------------------------------------------------- closing what is answered
@dataclass
class Live:
    workspace: object
    index: object  # ClusterIndex or None
    state: object  # cluster.State or None
    said: Said
    settings: dict

    @classmethod
    def of(cls, workspace, index=None) -> "Live":
        from . import cluster

        index = index if index is not None else cluster.load_index(workspace)
        state = cluster.state_of(workspace, index) if index is not None else None
        return cls(workspace, index, state, Said(workspace.db), recipe())


def _candidate_keys(candidate: dict) -> list[str]:
    keys = list(candidate.get("keys") or [])
    if not keys:
        keys = [key for panel in candidate.get("panels") or [] for key in panel.get("highlight") or []]
    return keys


def _group_verdict(live: Live, first: list[int], second: list[int]) -> str | None:
    """Same / different person by the live state, between two sets of track positions."""
    state = live.state
    if not first or not second:
        return None
    a, b = {state.find(k) for k in first}, {state.find(k) for k in second}
    if len(a) != 1 or len(b) != 1:
        return None
    ra, rb = a.pop(), b.pop()
    if ra == rb:
        return "same"
    one, other = state.members(ra), state.members(rb)
    if state.coexists(one, other) or state._between(state.apart, one, other):
        return "different"
    return None


def _reidentify(live: Live, task_type: str, subject: str, payload: dict) -> tuple[str, str] | None:
    """An identity link ("who is this person, seen before?") by the people as built now."""
    index, state, ws = live.index, live.state, live.workspace
    if index is None or state is None or payload.get("conflict") or not subject.startswith("identity_link:"):
        return None
    reference = index.tracks_of_keys(ws, payload.get("reference_keys") or [])
    if len(reference) != 1:
        return None
    r = reference[0]
    t = payload.get("time_seconds")
    moment = int(round(float(t) * 10.0)) if t is not None else int(index.first[r])
    slack = int(live.settings["track_slack"])
    earlier = [k for k in state.members(r) if k != r and int(index.last[k]) <= moment + slack]
    if earlier:
        names = ", ".join(str(int(index.track[k])) for k in sorted(earlier, key=lambda k: int(index.last[k]))[-3:])
        return "settled", f"already one person with track(s) {names}, seen before this moment"
    verdicts = {}
    for candidate in payload.get("candidates") or []:
        tracks = [k for k in index.tracks_of_keys(ws, _candidate_keys(candidate)) if k != r]
        verdicts[candidate["id"]] = _group_verdict(live, [r], tracks) if tracks else None
    return _decide(verdicts, payload, multiple=False, what="candidate")


def _decide(verdicts: dict, payload: dict, *, multiple: bool, what: str) -> tuple[str, str] | None:
    if not verdicts:
        return None
    same = [cid for cid, verdict in verdicts.items() if verdict == "same"]
    if same and not multiple:
        return "settled", f"{what} {same[0]} is already the same person"
    if all(verdict is not None for verdict in verdicts.values()):
        if same:
            return "settled", f"every {what} is already decided ({', '.join(same)} the same person)"
        if int(payload.get("more_candidates") or 0) > 0:
            return "starved", f"every {what} shown is already ruled out; the last solve holds {int(payload['more_candidates'])} more"
        return "settled", f"every {what} shown is already ruled out"
    return None


def settle(live: Live, task_type: str, subject: str, payload: dict) -> tuple[str, str] | None:
    """("settled" | "starved", why) when the live state already answers this question; None while it is open."""
    ui = payload.get("ui")
    if task_type == "answer_conflict":
        info = payload.get("contradiction") or {}
        gone = withdrawn(live.workspace.db)
        for side in ("same", "different"):
            constraint = (info.get(side) or {}).get("constraint")
            if constraint is None:
                continue
            if int(constraint) in gone or not live.workspace.db.constraint_active(int(constraint)):
                return "settled", f"the answer '{side}' it names has been taken back since"
        return None
    if ui != "reference_candidates":
        return None
    reference = list(payload.get("reference_keys") or [])
    if live.said.no_person(reference):
        return "settled", "the reference was said to be no person"
    if task_type == "reidentify":
        found = _reidentify(live, task_type, subject, payload)
        if found is not None:
            return found
    candidates = payload.get("candidates") or []
    if not candidates or not reference:
        return None
    verdicts = {candidate["id"]: live.said.between(reference, _candidate_keys(candidate)) for candidate in candidates}
    return _decide(verdicts, payload, multiple=bool(payload.get("multiple")), what="candidate")


# --------------------------------------------------------------------------- refresh
_REFRESHED: dict[str, tuple[tuple, dict]] = {}


def _signature(db, index) -> tuple:
    return (None if index is None else (index.round, str(index.directory)), _answered_signature(db),
            tuple(db.query("SELECT COUNT(*) AS n, COALESCE(MAX(id), 0) AS m, COALESCE(SUM(active), 0) AS a FROM constraints")[0]),
            tuple(db.query("SELECT COUNT(*) AS n, COALESCE(MAX(id), 0) AS i, COALESCE(SUM(id), 0) AS s FROM tasks WHERE status = 'open'")[0]),
            tuple(db.query("SELECT COUNT(*) AS n, COALESCE(MAX(id), 0) AS i FROM unknowns WHERE status = 'open'")[0]),
            json.dumps(db.get_meta("cluster_restarts", None), sort_keys=True))


def refresh(workspace, *, in_round: bool = False, force: bool = False) -> dict:
    """Close what is answered, open what is held back, and work out the round signal. Returns a summary
    ``{"closed": [...], "opened": {...}, "signal": {...}}``. Does nothing while a round runs (the round's own
    task stage calls it with ``in_round``)."""
    from ..runlock import holder
    from . import cluster

    settings = recipe()
    if not settings.get("enabled"):
        return {"enabled": False}
    if not in_round and holder(workspace):
        return {"skipped": "a round is running"}
    db = workspace.db
    index = cluster.load_index(workspace)
    key = str(db.path)
    signature = _signature(db, index)
    held = _REFRESHED.get(key)
    if held is not None and held[0] == signature and not force:
        return held[1]
    started = time.time()
    live = Live.of(workspace, index)
    closed = []
    if settings.get("close"):
        for task in db.tasks(status="open"):
            if task["type"] == "cluster":
                if index is not None and cluster.stale_screen(live.state, index, task):
                    db.set_task_status(task["id"], "superseded")
                    closed.append({"task": int(task["id"]), "type": "cluster", "subject": task["subject"], "kind": "settled",
                                   "why": "what this screen asks has been decided since", "at": time.time()})
                continue
            found = settle(live, task["type"], task["subject"], task["payload"])
            if found is None:
                continue
            db.set_task_status(task["id"], "superseded")
            closed.append({"task": int(task["id"]), "type": task["type"], "subject": task["subject"], "kind": found[0],
                           "why": found[1], "at": time.time()})
        if closed:
            history = (db.get_meta(META_CLOSED, []) or []) + closed
            db.set_meta(META_CLOSED, history[-KEEP_CLOSED:])
            db.log(f"live: {len(closed)} open question(s) closed, already answered by the answers given "
                   f"({', '.join(sorted({item['type'] for item in closed}))})", stage="tasks")
    opened, starved = {}, []
    if settings.get("top_up") and not in_round:
        from ..stages.tasks import top_up

        opened, starved = top_up(workspace, keep=lambda task_type, subject, payload: settle(live, task_type, subject, payload))
    found_signal = signal(workspace, live, starved=starved)
    db.set_meta(META_SIGNAL, found_signal)
    summary = {"closed": closed, "opened": opened, "signal": found_signal, "seconds": round(time.time() - started, 2)}
    _REFRESHED[key] = (_signature(db, index), summary)
    return summary


def closed_recently(db, limit: int = 50) -> list[dict]:
    return list(reversed((db.get_meta(META_CLOSED, []) or [])[-limit:]))


# --------------------------------------------------------------------------- is a round worth it?
def signal(workspace, live: Live | None = None, *, starved: list | None = None) -> dict:
    """Whether solving again from scratch would pay off now, and why (plain numbers, each with its reason)::

        {"suggest": bool, "reasons": [text, ...], "pending_answers": n, "merges": n, "merged_head": n,
         "head_share": x, "withdrawn": n, "starved": n, "touched_open": n, "open": n, "nothing_left": bool}

    ``merges``: groups of tracks people have joined since the last solve that it has as separate identities;
    ``merged_head``: head detections the solve would label differently (every piece of such a group but its
    largest). ``withdrawn``: answers the solve still honours that were taken back. ``starved``: questions whose
    shown candidates are all ruled out while the solve holds more (only a solve can offer them). ``touched_open``:
    open questions about a track whose person changed since the solve (a solve re-ranks or closes them).
    ``nothing_left``: answers wait and nothing is open that a person can answer without a solve."""
    from . import cluster

    db = workspace.db
    settings = recipe()
    live = live if live is not None else Live.of(workspace)
    found = pending(db)
    gone = withdrawn(db)
    honoured = [c for c in gone if db.constraint_active(int(c))]
    index, state = live.index, live.state
    merges = merged_head = 0
    head_total = 0
    changed: set[int] = set()
    if index is not None and state is not None:
        # What the last solve had: the index's tracks are its identities, and what was applied before it (joins it
        # held stay held: solving again does not change them). A live group made of more than one of those is
        # people joined since that a solve would label as one.
        head_total = int(index.head.sum())
        base = cluster.state_of(workspace, index, machine=False, pending=False)
        for members in state.groups().values():
            parts: dict[int, int] = {}
            for k in members:
                parts[base.find(k)] = parts.get(base.find(k), 0) + int(index.head[k])
            if len(parts) < 2:
                continue
            merges += 1
            merged_head += sum(parts.values()) - max(parts.values())
            changed.update(members)
    open_tasks = [task for task in db.tasks(status="open") if task["type"] != "cluster"]
    touched = 0
    if index is not None and changed:
        for task in open_tasks:
            keys = list(task["payload"].get("reference_keys") or [])
            if keys and set(index.tracks_of_keys(workspace, keys)) & changed:
                touched += 1
    # starved: closed here as such (or found so by the top-up) while the solve's question is still open and
    # nobody is asked it: only a solve can offer its other candidates
    open_subjects = {unknown["subject"] for unknown in db.unknowns(status="open")}
    asked = {task["subject"] for status in ("open", "answered") for task in db.tasks(status=status)}
    hungry = {item["subject"] for item in db.get_meta(META_CLOSED, []) or [] if item.get("kind") == "starved"}
    hungry = {subject for subject in hungry if subject in open_subjects and subject not in asked} | set(starved or [])
    starved_n = len(hungry)
    people_left = int((cluster.overview(workspace) or {}).get("to_build") or 0) if index is not None else 0
    answers = found.tasks
    nothing_left = answers > 0 and not open_tasks and people_left == 0
    share = merged_head / head_total if head_total else 0.0
    reasons = []
    if answers and share >= float(settings["min_head_share"]) and merges >= int(settings["min_merges"]):
        reasons.append(f"people joined since the last solve: {merges} people it has in pieces, "
                       f"{merged_head:,} head detections ({share:.1%}) it would label differently")
    if len(honoured) >= int(settings["min_withdrawn"]):
        reasons.append(f"{len(honoured)} answer(s) taken back that the last solve still follows")
    if starved_n >= int(settings["min_starved"]):
        reasons.append(f"{starved_n} question(s) whose candidates are all ruled out; the solve holds more to offer")
    if open_tasks and merges >= int(settings["min_merges"]) and touched / len(open_tasks) >= float(settings["min_touched_share"]):
        reasons.append(f"{touched} of {len(open_tasks)} open questions are about people that changed since the solve")
    if nothing_left:
        reasons.append(f"{answers} answers wait and nothing is left to ask without a new solve")
    return {"suggest": bool(reasons), "reasons": reasons, "pending_answers": answers, "merges": merges,
            "merged_head": merged_head, "head_total": head_total, "head_share": round(share, 4),
            "withdrawn": len(honoured), "starved": starved_n, "touched_open": touched, "open": len(open_tasks),
            "people_left": people_left, "nothing_left": nothing_left, "at": time.time()}

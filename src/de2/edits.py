"""The ONE edit path of the pages (docs/REDESIGN.md section 12.3): catalogue, translation of what a page knows into
``State`` edit actions, preview / commit / undo, and the plain-language result with the follow-up.

Catalogue (``catalogue()``; ``GET /api/r/{ds}/edit/catalogue``): per level the full action set of 12.1, each
``{id, label, hint, key, needs, multi, records, route?}`` in a fixed hotkey order. ``label`` / ``hint`` are i18n keys
(``edit.<level>.<id>`` / ``edit.<level>.<id>_hint``); ``records``: ``evidence`` (a statement), ``asked`` (not sure:
remembered, never evidence) or ``route`` (``someone_else`` on one image is not a verdict: it opens the tracklet tool's
``not_this`` on the image's tracklet, Split first when the tracklet has >= ``config.EDIT_SPLIT_FIRST_DETS``
detections: ``GET edit/someone-else?det=``). ``needs``: what the request must carry besides targets and seen.

======== level ======== id (key) ================ State actions =========================================
detection   fine F, not_object P, mixed M,      verdict (applied at once: commit with accept=True)
            bad_pose B, unusable U
            someone_else O                       none (route: tracklet / not_this)
tracklet    not_this 1                           not_belong(targets | the person's card images, person_seen=rest)
            belongs (via not_this)               [not_belong(targets | card, person_seen=rest)] + belong(targets | other)
                                                 (other.new: [not_belong(...)] + belong among the targets)
            not_person 2                         tracklet_not_object
            split 3 (one target)                 cut; with ``parts`` (a painted split, below): cut + per part
                                                 verdict | belong | not_belong | one_object, as one answer
            split_track (via split)              a cut in every tracklet of a track at one instant + not_belong(later |
                                                 earlier, person_seen=rest) [+ belong among the later pieces]
                                                 [+ belong(later | other)]
            one_person 5 (via split)             one_object per target
            not_sure 4                           none (asked)
identity    same_as J                            belong(identity | other)
            apart X                              not_belong(identity | other)
            rename R                             rename
            not_sure Q                           none (asked; with ``other``: a ``same.pair`` row)
            lookalikes (via the Person page's    lookalikes (one row of the answer; its links are the answer's machine
            "Look-alike pieces" panel)           follow-up, rule ``lookalike``: de2.lookalikes)
            looks (via the "Did <name> change    yes: belong(later looks | first look, the images shown) + looks;
            clothes?" prompt)                    no: looks (de2.looks.said_looks); per change: the yes changes as
                                                 above (looks between them merged), one looks(no) per no change

Request (what the PAGE knows; one request, or ``{requests: [...], ...}`` = several requests as ONE edit = one answer;
the answer is true all at once, so requests that are only verdicts are applied first - what the answer flags out is
out before its joins and moves are weighed, docs/REDESIGN.md 12.12):
``{level, action, targets: [tracklet ids | detection ids | [identity id]], seen: {"<target>": [det, ...]} | [det, ...]
(the detections that were on screen per target; taken exactly as sent), identity: id | null (the identity the
targets were shown in), rest: [det] (detections of that identity outside the targets that were on screen),
card: [det] (a move's: the person's card images the edit bar showed with it - what "not this person" is said
against; the rest only says where the person is, ``_person_side``),
other: {identity: id | null, tracklets: [id] | null, seen: [det], new: bool} (the object the statement is about),
at: [det] (split), label: str | null (rename), cause: evidence id | null (the answer a follow-up confirms),
prompt: prompt id | null (the prompt open on the page: stored as the answer's ``context.prompt`` for the log and undo,
and a compare's reference stays sticky; it marks nothing answered - a prompt ends when its question is settled,
``questions.prompt_status``), version: int | null, accept: true | [evidence id | "geometry"], give_way: [evidence id],
at_t: instant (split_track), fragments: [identity] (lookalikes: the pieces the panel showed and the person kept
chosen), looks: {said: yes | no | [yes | no | null per change], looks: [[det] per look shown, in time order], bounds: [instant]} (looks), parts: [{seen: [det], paint: label}] with paints: {label: {kind: stays | person | new |
unknown | not_object | mixed | unusable, identity?, seen?}} (a painted split)}``.

A painted split (``split`` with ``parts``: one per part the cuts ``at`` make, in time order, each with the detections
of it that were on screen): adjacent parts with the same paint are not cut apart. A split states things about THIS
tracklet only: the parts painted ``stays`` are this person as the session showed them (belong with the label's
``seen``, the person's card images; without them, belong with each other), never with the rest of the person; a part painted another ``person`` leaves for them (not_belong
with the stays parts, belong with that person as seen); ``new`` / ``unknown`` parts leave (not_belong with the stays
parts), the parts of one label being one object (belong among them) and two such labels that are not adjacent kept
apart. The request's ``rest`` (the person's other images on the screen) is sent with each not_belong as
``person_seen``: where the person is, deciding which side of the partition stays the person, never a side of a
statement (State._do_member); ``not_object`` / ``mixed`` / ``unusable`` = that verdict on every detection of the part. Nothing is assumed
about which part keeps the person: only the paints say it. A whole tracklet painted ``stays`` = one_object.
A track split (``split_track``): targets = the tracklets of one track (each with what was seen of it), ``at_t`` = the
instant; every tracklet that spans it is cut at its first detection at or after it (``looks.track_cuts``; ``at``, when
sent, must be exactly those detections: the page showed them); what comes after is one object that is not this person;
``other`` says who it is (a person, or ``new``), else it is left unassigned (the follow-up suggests).
``prompt``, ``accept``, ``give_way``, ``cause`` and ``version`` are read from the top level of a batch.

Preview (``preview(state, request, user, admin=False)``; changes nothing):
``{version, sentence: {code, values}, parts: [{code, values}] (one per request of a batch), effect: {dets, merged,
split, cut, groups, identities}, machine: {cut, reactivated, sentence | null}, against: [item], keeps: [{identity,
label, side}], needs_accept, needs_choice, blocked, flipped, accept: [what to send back to accept], split: null |
{tracklet, camera, parts: [{k, first, last, n, t0, t1, stays, seen_by}], why: {code, values}}, notes: [{code,
values}]}``. An item is one of
``{kind: 'statement', evidence, author, ts, statement, said, seen: [{det, camera, t}], equivalent, other_author,
differing_views, offer_split: null | {tracklet, camera, between: [det, det], t: [t, t]}, gives_way}``,
``{kind: 'chain', tracklets: [{tracklet, camera, t0, t1, n, dets: [{det, camera, t}], cut_from, strip: {tracklet,
camera, t0, t1, n, part} | null}], links: [{from, to, evidence, relation, author, ts, said, new, machine, cut, rule,
also: [{rule, cut}], may_give_way, other_author, equivalent, basis}], gives_way: [ids]}``
(``equivalent``: [{evidence, author, ts, said, other_author}], the statements a person's link (or a lone obstacle)
stands for - itself first and every statement equivalent to it (State, 12.9): ONE choice; ``evidence`` is the first,
any of them may be sent in ``give_way`` / ``accept``; ``basis.others``: the evidence of the others; ``also``: the other machine links between the same two tracklets, one per rule; link i joins tracklets[i] and
tracklets[(i+1) % n]; the last one is the closing ``different``, back to tracklets[0]; every tracklet is described as
it is inside the answer - ``cut_from``: a part the answer itself cuts off that tracklet; ``strip``: the tracklet that
holds its detections now, for a strip of it; ``basis``: what the link was based on, see "the chain's evidence"),
``{kind: 'geometry', check, sentence, t, camera, dets: [{det, camera, t}], gives_way}`` (a join's same-time conflict
adds ``pairs: [{camera, t, instants, a, b}]`` - each side {tracklet, identity, name, camera, t0, t1, n, det, image} -
and ``take_out: null | {clear, offers: [{tracklets, dets, requests, sentence, card}]}``: docs/REDESIGN.md 14.3),
``{kind: 'looks_different',
check, sentence, similar, seen_a: [{det, camera, t}], seen_b, gives_way}`` (the grouping's appearance check on a join:
a warning that ``accept`` passes like the geometry ones),
``{kind: 'other_author', evidence, author}``, ``{kind: 'flipped', times}``.

Commit (``commit(state, request, user, admin=False, lang='en')``) returns as soon as the State commit is done:
``{answer (id for Undo; null for not sure only), statements, superseded: [{evidence, author, ts, statement}],
gave_way: [[ids]] (the superseded statements per equivalence set: one entry per earlier answer), result:
{code, values}, effect, follow_up: [group], follow_up_pending, follow_ups_ready: [{answer, pending, groups,
seconds}] (earlier answers' follow-ups finished since, each delivered once), asked: [asked row ids], version,
prompt}``; group = ``{group (its identity), tracklets: [{id, camera, t0, t1, n, thumbs}], from, t0, t1, pending,
suggestion: null | {identity, label, thumbs}, why: {code, values}, alternatives: [{identity, label, thumbs, why}],
auto}``. While ``pending`` the suggestion is computed in the background (``FollowUps``); ``GET edit/follow-up?answer=``
(``follow_up_of``) gives it. The follow-up is ONLY about what the person acted on (owner's decision 2026-11-29): a
group is one the answer detached that holds tracklets the request named (or the parts a cut of them made) and that
the person left without a destination ("I don't know yet"); groups placed with a person or as a new person are left
alone. Suggestions come from ``propose.attach`` summed over the group's ``config.EDIT_GROUP_ATTACH_TRACKLETS`` largest
tracklets (groups with 3D overlap), else ``propose.links`` (``config.EDIT_LINK_MIN_P``). The machine commits only where
``propose.decisive`` holds, per group, as one ``add_machine_edges('attach', ..., no_bridge=True, follows=answer)``
(``auto: true``) after a guard (FollowUps); otherwise the page confirms or changes the suggestion with an ordinary
``belongs`` request (``cause`` = this answer).
What FELL OFF - tracklets the person did not name that hung on the moved ones alone (``falloff``: per person the
acted-on tracklets were in, its other tracklets grouped by where they are after the answer; the largest part is the
person, every other part fell off) - is never attached, suggested for or shown in a card: the result says it
(``notes``: ``edit.note.falloff`` / ``_split``; the preview says it before the commit: ``edit.note.falloff_would``),
``falloff`` lists it, and each part is raised as a "same person?" prompt for the person it came from with this answer
as its cause (``questions.raise_falloff``; reply ``raised`` = the prompt ids; undo withdraws them). A moving request's
sentence counts the detections of the tracklets it moves, not what fell off with them.
Sentences name people as ``identity_name`` / ``target_name`` ("Ana (Person 12)", in ``lang``) beside the ids, and
instants as ``time`` (m:ss.s) beside ``t``. A preview of a ``belong`` always has the geometric check (built on
demand, ``_checks_ready``), or says ``edit.note.no_geometry`` when the recording has no 3D.

Undo (``undo(state, answer, user, admin=False)``): ``State.undo``, which withdraws the machine attaches made as this
answer's follow-up in the same transaction, and refuses (``edit.undo_blocked``, why ``answered_after``) while a later
answer given in reply to it (cause = this answer) is in force. A labeler undoes only their own answers
(``edit.not_yours``). The reply names the prompt the answer was given in (``prompt``): a prompt it had settled is
open again when its question is (nothing is bookkept). ``undo_preview`` says beforehand, from ``State.undo_preview``,
whether an undo is possible and what it would change; ``recent(state, user)`` lists the person's latest answers (the
pages' "Recent answers" panel).

Errors: ``EditError(code, **values)`` (``edit.*``; ``Stale`` = ``edit.stale``) and the State's ``NeedsAccept`` /
``NeedsChoice`` (their ``.plan``: ``present`` it). Nothing returned to a labeler carries a score; ``admin=True`` adds
``details`` (scores, rules).

Reads for the folded-away layer: ``person_tracks`` (an identity as tracks -> cameras -> tracklets with evenly spread
usable detections), ``statements_about`` (earlier human statements whose seen detections lie in given tracklets),
``machine_reasons`` (the active machine links that hold a tracklet in its identity, in plain words), ``someone_else``,
``split_suggest`` (which tracklet of a selection is likeliest to change person, and where: ``de2.suspects``).
"""
from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from collections import OrderedDict, defaultdict, deque

import numpy as np

from . import config
from .state import HUMAN_SOURCES, OUT, VERDICTS, EditError, NeedsAccept, NeedsChoice, Stale, State

log = logging.getLogger(__name__)

__all__ = ["LEVELS", "CATALOGUE", "STATE_ACTIONS", "catalogue", "translate", "preview", "commit", "undo",
           "undo_preview", "recent", "present",
           "person_tracks", "statements_about", "machine_reasons", "someone_else", "split_suggest", "dets_info",
           "EditError", "Stale", "NeedsAccept", "NeedsChoice"]

LEVELS = ("detection", "tracklet", "identity")
VERDICT_ACTIONS = ("fine", "not_object", "mixed", "bad_pose", "unusable")
assert set(VERDICT_ACTIONS) == set(VERDICTS)


def _a(level, id_, key, needs=(), multi=True, records="evidence", hint=False, route=None, via=None) -> dict:
    out = {"id": id_, "label": f"edit.{level}.{id_}", "hint": f"edit.{level}.{id_}_hint" if hint else None,
           "key": key, "needs": list(needs), "multi": multi, "records": records}
    if route:
        out["route"] = route
    if via:
        out["via"] = via  # a step reached through another action: no key of its own
    return out


# Keys: the one hotkey scheme of the pages (mock-up v2): letters for the detection verdicts (they act on the image
# under the pointer), digits for the tracklet actions, letters for the identity header.
CATALOGUE = {
    "detection": [
        _a("detection", "fine", "F", hint=True),
        _a("detection", "not_object", "P"),
        _a("detection", "mixed", "M"),
        _a("detection", "bad_pose", "B", hint=True),
        _a("detection", "unusable", "U", hint=True),
        _a("detection", "someone_else", "O", multi=False, records="route", hint=True,
           route={"level": "tracklet", "action": "not_this", "split_first_min_dets": config.EDIT_SPLIT_FIRST_DETS}),
    ],
    "tracklet": [
        _a("tracklet", "not_this", "1", needs=("identity", "rest")),
        _a("tracklet", "belongs", None, needs=("other",), via="not_this"),
        _a("tracklet", "not_person", "2"),
        _a("tracklet", "split", "3", needs=("at",), multi=False, hint=True),
        _a("tracklet", "split_track", None, needs=("at_t", "identity"), hint=True, via="split"),
        _a("tracklet", "one_person", "5", via="split"),
        _a("tracklet", "not_sure", "4", records="asked"),
        _a("tracklet", "all_this", None, needs=("identity", "rest"), via="purity"),
    ],
    "identity": [
        _a("identity", "same_as", "J", needs=("other",), multi=False),
        _a("identity", "apart", "X", needs=("other",), multi=False),
        _a("identity", "rename", "R", needs=("label",), multi=False),
        _a("identity", "not_sure", "Q", multi=False, records="asked"),
        _a("identity", "lookalikes", None, needs=("fragments",), multi=False, hint=True, via="person_page"),
        _a("identity", "looks", None, needs=("looks",), multi=False, via="prompt"),
    ],
}

# the State edit actions each catalogue action may produce (the only server implementation of each action)
STATE_ACTIONS = {**{("detection", v): ("verdict", "verdict_range") for v in VERDICT_ACTIONS},
                 ("detection", "someone_else"): (),
                 ("tracklet", "not_this"): ("not_belong",),
                 ("tracklet", "belongs"): ("not_belong", "belong"),
                 ("tracklet", "not_person"): ("tracklet_not_object",),
                 ("tracklet", "split"): ("cut", "verdict", "belong", "not_belong", "one_object"),
                 ("tracklet", "split_track"): ("cut", "belong", "not_belong"),
                 ("tracklet", "one_person"): ("one_object",),
                 ("tracklet", "not_sure"): (),
                 ("tracklet", "all_this"): ("belong",),
                 ("identity", "same_as"): ("belong",),
                 ("identity", "apart"): ("not_belong",),
                 ("identity", "rename"): ("rename",),
                 ("identity", "not_sure"): (),
                 ("identity", "lookalikes"): ("lookalikes",),
                 ("identity", "looks"): ("belong", "looks")}

# machine rules said in plain words
RULE_REASONS = {"machine:import:assoc": "edit.reason.assoc", "machine:import:link": "edit.reason.link",
                "machine:lookalike": "edit.reason.lookalike",
                "machine:attach": "edit.reason.attach"}
LABEL_MAX = 60
# requests in one edit (one answer): a suggested group of unassigned people is accepted as one request per member, and
# single-camera tracks hold up to 81 of them on felix 12-23. The bound keeps the State lock short: a batch of joins
# costs about 3 ms per statement there (State._apply_batch), so 200 hold it under a second; beyond it the page asks
# for fewer (groups.too_many). docs/REDESIGN.md 12.11
MAX_REQUESTS = 200


def catalogue() -> dict:
    """The action set of every level (the same for every page and prompt)."""
    return {"levels": list(LEVELS), "actions": {lv: [dict(a) for a in CATALOGUE[lv]] for lv in LEVELS},
            "verdicts": list(VERDICT_ACTIONS)}


def _entry(level, action) -> dict:
    if level not in CATALOGUE:
        raise EditError("edit.unknown_level", level=str(level)[:20])
    for a in CATALOGUE[level]:
        if a["id"] == action:
            return a
    raise EditError("edit.unknown_action", action=str(action)[:40])


# --------------------------------------------------------------------------- requests
def _ints(x, field, limit) -> list[int]:
    if x is None:
        return []
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        x = [x]
    if not isinstance(x, (list, tuple)) or len(x) > limit:
        raise EditError("edit.bad_request", field=field)
    out = []
    for v in x:
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise EditError("edit.bad_request", field=field)
        out.append(int(v))
    return list(dict.fromkeys(out))


def _opt_int(x, field):
    if x is None:
        return None
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
        raise EditError("edit.bad_request", field=field)
    return int(x)


def _parse_one(body: dict) -> dict:
    if not isinstance(body, dict):
        raise EditError("edit.bad_request", field="request")
    level, action = body.get("level"), body.get("action")
    entry = _entry(level, action)
    targets = _ints(body.get("targets"), "targets", config.EDIT_MAX_TARGETS)
    if not targets:
        raise EditError("edit.no_targets")
    if not entry["multi"] and len(targets) > 1:
        raise EditError("edit.one_target", action=action)
    seen = body.get("seen")
    per: dict = {}
    if isinstance(seen, dict):
        for k, v in seen.items():
            try:
                t = int(k)
            except (TypeError, ValueError):
                raise EditError("edit.bad_request", field="seen") from None
            if t not in targets:
                raise EditError("edit.bad_request", field="seen")
            per[t] = _ints(v, "seen", config.EDIT_MAX_DETS)
        flat = list(dict.fromkeys(d for t in targets for d in per.get(t, [])))
    else:
        flat = _ints(seen, "seen", config.EDIT_MAX_DETS)
    other = body.get("other")
    if other is not None:
        if not isinstance(other, dict):
            raise EditError("edit.bad_request", field="other")
        other = {"identity": _opt_int(other.get("identity"), "other"),
                 "tracklets": _ints(other.get("tracklets"), "other", config.EDIT_MAX_TARGETS) or None,
                 "seen": _ints(other.get("seen"), "other", config.EDIT_MAX_DETS), "new": other.get("new") is True}
    label = body.get("label")
    if label is not None and not isinstance(label, str):
        raise EditError("edit.bad_label")
    if label is not None:
        label = " ".join(label.split())[:LABEL_MAX] or None
    parts, paints = _parse_parts(body)
    rng = body.get("range")
    if rng is not None:  # a range verdict: every detection of a stretch of one tracklet (docs/REDESIGN.md 13)
        if level != "detection" or not isinstance(rng, dict):
            raise EditError("edit.bad_request", field="range")
        rng = {"tracklet": _opt_int(rng.get("tracklet"), "range"), "lo": _opt_int(rng.get("lo"), "range"),
               "hi": _opt_int(rng.get("hi"), "range")}
        if None in rng.values() or rng["lo"] < 0 or rng["hi"] < rng["lo"]:
            raise EditError("edit.bad_request", field="range")
    return {"level": level, "action": action, "entry": entry, "targets": targets, "per": per, "seen": flat,
            "identity": _opt_int(body.get("identity"), "identity"),
            "rest": _ints(body.get("rest"), "rest", config.EDIT_MAX_DETS), "other": other,
            "card": _ints(body.get("card"), "card", config.EDIT_CARD_MAX),
            "left_open": _ints(body.get("left_open"), "left_open", config.EDIT_MAX_TARGETS),
            "at": _ints(body.get("at"), "at", config.EDIT_MAX_DETS), "label": label,
            "at_t": _opt_int(body.get("at_t"), "at_t"), "parts": parts, "paints": paints, "range": rng,
            "fragments": _ints(body.get("fragments"), "fragments", config.EDIT_MAX_TARGETS),
            "looks": _parse_looks(body.get("looks"))}


def _parse_looks(v) -> dict | None:
    if v is None:
        return None
    said = v.get("said") if isinstance(v, dict) else None
    per = isinstance(said, list) and 0 < len(said) < config.LOOKS_MAX_SAID \
        and all(x in ("yes", "no", None) for x in said) and any(x is not None for x in said)
    if not isinstance(v, dict) or not (said in ("yes", "no") or per) or not isinstance(v.get("looks"), list) \
            or not 2 <= len(v["looks"]) <= config.LOOKS_MAX_SAID:
        raise EditError("edit.bad_request", field="looks")
    return {"said": list(said) if per else said, "looks": [_ints(x, "looks", config.EDIT_MAX_DETS) for x in v["looks"]],
            "bounds": _ints(v.get("bounds"), "looks", config.LOOKS_MAX_SAID)}


def looks_answers(lk: dict) -> list:
    """The answer about each change of a ``looks`` request: "yes" / "no" / None (not answered), one per bound."""
    return list(lk["said"]) if isinstance(lk["said"], list) else [lk["said"]] * len(lk["bounds"])


PAINT_KINDS = ("stays", "person", "new", "unknown", "not_object", "mixed", "unusable")


def _parse_parts(body: dict) -> tuple[list, dict]:
    parts, paints = body.get("parts"), body.get("paints")
    if parts is None and paints is None:
        return [], {}
    if not isinstance(parts, list) or not parts or len(parts) > 100 or not isinstance(paints, dict) \
            or len(paints) > 26:
        raise EditError("edit.bad_request", field="parts")
    out_paints = {}
    for k, v in paints.items():
        if not isinstance(k, str) or len(k) > 8 or not isinstance(v, dict) or v.get("kind") not in PAINT_KINDS:
            raise EditError("edit.bad_request", field="paints")
        p = {"kind": v["kind"], "identity": _opt_int(v.get("identity"), "paints"),
             "seen": _ints(v.get("seen"), "paints", config.EDIT_MAX_DETS)}
        if p["kind"] == "person" and (p["identity"] is None or not p["seen"]):
            raise EditError("edit.bad_request", field="paints")
        out_paints[k] = p
    out_parts = []
    for q in parts:
        if not isinstance(q, dict) or q.get("paint") not in out_paints:
            raise EditError("edit.bad_request", field="parts")
        out_parts.append({"paint": q["paint"], "seen": _ints(q.get("seen"), "parts", config.EDIT_MAX_DETS)})
    return out_parts, out_paints


def parse(body) -> tuple[list[dict], dict]:
    """(requests, top-level fields) of a request body."""
    if not isinstance(body, dict):
        raise EditError("edit.bad_request", field="request")
    if "requests" in body:
        items = body["requests"]
        if not isinstance(items, list) or not items or len(items) > MAX_REQUESTS:
            raise EditError("edit.bad_request", field="requests")
        reqs = [_parse_one(r) for r in items]
    else:
        reqs = [_parse_one(body)]
    accept = body.get("accept", False)
    if accept is not True and accept is not False and accept is not None:
        if not isinstance(accept, list) or len(accept) > 500:
            raise EditError("edit.bad_request", field="accept")
        for x in accept:
            if x != "geometry" and (isinstance(x, bool) or not isinstance(x, (int, np.integer))):
                raise EditError("edit.bad_request", field="accept")
        accept = [x if x == "geometry" else int(x) for x in accept]
    prompt = body.get("prompt")
    if prompt is not None and (not isinstance(prompt, str) or len(prompt) > 4000):
        raise EditError("edit.bad_request", field="prompt")
    others = body.get("others")  # what happens to the others (docs/REDESIGN.md 15): {group key: choice}
    if others is not None and (not isinstance(others, dict) or len(others) > config.OTHERS_MAX_GROUPS or any(
            not isinstance(k, str) or len(k) > 40 or v not in OTHERS_CHOICES for k, v in others.items())):
        raise EditError("edit.bad_request", field="others")
    top = {"accept": accept or False, "give_way": _ints(body.get("give_way"), "give_way", 100),
           "cause": _opt_int(body.get("cause"), "cause"), "prompt": prompt,
           "version": _opt_int(body.get("version"), "version"),
           "others": others, "others_exact": bool(body.get("others_exact")) and others is not None,
           # the person's summary images shown next to "Stay" (what a "Stay" said by the person is compared with)
           "others_seen": _ints(body.get("others_seen"), "others_seen", 6),
           # a comparison of two shown things (a same-time prompt's X): neither was shown as "the person", so the
           # larger part keeps the number and name (docs/REDESIGN.md 15.1, decision 4's scope)
           "compare": bool(body.get("compare"))}
    for r in reqs:
        r["prompt"] = prompt  # the rest filter needs what the prompt itself measured (_rest_apart)
        r["compare"] = top["compare"]  # a move's statement side (_person_side)
    return reqs, top


# --------------------------------------------------------------------------- translation (one handler per action)
def _need_seen(r) -> list[int]:
    if not r["seen"]:
        raise EditError("edit.nothing_seen", what="targets")
    if r["per"]:
        missing = [t for t in r["targets"] if not r["per"].get(t)]
        if missing:
            raise EditError("edit.unseen_tracklet", tracklets=missing)
    return r["seen"]


def _side(r) -> dict:
    return {"tracklets": list(r["targets"]), "identity": r["identity"], "seen": _need_seen(r)}


def _rest(r) -> dict:
    return {"tracklets": None, "identity": r["identity"], "seen": list(r["rest"])}


def _other(r, allow_new=False) -> dict:
    o = r["other"]
    if not o or (not o["seen"] and not (allow_new and o["new"])):
        raise EditError("edit.needs_other", action=r["action"])
    return {"tracklets": o["tracklets"], "identity": o["identity"], "seen": list(o["seen"])}


def _seen_by_tracklet(st, r) -> dict:
    """The seen detections per target tracklet: as sent per target, or a flat list partitioned by where each one
    lies now (the State refuses a detection outside the named tracklets)."""
    if r["per"]:
        return {t: list(r["per"][t]) for t in r["targets"]}
    out: dict = defaultdict(list)
    for d in _need_seen(r):
        t = int(st.tracklet_of[d]) if 0 <= d < st.n_det else -1
        out[t if t in r["targets"] else -1].append(d)
    if out.get(-1):
        raise Stale(det=out[-1][0])
    missing = [t for t in r["targets"] if not out.get(t)]
    if missing:
        raise EditError("edit.unseen_tracklet", tracklets=missing)
    return dict(out)


def _verdict(st, r) -> list:
    """A detection verdict on the targets - or, with ``range``, on every detection of a stretch of one tracklet (by its
    positions lo..hi; the targets name its first detection as the page saw it): ONE statement however long."""
    rng = r.get("range")
    if rng:
        t = rng["tracklet"]
        if not st.has_tracklet(t):
            raise Stale(tracklet=t)
        d = st.dets_of(t)
        if rng["hi"] >= len(d) or (r["targets"] and int(d[rng["lo"]]) != r["targets"][0]):
            raise Stale(tracklet=t)
        r["targets"] = [int(x) for x in d[rng["lo"]:rng["hi"] + 1]]
        # the State's range verdict: one statement over the stretch, stored packed; the tracklet is not cut
        return [{"action": "verdict_range", "tracklet": int(t), "first": r["targets"][0], "last": r["targets"][-1],
                 "verdict": r["action"], "seen": [r["targets"][0], r["targets"][-1]]}]
    return [{"action": "verdict", "dets": list(r["targets"]), "verdict": r["action"]}]


def _route(st, r) -> list:
    raise EditError("edit.use_tracklet_tool", det=r["targets"][0])


def _person_side(st, r) -> dict:
    """The person a MOVE (Not this person, Belongs to) says the targets are not: side ``b`` and ``person_seen`` of its
    not_belong. The statement is about the person AS SHOWN WITH THE CHOICE: their card images (``card``: the edit bar
    shows them in the pending edit, at most EDIT_CARD_MAX, never an image of a target) - exactly as a split's staying
    part is "this person as shown" (owner, 2026-12-03). The rest of the person on the screen (``rest``) is never a side:
    it stood for the person as it was, mistakes included (felix 12-22, 2026-12-07: a tracklet of the moved body shown
    inside the person became "a person said these two are different", the opposite of what was meant, and then kept
    it in the person as an earlier answer). It says only where the person is (``person_seen``: the partition's side
    that stays, scaffold links dropped after the settle; State._do_member). A COMPARISON (``compare``: a same-time
    prompt's X) states about the two shown bodies, so its ``rest`` image is side b, as before."""
    if r["identity"] is None:
        raise EditError("edit.needs_identity")
    if r.get("compare"):
        if not r["rest"]:
            raise EditError("edit.nothing_left", identity=r["identity"])
        return {"b": _rest(r)}
    with st.lock:
        mine = {int(st.tracklet_of[d]) for d in _need_seen(r) if 0 <= d < st.n_det} | set(r["targets"])
        card = [d for d in r["card"] if 0 <= d < st.n_det and int(st.tracklet_of[d]) not in mine]
    if not card and not r["rest"]:
        raise EditError("edit.nothing_left", identity=r["identity"])
    out = {"b": {"tracklets": None, "identity": r["identity"], "seen": card}}
    if r["rest"]:
        out["person_seen"] = list(r["rest"])
    return out


def _not_this(st, r) -> list:
    return [{"action": "not_belong", "a": _side(r), **_person_side(st, r)}]


def _belongs(st, r) -> list:
    o = r["other"]
    if not o:
        raise EditError("edit.needs_other", action=r["action"])
    acts = []
    leave = r["identity"] is not None and bool(r["rest"])
    if o["new"]:
        if leave:
            acts.append({"action": "not_belong", "a": _side(r), **_person_side(st, r)})
        if len(r["targets"]) > 1:  # the targets are one object together
            by = _seen_by_tracklet(st, r)
            first, others = r["targets"][0], r["targets"][1:]
            acts.append({"action": "belong", "a": {"tracklets": [first], "identity": None, "seen": by[first]},
                         "b": {"tracklets": others, "identity": None,
                               "seen": [d for t in others for d in by[t]]}})
        if not acts:
            raise EditError("edit.nothing_to_do")
        return acts
    side_b = _other(r)
    if o["identity"] is None and not o["tracklets"]:
        raise EditError("edit.needs_other", action=r["action"])
    if r["identity"] is not None and o["identity"] == r["identity"]:
        raise EditError("edit.same_person", identity=r["identity"])
    if leave:
        acts.append({"action": "not_belong", "a": _side(r), **_person_side(st, r)})
    acts.append({"action": "belong", "a": _side(r), "b": side_b})
    return acts


def _rest_apart(st, r, target_seen, rest) -> list:
    """docs/REDESIGN.md 14 (R4): "rest" images (the page's sample standing for the rest of the person) never make a
    human link across a measured conflict. Returns the rest images to keep; those of rest tracklets measured apart from
    a target tracklet (a same-time conflict pair: one camera shows both at the same instants) are left out and counted
    on the request (``rest_apart``: images, ``rest_apart_tracklets``), and the page is told (``edit.note.rest_apart``).
    The pair a same-time purity prompt asks about is not a sample: its "rest" image is the measured other tracklet
    itself, shown on purpose - a belong across it is the person's own judgement and meets the geometry accept (R4)."""
    g = st.derived.peek("geometry")
    if g is None or not rest:
        return list(rest)
    from . import sametime
    with st.lock:
        tl = st.tracklet_of
        targets = {int(tl[d]) for d in target_seen if 0 <= d < st.n_det} - {-1}
        rest_tl = {int(tl[d]) for d in rest if 0 <= d < st.n_det} - {-1} - targets
        asked = set()
        prompt = r.get("prompt") or ""
        if prompt.startswith("purity:") and ";" in prompt:
            try:
                asked = {int(tl[int(x)]) for x in prompt.partition(":")[2].split(";")}
            except (ValueError, IndexError):
                asked = set()
        pairs = sametime.pairs_among(st, g, sorted(targets | rest_tl), across=targets) if targets and rest_tl else []
        apart = {t for p in pairs for t in p["tracklets"] if t in rest_tl} - asked
        keep = [d for d in rest if not (0 <= d < st.n_det and int(tl[d]) in apart)]
    r["rest_apart"] = r.get("rest_apart", 0) + (len(rest) - len(keep))
    r["rest_apart_tracklets"] = sorted(set(r.get("rest_apart_tracklets") or []) | apart)
    return keep


def _all_this(st, r) -> list:
    """"They are all <name>" (a purity hint, docs/REDESIGN.md 13): the tracklets ARE the person they are in - one
    membership statement between them and the rest of the person (seen: what was on the screen of each side).
    ``left_open``: the suspects the person left unselected (owner, 2026-11-30: the answer covers ONLY the selected
    ones; the others stay open). They are on neither side: an image of one sent as "rest" is not what the person
    vouched for as the rest of the person, so it is left out of side b (b names exactly the tracklets holding the
    remaining rest images - a side never names a tracklet it saw nothing of), and a target that is also left open is
    a contradiction (``edit.bad_request``)."""
    if r["identity"] is None:
        raise EditError("edit.needs_identity")
    open_ = set(r.get("left_open") or [])
    if open_ & set(r["targets"]):
        raise EditError("edit.bad_request", field="left_open")
    if open_:
        with st.lock:
            r["rest"] = [d for d in r["rest"] if not (0 <= d < st.n_det and int(st.tracklet_of[d]) in open_)]
    if not r["rest"]:
        raise EditError("edit.nothing_left", identity=r["identity"])
    r["rest"] = _rest_apart(st, r, _need_seen(r), r["rest"])
    if not r["rest"]:  # every rest image is measured apart from the targets: nothing is linked, and it says so
        raise EditError("edit.rest_all_apart", identity=r["identity"], count=r["rest_apart"],
                        tracklets=len(r["rest_apart_tracklets"]))
    return [{"action": "belong", "a": _side(r), "b": _rest(r)}]


def _not_person(st, r) -> list:
    return [{"action": "tracklet_not_object", "tracklets": list(r["targets"]), "seen": _need_seen(r)}]


def _split(st, r) -> list:
    if not r["at"] and not r["parts"]:
        raise EditError("edit.needs_at")
    t = r["targets"][0]
    if r["parts"]:
        return _split_painted(st, r)
    return [{"action": "cut", "tracklet": t, "at": list(r["at"]), "seen": list(r["seen"] or r["at"])}]


def _side_seen(identity, seen, tracklets=None) -> dict:
    return {"tracklets": tracklets, "identity": identity, "seen": list(dict.fromkeys(int(d) for d in seen))}


def _split_painted(st, r) -> list:
    """A split whose parts the person painted (see the module docstring), as one list of State actions."""
    from .looks import split_parts
    t = r["targets"][0]
    if not st.has_tracklet(t):
        raise Stale(tracklet=t)
    parts = split_parts(st, t, r["at"])
    if len(parts) != len(r["parts"]):
        raise EditError("edit.bad_request", field="parts")
    for p, q in zip(parts, r["parts"]):
        if not q["seen"] or not set(q["seen"]) <= set(p["dets"].tolist()):
            raise EditError("edit.bad_request", field="parts")
    merged: list[dict] = []  # adjacent parts with the same paint are one part: no cut between them
    for p, q in zip(parts, r["parts"]):
        if merged and merged[-1]["paint"] == q["paint"]:
            merged[-1]["seen"] += q["seen"]
            merged[-1]["dets"].append(p["dets"])
        else:
            merged.append({"paint": q["paint"], "seen": list(q["seen"]), "dets": [p["dets"]], "first": p["first"],
                           "k": len(merged)})
    for m in merged:
        m["dets"] = np.concatenate(m["dets"])
    paints = r["paints"]
    me = r["identity"] if r["identity"] is not None else st.identity_of(t)
    kind = lambda m: paints[m["paint"]]["kind"]  # noqa: E731
    acts = []
    points = [m["first"] for m in merged[1:]]
    if points:
        seen = list(dict.fromkeys(list(r["seen"]) + [d for m in merged for d in m["seen"]] + points))
        acts.append({"action": "cut", "tracklet": t, "at": points, "seen": seen})
    elif kind(merged[0]) == "stays":  # the whole tracklet is this person: one person all the way
        return [{"action": "one_object", "tracklet": t,
                 "seen": list(dict.fromkeys(list(r["seen"]) + merged[0]["seen"]))}]
    by_paint: dict = defaultdict(list)
    for m in merged:
        by_paint[m["paint"]].append(m)
    for label, ms in by_paint.items():
        if paints[label]["kind"] in ("not_object", "mixed", "unusable"):
            acts.append({"action": "verdict", "dets": [int(x) for m in ms for x in m["dets"]],
                         "verdict": paints[label]["kind"]})
    stays = [m for m in merged if kind(m) == "stays"]
    stays_seen = [d for m in stays for d in m["seen"]]
    # A split states things about THIS tracklet only (owner, 2026-12-03): the cut, who each of its parts is, and the
    # person a part goes to as shown. The rest of the person on the screen (`rest`) is never a side of a statement: it
    # stood for the person as it was, mistakes included, and a later fix of the person then met the split as an
    # earlier answer. It only says where the person is, so the partition knows which side stays (`person_seen`)
    rest = list(r["rest"])
    if me is None and any(kind(m) in ("stays", "person", "new", "unknown") for m in merged):
        raise EditError("edit.needs_identity")
    # the stays parts are this person AS SHOWN with the label (their card images: paints[stays].seen, never an image of
    # this tracklet), as a part going to another person is that person as shown; without images, they are one object
    # and keep the person by the partition only
    shown_me = []
    for label in {m["paint"] for m in stays}:
        shown_me += [int(d) for d in paints[label].get("seen") or ()]
    with st.lock:
        own = set(int(x) for m in merged for x in m["dets"])
        shown_me = [d for d in dict.fromkeys(shown_me) if 0 <= d < st.n_det and d not in own]
    if stays and shown_me:
        acts.append({"action": "belong", "a": _side_seen(me, stays_seen), "b": _side_seen(me, shown_me)})
    elif len(stays) >= 2:
        acts.append({"action": "belong", "a": _side_seen(me, stays[0]["seen"]),
                     "b": _side_seen(me, [d for m in stays[1:] for d in m["seen"]])})
    leaving = []
    for label, ms in by_paint.items():
        p = paints[label]
        if p["kind"] not in ("person", "new", "unknown"):
            continue
        seen = [d for m in ms for d in m["seen"]]
        if len(ms) >= 2:
            acts.append({"action": "belong", "a": _side_seen(me, ms[0]["seen"]),
                         "b": _side_seen(me, [d for m in ms[1:] for d in m["seen"]])})
        if stays_seen or rest:  # not the parts of this tracklet that stay; leaving where the person is
            act = {"action": "not_belong", "a": _side_seen(me, seen), "b": _side_seen(me, stays_seen)}
            if rest:
                act["person_seen"] = rest
            acts.append(act)
        if p["kind"] == "person":
            if p["identity"] == me:
                raise EditError("edit.same_person", identity=me)
            acts.append({"action": "belong", "a": _side_seen(me, seen), "b": _side_seen(p["identity"], p["seen"])})
        else:
            leaving.append(ms)
    for i in range(len(leaving)):  # two labels the person told apart are two objects (adjacent ones are cut apart)
        for j in range(i + 1, len(leaving)):
            if all(abs(a["k"] - b["k"]) > 1 for a in leaving[i] for b in leaving[j]):
                acts.append({"action": "not_belong", "a": _side_seen(me, [d for m in leaving[i] for d in m["seen"]]),
                             "b": _side_seen(me, [d for m in leaving[j] for d in m["seen"]])})
    if not acts:
        raise EditError("edit.nothing_to_do")
    return _then_moves(acts)


def _then_moves(acts) -> list:
    """A cut followed in the same answer by a not_belong (a part leaves): the not_belong separates the parts with its
    one partition (docs/REDESIGN.md 15), so the cut does not settle its own `different` first."""
    if not any(a["action"] == "not_belong" for a in acts):
        return acts
    # the cuts, then the moves (their partition meets the cut's own `different`), then the rest of the answer (who the
    # staying parts are, verdicts, the destination): none of those may separate the parts by a cut of its own first
    cuts = [dict(a, then_moves=True) for a in acts if a["action"] == "cut"]
    moves = [a for a in acts if a["action"] == "not_belong"]
    return cuts + moves + [a for a in acts if a["action"] not in ("cut", "not_belong")]


def _split_track(st, r) -> list:
    """A track cut at one instant in every camera at once; what comes after is someone else (one object)."""
    from .looks import track_cuts
    if r["at_t"] is None:
        raise EditError("edit.needs_at")
    me = r["identity"]
    if me is None:
        raise EditError("edit.needs_identity")
    by = _seen_by_tracklet(st, r)
    at_t = int(r["at_t"])
    cuts = track_cuts(st, r["targets"], at_t)
    if r["at"] and set(r["at"]) != set(cuts.values()):
        raise Stale(det=r["at"][0])
    tt = st.det["t"]
    acts, pieces, early_pieces = [], [], []
    for t in r["targets"]:
        seen_t = list(by.get(t) or [])
        if t in cuts:
            a = cuts[t]
            acts.append({"action": "cut", "tracklet": t, "at": [a], "seen": list(dict.fromkeys(seen_t + [a]))})
            pieces.append(list(dict.fromkeys([a] + [x for x in seen_t if tt[x] >= tt[a]])))
            early = [x for x in seen_t if tt[x] < tt[a]]
            if early:
                early_pieces.append(early)
        elif st.tracklet_summary(t)["t0"] >= at_t:
            pieces.append(seen_t)
        else:
            early_pieces.append(seen_t)
    later = [d for p in pieces for d in p]
    if not later or not early_pieces:
        raise EditError("edit.split_track_sides")
    # the track before the instant is one object, and so is the track after it (what the person saw on each side)
    for side in (pieces, early_pieces):
        if len(side) >= 2:
            acts.append({"action": "belong", "a": _side_seen(me, side[0]),
                         "b": _side_seen(me, [d for p in side[1:] for d in p])})
    # statements about the track only; the rest of the person on the screen says where the person is (_split_painted)
    early_all = list(dict.fromkeys(d for p in early_pieces for d in p))
    act = {"action": "not_belong", "a": _side_seen(me, later), "b": _side_seen(me, early_all)}
    if r["rest"]:
        act["person_seen"] = list(r["rest"])
    acts.append(act)
    o = r["other"]
    if o and not o["new"]:
        if o["identity"] is None or not o["seen"]:
            raise EditError("edit.needs_other", action=r["action"])
        if o["identity"] == me:
            raise EditError("edit.same_person", identity=me)
        acts.append({"action": "belong", "a": _side_seen(me, later),
                     "b": {"tracklets": o["tracklets"], "identity": o["identity"], "seen": list(o["seen"])}})
    return _then_moves(acts)


def _one_person(st, r) -> list:
    by = _seen_by_tracklet(st, r)
    return [{"action": "one_object", "tracklet": t, "seen": by[t]} for t in r["targets"]]


def _identity_side(r) -> dict:
    return {"tracklets": None, "identity": r["targets"][0], "seen": _need_seen(r)}


def _same_as(st, r) -> list:
    b = _other(r)
    if r["other"]["identity"] is None:
        raise EditError("edit.needs_other", action=r["action"])
    if r["other"]["identity"] == r["targets"][0]:
        raise EditError("edit.same_person", identity=r["targets"][0])
    return [{"action": "belong", "a": _identity_side(r), "b": b}]


def _apart(st, r) -> list:
    b = _other(r)
    if r["other"]["identity"] is None:
        raise EditError("edit.needs_other", action=r["action"])
    if r["other"]["identity"] == r["targets"][0]:
        raise EditError("edit.same_person", identity=r["targets"][0])
    return [{"action": "not_belong", "a": _identity_side(r), "b": b}]


def _rename(st, r) -> list:
    return [{"action": "rename", "identity": r["targets"][0], "label": r["label"]}]


def _unsure(st, r) -> list:
    return []


def _lookalikes(st, r) -> list:
    """The Person page's "Add look-alike pieces" (de2.lookalikes): the fragments the page showed that still look like
    the person (each fragment's link computed now); none left -> stale."""
    from . import lookalikes
    if not r["fragments"]:
        raise EditError("edit.needs_fragments")
    links = lookalikes.edges(st, r["targets"][0], r["fragments"])
    if not links:
        raise Stale(identity=r["targets"][0])
    return [{"action": "lookalikes", "identity": r["targets"][0], "edges": links}]


def _looks(st, r) -> list:
    """"Did <name> change clothes?" (questions kind ``looks``): the looks the prompt showed, each with the images of it
    that were on the screen, and the answer about each change between two of them (``said``: "yes" / "no" for all, or
    one per change: "yes", "no" or None, not answered - one change may be new clothes and another the same clothes in
    other light). The changes answered yes: one membership statement holding the looks they separate together (side a
    the later looks' images, side b the first look's: a later regroup never cuts a person a person vouched for between
    them) and one answer about them, the looks on either side of a change not answered yes taken as one; each change
    answered no: an answer about it and its two looks (the machine makes no change within LOOKS_SAID_TOL of it). A
    look that is someone else is not this answer: the prompt opens "Not this person" on that look's tracklets."""
    lk = r["looks"]
    if lk is None:
        raise EditError("edit.needs_looks")
    looks, bounds = lk["looks"], lk["bounds"]
    if any(not x for x in looks) or len(bounds) != len(looks) - 1 or len(looks_answers(lk)) != len(bounds):
        raise EditError("edit.bad_request", field="looks")
    said = looks_answers(lk)
    identity = r["targets"][0]
    out = []
    groups, yes = [list(looks[0])], []
    for j, a in enumerate(said):
        if a == "yes":
            groups.append(list(looks[j + 1]))
            yes.append(bounds[j])
        else:
            groups[-1] += looks[j + 1]
    if yes:
        out.append({"action": "belong", "a": _side_seen(identity, [d for x in groups[1:] for d in x]),
                    "b": _side_seen(identity, groups[0])})
        out.append({"action": "looks", "identity": identity, "said": "yes", "looks": groups, "bounds": yes})
    for j, a in enumerate(said):
        if a == "no":
            out.append({"action": "looks", "identity": identity, "said": "no", "looks": [looks[j], looks[j + 1]],
                        "bounds": [bounds[j]]})
    return out


HANDLERS = {**{("detection", v): _verdict for v in VERDICT_ACTIONS},
            ("detection", "someone_else"): _route,
            ("tracklet", "not_this"): _not_this, ("tracklet", "belongs"): _belongs,
            ("tracklet", "not_person"): _not_person, ("tracklet", "split"): _split,
            ("tracklet", "split_track"): _split_track,
            ("tracklet", "one_person"): _one_person, ("tracklet", "not_sure"): _unsure,
            ("tracklet", "all_this"): _all_this,
            ("identity", "same_as"): _same_as, ("identity", "apart"): _apart, ("identity", "rename"): _rename,
            ("identity", "not_sure"): _unsure, ("identity", "lookalikes"): _lookalikes, ("identity", "looks"): _looks}


_VERDICT_ACTIONS = ("verdict", "verdict_range", "tracklet_not_object")


def translate(st: State, reqs: list[dict]) -> tuple[list[dict], list[dict]]:
    """(State edit actions of all the requests in order, the not-sure requests)."""
    first, acts, unsure = [], [], []
    for r in reqs:
        out = HANDLERS[(r["level"], r["action"])](st, r)
        if r["entry"]["records"] == "asked":
            unsure.append(r)
        # One answer is true all at once. What it flags out (a request that is only verdicts) is out BEFORE its
        # joins and moves are weighed: they meet the earlier answers as those speak with the images flagged
        # (State._voice), whatever order the page listed the requests in
        (first if out and all(a["action"] in _VERDICT_ACTIONS for a in out) else acts).extend(out)
    return first + acts, unsure


# --------------------------------------------------------------------------- small reads
def _version(st) -> int:
    with st.lock:
        return st.version()


def dets_info(st, dets) -> list[dict]:
    """[{det, camera, t}] of detection ids (what a page needs to show and caption an image): the images of links,
    checks, statements and samples reach a page through here. One that is marked outside the valid area
    (``state.HIDDEN``) is left out, whatever named it (a machine link's end, a check's example)."""
    from .state import HIDDEN
    out = []
    cam, t, flags = st.det["cam"], st.det["t"], st.flags
    for d in dets:
        d = int(d)
        if 0 <= d < st.n_det and not flags[d] & HIDDEN:
            out.append({"det": d, "camera": st.cameras[int(cam[d])], "t": int(t[d])})
    return out


def _samples(st, tracklet: int, n: int) -> list[int]:
    """n usable detections (no flag that puts it outside identities) of a tracklet, evenly over its time."""
    d = np.asarray(st.dets_of(int(tracklet)), np.int64)
    if not len(d) or n <= 0:
        return []
    ok = d[(st.flags[d] & OUT) == 0]
    pool = ok if len(ok) else d
    idx = np.unique(np.linspace(0, len(pool) - 1, min(n, len(pool))).round().astype(int))
    return [int(pool[i]) for i in idx]


def _tracklet_brief(st, t: int, thumbs: int) -> dict:
    s = st.tracklet_summary(int(t))
    return {"id": int(t), "camera": s["camera"], "t0": s["t0"], "t1": s["t1"], "n": s["n"],
            "thumbs": _samples(st, t, thumbs)}


def _person_brief(st, identity) -> dict | None:
    if identity is None:
        return None
    try:
        r = st.identity_summary(int(identity))
    except KeyError:
        return None
    from .questions import _spread
    dets = np.concatenate([np.asarray(st.dets_of(t), np.int64) for t in st.tracklets_of(r["id"])] or
                          [np.zeros(0, np.int64)])
    return {"identity": r["id"], "label": r["label"], "thumbs": _spread(st, dets, config.EDIT_GROUP_THUMBS)}


def seen_of(row: dict) -> list[int]:
    """The detections a human statement saw (old statements: the detections it named)."""
    p = row.get("payload") or {}
    kind = row["kind"]
    out: list = []
    if kind == "member" or (kind in ("same", "different") and not p.get("rule")):
        for k in ("a", "b"):
            v = p.get(k)
            out += list(v.get("seen") or []) if isinstance(v, dict) else list(v or [])
    elif kind == "verdict":
        out = list(p.get("seen") or p.get("dets") or [])
    elif kind == "one_object":
        out = list(p.get("seen") or [])
    elif kind == "tracklet_cut":
        out = list(p.get("seen") or []) + list(p.get("at") or [])
    elif kind == "label":
        out = [p["anchor"]] if p.get("anchor") is not None else []
    elif kind == "cut":
        out = [p["at"]] if p.get("at") is not None else []
    elif kind == "reject":
        out = list(p.get("dets") or [])
    elif kind == "looks":
        out = list(p.get("seen") or [])
    return [int(d) for d in dict.fromkeys(out)]


def describe_statement(row: dict) -> dict:
    """What a human statement said, in words: {code, values} (i18n)."""
    p = row.get("payload") or {}
    kind = row["kind"]
    if kind == "member":
        sides = [p.get("a") or {}, p.get("b") or {}]
        values = {"count": len(sides[0].get("tracklets") or []), "other": len(sides[1].get("tracklets") or []),
                  "identity": sides[0].get("identity"), "target": sides[1].get("identity")}
        return {"code": "edit.said.belong" if p.get("relation") == "same" else "edit.said.not_belong",
                "values": {k: v for k, v in values.items() if v is not None}}
    if kind in ("same", "different"):
        return {"code": "edit.said.belong" if kind == "same" else "edit.said.not_belong", "values": {}}
    if kind == "verdict":
        if p.get("tracklets"):
            return {"code": "edit.said.not_person", "values": {"count": len(p["tracklets"])}}
        v = p.get("verdict") if p.get("verdict") in VERDICTS else "other"
        n = (p.get("range") or {}).get("n") if p.get("range") else len(p.get("dets") or [])
        return {"code": f"edit.said.verdict.{v}", "values": {"count": int(n or 0)}}
    if kind == "reject":
        v = p.get("reason") if p.get("reason") in VERDICTS else "other"
        return {"code": f"edit.said.verdict.{v}", "values": {"count": len(p.get("dets") or [])}}
    if kind == "one_object":
        return {"code": "edit.said.one_object", "values": {}}
    if kind in ("tracklet_cut", "cut"):
        return {"code": "edit.said.cut", "values": {"count": len(p.get("at") or []) if kind == "tracklet_cut" else 1}}
    if kind == "label":
        return {"code": "edit.said.rename", "values": {"label": p.get("label") or ""}}
    if kind == "undo":
        return {"code": "edit.said.undo", "values": {"target": p.get("target")}}
    if kind == "lookalikes":
        return {"code": "edit.said.lookalikes", "values": {"count": len(p.get("edges") or [])}}
    if kind == "looks":
        return {"code": f"edit.said.looks_{'yes' if p.get('said') == 'yes' else 'no'}",
                "values": {"count": len(p.get("looks") or [])}}
    if kind == "unlink" and isinstance((p.get("context") or {}).get("same_time"), dict):  # the same-time rule (14)
        m = p["context"]["same_time"].get("measurement") or {}
        return {"code": "edit.said.same_time", "values": {"count": len(p.get("edges") or []),
                                                           "camera": m.get("camera") or "", "time": clock(m.get("t"))}}
    return {"code": "edit.said.other", "values": {}}


def _row(st, evidence_id) -> dict | None:
    return st.evidence(int(evidence_id)) if evidence_id is not None else None


def _statement_item(st, row: dict, user: str, shown: int = config.EDIT_SEEN_SHOWN) -> dict:
    return {"evidence": row["id"], "answer": row.get("answer"), "kind": row["kind"], "author": row["author"],
            "ts": row["ts"], "status": row["status"], "imported": row["source"] == "import:human",
            "mine": row["author"] == user, "said": describe_statement(row),
            "seen": dets_info(st, seen_of(row)[:shown])}


# --------------------------------------------------------------------------- presenting a plan
def _sentence(st, reqs, plan, done: bool, moved: dict | None = None) -> tuple[dict, list]:
    """The plain sentence of the effect (future in a preview, past after a commit) and one per request. A request that
    moves tracklets counts THEIR detections (``moved``: request index -> detections); what fell off with them is said
    apart (``falloff``)."""
    eff = (plan or {}).get("effect") or {}
    dets = int(eff.get("dets") or 0)
    stem = "edit.result." if done else "edit.effect."
    parts = []
    for k, r in enumerate(reqs):
        a, n = r["action"], len(r["targets"])
        v: dict = {"count": n, "dets": (moved or {}).get(k, dets)}
        if r["level"] == "detection":
            code, v = f"{stem}verdict.{a}", {"count": n}
        elif a == "not_this":
            code, v = f"{stem}not_this", {**v, "identity": r["identity"]}
        elif a == "belongs":
            new = bool(r["other"] and r["other"]["new"])
            if new:
                code = f"{stem}belongs_new"
            else:
                code = f"{stem}belongs" if r["identity"] is not None else f"{stem}joins"
                v = {**v, "identity": r["identity"], "target": r["other"]["identity"]}
        elif a == "not_person":
            code = f"{stem}not_person"
        elif a == "all_this":  # only some of the suspects: says how many stay open
            left = len(r.get("left_open") or [])
            code, v = ((f"{stem}all_this_some", {"count": n, "open": left, "identity": r["identity"]}) if left
                       else (f"{stem}all_this", {"count": n, "identity": r["identity"]}))
        elif a == "split" and r["parts"]:
            code, v = f"{stem}split_painted", {"parts": len(r["parts"]), "dets": dets}
        elif a == "split":
            code, v = f"{stem}split", {"count": len(r["at"]), "parts": len(r["at"]) + 1, "dets": dets}
        elif a == "split_track":
            code, v = f"{stem}split_track", {"identity": r["identity"], "t": r["at_t"], "dets": dets}
            if r["other"] and not r["other"]["new"] and r["other"]["identity"] is not None:
                code, v = f"{stem}split_track_to", {**v, "target": r["other"]["identity"]}
        elif a == "one_person":
            code = f"{stem}one_person"
        elif a in ("same_as", "apart"):
            code = f"{stem}{a}"
            v = {"identity": r["targets"][0], "target": (r["other"] or {}).get("identity"), "dets": dets}
        elif a == "lookalikes":
            code = f"{stem}lookalikes"
            v = {"identity": r["targets"][0], "count": len(r["fragments"]), "dets": dets}
        elif a == "looks":
            said = looks_answers(r["looks"])
            ny, nn = said.count("yes"), said.count("no")
            if ny and nn:
                code, v = f"{stem}looks_mixed", {"identity": r["targets"][0], "count": ny, "same": nn}
            else:
                code = f"{stem}looks_{'yes' if ny else 'no'}"
                v = {"identity": r["targets"][0], "count": (ny + 1) if ny else len(r["looks"]["looks"])}
        elif a == "rename":
            code = f"{stem}rename" if r["label"] else f"{stem}unname"
            v = {"identity": r["targets"][0], "label": r["label"]}
        else:
            code, v = f"{stem}not_sure", {}
        parts.append({"code": code, "values": {k: x for k, x in v.items() if x is not None}})
    said = [p for p in parts if not p["code"].endswith("not_sure")]  # a "not sure" has its own note: not a change
    if len(said) <= 1:
        return (said or parts)[0], parts
    return {"code": f"{stem}many" if dets else f"{stem}many_said", "values": {"count": len(said), "dets": dets}}, parts


def _edge_time(st, edge_id) -> int | None:
    e = st.edge(edge_id)
    return None if e is None else int(st.det["t"][e["a"]])


def _machine(st, plan, admin) -> dict:
    m = (plan or {}).get("machine") or {"cut": [], "reactivated": []}
    cut, back = m.get("cut") or [], m.get("reactivated") or []
    times = sorted({t for t in (_edge_time(st, e["id"]) for e in cut) if t is not None and t >= 0})
    out = {"cut": len(cut), "reactivated": len(back),
           "sentence": {"code": "edit.machine.cut", "values": {"count": len(cut), "times": times[:4]}}
           if cut else None}
    if back:
        out["back_sentence"] = {"code": "edit.machine.back", "values": {"count": len(back)}}
    if admin:
        out["details"] = m
    return out


def _chain_tracklet(st, t, node: dict | None = None) -> dict:
    """A chain's tracklet for the page. `node` is how the State saw it INSIDE the answer (State._chain_node): a preview
    is rolled back before this runs, so a part the answer itself cuts off no longer exists here and a tracklet the
    answer shortens is back to its old extent - read now, such a node came back blank (no image, camera or time) and
    the link to it was drawn to nothing."""
    if node is not None:
        out = {"tracklet": int(t), "camera": node["camera"], "t0": node["t0"], "t1": node["t1"], "n": node.get("n"),
               "dets": dets_info(st, node["dets"]), "cut_from": node.get("cut_from")}
    else:
        try:
            s = st.tracklet_summary(int(t))
        except KeyError:
            return {"tracklet": int(t), "camera": None, "t0": None, "t1": None, "n": 0, "dets": [], "cut_from": None,
                    "strip": None}
        out = {"tracklet": int(t), "camera": s["camera"], "t0": s["t0"], "t1": s["t1"], "n": s["n"],
               "dets": dets_info(st, _samples(st, t, config.EDIT_CHAIN_DETS)), "cut_from": None}
    # the tracklet that holds this one's detections NOW (a part the answer cuts off: its parent), for "Show this
    # tracklet" (GET edit/strip reads tracklets as they are); ``part``: the node is only a part of it
    now = out["cut_from"] if out["cut_from"] is not None else out["tracklet"]
    try:
        s = st.tracklet_summary(int(now))
        # ``identity``: the person whose page holds it ("Split this tracklet": opened there, in a new window)
        out["strip"] = {"tracklet": int(now), "camera": s["camera"], "t0": s["t0"], "t1": s["t1"], "n": s["n"],
                        "identity": None if s["identity"] is None else int(s["identity"]),
                        "part": (s["t0"], s["t1"]) != (out["t0"], out["t1"])}
    except KeyError:
        out["strip"] = None
    return out


def _rule(source) -> str:
    """'machine:geometry' -> 'geometry' (the rule's name as the summary shows it)."""
    return str(source or "").split(":", 1)[-1]


# --------------------------------------------------------------------------- the chain's evidence, per link
# A link of a chain is judged by what it was based on (docs/REDESIGN.md 12.2, the chain view). Every link carries a
# ``basis``: ``available`` with what can be shown, else ``reason`` (an i18n key) saying in words why nothing can.
# * a person's statement: who, when, where it was given (``origin``: compare / purity / change / person prompt, a split,
#   the tracklet tool, an imported answer), and the detections that person SAW per side (``sides``; each detection with
#   ``here`` = it lies in one of the two tracklets the link joins, those first); seen detections that can no longer be
#   shown are counted per cause (``missing``: gone / retired / replaced since the statement);
# * the edit's own link: what is on the person's screen now (the request's seen detections);
# * a machine link: the rule, its strength in words, the rule's anchor pair (two cameras
#   at one instant for the rules that measure at the same instants, last seen / first seen for the rules that join
#   (the chain carries no score, not even for an admin)
#   across time) and the grouping's measurements behind it where the grouping kept them (``grouping/links.json``: the
#   links that merged in the first grouping), else ``measured: null`` with ``not_kept``; the same for every other
#   machine link between the same two tracklets (``also``).
_ORIGINS = ("compare", "purity", "change", "person")
_MEASURED = {"autofit": ("common", "seconds"), "geometry": ("n2", "n"), "colocated": ("median_m", "instants"),
             "handoff": ("distance_m", "gap_s"), "attach": ("n_match", "n_compared"),
             "continuation": ("distance_m", "gap_s", "how")}
_measures_cache: dict = {}


def _rule_measures(st) -> dict:
    """{(rule, a, b): measures} of the links the first grouping committed (grouping/links.json), read once per file
    version. Empty when the workspace was not grouped natively (an imported one)."""
    from pathlib import Path
    path = Path(st.ws.root) / "grouping" / "links.json"
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        return {}
    key = str(path)
    got = _measures_cache.get(key)
    if got and got[0] == stamp:
        return got[1]
    import json
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rows = []
    table = {(str(r.get("rule")), int(r["a"]), int(r["b"])): r.get("measures") or {} for r in rows
             if isinstance(r, dict) and "a" in r and "b" in r}
    _measures_cache[key] = (stamp, table)
    return table


def _strength(score) -> str:
    s = float(score or 0.0)
    return "strong" if s >= config.EDIT_CHAIN_STRONG else "fair" if s >= config.EDIT_CHAIN_FAIR else "weak"


def _in_node(st, d: int, node: dict) -> bool:
    """Does detection d lie in this chain tracklet as it is INSIDE the answer (a part the answer cuts off holds the
    detections of its parent within its own time)?"""
    tl = int(st.tracklet_of[d])
    if tl not in (node["tracklet"], node.get("cut_from")):
        return False
    t = int(st.det["t"][d])
    if t < 0 or node.get("t0") is None:
        return tl == node["tracklet"]
    return int(node["t0"]) <= t <= int(node["t1"])


def _shown_dets(st, dets, ends, after=None, only_ends=False) -> tuple[list, dict]:
    """The detections of a side that can still be shown (those in the link's two tracklets first, at most
    EDIT_CHAIN_SEEN), and the count of those that cannot, per cause (`after`: the statement's id, for 'replaced').
    only_ends: ONLY those in the link's two tracklets as they are now; the others ('elsewhere': in another tracklet
    of that side, or split off since) are not part of the link and are only counted (owner, 2026-12-03)."""
    from .state import RETIRED
    missing = {"gone": 0, "retired": 0, "replaced": 0}
    replaced = st.replaced_since(after) if after is not None else np.zeros(0, np.int64)
    ok = []
    for d in dict.fromkeys(int(x) for x in dets):
        if not 0 <= d < st.n_det:
            missing["gone"] += 1
        elif st.flags[d] & RETIRED:
            missing["retired"] += 1
        elif len(replaced) and d in replaced:
            missing["replaced"] += 1
        else:
            ok.append(d)
    here = [d for d in ok if any(_in_node(st, d, n) for n in ends)]
    rest = [d for d in ok if d not in set(here)]
    if only_ends and rest:
        missing["elsewhere"] = len(rest)
        rest = []
    shown = (here + rest)[:config.EDIT_CHAIN_SEEN]
    info = dets_info(st, shown)
    hs = set(here)
    for x in info:
        x["here"] = x["det"] in hs
    return info, {k: v for k, v in missing.items() if v}


def _origin(row: dict, kinds_in_answer: set) -> str:
    """Where a person's statement was given, in words the page knows."""
    if row.get("source") == "import:human":
        return "import"
    ctx_ = (row.get("payload") or {}).get("context") or {}
    prompt = str(ctx_.get("prompt") or "")
    kind = prompt.partition(":")[0]
    if kind in _ORIGINS:
        return kind
    if "tracklet_cut" in kinds_in_answer:
        return "split"
    return "tool"


def _human_basis(st, evidence_id: int, ends: list) -> dict:
    row = st.evidence(int(evidence_id))
    if row is None:
        return {"kind": "statement", "available": False, "reason": "tools.chain.no_statement"}
    p = row.get("payload") or {}
    kinds = set()
    if row.get("answer") is not None:
        with st.lock:
            kinds = {r[0] for r in st._conn.execute("SELECT kind FROM evidence WHERE answer=?", (row["answer"],))}
    sides, missing, elsewhere = [], {}, 0
    raw = [p.get("a"), p.get("b")] if row["kind"] in ("member", "same", "different") else [{"seen": seen_of(row)}]
    for s in raw:
        dets = (s.get("seen") or []) if isinstance(s, dict) else list(s or [])
        # what the person decides about is THIS link: only the images it saw that are in its two tracklets now
        shown, miss = _shown_dets(st, dets, ends, after=row["id"], only_ends=bool(ends))
        away = miss.pop("elsewhere", 0)
        elsewhere += away
        for k, v in miss.items():
            missing[k] = missing.get(k, 0) + v
        sides.append({"seen": shown, "identity": s.get("identity") if isinstance(s, dict) else None,
                      "n": len(dict.fromkeys(int(x) for x in dets)) - away - sum(miss.values())})
    available = any(s["seen"] for s in sides)
    return {"kind": "statement", "origin": _origin(row, kinds), "author": row["author"], "ts": row["ts"],
            "said": describe_statement(row), "relation": p.get("relation") or row["kind"],
            "task": ((p.get("context") or {}).get("task_type") if row.get("source") == "import:human" else None),
            "sides": sides, "missing": missing, "elsewhere": elsewhere, "available": available,
            "reason": None if available else ("tools.chain.seen_elsewhere" if elsewhere and not missing
                                              else "tools.chain.seen_missing" if missing else "tools.chain.seen_none")}


def _new_basis(reqs: list, st, ends: list) -> dict:
    """The edit's own link: what is on the person's screen now (the request's seen detections, per side)."""
    a, b = [], []
    for r in reqs or []:
        a += list(r.get("seen") or [])
        b += list(r.get("rest") or []) + list(((r.get("other") or {}).get("seen")) or [])
    sides = [{"seen": _shown_dets(st, x, ends)[0], "identity": None, "n": len(x)} for x in (a, b)]
    available = any(s["seen"] for s in sides)
    return {"kind": "new", "sides": sides, "available": available,
            "reason": None if available else "tools.chain.new_screen"}


def _pair_basis(st, edge_id, rule: str, measures: dict) -> dict:
    """One machine link's own evidence: its anchor pair and the rule's measurements behind it (when kept)."""
    from .grouping.rules import simultaneous
    e = st.edge(edge_id) if edge_id is not None else None
    if e is None:
        return {"rule": rule, "pair": [], "simultaneous": simultaneous(rule), "measured": None,
                "available": False, "reason": "tools.chain.edge_gone"}
    shown, missing = _shown_dets(st, [e["a"], e["b"]], [])
    shown.sort(key=lambda x: (x["t"] < 0, x["t"]))
    m = measures.get((rule, int(e["a"]), int(e["b"]))) or measures.get((rule, int(e["b"]), int(e["a"])))
    measured = None
    if m and rule in _MEASURED:
        values = {}
        for k in _MEASURED[rule]:
            v = m.get(k)
            if k == "how":
                values["how"] = "spot" if "spot" in str(v) else "reach"
            elif isinstance(v, float):
                values[k] = round(v, 1)
            elif v is not None:
                values[k] = v
        measured = {"code": f"tools.chain.measured.{rule}", "values": values}
    gap = None
    if len(shown) == 2 and shown[0]["t"] >= 0 and shown[1]["t"] >= 0:
        gap = round((shown[1]["t"] - shown[0]["t"]) / float(config.SYNC_HZ), 1)
    return {"rule": rule, "pair": shown, "simultaneous": simultaneous(rule), "gap_s": gap, "measured": measured,
            "strength": _strength(e["score"]), "missing": missing, "available": len(shown) == 2,
            "reason": None if len(shown) == 2 else "tools.chain.pair_missing"}


def _machine_basis(st, link: dict) -> dict:
    """A machine link's basis (the chain carries no score, not even for an admin: the strength says it in words)."""
    measures = _rule_measures(st)
    rule = _rule(link.get("machine"))
    main = _pair_basis(st, link.get("edge"), rule, measures)
    also = [_pair_basis(st, x.get("edge"), _rule(x.get("machine")), measures) | {"cut": bool(x.get("cut"))}
            for x in link.get("also") or []]
    return {"kind": "machine", **main, "also": also}


def _equivalent(st, item, user) -> list:
    """The statements one link (or one obstacle) stands for - itself and the statements equivalent to it (12.9) -
    each with who said it and when: [{evidence, author, ts, said, other_author}] in id order."""
    eq = item.get("equivalent") or ([{"evidence": item["evidence"], "author": item.get("author"),
                                      "ts": item.get("ts")}] if item.get("evidence") is not None else [])
    out = []
    for x in eq:
        row = _row(st, x["evidence"])
        out.append({"evidence": int(x["evidence"]), "author": x.get("author"), "ts": x.get("ts"),
                    "said": describe_statement(row) if row else None, "other_author": x.get("author") != user})
    return out


def _touched_tracklets(st, reqs) -> set:
    """The tracklets an edit is about: its tracklet targets and the tracklets of what it saw (never the rest of the
    person or the other side's sample)."""
    out: set = set()
    with st.lock:
        for r in reqs or ():
            if r.get("level") == "tracklet":
                out |= {int(t) for t in r.get("targets") or ()}
            seen = r.get("seen") or []
            dets = [d for v in seen.values() for d in v] if isinstance(seen, dict) else list(seen)
            out |= {int(st.tracklet_of[d]) for d in dets if 0 <= int(d) < st.n_det}
    return out - {-1}


def _against(st, item, user, plan, reqs=()) -> dict | None:
    kind = item["kind"]
    if kind == "statement":
        row = _row(st, item["evidence"]) or {"id": item["evidence"], "kind": item.get("statement"), "payload": {},
                                              "author": item.get("author"), "ts": item.get("ts"), "status": None,
                                              "source": None}
        eq = _equivalent(st, item, user)
        # the images it saw that lie in what this edit is about first (they are what clashes), marked `here`
        touched = _touched_tracklets(st, reqs)
        seen = [d for d in dict.fromkeys(int(x) for x in seen_of(row)) if 0 <= d < st.n_det]
        # only the images in tracklets the statement still joins: one split off since is not part of the clash
        # (owner, 2026-12-03); counted, not shown
        held = {int(st.tracklet_of[x]) for e in st.edges_of_evidence(int(item["evidence"])) if e["active"]
                for x in (e["a"], e["b"])}
        elsewhere = 0
        if held:
            kept = [d for d in seen if int(st.tracklet_of[d]) in held]
            elsewhere, seen = len(seen) - len(kept), kept
        here = [d for d in seen if 0 <= d < st.n_det and int(st.tracklet_of[d]) in touched]
        shown = dets_info(st, (here + [d for d in seen if d not in set(here)])[:config.EDIT_SEEN_SHOWN])
        for x in shown:
            x["here"] = x["det"] in set(here)
        out = {"kind": "statement", "evidence": int(item["evidence"]), "author": item.get("author"),
               "ts": item.get("ts"), "statement": item.get("statement"), "said": describe_statement(row),
               "answer": row.get("answer"), "seen": shown, "elsewhere": elsewhere, "equivalent": eq,
               "other_author": any(x["other_author"] for x in eq) if eq else item.get("author") != user,
               "differing_views": bool(item.get("differing_views")),
               "offer_split": None, "gives_way": bool(item.get("gives_way"))}
        look = item.get("look")
        if item.get("differing_views") and look:
            info = dets_info(st, look)
            t = int(st.tracklet_of[look[0]]) if 0 <= look[0] < st.n_det else item.get("tracklet")
            out["offer_split"] = {"tracklet": t, "camera": info[0]["camera"] if info else None,
                                  "between": [int(x) for x in look], "t": [x["t"] for x in info]}
        return out
    if kind == "chain":
        nodes = item.get("nodes") or [None] * len(item["tracklets"])
        tls = [_chain_tracklet(st, t, x) for t, x in zip(item["tracklets"], nodes)]
        links = []
        n = len(tls)
        for i, link in enumerate(item["links"]):
            row = _row(st, link.get("evidence")) if link.get("evidence") is not None else None
            machine = bool(link.get("machine"))
            ends = [tls[i], tls[(i + 1) % n]]
            if machine:
                basis = _machine_basis(st, link)
            elif link.get("new"):
                basis = _new_basis(reqs, st, ends)
            else:
                basis = _human_basis(st, link.get("evidence"), ends)
            eq = [] if machine or link.get("new") else _equivalent(st, link, user)
            if len(eq) > 1:  # the equivalent statements' own evidence: who, when, where, and what each saw
                basis["others"] = [_human_basis(st, x["evidence"], ends) for x in eq[1:]]
            links.append({"from": i, "to": (i + 1) % n, "evidence": link.get("evidence"), "equivalent": eq,
                          "answer": row.get("answer") if row else None,
                          "relation": link.get("relation"), "author": link.get("author"), "ts": link.get("ts"),
                          "said": describe_statement(row) if row else None, "new": bool(link.get("new")),
                          "machine": machine, "cut": bool(link.get("cut")) if machine else False,
                          "rule": _rule(link.get("machine")) if machine else None,
                          # the other machine links between the same two tracklets (one rule each): said, not hidden
                          "also": [{"rule": _rule(x["machine"]), "cut": bool(x["cut"])} for x in link.get("also") or []]
                          if machine else [],
                          "may_give_way": not link.get("new") and not machine,
                          # a resolver under a group of the others: the closing link is the person's CHOICE (15)
                          "choice": link.get("choice") if link.get("new") else None,
                          "other_author": bool(not machine and not link.get("new")
                                               and (any(x["other_author"] for x in eq) or link.get("author") != user)),
                          "basis": basis})
        gives = item.get("gives_way")
        return {"kind": "chain", "machine": bool(item.get("machine")), "tracklets": tls, "links": links,
                "gives_way": gives if gives == "machine" else list(gives or [])}
    if kind == "geometry":
        detail = item.get("detail") or {}
        ex = detail.get("example") or {}
        a, b = list(ex.get("a") or []), list(ex.get("b") or [])
        if item.get("check") == "looks_different":  # the join decision's appearance check: a warning, never a blocker
            return {"kind": "looks_different", "check": "looks_different",
                    "sentence": {"code": "edit.geometry.looks_different", "values": {"similar": detail.get("similarity")}},
                    "similar": detail.get("similarity"), "seen_a": dets_info(st, a[:3]), "seen_b": dets_info(st, b[:3]),
                    "gives_way": bool(item.get("gives_way"))}
        if item.get("check") == "inconsistent":
            # two images of two DIFFERENT cameras at one instant whose views of this person do not agree on one
            # position (geometry3d.measure's two-view part, one camera pair); the cameras themselves (calibration,
            # timing) may be why
            cam = st.det["cam"]
            pair = ([a[0]] if a else []) + ([b[0]] if b else [])
            names = [st.cameras[int(cam[x])] for x in pair]
            values = {"camera_a": names[0] if names else "-", "camera_b": names[1] if len(names) > 1 else "-",
                      "time": clock(detail.get("t")), "samples": int(detail.get("samples") or 0),
                      "seconds": int(detail.get("seconds") or 0)}
            return {"kind": "geometry", "check": "inconsistent",
                    "sentence": {"code": "edit.geometry.inconsistent", "values": values},
                    "t": detail.get("t"), "camera": None, "dets": dets_info(st, pair),
                    "gives_way": bool(item.get("gives_way"))}
        pair, camera = [], detail.get("camera")
        cam = st.det["cam"]
        for x in a:  # an instant and a camera where both are visible
            match = [y for y in b if int(cam[y]) == int(cam[x])]
            if match:
                pair, camera = [x, match[0]], st.cameras[int(cam[x])]
                break
        if not pair:
            pair = ([a[0]] if a else []) + ([b[0]] if b else [])
        values = {"instants": detail.get("instants")}
        if detail.get("distance_m") is not None:
            values["distance_m"] = detail["distance_m"]
        code = f"edit.geometry.{item.get('check')}"
        if (detail.get("pairs") or 0) > 1:  # the same-time accept covers every overlap between the two parts (14.3)
            code, values = "edit.geometry.two_poses_sides", dict(values, pairs=detail["pairs"],
                                                                 cameras=detail.get("cameras") or 1)
        out = {"kind": "geometry", "check": item.get("check"),
               "sentence": {"code": code, "values": values},
               "t": detail.get("t"), "camera": camera, "dets": dets_info(st, pair),
               "gives_way": bool(item.get("gives_way"))}
        if detail.get("across"):  # a same-time conflict of a join: which tracklets cause it, and taking them out first
            out.update(_take_out(st, detail["across"], reqs))
        return out
    if kind == "other_author":
        return {"kind": "other_author", "evidence": int(item["evidence"]), "author": item.get("author")}
    return None


def _named_tracklets(st, reqs) -> set:
    """The tracklets an answer's requests name (targets of a tracklet request, every detection shown as a side of it):
    a take-out never takes them out."""
    out = set()
    for r in reqs:
        dets = list(r.get("seen") or []) + list((r.get("other") or {}).get("seen") or [])
        dets += [d for q in r.get("parts") or [] for d in q.get("seen") or []]
        if r["level"] == "tracklet":
            out |= {int(t) for t in r["targets"]}
        elif r["level"] == "detection":
            dets += list(r["targets"])
        out |= {int(st.tracklet_of[d]) for d in dets if 0 <= int(d) < st.n_det}
    return out


def _take_out(st, across, reqs) -> dict:
    """docs/REDESIGN.md 14.5: the pairs a join's same-time warning is about, each as its two tracklets (camera, time,
    the person each is in now, the two images at one overlapping instant), and ``take_out``: the tracklets to take out
    of their person first (sametime.take_out_choice), each offer as ready requests - "Not this person" for those
    tracklets against their person's card images, left unassigned, exactly the statements that tool makes - which the
    page puts before its own requests in ONE answer. None when the tracklets the warning measured are not the ones the
    recording has now (the answer itself cuts them: a split), when the choice would take out a tracklet the answer
    names, or when a person would be left with nothing. Which tracklets: ``sametime.take_out_choice`` with the ones
    other cameras of their own person confirm (``_confirmed``) taken out last."""
    from . import sametime
    shown, weight, ok = [], {}, True
    with st.lock:
        def side(t, d, n):
            nonlocal ok
            if not (0 <= d < st.n_det) or int(st.tracklet_of[d]) != t or not st.has_tracklet(t) \
                    or len(st.dets_of(t)) != n:
                ok = False  # measured inside the answer on a tracklet the recording does not have as such
                return {"tracklet": t, "identity": None, "det": d}
            s = st.tracklet_summary(t)
            weight[t] = int(s["n"])  # the detections that would change person
            return {"tracklet": t, "identity": st.identity_of(t), "camera": st.cameras[int(st.det["cam"][d])],
                    "t0": s["t0"],
                    "t1": s["t1"], "n": int(s["n"]), "det": d}
        for q in across:
            (ta, tb), (da, db), (na, nb) = q["tracklets"], q["example"], q.get("n") or (-1, -1)
            shown.append({"camera": q["camera"], "t": q["t"], "instants": q["instants"],
                          "a": side(int(ta), int(da), na), "b": side(int(tb), int(db), nb)})
        fixed = _named_tracklets(st, reqs)
    for q in shown:
        for k in ("a", "b"):
            q[k]["image"] = (dets_info(st, [q[k]["det"]]) or [None])[0]
    out = {"pairs": shown, "take_out": None}
    if not ok:
        return out
    got = sametime.take_out_choice(across, weight, fixed, _confirmed(st, weight, fixed))
    if got is None:
        return out
    offers = []
    for pick in [got["tracklets"]] + ([] if got["clear"] or not got["other"] else [got["other"]["tracklets"]]):
        offer = _take_out_offer(st, shown, pick)
        if offer is None:
            return out
        offers.append(offer)
    out["take_out"] = {"clear": got["clear"], "offers": offers}
    return out


def _confirmed(st, tracklets, fixed) -> set:
    """The tracklets that other cameras of their own person place at the same position at those moments
    (``Geometry.measure`` against the rest of the person: two-view verdict ``consistent`` and no camera pair
    ``apart``). A wrong box (no person in it, or someone else) is rarely confirmed so; a tracklet of the person usually
    is when other cameras see them. Measured on one case only (golden practice, 2026-12-08: the wrong tracklet 347 had
    two camera pairs consistent and two apart, the person's own 354 four consistent and none apart)."""
    from . import geometry3d
    with st.lock:
        g = geometry3d.Geometry.maybe(st)
        todo = [(t, [x for x in st.tracklets_of(st.identity_of(t)) if x != t])
                for t in tracklets if t not in fixed and st.identity_of(t) is not None]
    out = set()
    for t, rest in todo:
        if g is None or not rest:
            continue
        tv = (g.measure(rest, [t]).get("parts") or {}).get("two_view") or {}
        if tv.get("verdict") == "consistent" and not any(
                (x or {}).get("verdict") == "apart" for x in (tv.get("pairs") or {}).values()):
            out.add(int(t))
    return out


def _take_out_offer(st, shown, pick) -> dict | None:
    """One take-out: per person the tracklets to take out, as a "Not this person" request (seen: the image of each
    tracklet the warning shows; card: a few images of the person's other tracklets, shown with the offer)."""
    det_of, facing = {}, {}  # each tracklet's image, and the person seen at the same time as it (the pair's other end)
    for q in shown:
        for k, o in (("a", "b"), ("b", "a")):
            det_of.setdefault(q[k]["tracklet"], q[k]["det"])
            facing.setdefault(q[k]["tracklet"], q[o]["identity"])
    by_person: dict = defaultdict(list)
    with st.lock:
        for t in pick:
            by_person[st.identity_of(int(t))].append(int(t))
        if None in by_person:
            return None
        requests, tracklets, dets = [], [], 0
        for ident, ts in sorted(by_person.items()):
            rest = sorted((t for t in st.tracklets_of(ident) if t not in ts),
                          key=lambda t: (-int(st.tracklet_summary(t)["n"]), t))[:3]
            card = [d for t in rest for d in _samples(st, t, 2)][:config.EDIT_CARD_MAX]
            if not card:
                return None  # nothing of the person would be left to say "not this person" against
            requests.append({"level": "tracklet", "action": "not_this", "targets": ts,
                             "seen": {str(t): [det_of[t]] for t in ts}, "identity": ident, "card": card,
                             "rest": card})
            for t in ts:
                s = st.tracklet_summary(t)
                dets += int(s["n"])
                tracklets.append({"tracklet": t, "identity": ident, "camera": st.cameras[int(st.det["cam"][det_of[t]])],
                                  "t0": s["t0"],
                                  "t1": s["t1"], "n": int(s["n"]), "image": det_of[t]})
    one = tracklets[0]
    target = facing.get(one["tracklet"])
    if len(tracklets) == 1:
        sentence = {"code": "edit.geometry.take_out_one",
                    "values": {"identity": one["identity"], "target": target, "camera": one["camera"],
                               "from": clock(one["t0"]), "to": clock(one["t1"]), "dets": one["n"]}}
    elif len(by_person) == 1:
        sentence = {"code": "edit.geometry.take_out_many",
                    "values": {"count": len(tracklets), "identity": one["identity"], "target": target, "dets": dets}}
    else:  # tracklets of both people (several overlaps, each best removed on its own side)
        sentence = {"code": "edit.geometry.take_out_both", "values": {"count": len(tracklets), "dets": dets}}
    return {"tracklets": tracklets, "dets": dets, "requests": requests, "sentence": sentence,
            "card": dets_info(st, requests[0]["card"][:3])}


def _split_parts(st, act) -> dict | None:
    """The parts a cut makes, with the ids they get in the dry run (the earlier part keeps the tracklet id; the next
    ones get the next free tracklet ids in time order, as State._do_cut makes them)."""
    t = int(act["tracklet"])
    try:
        d = np.asarray(st.dets_of(t), np.int64)
    except KeyError:
        return None
    frame = st.det["frame"]
    points = sorted({int(frame[x]) for x in act["at"] if 0 <= x < st.n_det and int(st.tracklet_of[x]) == t})
    points = [f for f in points if f > int(frame[d[0]])]
    if not points:
        return None
    nxt = st.next_tracklet_id()
    bounds = [-1] + points + [1 << 62]
    parts = []
    for k in range(len(bounds) - 1):
        sel = d[(frame[d] >= bounds[k]) & (frame[d] < bounds[k + 1])] if k else d[frame[d] < bounds[1]]
        if not len(sel):
            continue
        tt = st.det["t"][sel]
        tt = tt[tt >= 0]
        parts.append({"k": len(parts) + 1, "id": t if not parts else nxt + len(parts) - 1, "first": int(sel[0]),
                      "last": int(sel[-1]), "n": int(len(sel)), "t0": int(tt.min()) if len(tt) else -1,
                      "t1": int(tt.max()) if len(tt) else -1, "dets": sel})
    s = st.tracklet_summary(t)
    return {"tracklet": t, "camera": s["camera"], "identity": s["identity"], "parts": parts}


def _split_report(st, info, plan) -> dict | None:
    if info is None or plan is None:
        return None
    leaving = {t for g in plan["effect"].get("groups") or [] for t in g["tracklets"]}
    about = statements_about(st, [info["tracklet"]], user=None, raw=True)
    parts, any_seen = [], False
    for p in info["parts"]:
        seen_by = [r["id"] for r in about if r["kind"] == "member" and np.isin(seen_of(r), p["dets"]).any()]
        stays = info["identity"] is not None and p["id"] not in leaving
        parts.append({k: v for k, v in p.items() if k not in ("dets", "id")} | {"stays": stays, "seen_by": seen_by})
        any_seen |= bool(stays and seen_by)
    if plan.get("blocked"):
        why = {"code": "edit.split.blocked", "values": {}}
    elif any_seen:
        why = {"code": "edit.split.kept_seen", "values": {}}
    else:
        why = {"code": "edit.split.kept_larger", "values": {}}
    return {"tracklet": info["tracklet"], "camera": info["camera"], "parts": parts, "why": why}


_PERSON: dict = {}


def person_name(st, identity, lang: str = "en", label=None) -> str:
    """How a sentence names a person: "Ana (Person 12)" when it has a label, else "Person 12" (i18n key
    ``identity.person`` in the reader's language)."""
    if not _PERSON:
        import json as _json
        from pathlib import Path
        cat = _json.loads((Path(__file__).parent / "web" / "static" / "i18n.json").read_text(encoding="utf-8"))
        _PERSON.update(cat.get("identity.person") or {"en": "Person {n}"})
    plain = (_PERSON.get(lang) or _PERSON["en"]).replace("{n}", str(identity))
    if label is None and identity is not None and st.has_identity(identity):
        label = st.identity_summary(int(identity))["label"]
    return f"{label} ({plain})" if label else plain


def clock(t) -> str:
    """A sync instant as m:ss.s of the recording ('-' for none)."""
    from .questions import _clock
    return _clock(int(t)) if t is not None else "-"


def _named(st, s: dict, lang: str, labels: dict) -> dict:
    """A sentence with the people it names spelled out (``identity_name``, ``target_name``) and its instant as a
    time (``time``): the ids stay in the values."""
    v = dict(s["values"])
    for k in ("identity", "target"):
        if v.get(k) is not None:
            v[f"{k}_name"] = person_name(st, v[k], lang, labels.get(v[k]))
    if v.get("t") is not None and "time" not in v:
        v["time"] = clock(v["t"])
    return {"code": s["code"], "values": v}


def _labels(st, reqs) -> dict:
    """The labels of the people a request names, as they are now (a result names them as they were asked)."""
    labels = {}
    for r in reqs:
        for i in [r.get("identity"), *(r["targets"] if r["level"] == "identity" else []),
                  (r.get("other") or {}).get("identity")]:
            if i is not None and i not in labels and st.has_identity(i):
                labels[i] = st.identity_summary(int(i))["label"]
    return labels


OTHERS_CHOICES = ("follow", "stay", "unassoc")


def _with_others(acts, top) -> list:
    """The person's choices for the others (docs/REDESIGN.md 15) go with every not_belong of the answer: each takes
    the keys of its own groups. ``others`` present (even empty) = the page shows the section."""
    extra = {"compare": True} if top.get("compare") else {}
    if top.get("others") is not None:
        extra.update(others=top["others"], others_exact=top["others_exact"])
        if top.get("others_seen"):
            extra["others_seen"] = list(top["others_seen"])
    if not extra:
        return acts
    return [dict(a, **extra) if a.get("action") == "not_belong" else a for a in acts]


def _went(plan) -> set:
    """Tracklets that went with what the person moved by the answer's direction (followers): not "fallen off"."""
    return {int(t) for o in (plan or {}).get("others") or [] for g in o["groups"] for t in g.get("went") or []}


def _others_view(st, plan, fell, before, out, lang, done: bool = False) -> dict | None:
    """"What happens to the others" (docs/REDESIGN.md 15): one entry per group of the moving statement(s), large
    defaults first, and ONE summary sentence in the unit of the decision. None when nothing else is linked (today's
    experience unchanged: no section at all)."""
    if not plan or plan.get("blocked") and not plan.get("others"):
        return None
    entries = [o for o in plan.get("others") or [] if o.get("groups")]
    if not entries:
        return None
    against = plan.get("against") or []
    held_items = {i.get("group"): i for i in against if i.get("group")}
    groups = []
    labels = {o["identity"]: o.get("label") for o in entries}
    for o in entries:
        ident = o["identity"]
        moved_dets = int(o.get("moved_dets") or 0)
        for g in o["groups"]:
            large = g["choice"] != "stay" and (g["dets"] >= config.EDIT_FALLOFF_LARGE_DETS or g["dets"] > moved_dets)
            groups.append({
                "key": g["key"], "reason": g["reason"], "identity": ident, "default": g["default"],
                "choice": g["choice"], "options": g.get("options") or [g["default"]],
                "tracklets": len(g["tracklets"]), "dets": g["dets"], "cameras": g.get("cameras"),
                "t0": g.get("t0"), "t1": g.get("t1"), "samples": dets_info(st, g.get("samples") or []),
                "rows": [dict(r, image=(dets_info(st, [r["det"]]) or [None])[0]) for r in g.get("rows") or []],
                "more_rows": max(0, len(g["tracklets"]) - len(g.get("rows") or [])),
                "outcome": g.get("outcome") or {}, "held_by": _said_by(st, g.get("held_by") or []),
                "measured": g.get("measured_n"), "large": bool(large), "still_why": g.get("still_why"),
                "stay_said": bool(g.get("stay_said")), "stay_person": bool(g.get("stay_person")),
                "measured_apart": g.get("measured_apart") or [], "said_apart": bool(g.get("said_apart")),
                "conflict": bool(held_items.get(g["key"])) or (g["reason"] == "held" and g["choice"] != "stay"),
                "sentence": {"code": f"edit.others.why.{g['reason']}" + ("_linked" if g["reason"] == "measured" and not g.get("measured_n") else ""),
                             "values": {"identity": ident, "n": len(g["tracklets"]),
                                        "measured": g.get("measured_n") or 0, "seen": g.get("seen_rest") or 0}}})
    groups.sort(key=lambda g: (not g["large"], -g["dets"] if g["large"] else 0))
    # the summary, per moving statement's person (normally one): what the person keeps, what goes, what is left alone
    o = entries[0]
    ident = o["identity"]
    went = [g["outcome"].get("moved") or {} for g in groups]
    fol_t, fol_d = sum(x.get("tracklets", 0) for x in went), sum(x.get("dets", 0) for x in went)
    un = [p for p in fell or [] if p["from"] == ident]
    un_t, un_d = sum(len(p["tracklets"]) for p in un), sum(int(p["dets"]) for p in un)
    keep = o.get("keep") or {}
    gives = sum(len(i["gives_way"]) if isinstance(i.get("gives_way"), list) else 1 for i in against
                if (i["kind"] == "statement" and i.get("gives_way") is True)
                or (i["kind"] == "chain" and isinstance(i.get("gives_way"), list) and i["gives_way"]))
    values = {"identity": ident, "keep": keep.get("tracklets", 0), "keep_dets": keep.get("dets", 0),
              "moved": len(o.get("selected") or o["moved"]), "joined": len(o["moved"]) - len(o.get("selected") or o["moved"]),
              "moved_dets": int(o.get("moved_dets") or 0),
              "follow": fol_t, "follow_dets": fol_d, "unassigned": un_t, "unassigned_dets": un_d,
              "links": len(((plan.get("machine") or {}).get("cut")) or []), "gives": gives}
    if o.get("divide"):  # a comparison: no "you move", the identity divides as the person said
        dv = o["divide"]
        values.update(keep=dv["keeps"]["tracklets"], keep_dets=dv["keeps"]["dets"], new=dv["new"]["tracklets"],
                      new_dets=dv["new"]["dets"])
        notes = [{"code": "edit.others.summary_compare_done" if done else "edit.others.summary_compare", "values": values}]
        keep = {}
    else:
        notes = [{"code": "edit.others.summary_done" if done else "edit.others.summary", "values": values}]
    if values["joined"] and not o.get("divide"):  # what earlier answers of people join to what was selected moves with it: said apart
        notes.append({"code": "edit.others.joined", "values": {"count": values["joined"]}})
    if keep.get("larger_moved"):  # the number and name follow the rest the person saw, not the larger part
        notes.append({"code": "edit.others.name_stays", "values": {"identity": ident}})
    if gives:
        notes.append({"code": "edit.others.gives_way", "values": {"count": gives}})
    out_ = {"groups": groups, "summary": [_named(st, n, lang, labels) for n in notes],
            "large": any(g["large"] for g in groups), "follow": fol_t, "follow_dets": fol_d,
            "unassigned": un_t, "unassigned_dets": un_d}
    for g in out_["groups"]:
        g["sentence"] = _named(st, g["sentence"], lang, labels)
    return out_


def _said_by(st, ids) -> list:
    out = []
    for s in ids:
        row = st.evidence(int(s)) or {}
        out.append({"evidence": int(s), "author": row.get("author"), "ts": row.get("ts")})
    return out


def same_time_negative(reqs) -> bool:
    """"Not the same person" in a same-time purity prompt (docs/REDESIGN.md 14.4): a not_belong between the two
    tracklets the prompt measured. It MOVES nothing: what separates is the standing rule's one cut (State.separations),
    so there is no fall-off list, no fall-off prompt and no "where do these go?" card."""
    return len(reqs) == 1 and reqs[0]["action"] == "not_this" and str(reqs[0].get("prompt") or "").startswith(
        "purity:") and ";" in str(reqs[0].get("prompt"))


def _same_time_sentence(st, r, plan, done: bool) -> dict | None:
    """In the unit of the decision: "<name> becomes two people: N tracklets / M detections stay, n / m become a new
    person; k machine links are withdrawn" (the earlier answer that gives way is the preview's statement item)."""
    eff = plan.get("effect") or {}
    groups = sorted(eff.get("groups") or [], key=lambda g: -len(g["tracklets"]))
    ident = r.get("identity")
    if not groups or ident is None:
        return None
    dets = lambda tls: sum(int(st.tracklet_summary(t)["n"]) for t in tls if st.has_tracklet(t))  # noqa: E731
    new = groups[0]["tracklets"]
    others = [t for g in groups[1:] for t in g["tracklets"]]
    with st.lock:
        if not st.has_identity(ident):
            return None
        mine = set(st.tracklets_of(ident))
        stay = sorted(mine if done else mine - set(new) - set(others))
        values = {"identity": ident, "stay_tracklets": len(stay), "stay_dets": dets(stay), "new_tracklets": len(new),
                  "new_dets": dets(new), "links": len((plan.get("machine") or {}).get("cut") or []),
                  "more": len(groups) - 1, "count": len((plan.get("machine") or {}).get("cut") or [])}
    stem = "edit.result.same_time_apart" if done else "edit.effect.same_time_apart"
    return {"code": stem + ("_more" if len(groups) > 1 else ""), "values": values}


def present(st, plan: dict | None, reqs: list[dict], user: str, admin: bool = False, done: bool = False,
            split: dict | None = None, unsure=(), lang: str = "en", labels: dict | None = None,
            moved: dict | None = None, fell: list | None = None) -> dict:
    """What a page shows of a plan (see the module docstring)."""
    sentence, parts = _sentence(st, reqs, plan, done, moved)
    if plan and not plan.get("blocked") and same_time_negative(reqs):
        sentence = _same_time_sentence(st, reqs[0], plan, done) or sentence
    labels = _labels(st, reqs) if labels is None else labels
    sentence, parts = _named(st, sentence, lang, labels), [_named(st, p, lang, labels) for p in parts]
    plan = plan or {}
    eff = plan.get("effect") or {}
    against = []
    accept = []
    for item in plan.get("against") or []:
        x = _against(st, item, user, plan, reqs)
        if x is not None:
            if item.get("group"):  # an earlier answer a group's choice crosses: drawn under that group (15)
                x["group"] = item["group"]
                if item.get("choice"):
                    x["choice"] = item["choice"]
            against.append(x)
        if item["kind"] == "statement":
            accept.append(int(item["evidence"]))
        elif item["kind"] == "geometry":
            accept.append("geometry")
    for x in against:  # the pairs and the take-out offers name people like every sentence does
        for q in x.get("pairs") or []:
            for k in ("a", "b"):
                i = q[k].get("identity")
                q[k]["name"] = None if i is None else person_name(st, i, lang, labels.get(i))
        for o in ((x.get("take_out") or {}).get("offers") or []):
            o["sentence"] = _named(st, o["sentence"], lang, labels)
    if (plan.get("flipped") or 0) >= 2:
        against.append({"kind": "flipped", "times": int(plan["flipped"])})
    notes = []
    statuses = [a.get("status") for a in plan.get("actions") or []]
    # "They are all <name>" changes no membership by design (noop) but IS recorded: no "nothing changes" note
    if statuses and all(s == "noop" for s in statuses) and not all(r["action"] in ("all_this", "looks") for r in reqs):
        notes.append({"code": "edit.note.no_change", "values": {}})
    if unsure:
        notes.append({"code": "edit.note.not_sure", "values": {"count": len(unsure)}})
    apart = sum(int(r.get("rest_apart") or 0) for r in reqs)
    if apart:  # rest images left out of a "this person" link: one camera shows them apart from the targets (R4)
        tls = sorted({t for r in reqs for t in r.get("rest_apart_tracklets") or []})
        notes.append({"code": "edit.note.rest_apart", "values": {"count": apart, "tracklets": len(tls)}})
    notes +=[_named(st, n, lang, labels) for n in _falloff_notes(fell or [], done)]
    sup = plan.get("superseded") or []
    if done and sup:  # what gave way: counted per earlier ANSWER (an equivalence set is one answer said n times)
        gw = plan.get("gave_way") or [[s] for s in sup]
        code = "edit.note.replaced_repeated" if len(sup) > len(gw) else "edit.note.replaced"
        notes.append({"code": code, "values": {"count": len(gw), "statements": len(sup)}})
    quiet = plan.get("silent") or []
    if quiet:  # earlier answers that saw only images now flagged out in a tracklet: they say nothing there any more
        # (State._voice). Told, never asked: counted per earlier ANSWER
        answers = {(st.evidence(x["evidence"]) or {}).get("answer") or x["evidence"] for x in quiet}
        notes.append({"code": "edit.note.silent", "values": {"count": len(answers)}})
    out = {"version": _version(st), "sentence": sentence, "parts": parts if len(parts) > 1 else [],
           "effect": {"dets": int(eff.get("dets") or 0), "merged": len(eff.get("merged") or []),
                      "split": len(eff.get("split") or []), "cut": len(eff.get("cut") or []),
                      "groups": len(eff.get("groups") or []), "identities": list(eff.get("identities") or [])},
           "machine": _machine(st, plan, admin), "against": against,
           "keeps": [{k: v for k, v in x.items() if k != "evidence"} for x in plan.get("keeps") or []],
           "needs_accept": bool(plan.get("needs_accept")), "needs_choice": bool(plan.get("needs_choice")),
           "blocked": bool(plan.get("blocked")), "flipped": int(plan.get("flipped") or 0),
           "accept": list(dict.fromkeys(accept)), "split": _split_report(st, split, plan) if split else None,
           "notes": notes,
           "falloff": [{"from": p["from"], "tracklets": len(p["tracklets"]), "dets": p["dets"], "large": p["large"]}
                       for p in fell or []]}
    if admin:
        out["details"] = {"actions": plan.get("actions"), "superseded": plan.get("superseded"),
                          "against": plan.get("against"), "silent": quiet}
    return out


# --------------------------------------------------------------------------- preview / commit / undo
# An answer feels immediate only if the background work (the follow-up, the questions' refill) does not compete for
# the interpreter while it is being applied: they call pause_for_answers() between their steps (propose.PAUSE inside
# an attach), which waits while a preview, commit or undo is running.
_busy = [0]
_busy_lock = threading.Lock()
_idle = threading.Event()
_idle.set()


class _Answering:
    def __enter__(self):
        with _busy_lock:
            _busy[0] += 1
            _idle.clear()

    def __exit__(self, *exc):
        with _busy_lock:
            _busy[0] -= 1
            if not _busy[0]:
                _idle.set()


def pause_for_answers(st=None, limit: float = 1.0) -> None:
    """Background work: wait (at most `limit` s) while an answer is being previewed, committed or undone. Never while
    this thread holds `st`'s lock: the answer waits for that lock, so the wait would only stall both (2026-12-06: a
    People page ranking candidates under the lock paused 1 s per candidate behind an Undo preview - tens of minutes)."""
    if _idle.is_set() or (st is not None and st.lock._is_owned()):
        return
    _idle.wait(limit)


def _context(st, top) -> dict:
    ctx = {"via": "edit"}
    cause = top["cause"]
    if top["prompt"]:
        ctx["prompt"] = top["prompt"]
        from . import questions
        pc = questions.prompt_cause(st, top["prompt"])
        cause = cause if cause is not None else pc
    if cause is not None:
        ctx["cause"] = int(cause)
    if top["version"] is not None:
        ctx["version"] = top["version"]
    return ctx


def _single_split(st, reqs, acts) -> dict | None:
    if len(reqs) == 1 and reqs[0]["action"] == "split" and len(acts) == 1 and acts[0]["action"] == "cut":
        return _split_parts(st, acts[0])
    return None


def _checks_ready(st, acts) -> bool:
    """The geometric checks answer every belong, never silently missing: the check is registered here, and the
    Geometry is built when it is not yet (1.3 s once on felix; the warm-up at server start normally did it). A check
    then answers from the cached positions plus a torso-only triangulation bounded to the two objects' common
    instants (felix, cold, 30 pairs of the 12 largest people: median 6 ms, max 287 ms). False when the recording has
    no geometry at all (no calibration): the preview says so (``edit.note.no_geometry``)."""
    if not any(a.get("action") == "belong" for a in acts):
        return True
    from . import geometry3d
    geometry3d.register()
    with st.lock:
        return geometry3d.Geometry.maybe(st) is not None


def preview(st: State, body, user: str, admin: bool = False, lang: str = "en") -> dict:
    """What the request would do (nothing changes). EditError / Stale for an invalid or stale request."""
    reqs, top = parse(body)
    with _Answering(), st.lock:
        acts, unsure = translate(st, reqs)
        plan = None
        split = None
        ready = _checks_ready(st, acts)
        acted = _acted(st, reqs)
        before = _before(st, acted)
        moved = _moved(st, reqs)
        if acts:
            split = _single_split(st, reqs, acts)
            plan = st.preview(_with_others(acts, top), user, give_way=top["give_way"] or None,
                              context=_context(st, top))
        fell = falloff(st, before, acted | _went(plan), _plan_after(plan, before)) \
            if plan and not plan.get("blocked") and not same_time_negative(reqs) else []
        out = present(st, plan, reqs, user, admin, split=split, unsure=unsure, lang=lang, moved=moved, fell=fell)
        out["others"] = _others_view(st, plan, fell, before, out, lang)
        if not ready:
            out["notes"].append({"code": "edit.note.no_geometry", "values": {}})
        return out


def _verdicts_only(reqs) -> bool:
    return all(r["level"] == "detection" for r in reqs)


def _excluded_groups(st, reqs) -> set:
    """Tracklets whose group the person placed themselves: belongs with a new person (the targets are the new
    person and the rest stays who it was, whichever side keeps the identity id)."""
    out = set()
    for r in reqs:
        if r["action"] == "belongs" and r["other"] and r["other"]["new"]:
            out |= set(r["targets"])
            out |= {int(st.tracklet_of[d]) for d in r["rest"] if 0 <= d < st.n_det} - {-1}
    return out


def _excluded_dets(reqs) -> list[int]:
    """Detections whose group (after the commit) the person placed themselves: the parts of a painted split painted
    stays, a person or a new person (and the rest of the person), the later part of a track split given to someone."""
    out = []
    for r in reqs:
        if r["action"] == "split" and r["parts"]:
            out += [d for q in r["parts"] if r["paints"][q["paint"]]["kind"] in ("new", "person", "stays")
                    for d in q["seen"]] + list(r["rest"])
        elif r["action"] == "split_track" and r["other"]:
            out += list(r["at"]) + [d for v in r["per"].values() for d in v] + list(r["rest"])
    return out


TRACKLET_ACTIONS = ("not_this", "belongs", "not_person", "split", "split_track", "one_person")
MOVING_ACTIONS = ("not_this", "belongs", "not_person")


def _moved(st, reqs) -> dict:
    """request index -> the detections of the tracklets it moves (what the sentence counts)."""
    return {k: _dets_of_tracklets(st, [int(t) for t in r["targets"]]) for k, r in enumerate(reqs)
            if r["level"] == "tracklet" and r["action"] in MOVING_ACTIONS}


def _acted(st, reqs) -> set:
    """The tracklets the person acted on (named as targets of a tracklet-level request)."""
    return {int(t) for r in reqs if r["level"] == "tracklet" and r["action"] in TRACKLET_ACTIONS
            for t in r["targets"] if st.has_tracklet(int(t))}


def _before(st, acted) -> dict:
    """{identity: its tracklets} of the people the acted-on tracklets are in, before the answer."""
    ids = {st.identity_of(t) for t in acted} - {None}
    return {int(i): set(st.tracklets_of(i)) for i in ids}


def _dets_of_tracklets(st, tls) -> int:
    return int(sum(st.tracklet_summary(t)["n"] for t in tls if st.has_tracklet(t)))


def falloff(st, before: dict, acted: set, after) -> list[dict]:
    """What fell off with the answer: per person the acted-on tracklets were in, the rest of its tracklets (those not
    acted on) grouped by where they are after it (``after(t)`` -> a key, None = in no person); the part with the
    most detections is the person's remainder, every other part fell off because it hung on the acted-on tracklets
    alone. [{from: identity before, tracklets, dets, key, remainder: a tracklet of the remainder, large}]."""
    out = []
    for i, members in sorted(before.items()):
        parts: dict = {}
        for t in sorted(members - acted):
            k = after(t)
            if k is not None:
                parts.setdefault(k, []).append(t)
        if len(parts) < 2:
            continue
        sized = sorted(((_dets_of_tracklets(st, tls), k, tls) for k, tls in parts.items()),
                       key=lambda x: (-x[0], str(x[1])))
        rem = sized[0][2][0]
        for n, k, tls in sized[1:]:
            out.append({"from": i, "tracklets": tls, "dets": n, "key": k, "remainder": rem,
                        "large": n >= config.EDIT_FALLOFF_LARGE_DETS})
    return out


def _falloff_notes(parts, done: bool) -> list[dict]:
    """The plain words for what fell off (a preview says what would): short parts per person in one note, each large
    part on its own ("Person 17 is now two people")."""
    notes = []
    stem = "edit.note.falloff" if done else "edit.note.falloff_would"
    by: dict = {}
    large: dict = {}
    for p in parts:
        if p["large"]:
            large.setdefault(p["from"], []).append(p)
    many = {i for i, ps in large.items() if len(ps) > 3}  # a person breaking into many large parts: ONE note
    for i in sorted(many, key=str):
        ps = large[i]
        notes.append({"code": f"{stem}_many", "values": {"identity": i, "parts": len(ps) + 1,
                                                          "dets": sum(p["dets"] for p in ps),
                                                          "biggest": max(p["dets"] for p in ps)}})
    for p in parts:
        if p["large"] and p["from"] in many:
            continue
        if p["large"]:
            notes.append({"code": f"{stem}_split", "values": {"identity": p["from"], "dets": p["dets"]}})
        else:
            x = by.setdefault(p["from"], {"identity": p["from"], "count": 0, "dets": 0})
            x["count"] += len(p["tracklets"])
            x["dets"] += p["dets"]
    notes += [{"code": stem, "values": v} for _, v in sorted(by.items())]
    return notes


def _plan_after(plan, before):
    """after(t) for a preview: the dry-run identity of the group a tracklet left in, else the person it stays in."""
    where = {int(t): int(g["identity"]) for g in (plan or {}).get("effect", {}).get("groups") or []
             for t in g["tracklets"]}
    home = {t: i for i, m in before.items() for t in m}
    return lambda t: where.get(int(t), ("stays", home.get(int(t))))


def commit(st: State, body, user: str, admin: bool = False, lang: str = "en") -> dict:
    """Apply the request as ONE answer and return at once; the follow-up of the groups it detached is computed
    afterwards (FollowUps: ``follow_up_pending``, ``GET edit/follow-up``). Raises EditError / Stale / NeedsAccept /
    NeedsChoice."""
    reqs, top = parse(body)
    from . import questions
    ms = {"start": time.perf_counter()}
    with _Answering(), st.lock:
        ms["locked"] = time.perf_counter()
        acts, unsure = translate(st, reqs)
        exclude = _excluded_groups(st, reqs)
        answer = None
        result_plan = None
        _checks_ready(st, acts)
        labels = _labels(st, reqs)
        acted = _acted(st, reqs)
        before = _before(st, acted)
        moved = _moved(st, reqs)
        e0 = st.epoch()
        held = _membership(st)  # where the answer changes hands: the re-check's focus
        if acts:
            accept = True if _verdicts_only(reqs) else top["accept"]
            answer = st.commit(_with_others(acts, top), user, accept=accept, give_way=top["give_way"] or None,
                               context=_context(st, top))
            result_plan = answer.plan
            exclude |= {int(st.tracklet_of[d]) for d in _excluded_dets(reqs) if 0 <= d < st.n_det} - {-1}
            # the parts of an acted-on tracklet that a cut made are acted on too
            acted |= {int(new) for old, new in answer.changes.get("cut") or [] if int(old) in acted}
        ms["committed"] = time.perf_counter()
        asked = []
        for r in unsure:
            asked += questions.record_unsure(st, user, top["prompt"], r)
        if answer is not None and top["prompt"]:  # context only: the prompt ends when its question is settled
            questions.prompt_touched(st, top["prompt"], user)
        fell, raised = [], []
        negative = same_time_negative(reqs)  # moves nothing: no fall-off, no fall-off prompt, no card (14.4)
        if answer is not None and not negative:
            fell = falloff(st, before, acted | _went(result_plan),
                           lambda t: st.identity_of(t) if st.has_tracklet(t) else None)
            if top["others"] is None:  # a page that showed "What happens to the others" decided them in view: what
                # became unassigned lands in Unassigned, not one "same person?" prompt each (docs/REDESIGN.md 15)
                raised = questions.raise_falloff(st, answer.answer, user, [
                    {"identity": p["key"], "from": st.identity_of(p["remainder"])} for p in fell])
        # the "Where do these go?" card: only what the person acted on (and left without a destination)
        groups = [g for g in detached_groups(st, answer, exclude) if set(g["tracklets"]) & acted] \
            if answer is not None and not negative else []
        out = present(st, result_plan, reqs, user, admin, done=True, unsure=unsure, lang=lang, labels=labels,
                      moved=moved, fell=fell)
        superseded = []
        for s in (answer.superseded if answer else []):
            row = st.evidence(int(s)) or {}
            superseded.append({"evidence": int(s), "author": row.get("author"), "ts": row.get("ts"),
                               "statement": row.get("kind")})
        items = [_blank_item(st, g) for g in groups]
        reply = {"answer": answer.answer if answer else None, "statements": list(answer.statements) if answer else [],
                 "superseded": superseded, "gave_way": (result_plan or {}).get("gave_way") or [],
                 "result": out["sentence"], "parts": out["parts"],
                 "effect": out["effect"], "machine": out["machine"], "follow_up": [], "follow_up_pending": False,
                 "asked": asked, "notes": out["notes"], "falloff": out["falloff"], "raised": raised,
                 "version": _version(st), "prompt": top["prompt"],
                 "others": _others_view(st, result_plan, fell, before, out, lang, done=True)}
        if top["others"] is not None and reply["others"]:  # decided in view: said in the unit of the decision, and
            # what became unassigned is in Unassigned (no "comes up as a question": no prompt was raised)
            reply["notes"] = [n for n in reply["notes"] if not n["code"].startswith("edit.note.falloff")] \
                + list(reply["others"]["summary"])
        if admin:
            reply["details"] = out.get("details")
    fu = FollowUps.of(st)
    if answer is not None:  # outside the state's lock: a background thread computes, inline mode computes here
        # the standing same-time rule on what the answer changed runs FIRST in the same follow-up job; the reply does
        # not wait for it (a big person's cut takes seconds): its line arrives with GET edit/follow-up (same_time)
        fu.submit(answer.answer, user, groups, items, same_time=e0, lang=lang, recheck=held)
        done = fu.get(answer.answer, admin)
        reply["follow_up"], reply["follow_up_pending"] = done["groups"], bool(done["groups"]) and done["pending"]
        _same_time_reply(reply, done)
        if not done["pending"]:
            reply["version"] = _version(st)
    reply["follow_ups_ready"] = fu.ready_for(user, admin, skip={reply["answer"]})
    _refill(st)
    if admin:  # where the time went (ms): waiting for the lock, the State commit, the rest
        t, s = time.perf_counter(), ms["start"]
        reply.setdefault("details", {})["ms"] = {
            "lock": round(1000 * (ms["locked"] - s), 1),
            "state": round(1000 * (ms.get("committed", ms["locked"]) - ms["locked"]), 1),
            "total": round(1000 * (t - s), 1)}
    return reply


def _same_time_reply(reply: dict, done: dict) -> None:
    """The same-time pass's part of a reply: done already (inline) -> its notes and raised prompts; else pending
    (``same_time_pending``: the page asks GET edit/follow-up and adds the line to the answer in Recent answers)."""
    stp = done.get("same_time") or {}
    reply["same_time_pending"] = bool(stp.get("pending"))
    # the re-check after the answer still running: its lines come the same way (``same_time_shown``: how many of the
    # job's notes this reply carries already)
    reply["recheck_pending"] = bool(done.get("recheck_pending"))
    reply["same_time_shown"] = 0
    if not stp.get("pending"):
        reply["notes"] = list(reply.get("notes") or []) + list(stp.get("notes") or [])
        reply["raised"] = list(reply.get("raised") or []) + list(stp.get("raised") or [])
        reply["same_time_shown"] = len(stp.get("notes") or [])


def _membership(st):
    from .grouping.recheck import membership
    return membership(st)


def same_time_pass(st: State, e0: int, lang: str = "en") -> dict:
    """The same-time rule (de2.sametime, docs/REDESIGN.md 14) on the identities changed since epoch e0 (the journal's
    record: also what a verdict or a noop belong touched), run by the follow-up job after an answer or undo. Machine
    links that now hold two people one camera shows at once are withdrawn as one machine un-link per person. Returns
    {notes: [edit.note.same_time], raised: [prompt ids], withdrawn: [{identity, evidence, links}], ms}."""
    from . import sametime
    started = time.perf_counter()
    out = {"notes": [], "raised": [], "withdrawn": [], "ms": 0.0}
    changed = st.changed_since(e0)
    if changed is not None and not changed:
        return out
    try:  # trims first: a few detections of a neighbour that conflict are cut out of their tracklet (grouping.trim)
        from .grouping import trim
        trim.enforce(st, changed)
    except Exception:
        log.exception("trims after an answer failed")
    try:
        rep = sametime.enforce(st, changed, author=sametime.AUTHOR)
    except Exception:  # the answer is saved; the rule runs again with the next pass over these people
        log.exception("same-time rule after an answer failed")
        rep = {"withdrawn": []}
    for w in rep["withdrawn"]:
        m = w["measurement"]
        out["notes"].append(_named(st, {"code": "edit.note.same_time", "values": {
            "identity": w["identity"], "links": len(w["links"]), "count": len(w["links"]), "camera": m["camera"],
            "t": m["t"], "time": clock(m["t"]), "instants": m["instants"]}}, lang, {}))
        out["raised"] += list(w["raised"])
        out["withdrawn"].append({"identity": w["identity"], "evidence": w["evidence"], "links": len(w["links"])})
    out["ms"] = round(1000 * (time.perf_counter() - started), 1)
    return out


def follow_up_of(st: State, answer_id, admin: bool = False) -> dict:
    """The follow-up of an answer: {answer, pending, groups, seconds}; an answer this process has no follow-up for
    (made before a restart, or nothing detached) has none: pending false, no groups."""
    answer_id = _opt_int(answer_id, "answer")
    row = st.evidence(answer_id) if answer_id is not None else None
    if row is None or row.get("answer") != answer_id:
        raise EditError("edit.unknown_answer", answer=answer_id)
    got = FollowUps.of(st).get(answer_id, admin)
    return got or {"answer": answer_id, "pending": False, "groups": [], "seconds": None}


def _refill(st) -> None:
    from .questions import Engine
    eng = st.derived.peek("questions.engine")
    if eng is not None:
        eng._refill()


def _answers_back(row: dict, restored) -> int:
    """How many earlier ANSWERS an undo brings back: the restored statements counted per equivalence set that gave way
    together (the answer's ``gave_way``; 12.9), so one answer said twice is one."""
    restored = {int(x) for x in restored}
    gw = (((row.get("result") or {}).get("answer") or {}).get("gave_way")) or []
    groups = [g for g in ({int(x) for x in g} & restored for g in gw) if g]
    inside = set().union(*groups) if groups else set()
    return len(groups) + len(restored - inside)


def undo(st: State, answer_id, user: str, admin: bool = False, lang: str = "en") -> dict:
    """Undo one answer (and the machine attaches of its follow-up, State.undo takes them along) in one step."""
    answer_id = _opt_int(answer_id, "answer")
    with _Answering(), st.lock:
        row = st.evidence(answer_id) if answer_id is not None else None
        if row is None or row.get("answer") != answer_id:
            raise EditError("edit.unknown_answer", answer=answer_id)
        if not admin and row["author"] != user:
            raise EditError("edit.not_yours", answer=answer_id, author=row["author"])
        e0 = st.epoch()
        a = st.undo(answer_id, user, context={"via": "edit"})
        FollowUps.of(st).cancel(answer_id)  # still computing: it is dropped (the guard would drop it too)
        from . import questions
        questions.answer_undone(st, answer_id)
        extra = (a.outcomes[0].changes if a.outcomes else {}) or {}
        restored = list(extra.get("restored") or [])
        reply = {"answer": a.answer, "undid": answer_id,
                 "prompt": ((row.get("payload") or {}).get("context") or {}).get("prompt"),
                 "result": {"code": "edit.result.undone" if a.plan["effect"]["dets"] or restored
                            else "edit.result.undone_plain", "values": {"dets": int(a.plan["effect"]["dets"]),
                                                                        "restored": _answers_back(row, restored),
                                                                        "count": _answers_back(row, restored)}},
                 "restored": [_statement_item(st, r, user) for r in (st.evidence(x) for x in restored) if r],
                 "rejoined": len(extra.get("rejoined") or []), "machine_undone": int(extra.get("followup_edges") or 0),
                 "version": _version(st), "notes": [], "raised": []}
    # an undo that brings machine links back across a measured conflict: the rule withdraws them again (R1), in the
    # follow-up job (the reply does not wait; GET edit/follow-up?answer=<the undo's id> carries its line)
    fu = FollowUps.of(st)
    fu.submit(a.answer, user, [], [], same_time=e0, lang=lang)
    _same_time_reply(reply, fu.get(a.answer, admin) or {})
    _refill(st)
    return reply


def undo_preview(st: State, answer_id, user: str, admin: bool = False) -> dict:
    """What Undo of one answer would do, from State.undo_preview (nothing changes): ``{answer, possible, sentence:
    {code, values}, why: {code, values} | null, restored, machine_undone}`` - ``possible`` false with the reason
    (``edit.undo_blocked``'s why, already undone, not yours) instead of an error."""
    answer_id = _opt_int(answer_id, "answer")
    with _Answering(), st.lock:
        row = st.evidence(answer_id) if answer_id is not None else None
        if row is None or row.get("answer") != answer_id:
            raise EditError("edit.unknown_answer", answer=answer_id)
        out = {"answer": answer_id, "possible": False, "sentence": None, "why": None, "restored": 0,
               "machine_undone": 0}
        if not admin and row["author"] != user:
            out["why"] = {"code": "edit.not_yours", "values": {"author": row["author"]}}
            return out
        try:
            plan = st.undo_preview(answer_id, user)
        except EditError as e:
            code = f"tools.undo_why.{e.values.get('why')}" if e.code == "edit.undo_blocked" and e.values.get("why") \
                else e.code
            out["why"] = {"code": code, "values": {}}
            return out
        dets = int(plan["effect"].get("dets") or 0)
        back = _answers_back(row, plan.get("restored") or [])
        out.update(possible=True, restored=back, machine_undone=len(plan.get("followups") or []),
                   sentence={"code": "edit.undo_would", "values": {"dets": dets, "restored": back, "count": back}})
    return out


def recent(st: State, user: str, limit: int = 8) -> dict:
    """This person's latest answers on this recording, newest first: ``{answers: [{answer, ts, in_force, said: [{code,
    values}], prompt}]}`` (``said``: what each statement said, as the log words it; the page shows the result sentence
    it got at the commit where it has it)."""
    limit = max(1, min(int(limit), 30))
    by: dict = {}
    for r in st.statements(sources=("human",), statuses=None, exclude_kinds=("undo",)):  # newest first
        if r["author"] != user or r.get("answer") is None:
            continue
        a = int(r["answer"])
        if a not in by:
            if len(by) >= limit:
                break
            by[a] = []
        by[a].append(r)
    out = []
    for a, stmts in by.items():
        stmts.sort(key=lambda s: s["id"])
        first = stmts[0]
        out.append({"answer": a, "ts": first["ts"], "in_force": not any(s["status"] == "retracted" for s in stmts),
                    "said": [describe_statement(s) for s in stmts][:3],
                    "prompt": ((first.get("payload") or {}).get("context") or {}).get("prompt")})
    return {"answers": out}


# --------------------------------------------------------------------------- the follow-up (detached groups)
def _geometry(st):
    """The recording's Geometry when it is built (seam; never builds it: nothing waits for the warm-up)."""
    return st.derived.peek("geometry")


def _attach(st, tracklet: int, exclude=()) -> list[dict]:
    """propose.attach of one tracklet, every candidate but those in `exclude` (seam)."""
    from . import propose
    return propose.attach(st, int(tracklet), limit=0, exclude=exclude)


def _links(st, identity: int) -> list[dict]:
    """propose.links of an identity (seam)."""
    from . import propose
    return propose.links(st, int(identity), limit=config.EDIT_ALTERNATIVES + 1)


def _said_apart(st, a: int, b: int) -> bool:
    try:
        return any(e["source"] == "human" for e in st.edges_between(int(a), int(b), "different"))
    except KeyError:
        return False


def group_candidates(st, group: dict) -> list[dict]:
    """Attach candidates of a group: propose.attach summed over its config.EDIT_GROUP_ATTACH_TRACKLETS largest
    tracklets, never measuring the group's own identity or one a person said it is not (left out):
    [{identity, score, n_compared, n_match, n_overlap, anchor}], best first."""
    me = int(group["identity"])
    apart = {int(x) for x in group.get("from") or [] if _said_apart(st, me, x)}
    ranked = sorted(group["tracklets"], key=lambda t: (-st.tracklet_summary(t)["n_clear"], t))
    agg: dict = {}
    for tl in ranked[:config.EDIT_GROUP_ATTACH_TRACKLETS]:
        pause_for_answers(st)
        for c in _attach(st, tl, {me} | apart):
            z = int(c["identity"])
            if z == me or z in apart:
                continue
            a = agg.setdefault(z, {"identity": z, "n_compared": 0, "n_match": 0, "n_overlap": 0, "anchor": None,
                                   "_best": -1})
            a["n_compared"] += int(c["n_compared"])
            a["n_match"] += int(c["n_match"])
            a["n_overlap"] += int(c.get("n_overlap") or 0)
            if c.get("anchor") and int(c["n_match"]) > a["_best"]:
                a["anchor"], a["_best"] = list(c["anchor"]), int(c["n_match"])
    out = []
    for z, a in agg.items():
        if _said_apart(st, me, z):
            continue
        a.pop("_best")
        a["score"] = round(a["n_match"] / max(a["n_compared"], 1), 4)
        out.append(a)
    out.sort(key=lambda x: (-x["n_match"], -x["score"], x["identity"]))
    return out


def detached_groups(st, answer, exclude=()) -> list[dict]:
    """The groups an answer detached that the follow-up looks after: [{identity, tracklets, from}] (under the lock)."""
    out = []
    with st.lock:
        for g in answer.detached or []:
            if not st.has_identity(g["identity"]) or set(g["tracklets"]) & set(exclude):
                continue
            out.append({"identity": int(g["identity"]),
                        "tracklets": sorted(int(t) for t in g["tracklets"] if st.has_tracklet(t)),
                        "from": [int(x) for x in g.get("from") or []]})
    return out


def _blank_item(st, g) -> dict:
    """What the page shows of a group at once: its tracklets, the suggestion still pending."""
    briefs = [_tracklet_brief(st, t, config.EDIT_GROUP_THUMBS) for t in g["tracklets"]]
    times = [b for b in briefs if b["t0"] >= 0]
    return {"group": g["identity"], "tracklets": briefs, "from": g["from"],
            "t0": min((b["t0"] for b in times), default=-1), "t1": max((b["t1"] for b in times), default=-1),
            "suggestion": None, "why": {"code": "edit.why.pending", "values": {}}, "alternatives": [], "auto": False,
            "pending": True}


def _suggest(st, g, item) -> tuple | None:
    """Fill a group's suggestion (WITHOUT the state's lock: the proposers take it for their short reads and
    triangulate outside it). Returns the decisive attach edge (a, b, score) or None."""
    from . import propose
    item.update(pending=False, suggestion=None, alternatives=[], auto=False)
    details: dict = {}
    item["details"] = details
    if _geometry(st) is None:
        item["why"] = {"code": "edit.why.not_ready", "values": {}}
        return None
    item["why"] = {"code": "edit.why.none", "values": {}}
    try:
        cands = group_candidates(st, g)
    except Exception:  # a proposer failing never fails the answer, which is already committed
        log.exception("attach failed for group %s", g["identity"])
        cands = []
    details["attach"] = cands
    cands = [c for c in cands if c["n_match"] > 0]  # a pose that matches at no moment is no suggestion
    if cands:
        best = cands[0]
        item["suggestion"] = _person_brief(st, best["identity"])
        item["why"] = {"code": "edit.why.attach", "values": {"instants": best["n_match"], "of": best["n_compared"]}}
        for c in cands[1:1 + config.EDIT_ALTERNATIVES]:
            alt = _person_brief(st, c["identity"])
            if alt:
                alt["why"] = {"code": "edit.why.attach", "values": {"instants": c["n_match"], "of": c["n_compared"]}}
                item["alternatives"].append(alt)
        if propose.decisive(cands) and best["anchor"]:
            return int(best["anchor"][0]), int(best["anchor"][1]), float(best["score"])
        return None
    try:
        found = [x for x in _links(st, g["identity"]) if not _said_apart(st, g["identity"], x["identity"])]
    except Exception:
        log.exception("links failed for group %s", g["identity"])
        found = []
    details["links"] = found
    for x in [x for x in found if (x.get("p") or 0) >= config.EDIT_LINK_MIN_P][:1 + config.EDIT_ALTERNATIVES]:
        why = x.get("why") or {}
        values = {k: why[k] for k in ("gap_s", "distance_m") if why.get(k) is not None}
        code = "edit.why.link_same_time" if why.get("same_time") else \
            "edit.why.link" if "distance_m" in values else "edit.why.link_gap"
        brief = _person_brief(st, x["identity"])
        if brief is None:
            continue
        if item["suggestion"] is None:
            item["suggestion"], item["why"] = brief, {"code": code, "values": values}
        else:
            brief["why"] = {"code": code, "values": values}
            item["alternatives"].append(brief)
    return None


def _public(item: dict, admin: bool) -> dict:
    out = {k: v for k, v in item.items() if k != "details"}
    if admin and "details" in item:
        out["details"] = item["details"]
    return out


class FollowUps:
    """The follow-up of the answers of one State, computed AFTER the commit (``commit`` returns at once with the
    groups and ``pending``): one background thread per recording takes the answers in order. Before the machine's
    decisive attach is committed (``add_machine_edges('attach', ..., follows=answer)``, so that undo takes it) the
    guard checks, under the state's lock, that the answer is in force, that each group is still exactly what it was
    and that no operation since the computation began touched the group or the identities suggested; a group that
    changed is dropped (``why: edit.why.changed``), one whose surroundings changed is computed again (at most
    ``config.EDIT_FOLLOWUP_RETRIES`` times, then shown without the machine's attach). ``FollowUps.background =
    False`` computes inline (tests)."""

    background = True

    def __init__(self, st: State):
        self.st = st
        self._lock = threading.Lock()
        self._results: "OrderedDict[int, dict]" = OrderedDict()  # the answers' follow-ups (results, not derived state)
        self._queue: "queue.Queue" = queue.Queue()
        self._thread: threading.Thread | None = None
        self.timings: deque = deque(maxlen=2000)  # seconds from commit to suggestion

    @classmethod
    def of(cls, st: State) -> "FollowUps":
        return st.derived.object("edits.followups", lambda: cls(st))

    def close(self) -> None:
        pass

    def _touched_after(self, epoch: int) -> tuple[set, bool]:
        """(identities the State recorded as changed since `epoch`, everything changed) - under the State's lock."""
        changed = self.st.changed_since(epoch)
        return (set(), True) if changed is None else (changed, False)

    def submit(self, answer: int, user: str, groups: list[dict], items: list[dict], same_time: int | None = None,
               lang: str = "en", recheck=None) -> dict:
        """``same_time``: the epoch before the answer: the same-time pass (same_time_pass) runs first in the job, its
        result in ``res['same_time']`` ({pending, notes, raised, withdrawn}). ``recheck``: each tracklet's identity
        before the answer (``recheck.membership``; an answer, not an undo):
        the re-check (grouping/recheck.py) runs last, after the same-time result and the groups' suggestions are out
        (``recheck_pending`` meanwhile); its notes are added to the same-time ones."""
        res = {"answer": int(answer), "user": user, "pending": bool(groups) or same_time is not None, "groups": items,
               "delivered": False, "started": time.perf_counter(), "cancelled": False,
               "same_time": {"pending": same_time is not None, "notes": [], "raised": [], "withdrawn": []},
               "same_time_epoch": same_time, "lang": lang, "recheck": recheck}
        with self._lock:
            self._results[int(answer)] = res
            while len(self._results) > config.EDIT_FOLLOWUP_KEPT:
                self._results.popitem(last=False)
        if not groups and same_time is None:
            return res
        # on the activity board from now on, queued behind earlier answers included, until the job ends (_work): the
        # page that made the answer says the server is still on it while it is there (activity.js), with no gap
        from . import activity
        tk = activity.task(self.st, "activity.followup.queued", answer=int(answer))
        with self._lock:
            res["stage"] = {"code": tk.code, "values": {}, "done": 0, "total": None}
        job = (int(answer), groups, res, tk)
        if not self.background:
            self._work(job)
            return res
        self._queue.put(job)
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name=f"de2-followup-{self.st.ws.dataset}",
                                                daemon=True)
                self._thread.start()
        return res

    def _loop(self) -> None:
        while True:
            try:
                job = self._queue.get(timeout=60)
            except queue.Empty:
                with self._lock:
                    if self._queue.empty():
                        self._thread = None
                        return
                continue
            try:
                self._work(job)
            except Exception:
                log.exception("follow-up of answer %s failed", job[0])
                with self._lock:
                    job[2]["pending"] = False
                    for item in job[2]["groups"]:
                        if item.get("pending"):
                            item.update(pending=False, why={"code": "edit.why.none", "values": {}})

    def cancel(self, answer: int) -> None:
        """The answer was undone (or replaced): its follow-up, if still pending, is dropped."""
        with self._lock:
            res = self._results.get(int(answer))
            if res is not None and res["pending"]:
                res["cancelled"] = True

    def _intact(self, g) -> bool:
        st = self.st
        return st.has_identity(g["identity"]) and sorted(st.tracklets_of(g["identity"])) == g["tracklets"]

    def _stage(self, res: dict, tk, code: str | None = None, done=None, total=None, **values) -> None:
        """The follow-up's current stage: on the activity board and in the result (GET edit/follow-up: ``stage``)."""
        tk.step(done, total, code=code, **values)
        with self._lock:
            res["stage"] = {"code": tk.code, "values": dict(tk.values), "done": tk.done, "total": tk.total}

    def _recheck(self, answer: int, res: dict, groups: list[dict], tk) -> None:
        """The re-check after the answer (grouping/recheck.py) on what the answer, its trims, the same-time rule and
        the follow-up's attaches changed, when the answer is still in force; then trims and the same-time rule again
        on what it joined. Its joins follow the answer (undo withdraws them). It runs after the same-time result and
        the groups' suggestions are out (the page does not wait for it): its ``edit.note.recheck`` lines are added to
        the same-time notes, and a group still unplaced that it joined to a person is shown as placed (``auto``)."""
        from .grouping import recheck
        st = self.st
        lang = res.get("lang") or "en"
        row = st.evidence(answer) or {}
        if row.get("status") not in ("applied", "noop"):
            return
        e1 = st.epoch()
        intact = [g for g in groups if self._intact(g)]

        def progress(code, done=None, total=None, **values):
            self._stage(res, tk, code, done, total, **values)

        try:
            rep = recheck.run(st, st.changed_since(res["same_time_epoch"]), follows=int(answer), before=res["recheck"],
                              progress=progress)
        except Exception:
            log.exception("re-check after answer %s failed", answer)
            return
        res["recheck"] = None  # the snapshot is not kept
        res["recheck_report"] = {k: rep.get(k) for k in ("rounds", "committed", "focus_s", "ms", "skipped")}
        log.info("re-check after answer %s: %s", answer, res["recheck_report"])
        if not rep["joined"]:
            return
        notes, raised, withdrawn = [], [], []
        by_person: dict = {}
        for j in rep["joined"]:
            by_person.setdefault(j["identity"], []).extend(j["tracklets"])
        for ident, tls in sorted(by_person.items()):
            if st.has_identity(ident):
                notes.append(_named(st, {"code": "edit.note.recheck", "values": {
                    "identity": ident, "count": len(tls)}}, lang, {}))
        placed = {}
        for g in intact:  # a group the re-check put in a bigger person: all its tracklets in one, with others
            owners = {st.identity_of(t) for t in g["tracklets"]}
            now = owners.pop() if len(owners) == 1 else None
            if now is not None and len(st.tracklets_of(now)) > len(g["tracklets"]):
                placed[g["identity"]] = _person_brief(st, now)
        try:  # what it joined: the standing rules again (trims, same-time)
            again = same_time_pass(st, e1, lang)
            notes += again["notes"]
            raised += again["raised"]
            withdrawn += again["withdrawn"]
        except Exception:
            log.exception("same-time pass after the re-check of answer %s failed", answer)
        with self._lock:
            stp = res["same_time"]
            res["same_time"] = dict(stp, notes=list(stp.get("notes") or []) + notes,
                                    raised=list(stp.get("raised") or []) + raised,
                                    withdrawn=list(stp.get("withdrawn") or []) + withdrawn)
            for it in res["groups"]:
                brief = placed.get(it["group"])
                if brief is not None and not it.get("auto"):
                    it.update(pending=False, auto=True, alternatives=[], suggestion=brief,
                              why={"code": "edit.why.recheck", "values": {}})

    def _work(self, job) -> None:
        answer, groups, res, tk = job
        with tk:  # leaves the board however the job ends
            self._stage(res, tk, "activity.followup.same_time" if res.get("same_time_epoch") is not None
                        else "activity.followup.groups")
            self._work_in(answer, groups, res, tk)
        with self._lock:
            res["recheck_pending"] = False
            res["stage"] = None

    def _work_in(self, answer: int, groups: list[dict], res: dict, tk) -> None:
        st = self.st
        rechecking = res.get("recheck") is not None
        if res.get("same_time_epoch") is not None:
            self._stage(res, tk)
            try:
                got = same_time_pass(st, res["same_time_epoch"], res.get("lang") or "en")
            except Exception:
                log.exception("same-time pass of answer %s failed", answer)
                got = {"notes": [], "raised": [], "withdrawn": []}
            with self._lock:
                res["same_time"] = dict(got, pending=False)
                res["recheck_pending"] = rechecking and not res["cancelled"]
                if not groups:
                    res["pending"] = False
                    res["seconds"] = round(time.perf_counter() - res["started"], 3)
        items = {it["group"]: it for it in res["groups"]}
        todo = list(groups)
        if todo:
            self._stage(res, tk, "activity.followup.groups", 0, len(todo))
        for attempt in range(config.EDIT_FOLLOWUP_RETRIES + 1):
            if res["cancelled"] or not todo:
                break
            v0 = st.epoch()
            computed = []
            for k, g in enumerate(todo):
                item = dict(items[g["identity"]])
                if not self._intact(g):
                    computed.append((g, item, None, False))
                    continue
                computed.append((g, item, _suggest(st, g, item), True))
                self._stage(res, tk, done=k + 1)
            with st.lock:
                touched, reset = self._touched_after(v0)
                row = st.evidence(answer) or {}
                in_force = row.get("status") in ("applied", "noop") and not res["cancelled"]
                again, edges = [], []
                for g, item, edge, ok in computed:
                    involved = {g["identity"]} | {x["identity"] for x in [item.get("suggestion")] +
                                                  item.get("alternatives", []) if x}
                    if not in_force or not ok or not self._intact(g):
                        item.update(pending=False, suggestion=None, alternatives=[], auto=False,
                                    why={"code": "edit.why.changed", "values": {}})
                    elif (reset or involved & touched) and attempt < config.EDIT_FOLLOWUP_RETRIES:
                        again.append(g)
                        continue
                    elif edge is not None and not (reset or involved & touched):
                        edges.append((item, edge))
                    with self._lock:
                        items[g["identity"]].clear()
                        items[g["identity"]].update(item)
                if edges and in_force:
                    o = st.add_machine_edges("attach", [e for _, e in edges], author="machine",
                                             context={"after": int(answer)}, no_bridge=True, follows=int(answer))
                    bad = {(int(a), int(b)) for a, b, _s, _k in o.changes.get("skipped") or []}
                    for item, (a, b, _s) in edges:
                        auto = (a, b) not in bad and o.status in ("applied", "noop")
                        with self._lock:
                            target = items[item["group"]]
                            target["auto"] = auto
                            if auto:
                                t = st.tracklet_of_det(a)
                                now = st.identity_of(t) if t >= 0 else None
                                target["suggestion"] = _person_brief(st, now) or target["suggestion"]
            todo = again
        with self._lock:
            for it in res["groups"]:
                if it.get("pending"):
                    it.update(pending=False, why={"code": "edit.why.changed", "values": {}})
            res["pending"] = False
            res["seconds"] = round(time.perf_counter() - res["started"], 3)
            self.timings.append(res["seconds"])
        # the re-check last: the page has the same-time result and the suggestions already (recheck_pending)
        if rechecking and not res["cancelled"]:
            self._stage(res, tk, "activity.followup.recheck")
            self._recheck(answer, res, groups, tk)

    def get(self, answer: int, admin: bool = False) -> dict | None:
        with self._lock:
            res = self._results.get(int(answer))
            if res is None:
                return None
            if not res["pending"]:
                res["delivered"] = True
            stp = res.get("same_time") or {}
            return {"answer": res["answer"], "pending": res["pending"],
                    "groups": [_public(dict(it), admin) for it in res["groups"]], "seconds": res.get("seconds"),
                    "same_time": {k: stp.get(k) for k in ("pending", "notes", "raised", "withdrawn")},
                    "recheck_pending": bool(res.get("recheck_pending")),
                    "stage": dict(res["stage"], seconds=round(time.perf_counter() - res["started"], 1))
                    if res.get("stage") else None}

    def ready_for(self, user: str, admin: bool = False, skip=()) -> list[dict]:
        """Finished follow-ups of this user's answers not delivered yet (each delivered once)."""
        out = []
        with self._lock:
            for a, res in self._results.items():
                if res["user"] == user and not res["pending"] and not res["delivered"] and a not in skip \
                        and res["groups"]:
                    res["delivered"] = True
                    out.append({"answer": a, "pending": False, "seconds": res.get("seconds"),
                                "groups": [_public(dict(it), admin) for it in res["groups"]]})
        return out

    def wait(self, answer: int, timeout: float = 30.0) -> bool:
        """For tools and tests: wait until the follow-up of `answer` is done."""
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            with self._lock:
                res = self._results.get(int(answer))
                if res is None or not (res["pending"] or res.get("recheck_pending")):
                    return True
            time.sleep(0.01)
        return False


def _install_pause() -> None:
    from . import propose
    propose.PAUSE = pause_for_answers


_install_pause()


# --------------------------------------------------------------------------- reads for the tools
def _one_object_tracklets(st) -> set:
    """Tracklets holding seen detections of an 'one object all the way' statement in force."""
    with st.lock:
        out = set()
        for seen in st.one_object_marks().values():
            out |= {int(t) for t in np.unique(st.tracklet_of[np.asarray(seen, np.int64)]) if t >= 0}
        return out


def person_tracks(st, identity: int, per: int = config.EDIT_PERSON_SAMPLES) -> dict:
    """An identity as its tracks (containers) -> cameras -> tracklets, each tracklet with ``per`` usable detections
    evenly over its time. KeyError when the identity does not exist."""
    from .questions import _spread
    with st.lock:
        r = st.identity_summary(int(identity))
        one = _one_object_tracklets(st)
        members = st.tracklets_of(r["id"])
        in_track = set()
        tracks = []
        for tr in st.tracks_of(r["id"]):
            cams: dict = defaultdict(list)
            for t in tr["tracklets"]:
                in_track.add(t)
                s = st.tracklet_summary(t)
                cams[s["camera"]].append({"id": t, "t0": s["t0"], "t1": s["t1"], "n": s["n"], "n_ok": s["n_ok"],
                                          "n_clear": s["n_clear"], "one_person": t in one,
                                          "samples": dets_info(st, _samples(st, t, per))})
            tracks.append({"k": tr["k"], "t0": tr["t0"], "t1": tr["t1"], "n": sum(x["n"] for v in cams.values()
                                                                                for x in v),
                           "tracklets": len(tr["tracklets"]),
                           "cameras": [{"camera": c, "tracklets": sorted(v, key=lambda x: (x["t0"], x["id"]))}
                                       for c, v in sorted(cams.items())]})
        untimed = []
        for t in members:
            if t not in in_track:
                s = st.tracklet_summary(t)
                untimed.append({"id": t, "camera": s["camera"], "n": s["n"], "one_person": t in one,
                                "samples": dets_info(st, _samples(st, t, per))})
        dets = np.concatenate([np.asarray(st.dets_of(t), np.int64) for t in members] or [np.zeros(0, np.int64)])
        cameras = sorted({st.tracklet_summary(t)["camera"] for t in members})
        reps = _spread(st, dets, config.EDIT_PERSON_SAMPLES)
    return {"person": {"id": r["id"], "label": r["label"], "cls": r["cls"], "n": r["n"], "n_clear": r["n_clear"],
                       "t0": r["t0"], "t1": r["t1"], "tracklets": len(members), "cameras": cameras,
                       "reps": dets_info(st, reps)},
            "tracks": tracks, "untimed": untimed, "hz": config.SYNC_HZ, "version": _version(st)}


def statements_about(st, tracklets, user=None, include_superseded: bool = True, limit: int = 50,
                     raw: bool = False) -> list:
    """Earlier human statements whose seen detections lie in these tracklets now, newest first."""
    tls = np.asarray(sorted({int(t) for t in tracklets}), np.int64)
    states = ("applied", "noop", "superseded") if include_superseded else ("applied", "noop")
    with st.lock:
        rows = st.statements(HUMAN_SOURCES, states)
        tl_of = st.tracklet_of
        out = []
        for row in rows:
            d = np.asarray([x for x in seen_of(row) if 0 <= x < st.n_det], np.int64)
            if len(d) and np.isin(tl_of[d], tls).any():
                out.append(row if raw else _statement_item(st, row, user))
                if len(out) >= limit:
                    break
    return out


def machine_reasons(st, tracklet: int, admin: bool = False) -> dict:
    """Why the machine put a tracklet where it is: its active machine links within its identity, in plain words,
    and how many statements by people hold it there. KeyError when the tracklet does not exist."""
    with st.lock:
        t = int(tracklet)
        s = st.tracklet_summary(t)
        me = st.identity_of(t)
        links, human = [], set()
        for e in st.edges_of_tracklet(t, active=True, kind="same"):
            o = e["other"]
            if me is None or st.identity_of(o) != me:
                continue
            if e["source"] == "human":
                human.add(e["evidence"])
                continue
            mine, theirs = (e["a"], e["b"]) if e["ta"] == t else (e["b"], e["a"])
            other = st.tracklet_summary(o)
            item = {"sentence": {"code": RULE_REASONS.get(e["source"], "edit.reason.machine"),
                                 "values": {"camera": other["camera"], "t": int(st.det["t"][theirs]),
                                            "time": clock(int(st.det["t"][theirs]))}},
                    "other": {"tracklet": o, "camera": other["camera"], "t0": other["t0"], "t1": other["t1"]},
                    "dets": dets_info(st, [mine, theirs])}
            if admin:
                item["details"] = {"rule": e["source"], "score": e["score"], "edge": e["id"],
                                   "evidence": e["evidence"]}
            links.append(item)
    return {"tracklet": t, "camera": s["camera"], "identity": me, "machine": links,
            "people": {"code": "edit.reason.people", "values": {"count": len(human)}} if human else None}


def someone_else(st, det: int) -> dict:
    """"Someone else" on one image: its tracklet, and whether the page opens Split first (a long tracklet), with
    where it likeliest changes person."""
    with st.lock:
        det = int(det)
        if not 0 <= det < st.n_det or int(st.tracklet_of[det]) < 0:
            raise EditError("edit.no_tracklet", det=det)
        t = int(st.tracklet_of[det])
        s = st.tracklet_summary(t)
        out = {"det": det, "tracklet": t, "identity": s["identity"], "camera": s["camera"], "t0": s["t0"],
               "t1": s["t1"], "n": s["n"], "split_first": s["n"] >= config.EDIT_SPLIT_FIRST_DETS, "at": None,
               "reasons": []}
    if out["split_first"]:
        ranked = split_suggest(st, [t])
        if ranked:
            out["at"], out["reasons"] = ranked[0]["at"], timed_reasons(ranked[0]["reasons"])
    return out


def timed_reasons(reasons) -> list[dict]:
    """suspects' reasons ({code, values: {t}}) with the instant also as m:ss.s (``time``)."""
    return [{"code": r["code"], "values": {**r["values"], **({"time": clock(r["values"]["t"])}
                                                            if r["values"].get("t") is not None else {})}}
            for r in reasons]


def split_suggest(st, tracklets, admin: bool = False) -> list[dict]:
    """The tracklets of a selection, the likeliest to change person first, each with where (``at``: a detection)
    and the reasons in words (de2.suspects.switch_rank)."""
    from . import suspects
    ids = [int(t) for t in tracklets][:config.EDIT_MAX_TARGETS]
    ranked = suspects.switch_rank(st, ids)
    out = []
    with st.lock:
        for k, r in enumerate(ranked):
            try:
                s = st.tracklet_summary(r["tracklet"])
            except KeyError:
                continue
            d = st.dets_of(r["tracklet"])
            at = int(d[r["at"]]) if r["at"] is not None and r["at"] < len(d) else None
            item = {"tracklet": s["id"], "camera": s["camera"], "t0": s["t0"], "t1": s["t1"], "n": s["n"],
                    "identity": s["identity"], "thumbs": dets_info(st, _samples(st, s["id"], 3)), "at": at,
                    "at_t": int(st.det["t"][at]) if at is not None else None, "reasons": timed_reasons(r["reasons"]),
                    "suggested": k == 0 and bool(r["reasons"])}
            if admin:
                item["score"] = r["score"]
            out.append(item)
    return out


def new_answer_key() -> str:
    """A key unique to one answer (asked rows are per answer, never overwritten in place)."""
    return uuid.uuid4().hex[:12]

"""Tasks stage: the smallest useful set of human questions for the open unknowns.

One task per unknown, capped per round: answers are applied as constraints and the next round usually resolves
many of the remaining unknowns by itself (a confirmed link removes competitors elsewhere), so asking everything
up front would waste human time on questions that are about to answer themselves.

**Head first** (``RECIPE["task_phases"]``, ``experiments/head_first/REPORT.md``). Every unknown carries how many
head detections - clear views of people seen by 2+ cameras - it puts at stake (``solve/head.py``). While the
head is not settled the round is in the *head phase*: its questions are the head questions (who a long track
is: identity links of long fragments, swaps between long identities, held answers, continuity questions inside
head tracks), largest stake first, plus a small share of everything else so that nothing starves. The *tail
phase* is the behaviour before this rule: a fixed budget per task type, largest label volume first. The phase
and why are recorded every round and shown to the reviewer. Tail unknowns stay open in the ledger; they wait.
Which question is asked first changes no label.

Single-camera triage questions the recording has shown to have one answer are closed by rule, with an audit
(``tasks/triage_rule.py``). A cross-camera match whose only candidate has strong pose evidence is shown with
that candidate pre-selected (``preselected``).

A question that a human already answered "unsure" is not asked again with the same
evidence (golden-set learning: resending an unclear page teaches nothing); it stays an
open unknown, marked as needing different evidence.
"""

from __future__ import annotations

import json

from ..config import RECIPE
from ..engine import Context, StageResult
from ..store import parse_det_key
from ..taxonomy import KINDS, TASK_TYPES

# Tail phase (and every round before the head measure existed): new tasks per round and type.
ROUND_BUDGET = {"cross_view_match": 40, "reidentify": 40, "detection_triage": 25, "pose_ownership": 15,
                "swap_check": 30, "answer_conflict": 20,
                "calibration_review": 10, "alignment_review": 10, "operator_decision": 10, "continuity": 20}
# Decisions about the input and the configuration: asked in every phase, with their own budget.
OPERATOR_TYPES = ("calibration_review", "alignment_review", "operator_decision")
# Asked in every phase with their own budget: those, and answers that contradict each other - there are few, and
# an answer a reviewer gave is held until each is answered. (As a head question it would wait whenever the
# round's head questions are already open as tasks: felix round 22 created none of its 10 for that reason.)
OWN_BUDGET_TYPES = (*OPERATOR_TYPES, "answer_conflict")
HEAD_PRIORITY = 1e7  # head phase: head questions come before every other task in the runner, largest stake first
PHASE_KEY, PHASE_HISTORY_KEY = "task_phase", "task_phase_history"
WAITING = {"unassigned": "single-camera pieces", "association": "cross-camera matches", "pose_ownership": "double poses",
           "identity_link": "short tracks", "identity_swap": "swap checks", "tracklet_purity": "continuity questions",
           "identity_conflict": "held answers", "answer_conflict": "contradicting answers"}
COLORS = ["magenta", "cyan", "yellow", "orange"]


def panel(context: Context, key: str, *, label: str = "", color: str = "green", context_view: bool = True) -> dict:
    camera, frame, _ = parse_det_key(key)
    box, _ = context.workspace.detections.lookup(key)
    return {"camera": camera, "frame": int(frame), "box": [float(v) for v in box[:4]], "highlight": [key],
            "others": True, "project": [], "label": label, "color": color, "context": context_view}


def time_text(context: Context, t: int | None) -> tuple[float | None, str]:
    if t is None:
        return None, ""
    seconds = t / 10.0
    return seconds, f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def text_key(name: str, **values) -> list:
    """A text's key and its values, so that the browser can say the text in the reader's language
    (``web/static/i18n_runner.js``). It is stored next to the English text of a field, as ``<field>_key``; the
    English text stays what an English reader and an older page see. A value may itself be a key."""
    return [name, values]


def base_payload(task_type: str, title: str, why: str, evidence: dict, seconds: float | None) -> dict:
    spec = TASK_TYPES[task_type]
    return {"ui": spec.ui, "title": title, "question": spec.question, "why": why, "evidence": evidence,
            "time_seconds": seconds}


def answers(payload: dict, mode: str, *, multiple: bool = False, more_candidates: int = 0, **texts: str) -> None:
    """What the person can answer, and what each answer will do (shown in the task's status line).

    mode       "match": is each candidate group the same person as the reference group;
               "person": is the reference a real person (no candidates);
               "duplicate": are the two poses one person (then: which pose is better) or two people.
    multiple   several candidates may be the same person
    more_candidates   candidates the engine holds back: "none of these" then does not close the question
    Every image can be flagged (taxonomy.IMAGE_FLAGS); the answer applies to the images that remain.
    """
    payload.update({"answer_model": 2, "mode": mode, "multiple": multiple, "single_choice": not multiple,
                    "allow_none": False, "more_candidates": int(more_candidates), "texts": texts})


def preselected(detail: dict) -> dict | None:
    """Is this cross-camera match in the evidence class whose answer has always been "the candidate"
    (``RECIPE["preselect"]["cross_view"]``)? Exactly one candidate - one tracked person, and none held back -
    found by projecting that person's 3D pose into the piece's camera, compared on at least ``min_frames``
    frames of which at least ``min_share`` match. Returns the class and its numbers, or None.

    This is the only place the class is tested. It answers nothing by itself: the screen shows the candidate
    as "same" and the reviewer confirms or changes it."""
    from .solve import merge_same_person

    recipe = RECIPE["preselect"]["cross_view"]
    candidates = merge_same_person(detail.get("candidates") or [])
    if not recipe.get("enabled") or len(candidates) != 1 or detail.get("more_candidates"):
        return None
    candidate = candidates[0]
    compared, matching = int(candidate.get("frames_compared") or 0), int(candidate.get("frames_matching") or 0)
    if candidate.get("evidence") != "projected 3D pose" or compared < int(recipe["min_frames"]) \
            or matching < float(recipe["min_share"]) * compared:
        return None
    return {"class": "cross_view_one_candidate_by_pose", "version": int(recipe["version"]),
            "frames_compared": compared, "frames_matching": matching,
            "why": f"the only candidate, found by projecting this person's 3D pose into the camera: {matching} of "
                   f"{compared} frames match (the class: at least {recipe['min_frames']} frames compared, at least "
                   f"{float(recipe['min_share']):.0%} matching). Reviewers have confirmed every question of this class "
                   "so far (92 of 92 on the first recording)",
            "why_key": text_key("task.preselect.why", matching=matching, compared=compared, frames=recipe["min_frames"],
                                share=f"{float(recipe['min_share']):.0%}")}


def association_task(context: Context, unknown: dict) -> tuple[str, dict]:
    from .solve import merge_same_person  # an unknown stored before the solve merged them: still one entry per track

    detail = unknown["detail"]
    seconds, clock = time_text(context, detail.get("t"))
    payload = base_payload(
        "cross_view_match", f"Who is this in {detail['camera']} at {clock}?",
        "Geometry alone could not decide: more than one tracked person is consistent with this detection, "
        "or its only match is not confirmed by the person's other views.",
        {"detections in this piece": detail["detections"], "candidates": len(merge_same_person(detail["candidates"]))}, seconds)
    payload["title_key"] = text_key("task.cross.title", camera=detail["camera"], clock=clock)
    payload["why_key"] = text_key("task.cross.why")
    payload["evidence_keys"] = {"detections in this piece": "task.ev.detectionsInPiece", "candidates": "task.ev.candidates"}
    payload["reference"] = {"id": "A", "caption": f"{detail['camera']} - the piece in question",
                            "caption_key": text_key("task.cross.ref", camera=detail["camera"]),
                            "panels": [panel(context, key, label="A") for key in detail["reference_keys"]]}
    payload["candidates"] = []
    for index, candidate in enumerate(merge_same_person(detail["candidates"])):
        letter = chr(ord("B") + index)
        facts = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in candidate.items()
                          if k in ("share_within_gate", "samples", "frames_matching", "frames_compared"))
        more = len(candidate.get("merged", ()))
        payload["candidates"].append({
            "id": letter, "track": candidate["identity"],
            "caption": f"person {candidate['identity']} ({candidate['evidence']}; {facts}"
                       + (f"; {more} more piece{'s' if more > 1 else ''} of this person's track" if more else "") + ")",
            "caption_key": text_key("task.cross.cand", id=candidate["identity"], evidence=candidate["evidence"], facts=facts,
                               more=text_key("task.cross.cand.more" if more > 1 else "task.cross.cand.more.1", n=more) if more else ""),
            "panels": [panel(context, key, label=letter, color=COLORS[index % len(COLORS)])
                       for key in candidate["keys"]],
            "keys": candidate["keys"], "component": candidate["component"],
            **({"components": candidate["components"]} if "components" in candidate else {})})
    payload["reference_keys"] = detail["reference_keys"]
    answers(payload, "match", more_candidates=detail.get("more_candidates", 0),
            same="{ref} is {ids}: this piece joins that person's track.",
            none_closed="{ref} is none of the tracked people shown: it stays a single-camera track of its own.",
            none_more="{ref} is none of these. The engine has {n} more candidate(s) and will ask about them next.")
    payload["texts"].update(same_key=text_key("task.cross.same"), none_closed_key=text_key("task.cross.noneClosed"),
                            none_more_key=text_key("task.cross.noneMore"))
    found = preselected(detail)
    if found is not None and payload["candidates"]:
        # The answer this evidence class has always had, set on the screen for the reviewer to confirm (Enter)
        # or change. The screen says so; the stored answer records whether the pre-selection was kept.
        payload["preselect"] = {**found, "candidates": {payload["candidates"][0]["id"]: "same"}}
    return "cross_view_match", payload


def unassigned_task(context: Context, unknown: dict) -> tuple[str, dict]:
    detail = unknown["detail"]
    if detail.get("policy") == "outside_coverage":
        payload = base_payload(
            "operator_decision", f"People outside the 3D-covered area in {detail['camera']}", detail["why"],
            {"pieces": detail["pieces"], "detections": detail["detections"]}, None)
        payload["question"] = ("These people are visible to this camera only, in a region no other camera covers. "
                               "How should the engine treat everyone seen only there?")
        payload["panels"] = [panel(context, key, label=str(index + 1)) for index, key in
                             enumerate(detail["reference_keys"])]
        payload["options"] = [
            {"value": "undeterminable", "label": "Out of scope", "hotkey": "1",
             "hint": "Not part of the labels (kept in the raw store); cannot be measured in 3D"},
            {"value": "single_view_tracks", "label": "Keep as single-camera tracks", "hotkey": "2",
             "hint": "Real people with 2D tracklets only; no 3D positions"},
            {"value": "review_individually", "label": "Ask me about each piece", "hotkey": "3",
             "hint": "Creates one triage question per piece"}]
        payload["policy"] = {"camera": detail["camera"], "kind": "outside_coverage"}
        payload["reference_keys"] = detail["reference_keys"]
        return "operator_decision", payload
    if detail.get("policy_question"):
        payload = base_payload(
            "operator_decision", f"Short single-camera fragments in {detail['camera']}", detail["why"],
            {"detections": detail["detections"]}, None)
        payload["question"] = ("These detections belong to no track and are too short to review one by one. "
                               "How should the engine treat them?")
        payload["panels"] = []
        payload["options"] = [
            {"value": "undeterminable", "label": "Leave out of tracks", "hotkey": "1",
             "hint": "Recorded as undeterminable: kept in the raw store, not part of any track"},
            {"value": "keep_open", "label": "Keep as open unknown", "hotkey": "2",
             "hint": "Do not close; later rounds or retrained models may attach them"}]
        payload["policy"] = {"camera": detail["camera"]}
        return "operator_decision", payload
    seconds, clock = time_text(context, detail.get("t"))
    payload = base_payload(
        "detection_triage", f"Unassigned track in {detail['camera']} at {clock}", detail["why"],
        {"detections in this piece": detail["detections"]}, seconds)
    payload["title_key"] = text_key("task.triage.title", camera=detail["camera"], clock=clock)
    payload["evidence_keys"] = {"detections in this piece": "task.ev.detectionsInPiece",
                                "consecutive pieces at the same place": "task.ev.piecesSamePlace"}
    payload["reference"] = {"id": "A", "caption": f"{detail['camera']} - seen by this camera only",
                            "caption_key": text_key("task.triage.ref", camera=detail["camera"]),
                            "panels": [panel(context, key, label="A") for key in detail["reference_keys"]]}
    # the answer applies to every piece of the chain, not only the crops shown
    payload.update({"candidates": [], "reference_keys": detail.get("member_keys") or detail["reference_keys"]})
    answers(payload, "person",
            person="A real person seen by this camera only: kept as a single-camera track, without 3D.",
            not_person="Not a person: these detections are taken out of every track (they stay in the raw store).")
    payload["texts"].update(person_key=text_key("task.triage.person"), not_person_key=text_key("task.triage.notPerson"))
    if detail.get("pieces", 1) > 1:
        payload["evidence"]["consecutive pieces at the same place"] = detail["pieces"]
    return "detection_triage", payload


def identity_task(context: Context, unknown: dict) -> tuple[str, dict]:
    detail = unknown["detail"]
    if detail.get("policy") == "short_identities":
        payload = base_payload("operator_decision", "Short 3D tracks without an established person", detail["why"],
                               {"tracks": detail["tracks"], "detections": detail["detections"]}, None)
        payload["question"] = ("These brief 3D tracks could not be tied to an earlier person. "
                               "How should the engine treat them?")
        payload["panels"] = [panel(context, key, label=str(index + 1)) for index, key in
                             enumerate(detail["reference_keys"])]
        payload["options"] = [
            {"value": "leave_unlinked", "label": "Leave as separate short tracks", "hotkey": "1",
             "hint": "Each stays a correct, brief track; no identity is assumed"},
            {"value": "review_individually", "label": "Ask me about each", "hotkey": "2",
             "hint": "One re-identification question per short track"}]
        payload["policy"] = {"kind": "short_identities"}
        return "operator_decision", payload
    seconds, clock = time_text(context, detail.get("t"))
    payload = base_payload(
        "reidentify", f"Person {detail['identity']} appears at {clock} - who are they?", detail["why"],
        {"earlier people who could have reached this spot": detail["feasible_candidates"],
         **({"shown first": "the likeliest: by distance for the time passed, and by appearance where both tracks "
                            "have clear views"} if any("score" in c for c in detail["candidates"]) else {})}, seconds)
    payload["title_key"] = text_key("task.reid.title", id=detail["identity"], clock=clock)
    payload["evidence_keys"] = {"earlier people who could have reached this spot": "task.ev.earlierPeople", "shown first": "task.ev.shownFirst"}
    payload["evidence_values"] = {"shown first": text_key("task.ev.shownFirst.value")}
    payload["reference"] = {"id": "A", "caption": f"person {detail['identity']}, just after appearing",
                            "caption_key": text_key("task.reid.ref", id=detail["identity"]),
                            "panels": [panel(context, key, label="A") for key in detail["reference_keys"]]}
    payload["candidates"] = []
    letter_of = {}
    for index, candidate in enumerate(detail["candidates"]):
        letter = chr(ord("B") + index)
        letter_of[candidate["component"]] = letter
        tracked, tracked_key = "", ""
        if candidate.get("tracked_t"):
            tracked = f", tracked {time_text(context, candidate['tracked_t'][0])[1]} to {time_text(context, candidate['tracked_t'][1])[1]}"
            tracked_key = text_key("task.reid.tracked", a=time_text(context, candidate["tracked_t"][0])[1],
                              b=time_text(context, candidate["tracked_t"][1])[1])
        looks, looks_key = "", ""
        if "score" in candidate or "similarity" in candidate:
            # What the order of the candidates rests on (solve/link_ranking.py): shown, never decisive.
            if candidate.get("similarity") is None:
                looks = "; appearance not compared (no clear view of both)"
                looks_key = text_key("task.reid.looks.none")
            else:
                evidence = candidate.get("appearance", 0)
                word = "alike" if evidence > 1 else "different" if evidence < -1 else "inconclusive"
                where = "same camera" if candidate.get("compared") == "same_camera" else "different cameras"
                looks = f"; appearance {word} ({candidate['similarity']:.2f}, {where})"
                looks_key = text_key("task.reid.looks", word=text_key({"alike": "task.reid.looks.alike", "different": "task.reid.looks.different",
                                               "inconclusive": "task.reid.looks.inconclusive"}[word]), similarity=f"{candidate['similarity']:.2f}",
                                where=text_key("task.reid.sameCamera" if where == "same camera" else "task.reid.otherCameras"))
        payload["candidates"].append({
            "id": letter, "track": candidate["identity"],
            # with the candidate's place in the order shown and in fast-reid's order (solve.note_both_orders):
            # the answer is stored with the task, so each answer measures both orders
            "ranking": {name: candidate[name] for name in ("score", "motion", "appearance", "similarity", "compared",
                                                           "speed_mps", "clear_views", "place", "ordered_by",
                                                           "place_general", "similarity_general") if name in candidate},
            "caption": f"person {candidate['identity']}, last seen {candidate['gap_s']} s earlier, "
                       f"{candidate['distance_m']} m away{looks}{tracked}"
                       + (" - the only one that fits once recovered positions are known" if candidate.get("proposed_after_recovery") else ""),
            "caption_key": text_key("task.reid.cand", id=candidate["identity"], gap=candidate["gap_s"], distance=candidate["distance_m"],
                               looks=looks_key, tracked=tracked_key,
                               recovered=text_key("task.reid.recovered") if candidate.get("proposed_after_recovery") else ""),
            "panels": [panel(context, key, label=letter, color=COLORS[index % len(COLORS)])
                       for key in candidate["keys"]],
            "keys": candidate["keys"], "component": candidate["component"]})
    # Several candidates can be the same person (a track that broke more than once). Only two candidates that
    # are measured at the same time in different places exclude each other.
    # (The name is historic: marking both is allowed. It contradicts the tracks, and the screen says so.)
    payload["cannot_both"] = [
        {"ids": [letter_of[a], letter_of[b]],
         "why": f"they are tracked at the same time for {pair['seconds']} s, {pair['distance_m']} m apart: two people"}
        for pair in detail.get("cannot_both", []) for a, b in [pair["components"]] if a in letter_of and b in letter_of]
    # the reasons by key, entry for entry (a list of its own: the entries above stay as they always were)
    payload["cannot_both_keys"] = [
        text_key("task.reid.cannotBoth", seconds=pair["seconds"], distance=pair["distance_m"])
        for pair in detail.get("cannot_both", []) for a, b in [pair["components"]] if a in letter_of and b in letter_of]
    payload["reference_keys"] = detail["reference_keys"]
    answers(payload, "match", multiple=True,
            more_candidates=max(0, int(detail.get("feasible_candidates", 0)) - len(payload["candidates"])),
            same="{ref} is the same person as {ids}: the tracks are joined.",
            none_closed="{ref} is none of the earlier people who could have been here: it stays a separate person.",
            none_more="{ref} is none of these. {n} more earlier people could have reached this spot; the engine "
                      "will ask about them next.")
    payload["texts"].update(same_key=text_key("task.reid.same"), none_closed_key=text_key("task.reid.noneClosed"),
                            none_more_key=text_key("task.reid.noneMore"))
    return "reidentify", payload


def conflict_task(context: Context, unknown: dict) -> tuple[str, dict]:
    """Answers made one person of two tracks that are tracked apart at the same time: which is it, at that time?

    Reference A: the images that were judged. B: the track A is part of (or was joined to), at the moment the
    two are apart. C: the track A was also said to be - that join is held - at the same moment."""
    detail = unknown["detail"]
    seconds, clock = time_text(context, detail.get("t"))
    title = f"Two tracks said to be one person are {detail['distance_m']} m apart at {clock}"
    payload = base_payload("reidentify", title, detail["why"],
                           {"tracked at the same time (s)": detail["seconds"], "distance apart (m)": detail["distance_m"]},
                           seconds)
    payload["question"] = ("Reference A was said to be the same person as both tracks, but at this moment the two are "
                           "tracked in different places. Which of them shows A's person here? One, neither, or both "
                           "(then one of the positions is wrong).")
    payload["title_key"] = text_key("task.apart.title", distance=detail["distance_m"], clock=clock)
    payload["question_key"] = text_key("task.apart.question")
    payload["evidence_keys"] = {"tracked at the same time (s)": "task.ev.sameTime", "distance apart (m)": "task.ev.distanceApart"}
    payload["reference"] = {"id": "A", "caption": "the images you judged", "caption_key": text_key("task.apart.ref"),
                            "panels": [panel(context, key, label="A") for key in detail["reference_keys"]]}
    said = {"joined": "the track A belongs to", "held": "the track A was also said to be; that join is held"}
    payload["candidates"] = []
    for index, candidate in enumerate(detail["candidates"]):
        letter = chr(ord("B") + index)
        payload["candidates"].append({
            "id": letter, "track": candidate["identity"],
            "caption": f"{said.get(candidate.get('state'), 'said to be A')} - at the moment they are apart",
            "caption_key": text_key({"joined": "task.apart.cand.joined", "held": "task.apart.cand.held"}.get(candidate.get("state"), "task.apart.cand.said")),
            "panels": [panel(context, key, label=letter, color=COLORS[index % len(COLORS)]) for key in candidate["keys"]],
            "keys": candidate["keys"], "component": candidate["component"],
            # where a person judged this track to be A's person: "not here" then means it changes person in between
            "judged_keys": list(candidate.get("judged_keys") or [])})
    if detail.get("said_same_keys"):
        payload["context_panels"] = [panel(context, key, label="said to be A", color=COLORS[1])
                                     for key in detail["said_same_keys"]]
    apart = f"they are tracked at this very moment, {detail['distance_m']} m apart"
    payload["cannot_both"] = [{"ids": ["B", "C"], "why": apart}]
    payload["cannot_both_keys"] = [text_key("task.apart.cannotBoth", distance=detail["distance_m"])]
    payload["reference_keys"] = detail["reference_keys"]
    payload["conflict"] = {"apart": apart}
    answers(payload, "match", multiple=True, more_candidates=0,
            same="{ref} is {ids} at this moment.",
            none_closed="{ref} is neither of them at this moment: both tracks show somebody else here, and each is "
                        "kept apart from {ref} at this time.")
    payload["texts"].update(same_key=text_key("task.apart.same"), none_closed_key=text_key("task.apart.noneClosed"))
    return "reidentify", payload


def contradiction_task(context: Context, unknown: dict) -> tuple[str, dict]:
    """Two answers contradict each other (``solve/contradiction.py``): which of the four statements is wrong?

    A, B: detections said to be one person (the held "same"). C, D: detections said to be different people (the
    "different" that stands). A and C lie in one track, B and D in the other. Where both answers name the same
    detection of a track it is shown once (C is A, or D is B) and that track cannot be what is wrong."""
    detail = unknown["detail"]
    if detail.get("not_askable"):
        raise ValueError(detail["not_askable"])
    groups, shared = detail["groups"], detail["shared"]
    c, d = "A" if shared["first"] else "C", "B" if shared["second"] else "D"
    seconds, clock = time_text(context, detail.get("t"))
    payload = base_payload("answer_conflict", f"Two answers contradict each other ({clock})", detail["why"],
                           {"detections in the two tracks": " and ".join(str(n) for n in detail["detections"])}, seconds)
    said_same = "one person detected twice" if detail["same"]["kind"] == "duplicate" else "the same person"
    said_different = ("a reviewer flagged an image as someone else" if detail["different"].get("flag") else
                      "the track was cut between them" if detail["different"]["kind"] == "split" else
                      "a reviewer said they are different people")
    tracks = [f"track {n}" if n is not None else "a single-camera piece" for n in detail["tracks"]]
    same_key = text_key("task.conflict.said.duplicate" if detail["same"]["kind"] == "duplicate" else "task.conflict.said.same")
    different_key = text_key("task.conflict.why.flag" if detail["different"].get("flag") else
                        "task.conflict.why.split" if detail["different"]["kind"] == "split" else "task.conflict.why.said")
    track_keys = [text_key("task.conflict.track", n=n) if n is not None else text_key("task.conflict.piece") for n in detail["tracks"]]
    payload["title_key"] = text_key("task.conflict.title", clock=clock)
    payload["evidence_keys"] = {"detections in the two tracks": "task.ev.detectionsTwoTracks"}
    if shared["first"] and shared["second"]:
        payload["question"] = (f"A and B were said to be {said_same} in one answer and different people in another "
                               f"({said_different}). Which is right?")
        payload["question_key"] = text_key("task.conflict.question.both", same=same_key, different=different_key)
    else:
        together = [f"{one} and {other} are in one track ({track})" for one, other, track, same in
                    (("A", "C", tracks[0], shared["first"]), ("B", "D", tracks[1], shared["second"])) if not same]
        payload["question"] = (f"A and B were said to be {said_same}. {c} and {d} were said to be different people "
                               f"({said_different}). But {' and '.join(together)}, so these cannot all be true. "
                               "Which one is wrong?")
        in_one = [text_key("task.conflict.together", one=one, other=other, track=track) for one, other, track, shared_here in
                  (("A", "C", track_keys[0], shared["first"]), ("B", "D", track_keys[1], shared["second"])) if not shared_here]
        payload["question_key"] = text_key("task.conflict.question", same=same_key, different=different_key, c=c, d=d,
                                      together=in_one[0] if len(in_one) == 1 else text_key("task.conflict.and", first=in_one[0], second=in_one[1]))

    def panels(letter: str, color: str) -> list[dict]:
        return [panel(context, key, label=letter, color=color) for key in groups[letter]]

    # One colour per track: A and C are drawn in the first, B and D in the second.
    rows = [{"caption": f"Said to be {said_same}", "caption_key": text_key("task.conflict.rowSame", same=same_key),
             "panels": panels("A", COLORS[0]) + panels("B", COLORS[1])}]
    if not (shared["first"] and shared["second"]):
        rows.append({"caption": "Said to be different people",
                     "panels": ([] if shared["first"] else panels("C", COLORS[0])) + ([] if shared["second"] else panels("D", COLORS[1]))})
        if shared["first"] or shared["second"]:
            rows[-1]["caption"] += f" ({c} and {d})"
        rows[-1]["caption_key"] = text_key("task.conflict.rowDifferent", who=text_key("task.conflict.rowWho", c=c, d=d) if shared["first"] or shared["second"] else "")
    payload["panel_groups"] = rows
    payload["panels"] = [figure for row in rows for figure in row["panels"]]
    payload["options"] = [
        {"value": "same_wrong", "hotkey": "1", "label": "A and B are different people",
         "hint": "The answer 'same' was wrong: it is withdrawn and the two are kept apart.",
         "label_key": text_key("task.conflict.opt.sameWrong"), "hint_key": text_key("task.conflict.opt.sameWrong.hint")},
        {"value": "different_wrong", "hotkey": "2", "label": f"{c} and {d} are the same person",
         "hint": "The answer 'different' was wrong: it is withdrawn and the two are joined.",
         "label_key": text_key("task.conflict.opt.differentWrong", c=c, d=d), "hint_key": text_key("task.conflict.opt.differentWrong.hint")}]
    if not shared["first"]:
        payload["options"].append(
            {"value": "first_mixed", "hotkey": "3", "label": "A and C are different people",
             "hint": f"Both answers were right: {tracks[0]} holds two people. They are kept apart.",
             "label_key": text_key("task.conflict.opt.mixed", one="A", other="C"), "hint_key": text_key("task.conflict.opt.mixed.hint", track=track_keys[0])})
    if not shared["second"]:
        payload["options"].append(
            {"value": "second_mixed", "hotkey": "4", "label": "B and D are different people",
             "hint": f"Both answers were right: {tracks[1]} holds two people. They are kept apart.",
             "label_key": text_key("task.conflict.opt.mixed", one="B", other="D"), "hint_key": text_key("task.conflict.opt.mixed.hint", track=track_keys[1])})
    payload["contradiction"] = {"groups": groups, "shared": shared, "same": detail["same"], "different": detail["different"]}
    payload["reference_keys"] = detail["keys"]
    return "answer_conflict", payload


def swap_task(context: Context, unknown: dict) -> tuple[str, dict]:
    detail = unknown["detail"]
    seconds, clock = time_text(context, detail.get("t"))
    a, b = detail["identity"], detail["other"]
    title = {"exchange": f"Tracks {a} and {b} exchanged places at {clock}",
             "ending": f"Track {b} ends next to person {a} at {clock}",
             "crossing": f"People {a} and {b} came very close at {clock}"}[detail["moment"]]
    payload = base_payload("swap_check", title, detail["why"],
                           {"closest distance (m)": detail.get("min_distance_m"), **{
                               key.replace("_", " "): value for key, value in detail["cues"].items() if value is not None}},
                           seconds)
    payload["question"] = (f"Reference A is person {a} just before. Which candidate shows the same person just "
                           "after? Both, if both show this person; neither, if neither does.")
    payload["title_key"] = text_key({"exchange": "task.swap.title.exchange", "ending": "task.swap.title.ending",
                                     "crossing": "task.swap.title.crossing"}[detail["moment"]], a=a, b=b, clock=clock)
    payload["question_key"] = text_key("task.swap.question", a=a)
    payload["reference"] = {"id": "A", "caption": f"person {a}, just before", "caption_key": text_key("task.swap.ref", a=a),
                            "panels": [panel(context, key, label="A") for key in detail["reference_keys"]]}
    payload["candidates"] = [{
        "id": "B", "track": a, "caption": f"labelled person {a} just after (no swap)", "keys": detail["after_a_keys"],
        "caption_key": text_key("task.swap.candStay", a=a), "if_same_key": text_key("task.swap.ifStay", a=a),
        "continuation": True, "if_same": f"No swap: track {a} stays on this person.",
        "panels": [panel(context, key, label="B", color=COLORS[0]) for key in detail["after_a_keys"]]}]
    if detail.get("after_b_keys"):
        payload["candidates"].append({
            "id": "C", "track": b, "caption": f"labelled person {b} just after (a swap if this is A)",
            "keys": detail["after_b_keys"],
            "if_same": f"A swap: this person continues under the label {b}; track {a} is cut at this moment.",
            "caption_key": text_key("task.swap.candOther", b=b), "if_same_key": text_key("task.swap.ifOther", a=a, b=b),
            "panels": [panel(context, key, label="C", color=COLORS[1]) for key in detail["after_b_keys"]]})
    if detail.get("before_b_keys"):
        payload["context_panels"] = [panel(context, key, label=f"person {b} before", color=COLORS[2])
                                     for key in detail["before_b_keys"]]
        # Asked only when A is both candidates: did track b show this person before the moment as well?
        payload["other_before"] = {"track": b, "keys": detail["before_b_keys"]}
    payload["reference_keys"] = detail["reference_keys"]
    answers(payload, "match", multiple=True,
            same="{ref} is {ids}.",
            none_closed=f"{{ref}} is neither: track {a} did not stay on this person and is cut at this moment.")
    payload["texts"].update(same_key=text_key("task.swap.same"), none_closed_key=text_key("task.swap.noneClosed", a=a))
    return "swap_check", payload


def ownership_task(context: Context, unknown: dict) -> tuple[str, dict]:
    detail = unknown["detail"]
    seconds, clock = time_text(context, detail.get("t"))
    first, second = detail["keys"]
    payload = base_payload("pose_ownership", f"One person or two? {detail['camera']} at {clock}", detail["why"],
                           {"frames where both appear": detail["frames_shared"],
                            "3D distance (in)": detail["median_distance_in"]}, seconds)
    payload["question"] = "Is pose B the same person as pose A (a duplicate detection), or someone else?"
    payload["title_key"] = text_key("task.own.title", camera=detail["camera"], clock=clock)
    payload["question_key"] = text_key("task.own.question")
    payload["evidence_keys"] = {"frames where both appear": "task.ev.framesBoth", "3D distance (in)": "task.ev.distance3d"}
    payload["reference"] = {"id": "A", "caption": "pose A", "caption_key": text_key("task.own.pose", id="A"),
                            "panels": [panel(context, first, label="A")]}
    payload["candidates"] = [{"id": "B", "caption": "pose B", "caption_key": text_key("task.own.pose", id="B"), "keys": [second], "track": None,
                              "panels": [panel(context, second, label="B", color="magenta")]}]
    payload["reference_keys"] = [first]
    answers(payload, "duplicate",
            same="One person with two poses: the better one is used, the other is kept as its duplicate.",
            different="Two people: the two poses are kept apart.")
    payload["texts"].update(same_key=text_key("task.own.same"), different_key=text_key("task.own.different"))
    return "pose_ownership", payload


def purity_task(context: Context, unknown: dict) -> tuple[str, dict]:
    """A reviewer said two crops of one single-camera tracklet show different people: where does it change?"""
    detail = unknown["detail"]
    seconds, clock = time_text(context, detail.get("t"))
    facts = {"detections in between": detail["detections"]}
    if detail.get("flagged_crop"):
        facts.update({"crop you flagged as someone else": detail["flagged_crop"],
                      "detections still in the track": detail["left_in_track"]})
    payload = base_payload("continuity", f"Where does this track change person? {detail['camera']} at {clock}",
                           detail["why"], facts, seconds)
    payload["title_key"] = text_key("task.purity.title", camera=detail["camera"], clock=clock)
    payload["evidence_keys"] = {"detections in between": "task.ev.between", "crop you flagged as someone else": "task.ev.flaggedCrop",
                                "detections still in the track": "task.ev.leftInTrack"}
    payload["panels"] = [panel(context, key, label=f"{index + 1} flagged" if key == detail.get("flagged_key") else str(index + 1))
                         for index, key in enumerate(detail["keys"])]
    payload["reference_keys"] = detail["keys"]
    return "continuity", payload


def flat_facts(detail: dict) -> dict:
    """Scalar facts of an unknown's detail (one level deep) for the evidence line."""
    facts = {}
    for key, value in detail.items():
        if isinstance(value, dict):
            facts.update({k: v for k, v in value.items() if isinstance(v, (int, float, str)) and v != ""})
        elif isinstance(value, (int, float, str)) and key not in ("explanation", "what_would_resolve"):
            facts[key] = value
    return facts


def calibration_task(context: Context, unknown: dict) -> tuple[str, dict]:
    detail = unknown["detail"]
    camera = detail.get("camera") or unknown["subject"].split(":", 1)[1]
    payload = base_payload("calibration_review", f"Calibration of {camera}",
                           detail.get("explanation") or "The camera view differs from the calibration capture.",
                           flat_facts(detail), None)
    payload["question"] = (f"{camera} appears to have moved since calibration. Which calibration should this "
                           "dataset use for it?")
    payload["panels"] = []
    hints = {"use_standard": "Accept the small shift as is",
             "use_corrected": "Apply the rotation measured by the mount check",
             "exclude_camera": "Do not use this camera for 3D"}
    options = detail.get("options") or list(hints)
    payload["options"] = []
    for index, option in enumerate(options):
        value = option["value"] if isinstance(option, dict) else option
        label = option.get("label") if isinstance(option, dict) else None
        payload["options"].append({"value": value, "label": label or value.replace("_", " ").capitalize(),
                                   "hint": hints.get(value, ""), "hotkey": str(index + 1)})
    payload["camera"] = camera
    return "calibration_review", payload


def alignment_task(context: Context, unknown: dict) -> tuple[str, dict]:
    detail = unknown["detail"]
    camera = detail.get("camera") or unknown["subject"].split(":")[1]
    payload = base_payload("operator_decision", f"Time alignment of {camera}",
                           detail.get("explanation") or "The machine alignment could not resolve this camera.",
                           {"reasons": "; ".join(detail.get("reasons", []))} if detail.get("reasons") else {}, None)
    payload["question"] = (f"{camera} has no confirmed time offset here. Review it in the data_management alignment "
                           "view (Recorded datasets > deep dive > Save as human-confirmed), or exclude the camera.")
    payload["panels"] = []
    payload["options"] = [
        {"value": "reviewed", "label": "I saved a human-confirmed alignment", "hotkey": "1",
         "hint": "The next round reads the app_review alignment set"},
        {"value": "exclude_camera", "label": "Exclude this camera for now", "hotkey": "2",
         "hint": "3D uses the remaining cameras; its detections stay single-view"}]
    payload["camera"] = camera
    return "operator_decision", payload


BUILDERS = {"association": association_task, "unassigned": unassigned_task, "identity_link": identity_task,
            "identity_conflict": conflict_task, "answer_conflict": contradiction_task,
            "pose_ownership": ownership_task, "calibration": calibration_task, "alignment": alignment_task,
            "identity_swap": swap_task, "tracklet_purity": purity_task}


def evidence_signature(payload: dict) -> str:
    keys = list(payload.get("reference_keys", []))
    for candidate in payload.get("candidates", []):
        keys.extend(candidate.get("keys", []))
    return json.dumps(sorted(keys))


def head_of(unknown: dict) -> dict:
    """The unknown's head detections at stake and its class, as the solve measured them (``solve/head.py``)."""
    return (unknown.get("detail") or {}).get("head") or {}


def unknown_info(unknown: dict, *, audit: bool = False, reopened: bool = False) -> dict:
    """What a task says about the unknown it asks about (``payload["unknown"]``)."""
    detail = unknown.get("detail") or {}
    info = {"id": unknown["id"], "kind": unknown["kind"], "subject": unknown["subject"],
            "meaning": KINDS[unknown["kind"]].meaning}
    if detail.get("image_choice"):
        info["image_choice"] = detail["image_choice"]
    if detail.get("head"):
        info["head"] = detail["head"]
    if detail.get("triage"):
        info["triage"] = detail["triage"]
    if audit:
        # An audit of the triage rule: the rule would have closed this question as "a person". The screen does
        # not show it, so that the answer is given as to any other question.
        from ..tasks import triage_rule

        info["audit"] = {"rule": triage_rule.RULE, "version": int(triage_rule.recipe()["version"]),
                         "expected": triage_rule.EXPECTED}
    if reopened:
        info["reopened"] = "closed by the triage rule, re-opened when the rule was suspended"
    return info


def decide_phase(head: dict | None, head_work: int, head_rounds: int, settings: dict) -> tuple[str, str]:
    """(phase, why): ``head`` while the head is being settled, else ``tail``.

    ``head``: the solve's head measure (None: the last solve ran before it existed). ``head_work``: head
    questions that are open as tasks or can be asked now. ``head_rounds``: earlier rounds of the head phase in
    which reviewer answers were applied."""
    if not settings.get("enabled"):
        return "tail", "phases are switched off (RECIPE task_phases.enabled)"
    if not head:
        return "tail", "the last solve did not measure the head (it ran before the measure existed)"
    covered, gate = float(head.get("settled_share") or 0.0), float(settings["coverage_gate"])
    if covered >= gate:
        return "tail", f"{covered:.0%} of the head detections are in settled identities (gate {gate:.0%})"
    if head_work <= 0:
        return "tail", (f"no head question is open or can be asked ({covered:.0%} of the head detections are in "
                        f"settled identities, gate {gate:.0%})")
    if head_rounds >= int(settings["max_head_rounds"]):
        return "tail", (f"{head_rounds} rounds of answers were spent in the head phase (limit "
                        f"{settings['max_head_rounds']}): the other questions no longer wait ({covered:.0%} of the head "
                        f"detections are in settled identities, gate {gate:.0%})")
    return "head", (f"{covered:.0%} of the head detections are in settled identities (gate {gate:.0%}); "
                    f"{head_work} head question(s) are open")


def choose(candidates: list[dict], phase: str, open_tasks: dict, settings: dict,
           budgets: dict[str, int] | None = None) -> tuple[list[dict], list[dict]]:
    """Which questions become tasks this round: (chosen, held back).

    ``candidates``: the open unknowns that can be asked and are not asked yet, in the ledger's order (largest
    label volume first): ``{"task_type", "kind", "class" (head | tail | policy), "n_head", "severity",
    "audit", "reopened" (rank or None)}`` (other keys are passed through). ``open_tasks``: tasks that are
    already open, ``{"by_type": {type: n}, "head": n, "other": n}``.

    Tail phase: ``budgets`` per task type, in the given order; questions the triage rule re-opened come first
    among theirs, nearest in evidence first. Head phase: ``round_tasks`` questions about people and tracks -
    head questions by head detections at stake, and ``tail_share`` of the round for the rest: re-opened
    questions first, then one of each type in turn. Operator decisions and contradicting answers
    (``OWN_BUDGET_TYPES``) keep their budgets in both phases.
    Audits of the triage rule are always asked, in both phases (they take a place of their budget where one is
    left): what the rule closed is vouched for only by their answers. Pure: the replay of earlier rounds calls
    it too."""
    budgets = dict(ROUND_BUDGET if budgets is None else budgets)
    left = {task_type: budget - int(open_tasks.get("by_type", {}).get(task_type, 0)) for task_type, budget in budgets.items()}
    audits = [item for item in candidates if item.get("audit")]
    candidates = [item for item in candidates if not item.get("audit")]
    chosen, held = list(audits), []

    def by_type_budget(items: list[dict]) -> None:
        for item in items:
            if left.get(item["task_type"], 0) > 0:
                left[item["task_type"]] -= 1
                chosen.append(item)
            else:
                held.append(item)

    def urgent_first(items: list[dict]) -> list[dict]:
        """Re-opened questions before the others (stable), nearest in evidence first."""
        return sorted(items, key=lambda item: (item.get("reopened") is None, item.get("reopened") or 0))

    if phase != "head":
        for item in audits:
            left[item["task_type"]] = left.get(item["task_type"], 0) - 1
        by_type_budget(urgent_first(candidates))
        return chosen, held
    by_type_budget([item for item in candidates if item["task_type"] in OWN_BUDGET_TYPES])
    people = [item for item in candidates if item["task_type"] not in OWN_BUDGET_TYPES]
    total = int(settings["round_tasks"])
    tail_budget = int(round(total * float(settings["tail_share"])))
    head_left = max((total - tail_budget) - int(open_tasks.get("head", 0)), 0)
    tail_left = max(tail_budget - int(open_tasks.get("other", 0)) - len(audits), 0)
    heads = sorted((item for item in people if item.get("class") == "head"),
                   key=lambda item: (-int(item.get("n_head") or 0), -float(item.get("severity") or 0)))
    chosen.extend(heads[:head_left])
    held.extend(heads[head_left:])
    others = [item for item in people if item.get("class") != "head"]
    first = urgent_first([item for item in others if item.get("reopened") is not None])
    queues: dict[str, list[dict]] = {}
    for item in others:
        if item.get("reopened") is None:
            queues.setdefault(item["task_type"], []).append(item)
    turn = []  # one of each type in turn, so that no kind of question starves
    while any(queues.values()):
        for task_type in list(queues):
            if queues[task_type]:
                turn.append(queues[task_type].pop(0))
    ordered = first + turn
    chosen.extend(ordered[:tail_left])
    held.extend(ordered[tail_left:])
    return chosen, held


def priority_of(unknown: dict, phase: str) -> float:
    """The order in the task runner: in the head phase head questions first, by head detections at stake."""
    info = head_of(unknown)
    if phase == "head" and info.get("class") == "head":
        return HEAD_PRIORITY + float(info.get("n_head") or 0)
    return float(unknown["severity"])


def phase_text(phase: str, waiting: dict[str, int]) -> str:
    """One line for the reviewer: what this round's questions are about and what waits."""
    count = sum(waiting.values())
    if phase != "head":
        return "Tail phase: every kind of question is asked." + (f" {count} more wait for a later round." if count else "")
    parts = ", ".join(f"{n} {WAITING.get(kind, kind)}" for kind, n in sorted(waiting.items(), key=lambda item: -item[1]) if n)
    return "Head phase: joining long tracks." + (f" {count} other questions wait ({parts})." if count else "")


def phase_status(db) -> dict | None:
    """The phase recorded by the last tasks stage (for the dashboard and the task runner)."""
    return db.get_meta(PHASE_KEY, None)


def _unsure(db) -> set[tuple[str, str]]:
    """Questions already answered "unsure" with identical evidence: (subject, evidence signature). Not repeated."""
    unsure = set()
    for task in db.tasks(status="applied"):
        answer = task["answer"] or {}
        values = list((answer.get("candidates") or {}).values()) + [answer.get("choice"), answer.get("verdict")]
        values += [flags.get("exclude") for flags in (answer.get("images") or {}).values() if isinstance(flags, dict)]
        if ("unsure" in values or "keep_open" in values) and "same" not in values:
            unsure.add((task["subject"], evidence_signature(task["payload"])))
    return unsure


def _open_counts(open_tasks: list[dict], by_subject: dict[str, dict]) -> dict:
    counts = {"by_type": {}, "head": 0, "other": 0}
    for task in open_tasks:
        counts["by_type"][task["type"]] = counts["by_type"].get(task["type"], 0) + 1
        if task["type"] not in OWN_BUDGET_TYPES:
            known = by_subject.get(task["subject"])
            info = head_of(known) if known is not None else (task["payload"].get("unknown") or {}).get("head") or {}
            counts["head" if info.get("class") == "head" else "other"] += 1
    return counts


def _builder(context: Context, rule: dict):
    def build(unknown: dict) -> tuple[str, dict]:
        task_type, payload = BUILDERS[unknown["kind"]](context, unknown)
        reopened = unknown["subject"] in rule["reopened"]
        payload["unknown"] = unknown_info(unknown, audit=unknown["subject"] in rule["audits"], reopened=reopened)
        if reopened:
            payload["evidence"]["re-opened"] = ("the triage rule had closed this as a person seen by one camera; the "
                                                "rule was suspended and its closure withdrawn")
        return task_type, payload
    return build


def top_up(workspace, *, keep=None, phase: str | None = None, skip_keep=()) -> tuple[dict[str, int], list[str]]:
    """Between rounds (``tasks/live.py``): as answers empty the queue, open the questions of the last solve that
    are not asked yet - held back by the round budget, or asked before and closed while an answer that has since
    been taken back stood - by the same budget and phase as the task stage (``choose``; the phase the last task
    stage recorded). The triage rule closes what it may first, as at a round. ``keep(task_type, subject,
    payload)``: what the live state says about a question (``live.settle``; None: open); a question it answers
    is not opened. A question a person skipped is not opened again here (the next round decides, as before).
    ``phase``: the phase now (``live.head_measure``: the head may have been settled since the last stage);
    ``skip_keep``: subjects ``keep`` is not asked about (disputed: the solve has the say).
    Returns (opened, by task type; subjects whose candidates are all ruled out while the solve holds more)."""
    from ..tasks import triage_rule

    db = workspace.db
    settings = RECIPE["task_phases"]
    phase = phase or (db.get_meta(PHASE_KEY, None) or {}).get("phase") or "tail"
    context = Context(workspace, db.current_round(), "tasks")
    open_unknowns = db.unknowns(status="open")
    by_subject = {unknown["subject"]: unknown for unknown in open_unknowns}
    counts = _open_counts(db.tasks(status="open"), by_subject)
    if phase == "head":
        room = int(settings["round_tasks"]) - counts["head"] - counts["other"]
        room += sum(max(ROUND_BUDGET.get(t, 0) - counts["by_type"].get(t, 0), 0) for t in OWN_BUDGET_TYPES)
    else:
        room = sum(max(budget - counts["by_type"].get(t, 0), 0) for t, budget in ROUND_BUDGET.items())
    if room <= 0:
        return {}, []
    rule = triage_rule.adopt(db, str(getattr(workspace, "dataset_id", "")), context.round,
                             [unknown for unknown in open_unknowns if unknown["kind"] == triage_rule.KIND])
    if rule["closed"]:
        open_unknowns = db.unknowns(status="open")
    build = _builder(context, rule)
    unsure = _unsure(db)
    asked = {task["subject"] for status in ("open", "answered", "skipped") for task in db.tasks(status=status)}
    candidates, starved = [], []
    for unknown in open_unknowns:
        if unknown["kind"] not in BUILDERS or unknown["subject"] in asked or (unknown.get("detail") or {}).get("not_askable"):
            continue
        try:
            task_type, payload = build(unknown)
        except (KeyError, IndexError, ValueError):
            continue
        if (unknown["subject"], evidence_signature(payload)) in unsure:
            continue
        found = keep(task_type, unknown["subject"], payload) if keep is not None and unknown["subject"] not in skip_keep else None
        if found is not None:
            if found[0] == "starved":
                starved.append(unknown["subject"])
            continue
        info = head_of(unknown)
        candidates.append({"unknown": unknown, "task_type": task_type, "payload": payload, "kind": unknown["kind"],
                           "class": info.get("class"), "n_head": int(info.get("n_head") or 0),
                           "severity": float(unknown["severity"]), "audit": unknown["subject"] in rule["audits"],
                           "reopened": rule["reopened"].get(unknown["subject"])})
    chosen, _held = choose(candidates, phase, counts, settings)
    opened: dict[str, int] = {}
    for item in chosen:
        unknown = item["unknown"]
        task_id = db.add_task(item["task_type"], unknown["subject"], item["payload"], priority=priority_of(unknown, phase),
                              round_number=context.round, unknown_ids=[unknown["id"]])
        if task_id is not None:
            opened[item["task_type"]] = opened.get(item["task_type"], 0) + 1
    if opened:
        db.log(f"live: {sum(opened.values())} question(s) opened as the queue emptied "
               f"({', '.join(f'{n} {t}' for t, n in opened.items())})", stage="tasks")
    return opened, starved


def _warn(context, message: str) -> None:
    log = getattr(context, "log", None)
    if log is not None:
        log(message, level="warning")


def run(context: Context) -> StageResult:
    from ..tasks import live, triage_rule

    db = context.db
    settings = RECIPE["task_phases"]
    unsure = _unsure(db)
    # Single-camera triage: what the rule may close is closed before anything is asked (tasks/triage_rule.py).
    rule = triage_rule.adopt(db, str(getattr(context.workspace, "dataset_id", "")), context.round,
                             db.unknowns(status="open", kind=triage_rule.KIND))
    created: dict[str, int] = {}
    skipped_unsure = failed = 0
    open_unknowns = db.unknowns(status="open")
    live_subjects = {unknown["subject"] for unknown in open_unknowns}
    # An open task whose unknown was resolved by the machine in the meantime is withdrawn.
    superseded = 0
    for task in db.tasks(status="open"):
        if task["subject"] not in live_subjects:
            db.set_task_status(task["id"], "superseded")
            superseded += 1
    by_subject = {unknown["subject"]: unknown for unknown in open_unknowns}
    build = _builder(context, rule)
    # What the answers given so far already answer is not asked (tasks/live.py; answers that wait count too)
    state_now, contested = None, set()
    if live.recipe().get("enabled"):
        try:
            state_now = live.Live.of(context.workspace)
            contested = live.disputed(db)  # re-reported by this solve after a closing between rounds: asked
        except Exception as exc:  # never a reason for a round to fail: everything is asked, as before
            _warn(context, f"live state not available, nothing is left out as already answered: {type(exc).__name__}: {exc}")
    settled_now = 0

    # Every open unknown that can be asked and is not asked yet, in the ledger's order (largest volume first).
    asked = {task["subject"] for status in ("open", "answered") for task in db.tasks(status=status)}
    candidates = []
    for unknown in open_unknowns:  # ordered by severity
        if unknown["kind"] not in BUILDERS or unknown["subject"] in asked or (unknown.get("detail") or {}).get("not_askable"):
            continue
        try:
            task_type, payload = build(unknown)
        except (KeyError, IndexError, ValueError) as exc:
            failed += 1
            context.log(f"could not build a task for {unknown['subject']}: {exc}", level="warning")
            continue
        if (unknown["subject"], evidence_signature(payload)) in unsure:
            skipped_unsure += 1
            continue
        if (state_now is not None and unknown["subject"] not in contested
                and live.settle(state_now, task_type, unknown["subject"], payload) is not None):
            settled_now += 1
            continue
        info = head_of(unknown)
        candidates.append({"unknown": unknown, "task_type": task_type, "payload": payload, "kind": unknown["kind"],
                           "class": info.get("class"), "n_head": int(info.get("n_head") or 0),
                           "severity": float(unknown["severity"]), "audit": unknown["subject"] in rule["audits"],
                           "reopened": rule["reopened"].get(unknown["subject"])})
    # The phase: head while the head is being settled (decide_phase).
    open_tasks = db.tasks(status="open")
    counts = _open_counts(open_tasks, by_subject)
    solve = db.latest_stage_run("solve", "done")
    head = (solve or {}).get("metrics", {}).get("head")
    history = [entry for entry in db.get_meta(PHASE_HISTORY_KEY, []) if entry.get("round") != context.round]
    head_rounds = sum(1 for entry in history if entry.get("phase") == "head" and entry.get("answers_applied"))
    # head questions still to be worked on: open, answered since this round started, or askable now
    pending = sum(1 for task in db.tasks(status="answered")
                  if head_of(by_subject.get(task["subject"]) or {}).get("class") == "head")
    head_work = counts["head"] + pending + sum(1 for item in candidates if item["class"] == "head")
    phase, why = decide_phase(head, head_work, head_rounds, settings)
    # An open task shows the question as the last solve states it: candidates, their track numbers and what
    # can be answered may have changed since the task was created. Answered tasks are never touched.
    refreshed = 0
    for task in open_tasks:
        unknown = by_subject.get(task["subject"])
        if unknown is None or unknown["kind"] not in BUILDERS:
            continue
        try:
            task_type, payload = build(unknown)
        except (KeyError, IndexError, ValueError):
            continue
        if task_type != task["type"]:
            continue
        priority = priority_of(unknown, phase)
        if (task["payload"].get("unknown") or {}).get("audit"):
            payload["unknown"]["audit"] = task["payload"]["unknown"]["audit"]  # once drawn as an audit, it stays one
        if json.dumps(payload, sort_keys=True) != json.dumps(task["payload"], sort_keys=True) or priority != task["priority"]:
            db.update_task(task["id"], payload, priority=priority)
            refreshed += 1
    chosen, held = choose(candidates, phase, counts, settings)
    classes: dict[str, int] = {}
    stake = 0
    for item in chosen:
        unknown = item["unknown"]
        task_id = db.add_task(item["task_type"], unknown["subject"], item["payload"], priority=priority_of(unknown, phase),
                              round_number=context.round, unknown_ids=[unknown["id"]])
        if task_id is not None:
            created[item["task_type"]] = created.get(item["task_type"], 0) + 1
            classes[item["class"] or "unclassified"] = classes.get(item["class"] or "unclassified", 0) + 1
            stake += item["n_head"]
    waiting: dict[str, int] = {}
    for item in held:
        waiting[item["kind"]] = waiting.get(item["kind"], 0) + 1
    total = sum(created.values())
    applied = int(db.query("SELECT COUNT(*) AS n FROM tasks WHERE applied_round = ?", (context.round,))[0]["n"])
    record = {"round": context.round, "phase": phase, "why": why, "text": phase_text(phase, waiting),
              "waiting": waiting, "waiting_total": len(held), "head_rounds": head_rounds,
              "max_head_rounds": int(settings["max_head_rounds"]), "coverage_gate": float(settings["coverage_gate"]),
              "settled_share": (head or {}).get("settled_share"), "created_by_class": classes,
              "head_detections_at_stake": stake, "answers_applied": applied}
    db.set_meta(PHASE_KEY, record)
    db.set_meta(PHASE_HISTORY_KEY, (history + [{name: record[name] for name in
                                                 ("round", "phase", "why", "answers_applied", "settled_share")}])[-200:])
    metrics = {"created": created, "created_total": total, "withdrawn": superseded, "refreshed": refreshed,
               "held_back_by_round_budget": len(held), "not_repeated_after_unsure": skipped_unsure,
               "already_answered": settled_now,
               "open_tasks": len(db.tasks(status="open")), "build_failures": failed,
               "phase": phase, "phase_why": why, "created_by_class": classes, "head_detections_at_stake": stake,
               "waiting_by_kind": waiting,
               "triage_rule": {"state": rule["state"], "closed": rule["closed"], "audits": len(rule["audits"]),
                               "left_to_people": rule["left"]}}
    message = (f"{phase} phase ({why}): {total} new tasks ({', '.join(f'{n} {t}' for t, n in created.items()) or 'none'}); "
               + (f"{refreshed} open tasks updated to the current solve; " if refreshed else "")
               + (f"the triage rule closed {rule['closed']} single-camera pieces; " if rule["closed"] else "")
               + f"{len(held)} unknowns held back for a later round")
    if state_now is not None:  # open questions that answers given meanwhile answer, and the round signal
        try:
            after = live.refresh(context.workspace, in_round=True, force=True)
            metrics["live"] = {"closed": len(after.get("closed") or []), "signal": after.get("signal")}
        except Exception as exc:
            _warn(context, f"live refresh failed: {type(exc).__name__}: {exc}")
    return StageResult(metrics=metrics, message=message)

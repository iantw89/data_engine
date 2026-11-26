"""Validate a human answer against the task's UI kind and payload.

Returns the cleaned answer or raises ``AnswerError`` whose message names every problem.
"Unsure" is always a legal, recorded answer and is never rejected.
"""

from __future__ import annotations

from typing import Any

VERDICTS = ("continuous", "break", "unclear")
REFERENCE_VALUES = ("same", "different", "unsure")
MAX_NOTES = 5000


class AnswerError(ValueError):
    pass


def _notes(answer: dict, problems: list[str]) -> str:
    notes = answer.get("notes", "")
    if notes is None:
        return ""
    if not isinstance(notes, str):
        problems.append("notes must be a string")
        return ""
    return notes[:MAX_NOTES]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


STRIP_MARKS = ("unclear", "not_person", "mixed")  # a crop taken out of the strip, and why


def strip_switches(answer: dict) -> list[int]:
    """Crop indices at which a different person starts. Answers given before several switches could be marked
    carry one, as ``first_different``."""
    if answer.get("verdict") != "break":
        return []
    switches = answer.get("switches")
    if switches is None:
        first = answer.get("first_different")
        switches = [first] if _is_int(first) else []
    return sorted({int(i) for i in switches if _is_int(i)})


def strip_segments(count: int, answer: dict) -> list[dict]:
    """The runs of crops between switches and the person each shows:
    ``{"start", "stop", "person", "said", "options"}``. The first run is person 1. A run after a switch is
    another person than the run before it. ``who`` can say more for a run from the third on: an earlier
    person's number (``said`` "back": the same person again) or "new" (none of the people seen before in the
    strip); without it (``said`` "switch") only the difference to the run before is stated. ``options``: the
    earlier people it could be."""
    who = answer.get("who") or {}
    bounds = [0, *strip_switches(answer), count]
    segments, following = [], 2
    for k, (start, stop) in enumerate(zip(bounds, bounds[1:])):
        earlier = list(dict.fromkeys(segment["person"] for segment in segments))
        options = [person for person in earlier if person != segments[-1]["person"]] if k >= 2 else []
        said = who.get(str(start), who.get(start))
        if k == 0:
            person, how = 1, "first"
        elif _is_int(said) and said in options:
            person, how = int(said), "back"
        else:
            person, how, following = following, "new" if said == "new" and k >= 2 else "switch", following + 1
        segments.append({"start": start, "stop": stop, "person": person, "said": how, "options": options})
    return segments


def _strip(payload: dict, answer: dict, problems: list[str]) -> dict:
    count = len(payload.get("panels") or [])
    verdict = answer.get("verdict")
    if verdict not in VERDICTS:
        problems.append(f"verdict must be one of {', '.join(VERDICTS)}")
    given = answer.get("switches")
    if given is not None and (not isinstance(given, list) or not all(_is_int(i) for i in given)):
        problems.append("switches must be a list of crop indices")
        given = []
    first = answer.get("first_different")
    switches = strip_switches({**answer, "switches": given})
    if verdict == "break":
        if not switches or not all(1 <= i < count for i in switches):
            problems.append(f"a break needs switches (or first_different) between 1 and {count - 1}: the index of each "
                            "crop at which a different person starts")
            switches = [i for i in switches if 1 <= i < count]
    elif first is not None or given:
        problems.append("first_different and switches must be empty unless the verdict is 'break'")
    marks = {}
    for name in STRIP_MARKS:
        indices = answer.get(name, [])
        if not isinstance(indices, list) or not all(_is_int(i) and 0 <= i < count for i in indices):
            problems.append(f"{name} must be a list of crop indices in 0..{count - 1}")
            indices = []
        marks[name] = sorted(set(indices))
    for a, b in (("unclear", "not_person"), ("unclear", "mixed"), ("not_person", "mixed")):
        if set(marks[a]) & set(marks[b]):
            problems.append(f"a crop can be {a} or {b}, not both")
    cleaned = {"verdict": verdict, "switches": switches if verdict == "break" else [],
               "first_different": switches[0] if verdict == "break" and switches else None}
    who = answer.get("who") or {}
    if not isinstance(who, dict):
        problems.append("who must be an object {switch index: an earlier person's number | 'new'}")
        who = {}
    cleaned_who = {}
    segments = {segment["start"]: segment for segment in strip_segments(count, {**cleaned, "who": who})}
    for key, value in who.items():
        segment = segments.get(int(key)) if str(key).lstrip("-").isdigit() else None
        if segment is None or segment["said"] == "first":
            problems.append(f"who: {key} is not a crop at which a different person starts")
        elif value == "new" and segment["options"]:
            cleaned_who[str(key)] = "new"
        elif _is_int(value) and value in segment["options"]:
            cleaned_who[str(key)] = int(value)
        elif value is not None and not (value == "new" and not segment["options"]):
            problems.append(f"who: the person at crop {int(key) + 1} can be one of {segment['options'] or 'nobody earlier'} "
                            f"or 'new' (got {value!r}); the person just before is a different one by definition")
    return {**cleaned, "who": cleaned_who, **marks, "notes": _notes(answer, problems)}


IMAGE_EXCLUSIONS = ("other_person", "mixed", "not_person", "unsure")
MODE_BY_TYPE_HINT = {"person": "detection_triage", "duplicate": "pose_ownership"}


def group_keys(payload: dict) -> dict[str, list[str]]:
    """Group id -> detection keys of the images shown in it (reference first)."""
    def keys(panels):
        return [panel["highlight"][0] for panel in panels or [] if panel.get("highlight")]
    groups = {}
    reference = payload.get("reference")
    if reference:
        groups[str(reference.get("id", "A"))] = keys(reference.get("panels"))
    for candidate in payload.get("candidates") or []:
        groups[str(candidate["id"])] = keys(candidate.get("panels")) or list(candidate.get("keys") or [])
    return groups


CONTEXT = "context"  # id of the group of comparison images (a swap check's "other person before")


def context_keys(payload: dict) -> list[str]:
    """Images shown for comparison only. They are one track too, so any of them can be flagged."""
    return [panel["highlight"][0] for panel in payload.get("context_panels") or [] if panel.get("highlight")]


def flag_groups(payload: dict) -> dict[str, list[str]]:
    """Every group whose images can be flagged: reference, candidates and the comparison images."""
    groups = group_keys(payload)
    context = context_keys(payload)
    if context:
        groups[CONTEXT] = context
    return groups


def answer_mode(payload: dict) -> str:
    if payload.get("mode"):
        return payload["mode"]
    if not payload.get("candidates"):
        return "person"
    return "match"


def other_before(payload: dict) -> dict | None:
    """Swap check: the other track just before the moment ({"track", "keys"}), shown for comparison. When the
    reference is both candidates, the answer also says whether that track showed this person before."""
    candidates = payload.get("candidates") or []
    if not any(candidate.get("continuation") for candidate in candidates):
        return None
    given = payload.get("other_before") or {}
    keys = list(given.get("keys") or []) or [panel["highlight"][0] for panel in payload.get("context_panels") or []
                                               if panel.get("highlight")]
    others = [candidate for candidate in candidates if not candidate.get("continuation")]
    if not keys or not others:
        return None
    return {"track": given.get("track", others[0].get("track")), "keys": keys, "id": str(others[0]["id"])}


def preselection(payload: dict) -> dict[str, str]:
    """Candidate id -> the answer the task shows pre-selected (``payload["preselect"]``); empty when none."""
    offered = (payload.get("preselect") or {}).get("candidates") or {}
    known = {str(candidate["id"]) for candidate in payload.get("candidates") or []}
    return {str(cid): value for cid, value in offered.items() if str(cid) in known and value in REFERENCE_VALUES}


def several_allowed(payload: dict) -> bool:
    """Several candidates can be the reference's person: a track that broke more than once (re-identification),
    or two tracks on one person (swap check; payloads built before that was allowed do not say so)."""
    if any(candidate.get("continuation") for candidate in payload.get("candidates") or []):
        return True
    return bool(payload.get("multiple", not payload.get("single_choice", True)))


def _groups(payload: dict, answer: dict, problems: list[str]) -> dict:
    """Answer model 2: flags on single images, then a verdict on what remains (taxonomy.IMAGE_FLAGS)."""
    groups = group_keys(payload)
    flagged = flag_groups(payload)
    reference_id = str((payload.get("reference") or {}).get("id", "A"))
    group_of = {key: gid for gid, keys in flagged.items() for key in keys}
    images = answer.get("images") or {}
    if not isinstance(images, dict):
        problems.append("images must be an object {detection key: {exclude, bad_pose}}")
        images = {}
    cleaned_images = {}
    for key, flags in images.items():
        if key not in group_of:
            problems.append(f"'{key}' is not an image of this task")
            continue
        flags = flags if isinstance(flags, dict) else {}
        exclude, bad_pose = flags.get("exclude"), flags.get("bad_pose", False)
        if exclude is not None and exclude not in IMAGE_EXCLUSIONS:
            problems.append(f"image flag must be one of {', '.join(IMAGE_EXCLUSIONS)} (got {exclude!r})")
            exclude = None
        if not isinstance(bad_pose, bool):
            problems.append("bad_pose must be true or false")
            bad_pose = False
        if exclude or bad_pose:
            cleaned_images[key] = {"exclude": exclude,
                                   "bad_pose": bool(bad_pose) and exclude in (None, "other_person", "unsure")}
    kept = {gid: [key for key in keys if not cleaned_images.get(key, {}).get("exclude")] for gid, keys in flagged.items()}
    for key, flags in cleaned_images.items():
        if flags["exclude"] == "other_person" and not kept[group_of[key]]:
            name = "the comparison images" if group_of[key] == CONTEXT else f"group {group_of[key]}"
            problems.append(f"'someone else' needs one image of {name} left to be the person the "
                            "others differ from; flag the others, or use 'not a person' / 'two people in one pose'")
            break
    mode = answer_mode(payload)
    reference_alive = bool(kept.get(reference_id)) if reference_id in groups else True
    candidates = [gid for gid in groups if gid != reference_id]
    values = answer.get("candidates") or {}
    if not isinstance(values, dict):
        problems.append("candidates must be an object {candidate id: same|different|unsure}")
        values = {}
    cleaned_values = {}
    for cid, value in values.items():
        if str(cid) not in candidates:
            problems.append(f"unknown candidate '{cid}'")
    for cid in candidates:
        value = values.get(cid)
        if reference_alive and kept[cid]:
            if value not in REFERENCE_VALUES:
                problems.append(f"candidate {cid} needs an answer: same, different or unsure")
            cleaned_values[cid] = value
        else:
            cleaned_values[cid] = None  # nothing left to compare: no answer is needed, and none is recorded
    same = [cid for cid, value in cleaned_values.items() if value == "same"]
    # Entries of one track (a task created before the engine merged them) are one person: "same" to both is one answer.
    track_of = {str(c["id"]): c.get("track") for c in payload.get("candidates") or []}
    people = {("track", track_of[cid]) if isinstance(track_of.get(cid), int) and track_of[cid] >= 0 else ("entry", cid)
              for cid in same}
    if len(people) > 1 and not several_allowed(payload):
        problems.append(f"only one candidate can be 'same' (got {', '.join(same)})")
    cleaned = {"images": cleaned_images, "candidates": cleaned_values, "notes": _notes(answer, problems)}
    offered = preselection(payload)
    if offered and answer.get("preselected"):
        # The screen showed these candidates pre-selected (stages/tasks.py: preselected). Recorded with the
        # answer, so that a confirmed pre-selection can be told from an answer nobody prompted: ``confirmed``
        # says whether every pre-selected value is the value that was sent.
        cleaned["preselected"] = {
            "class": payload["preselect"].get("class"), "version": payload["preselect"].get("version"), "offered": offered,
            "confirmed": all(cleaned_values.get(cid) == value for cid, value in offered.items())}
    # Two candidates the engine tracks at the same time in different places can both be the reference: the
    # person judges images, and a track can be wrong. The answer is taken and says what it contradicts.
    contradicts = [{"ids": [str(cid) for cid in pair["ids"]], "why": pair.get("why", "")}
                   for pair in payload.get("cannot_both") or [] if all(str(cid) in same for cid in pair["ids"])]
    if contradicts:
        cleaned["contradicts"] = contradicts
    other = other_before(payload)
    if other is not None:
        # Both tracks show the reference's person after the moment: was the other track this person before too?
        # ... asked only while an image of that track before the moment is left to judge.
        before = answer.get("other_before")
        asked = len(same) > 1 and any(not cleaned_images.get(key, {}).get("exclude") for key in other["keys"])
        if asked and before not in REFERENCE_VALUES:
            problems.append(f"{' and '.join(same)} are both the reference: say whether track {other['track']} showed "
                            "this person before the moment as well (other_before: same, different or unsure)")
        cleaned["other_before"] = before if asked else None
    if mode == "person":
        verdict = answer.get("verdict")
        if reference_alive and verdict not in ("person", "not_person", "unsure"):
            problems.append("verdict must be person, not_person or unsure")
        cleaned["verdict"] = verdict if reference_alive else None
    if mode == "duplicate":
        better = answer.get("better")
        if better is not None and str(better) not in (*groups, "equal"):
            problems.append(f"better must be one of {', '.join([*groups, 'equal'])}")
            better = None
        cleaned["better"] = str(better) if better is not None and same else None
    return cleaned


def _reference_candidates(payload: dict, answer: dict, problems: list[str]) -> dict:
    # Answers of model 1 (reference_ok / none_of_these / problems) are still understood: tasks answered
    # before the change keep their meaning.
    if not any(key in answer for key in ("reference_ok", "none_of_these", "problems")):
        return _groups(payload, answer, problems)
    candidates = {str(c["id"]): c for c in payload.get("candidates") or []}
    reference_id = str((payload.get("reference") or {}).get("id", "A"))
    reference_ok = answer.get("reference_ok", True)
    if not isinstance(reference_ok, bool):
        problems.append("reference_ok must be true or false")
        reference_ok = True
    values = answer.get("candidates", {})
    if not isinstance(values, dict):
        problems.append("candidates must be an object {candidate id: same|different|unsure}")
        values = {}
    for cid, value in values.items():
        if str(cid) not in candidates:
            problems.append(f"unknown candidate '{cid}'")
        elif value not in REFERENCE_VALUES:
            problems.append(f"candidate '{cid}' must be one of same, different, unsure (got {value!r})")
    none_of = answer.get("none_of_these", False)
    if not isinstance(none_of, bool):
        problems.append("none_of_these must be true or false")
        none_of = False
    if none_of and not payload.get("allow_none", True):
        problems.append("this task does not allow 'none of these'")
    if reference_ok:
        missing = [cid for cid in candidates if cid not in {str(k) for k in values}]
        if missing:
            problems.append(f"every candidate needs an explicit value; missing: {', '.join(missing)}")
        same = [cid for cid, v in values.items() if v == "same"]
        if payload.get("single_choice") and len(same) > 1:
            problems.append(f"only one candidate can be 'same' (got {', '.join(map(str, same))})")
        for pair in payload.get("cannot_both") or []:
            if all(str(cid) in {str(s) for s in same} for cid in pair["ids"]):
                problems.append(f"{' and '.join(map(str, pair['ids']))} cannot both be 'same': {pair['why']}")
        if none_of and same:
            problems.append("'none of these' contradicts a candidate marked 'same'")
    else:
        none_of = False
    problem_values = answer.get("problems", {})
    allowed = payload.get("problem_kinds")
    if not isinstance(problem_values, dict):
        problems.append("problems must be an object {candidate id: kind}")
        problem_values = {}
    for cid, kind in problem_values.items():
        if str(cid) not in candidates and str(cid) != reference_id:
            problems.append(f"problem given for unknown id '{cid}'")
        elif not isinstance(kind, str) or not kind:
            problems.append(f"problem kind for '{cid}' must be a non-empty string")
        elif allowed and kind not in allowed:
            problems.append(f"problem kind '{kind}' not allowed (use {', '.join(allowed)})")
    return {"reference_ok": reference_ok,
            "candidates": {str(k): v for k, v in values.items() if str(k) in candidates},
            "none_of_these": none_of, "problems": {str(k): v for k, v in problem_values.items()},
            "notes": _notes(answer, problems)}


def _decision(payload: dict, answer: dict, problems: list[str]) -> dict:
    allowed = [str(o["value"]) for o in payload.get("options") or []]
    choice = answer.get("choice")
    if choice != "unsure" and str(choice) not in allowed:
        problems.append(f"choice must be one of {', '.join(allowed + ['unsure'])}")
    return {"choice": choice, "notes": _notes(answer, problems)}


def _frame_picker(payload: dict, answer: dict, problems: list[str]) -> dict:
    allowed = [str(c["id"]) for c in payload.get("candidates") or []] + ["none", "unsure"]
    choice = answer.get("choice")
    if str(choice) not in allowed:
        problems.append(f"choice must be one of {', '.join(allowed)}")
    return {"choice": choice, "notes": _notes(answer, problems)}


def _cvat(payload: dict, answer: dict, problems: list[str]) -> dict:
    if answer.get("done") is not True:
        problems.append("a CVAT task is answered with {\"done\": true}")
    return {**{k: v for k, v in answer.items() if k != "notes"}, "done": True, "notes": _notes(answer, problems)}


def _cluster(payload: dict, answer: dict, problems: list[str]) -> dict:
    """Build a person (``tasks/cluster.py``): every candidate track is ruled ``in``, ``out`` or left (``unsure``);
    any crop shown - the person so far, a candidate's two crops, the crops of its popup - can be flagged like
    an image of answer model 2. A verdict is about the crops that are always on screen; "someone else" needs one
    of those left in its group to be the person the flagged crop differs from."""
    from ..tasks.cluster import VALUES, shown_groups

    groups = shown_groups(payload)
    group_of = {key: gid for gid, part in groups.items() for key in part["judged"] + part["more"]}
    images = answer.get("images") or {}
    if not isinstance(images, dict):
        problems.append("images must be an object {detection key: {exclude, bad_pose}}")
        images = {}
    cleaned_images = {}
    for key, flags in images.items():
        if key not in group_of:
            problems.append(f"'{key}' is not an image of this task")
            continue
        flags = flags if isinstance(flags, dict) else {}
        exclude, bad_pose = flags.get("exclude"), flags.get("bad_pose", False)
        if exclude is not None and exclude not in IMAGE_EXCLUSIONS:
            problems.append(f"image flag must be one of {', '.join(IMAGE_EXCLUSIONS)} (got {exclude!r})")
            exclude = None
        if not isinstance(bad_pose, bool):
            problems.append("bad_pose must be true or false")
            bad_pose = False
        if exclude or bad_pose:
            cleaned_images[key] = {"exclude": exclude,
                                   "bad_pose": bool(bad_pose) and exclude in (None, "other_person", "unsure")}
    for key, flags in cleaned_images.items():
        gid = group_of[key]
        if flags["exclude"] == "other_person" and not [k for k in groups[gid]["judged"] if not cleaned_images.get(k, {}).get("exclude")]:
            problems.append(f"'someone else' needs one of the crops of {gid} that are always shown left to be the "
                            "person the flagged crop differs from; use 'not a person' / 'two people in one pose', "
                            "or rule the track out")
            break
    values = answer.get("candidates") or {}
    if not isinstance(values, dict):
        problems.append("candidates must be an object {candidate id: in|out|unsure}")
        values = {}
    known = [str(candidate["id"]) for candidate in payload.get("candidates") or []]
    for cid, value in values.items():
        if str(cid) not in known:
            problems.append(f"unknown candidate '{cid}'")
        elif value is not None and value not in VALUES:
            problems.append(f"candidate {cid}: in, out or unsure (got {value!r})")
    cleaned_values = {cid: values.get(cid) if values.get(cid) in VALUES else "unsure" for cid in known}
    ruled_in = [cid for cid in known if cleaned_values[cid] == "in"]
    cleaned = {"images": cleaned_images, "candidates": cleaned_values, "notes": _notes(answer, problems)}
    # A decoy is tracked at the same time as the person: ruled in, it is recorded as said (one person is sometimes
    # tracked twice, and the solver holds a join that puts one person in two places) and counted here.
    decoys = [str(candidate["id"]) for candidate in payload.get("candidates") or [] if candidate.get("decoy")]
    if decoys:
        cleaned["decoys"] = {"shown": decoys, "ruled_in": [cid for cid in decoys if cid in ruled_in],
                             "ruled_out": [cid for cid in decoys if cleaned_values[cid] == "out"]}
    contradicts = [{"ids": [str(cid) for cid in pair["ids"]], "why": pair.get("why", "")}
                   for pair in payload.get("cannot_both") or [] if all(str(cid) in ruled_in for cid in pair["ids"])]
    if contradicts:
        cleaned["contradicts"] = contradicts
    return cleaned


VALIDATORS = {"strip": _strip, "reference_candidates": _reference_candidates, "decision": _decision,
              "frame_picker": _frame_picker, "cvat": _cvat, "cluster": _cluster}


# Task types whose candidates can all be the reference's person, whatever an older payload says: a cross-camera
# match was single-choice until 2026-11-25 (one person tracked twice in a camera, or a candidate group with a wrong
# image that once taken out shows the same person as another candidate). Open tasks built before then follow it too.
SEVERAL_SAME = ("cross_view_match",)


def validate_answer(ui: str, payload: dict, answer: Any, task_type: str | None = None) -> dict:
    if task_type in SEVERAL_SAME:
        payload = {**payload, "multiple": True, "single_choice": False}
    if ui not in VALIDATORS:
        raise AnswerError(f"unknown ui kind '{ui}'")
    if not isinstance(answer, dict):
        raise AnswerError("answer must be a JSON object")
    problems: list[str] = []
    cleaned = VALIDATORS[ui](payload, answer, problems)
    if problems:
        raise AnswerError("; ".join(problems))
    return cleaned

"""Single-camera triage closed by rule, with an audit.

The question "is this a real person?" about a tracklet seen by one camera only has had one answer on the felix
hour: "a person", 74 of 74 decided answers (``experiments/answer_generalisation/REPORT.md`` 3b). The answer adds
no identity; it only says the tracklet is "a person seen by one camera, identity unknown". This rule gives that
answer itself, once the recording has earned it, and keeps checking it:

* **Warm-up.** The rule starts only when reviewers have answered ``warmup`` triage questions "a person" in a
  row, with no exception, on THIS recording (``RECIPE["triage_rule"]``; 0 exceptions in n answers bound the
  error rate at about 3 / n).
* **What it does.** For an open ``unassigned`` unknown of the class it records exactly what a reviewer's "a
  person" records (``tasks/apply.py``): an ``undeterminable`` constraint on the same detection keys with reason
  ``single_view_person`` - but with source ``machine:triage_rule:v<version>``, never ``human`` - and closes the
  unknown with that resolution. Nothing is joined, no linked track is given, no detection changes: the tracklets stay
  single-camera detections without linked track, exactly as after the human answer. In particular the rule never
  says the tracklets of a chain show ONE person (20 of 49 triage answers carried a "someone else" flag).
* **Never** for a tracklet cut by the image border (more than ``max_border_cut_share`` of its detections: a cut box
  holds a skeleton fitted into a limb), never for a question a person has already answered in any way, and
  never while the solve has not measured the tracklet.
* **Audit.** ``audit_share`` of the class is still asked, chosen by a hash of the dataset and the question's
  subject (reproducible). The reviewer is not told which questions are audits; the task payload is. An audit
  answered anything but "a person" - or any answer "not a person" to a question of the class - SUSPENDS the
  rule for the recording: what it closed since the last passed audit is re-opened - the closures of the rounds
  after the one that audit was drawn in, and of the round the failed question was drawn in (constraints
  deactivated, unknowns open again, asked nearest in evidence to the failure first) - and it stays suspended
  until an operator resumes it (``data-engine triage-rule DATASET --resume``).
* **A human answer always wins.** A human constraint that names a detection of a closure withdraws that
  closure; if it says "not a person" it is an exception and suspends the rule.

There is no logical net for this class (one camera: nothing else can contradict a wrong closure), so the audit
is the only protection; that is why it is not optional.

State and evidence are one row of the ``adoptions`` table (state ``collecting`` | ``adopting`` | ``suspended`` |
``revoked``, the answers it rests on, exceptions, audits, every change of state). What it closed are its
constraints (``ledger_only``: they close a question and change no label, so they make no stage out of date).
"""

from __future__ import annotations

import hashlib
import math
import time

import numpy as np

from ..config import RECIPE
from ..store import parse_det_key
from ..workspace import Workspace

RULE = "triage_rule"
KIND, TASK_TYPE = "unassigned", "detection_triage"
EXPECTED = "person"
REASON = "single_view_person"  # what a reviewer's "a person" records


def recipe() -> dict:
    return RECIPE["triage_rule"]


def source(version: int | None = None) -> str:
    return f"machine:{RULE}:v{int(recipe()['version'] if version is None else version)}"


def is_closure(constraint: dict) -> bool:
    return str(constraint.get("source", "")).startswith(f"machine:{RULE}:")


def outcome(task: dict) -> str:
    """What a reviewer said to a triage question: ``person``, ``not_person`` or ``undecided`` (unsure, or flags
    only). An image flagged "not a person" counts as "not a person": the rule would have kept that detection."""
    answer = task.get("answer") or {}
    if any(key in answer for key in ("reference_ok", "none_of_these", "problems")):  # the first answer model
        if answer.get("reference_ok") is False:
            return "not_person"
        return "person" if answer.get("none_of_these") else "undecided"
    flags = [flag.get("exclude") for flag in (answer.get("images") or {}).values() if isinstance(flag, dict)]
    if answer.get("verdict") == "not_person" or "not_person" in flags:
        return "not_person"
    return "person" if answer.get("verdict") == "person" else "undecided"


def border_cut(triage: dict | None) -> bool | None:
    """Is the tracklet cut by the image border (None: the solve has not measured it)."""
    if not isinstance(triage, dict) or "border_cut_share" not in triage:
        return None
    return float(triage["border_cut_share"]) > float(recipe()["max_border_cut_share"])


def in_class(task: dict) -> bool:
    """A triage answer the rule rests on: every answer to a single-camera triage question, whatever the tracklet.
    Tracklets cut by the border are part of the evidence (felix: 20 of the 75 answered, all "a person") although
    the rule never closes one - so a "not a person" about a cut tracklet suspends the rule too."""
    return task.get("type") == TASK_TYPE


def audit_of(task: dict) -> dict | None:
    audit = ((task.get("payload") or {}).get("unknown") or {}).get("audit")
    return audit if isinstance(audit, dict) and audit.get("rule") == RULE else None


def audit_sample(dataset_id: str, subject: str, share: float | None = None) -> bool:
    """Is this question of the class asked although the rule would close it? The same for every run."""
    share = float(recipe()["audit_share"] if share is None else share)
    digest = hashlib.sha256(f"{dataset_id}|{RULE}|{subject}".encode()).hexdigest()
    return int(digest[:12], 16) / float(16 ** 12) < share


def member_keys(unknown: dict) -> list[str]:
    """The detections a reviewer's answer to this unknown binds (``stages/tasks.py: unassigned_task``)."""
    detail = unknown.get("detail") or {}
    return list(detail.get("member_keys") or detail.get("reference_keys") or [])


def is_member(unknown: dict) -> bool:
    detail = unknown.get("detail") or {}
    return unknown.get("kind") == KIND and not (detail.get("policy") or detail.get("policy_question"))


def answered_tasks(db) -> list[dict]:
    """Triage tasks a person answered, in the order of answering."""
    tasks = [task for status in ("answered", "applied") for task in db.tasks(status=status, task_type=TASK_TYPE)]
    return sorted(tasks, key=lambda task: (task.get("answered") or 0, task["id"]))


def evidence(db) -> dict:
    """What the reviewers' answers say about the class, from the tasks themselves (nothing is stored)."""
    agreeing, answers, undecided, cut, exceptions = 0, 0, 0, 0, []
    passed, failed = [], []
    for task in answered_tasks(db):
        if not in_class(task):
            continue
        cut += border_cut(((task.get("payload") or {}).get("unknown") or {}).get("triage")) is True
        said = outcome(task)
        audit = audit_of(task)
        if said == "person":
            agreeing, answers = agreeing + 1, answers + 1
        elif said == "not_person":
            agreeing, answers = 0, answers + 1
            exceptions.append(task["id"])
        else:
            undecided += 1
        if audit is not None:
            (passed if said == EXPECTED else failed).append(task["id"])
    open_audits = sum(1 for task in db.tasks(status="open", task_type=TASK_TYPE) if audit_of(task) is not None)
    closures = [c for c in db.constraints("undeterminable", active_only=False) if is_closure(c)]
    n = max(agreeing, 1)
    return {"agreeing_in_a_row": agreeing, "decided_answers": answers, "undecided_answers": undecided,
            "answers_about_border_cut_pieces": int(cut), "exceptions": exceptions,
            # 0 exceptions in n answers: the error rate is below 1 - 0.05 ** (1 / n) at 95% (about 3 / n)
            "error_bound_95": round(1.0 - 0.05 ** (1.0 / n), 4) if agreeing else None,
            "audits": {"passed": passed, "failed": failed, "open": open_audits},
            "closed": sum(1 for c in closures if c["active"]), "withdrawn": sum(1 for c in closures if not c["active"])}


def _row(db) -> dict:
    return db.adoption(RULE) or {"rule": RULE, "version": int(recipe()["version"]), "state": "collecting",
                                 "evidence": {}, "history": []}


def _save(db, row: dict, state: str, round_number: int | None, reason: str, **facts) -> None:
    if state != row["state"] or facts.get("always"):
        facts.pop("always", None)
        row["history"].append({"time": time.time(), "round": round_number, "from": row["state"], "to": state,
                               "reason": reason, **facts})
    row["state"] = state
    db.save_adoption(RULE, int(recipe()["version"]), state, row["evidence"], row["history"])


def _place(camera: str | None, t, triage: dict | None) -> tuple:
    place = (triage or {}).get("place") or [None, None, None]
    return camera, t, place


def _distance(a: tuple, b: tuple) -> float:
    """How far two tracklets are in evidence: another camera is far; in one camera, the distance in the image in
    box heights, then the time between them (a reflection or a poster stays where it is)."""
    (camera_a, t_a, place_a), (camera_b, t_b, place_b) = a, b
    if camera_a is None or camera_a != camera_b:
        return 1e6
    seconds = abs(float(t_a or 0) - float(t_b or 0)) / 10.0
    if None in place_a or None in place_b:
        return 1e3 + seconds / 3600.0
    scale = max(place_a[2], place_b[2], 0.02)
    return math.hypot(place_a[0] - place_b[0], place_a[1] - place_b[1]) / scale + seconds / 3600.0


def withdraw(db, round_number: int | None, reason: str, *, since_round: int | None = None, near: tuple | None = None,
             by: int | None = None, only: list[dict] | None = None) -> list[str]:
    """Withdraw closures of the rule: constraints deactivated (kept, with the reason), unknowns open again.
    ``since_round``: only what was closed in that round or later. ``near``: order the re-opened questions by
    their distance in evidence to this tracklet. Returns the subjects re-opened, nearest first."""
    closures = only if only is not None else [c for c in db.constraints("undeterminable") if is_closure(c)]
    if since_round is not None:
        closures = [c for c in closures if int(c["round"]) >= int(since_round)]
    details = {row["subject"]: row for row in db.unknowns(status=None, kind=KIND)}
    reopened = []
    for constraint in closures:
        subject = constraint["detail"].get("unknown")
        db.revoke_machine_constraint(constraint["id"], reason, by)
        if subject:
            db.reopen_unknown(KIND, subject, constraint["source"])
            detail = (details.get(subject) or {}).get("detail") or {}
            reopened.append((_distance(near, _place(detail.get("camera"), detail.get("t"), detail.get("triage")))
                             if near else 0.0, subject))
    return [subject for _, subject in sorted(reopened)]


def review(workspace: Workspace, round_number: int) -> dict:
    """Read the answers that have arrived and decide the rule's state. Called at the start of every round, after
    the reviewers' answers became constraints and before any stage runs (``Engine.advance``)."""
    settings = recipe()
    db = workspace.db
    if not settings.get("enabled"):
        return {"state": "off"}
    row = _row(db)
    stored = row["evidence"]
    judged = set(stored.get("judged") or [])
    tasks = [task for task in answered_tasks(db) if in_class(task)]
    state = row["state"]
    # A human answer about a detection the rule closed always wins (an answer given after the closure: what
    # reviewers had said before is what the rule started from).
    human = {}
    for constraint in db.constraints():  # ordered by id: the latest answer about a detection is kept
        if constraint["source"] == "human":
            for key in list(constraint["a"]) + list(constraint["b"]):
                human[key] = constraint
    overridden = []
    for closure in [c for c in db.constraints("undeterminable") if is_closure(c)]:
        said = next((human[key] for key in closure["a"] if key in human and human[key]["id"] > closure["id"]), None)
        if said is None:
            continue
        withdraw(db, round_number, f"a reviewer's answer (constraint {said['id']}, {said['kind']}) names a detection of it",
                 by=said["id"], only=[closure])
        overridden.append({"unknown": closure["detail"].get("unknown"), "constraint": said["id"], "kind": said["kind"],
                           "task": said.get("task_id")})
    if overridden:
        stored.setdefault("overridden", []).extend(overridden)
        db.log(f"triage rule: {len(overridden)} closure(s) withdrawn because a reviewer answered about the same detections",
               level="warning", stage="tasks")
    failure = None
    if state == "adopting":
        contradicted = next((item for item in overridden if item["kind"] == "not_person"), None)
        for task in tasks:
            if task["id"] in judged:
                continue
            said = outcome(task)
            if said == "not_person" or (audit_of(task) is not None and said != EXPECTED):
                panels = (task["payload"].get("reference") or {}).get("panels") or [{}]
                failure = {"task": task["id"], "said": said, "audit": audit_of(task) is not None,
                           "answered": task.get("answered"), "subject": task["subject"], "round": task["round"],
                           "near": _place(panels[0].get("camera"), round(float(task["payload"].get("time_seconds") or 0) * 10),
                                          (task["payload"].get("unknown") or {}).get("triage"))}
                break
        if failure is None and contradicted is not None:
            failure = {"task": contradicted.get("task"), "said": "not_person", "audit": False, "answered": time.time(),
                       "subject": contradicted.get("unknown"), "round": None, "near": None}
    if failure is not None:
        # What the rule closed since the last passed audit is no longer vouched for. Questions are closed and
        # audits drawn round by round, so "since" is: the rounds after the one that audit was drawn in - and the
        # round the failed question itself was drawn in, whose closures come from the same batch as the failure.
        passed = [task for task in tasks if audit_of(task) is not None and outcome(task) == EXPECTED
                  and (task.get("answered") or 0) <= (failure["answered"] or 0) and task["id"] != failure["task"]]
        since = None
        if passed:
            since = int(max(passed, key=lambda task: (task.get("answered") or 0, task["id"]))["round"]) + 1
            if failure["round"] is not None:
                since = min(since, int(failure["round"]))
        what = (f"audit task #{failure['task']} was answered '{failure['said']}', not 'a person'" if failure["audit"]
                else f"task #{failure['task']} of the class was answered 'not a person'")
        reopened = withdraw(db, round_number, what, since_round=since, near=failure["near"])
        stored["reopened"] = {subject: rank for rank, subject in enumerate(reopened)}
        stored["suspended_by"] = {"task": failure["task"], "said": failure["said"], "audit": failure["audit"],
                                  "round": round_number, "reopened": len(reopened),
                                  "since_round": since, "what": what}
        state = "suspended"
        db.log(f"TRIAGE RULE SUSPENDED: {what}. {len(reopened)} question(s) it had closed "
               + (f"since round {since} " if since is not None else "")
               + "are open again and will be asked, nearest to the failure first. It stays suspended until an operator "
                 f"resumes it (data-engine triage-rule {workspace.dataset_id} --resume)", level="error", stage="tasks")
    stored["judged"] = sorted(judged | {task["id"] for task in tasks})
    found = evidence(db)
    stored.update(found)
    if state == "collecting" and found["agreeing_in_a_row"] >= int(settings["warmup"]):
        state = "adopting"
        db.log(f"triage rule: adopting - reviewers answered 'a person' to {found['agreeing_in_a_row']} single-camera "
               f"questions in a row (warm-up {settings['warmup']}); {settings['audit_share']:.0%} of the class stays "
               "asked as an audit", stage="tasks")
    reason = (stored.get("suspended_by") or {}).get("what", "") if state == "suspended" else \
        f"{found['agreeing_in_a_row']} agreeing answers in a row (warm-up {settings['warmup']})"
    _save(db, row, state, round_number, reason)
    return {"state": state, **found}


def adopt(db, dataset_id: str, round_number: int, unknowns: list[dict]) -> dict:
    """Close the open unknowns of the class the rule may close (state ``adopting`` only; called by the tasks stage
    before it asks anything). Returns what it did and which subjects are audits:
    ``{"state", "closed", "audits": {subject}, "left": {reason: count}, "reopened": {subject: rank}}``."""
    settings = recipe()
    result = {"state": "off", "closed": 0, "audits": set(), "left": {}, "reopened": {}}
    if not settings.get("enabled"):
        return result
    row = _row(db)
    result["state"] = row["state"]
    result["reopened"] = dict(row["evidence"].get("reopened") or {})
    if row["state"] != "adopting":
        return result
    answered = {task["subject"] for task in answered_tasks(db)}
    overridden = {item.get("unknown") for item in row["evidence"].get("overridden") or []}

    def leave(why: str) -> None:
        result["left"][why] = result["left"].get(why, 0) + 1

    for unknown in unknowns:
        if not is_member(unknown) or unknown.get("status", "open") != "open":
            continue
        subject, keys = unknown["subject"], member_keys(unknown)
        cut = border_cut((unknown.get("detail") or {}).get("triage"))
        if subject in answered or subject in overridden:
            leave("a person answered it")
        elif cut is None or not keys:
            leave("not measured by the solve yet")
        elif cut:
            leave("cut by the image border")
        elif audit_sample(dataset_id, subject):
            result["audits"].add(subject)
            leave("audit sample")
        else:
            db.add_constraint("undeterminable", keys, None, source=source(), round_number=round_number, detail={
                "reason": REASON, "rule": RULE, "version": int(settings["version"]), "unknown": subject,
                "ledger_only": True, "rests_on": {"agreeing_in_a_row": row["evidence"].get("agreeing_in_a_row"),
                                                  "exceptions": len(row["evidence"].get("exceptions") or [])}})
            db.close_unknown(unknown["id"], round_number, source())
            result["closed"] += 1
    if result["closed"]:
        row["evidence"].update(evidence(db))
        db.save_adoption(RULE, int(settings["version"]), row["state"], row["evidence"], row["history"])
        db.log(f"triage rule: {result['closed']} single-camera pieces closed as 'a person seen by one camera, identity "
               f"unknown' ({source()}); left to people: "
               + (", ".join(f"{n} {why}" for why, n in result["left"].items()) or "none"), stage="tasks")
    return result


def resume(workspace: Workspace, by: str = "operator") -> str:
    """Operator decision: a suspended or revoked rule may start again (once the warm-up holds again)."""
    db = workspace.db
    row = _row(db)
    if row["state"] not in ("suspended", "revoked"):
        return f"nothing to resume: the rule is '{row['state']}'"
    _save(db, row, "collecting", db.current_round(), f"resumed by {by}")
    db.log(f"triage rule resumed by {by}: it adopts again at the next round if the warm-up holds", stage="tasks")
    return "resumed: the rule adopts again at the next round if reviewers' answers since the last exception reach the warm-up"


def revoke(workspace: Workspace, by: str = "operator") -> str:
    """Operator decision: switch the rule off for this recording and re-open everything it closed."""
    db = workspace.db
    row = _row(db)
    reopened = withdraw(db, db.current_round(), f"revoked by {by}")
    row["evidence"]["reopened"] = {}
    row["evidence"].update(evidence(db))
    _save(db, row, "revoked", db.current_round(), f"revoked by {by}", reopened=len(reopened), always=True)
    db.log(f"triage rule revoked by {by}: {len(reopened)} question(s) it had closed are open again", level="warning", stage="tasks")
    return f"revoked: {len(reopened)} question(s) the rule had closed are open again"


def summary(db) -> dict:
    """The rule's state and evidence for the dashboard and the command line (read only)."""
    settings = recipe()
    row = db.adoption(RULE)
    found = evidence(db)
    state = "off" if not settings.get("enabled") else (row or {}).get("state", "collecting")
    history = (row or {}).get("history") or []
    return {"rule": RULE, "version": int(settings["version"]), "source": source(), "state": state,
            "warmup": int(settings["warmup"]), "audit_share": float(settings["audit_share"]),
            "max_border_cut_share": float(settings["max_border_cut_share"]), **found,
            "suspended_by": ((row or {}).get("evidence") or {}).get("suspended_by") if state == "suspended" else None,
            "waiting_reopened": len(((row or {}).get("evidence") or {}).get("reopened") or {}) if state == "suspended" else 0,
            "last_change": history[-1] if history else None}


def closed_keys(db) -> set[str]:
    """Detection keys of what the rule has closed (active closures)."""
    return {key for constraint in db.constraints("undeterminable") if is_closure(constraint) for key in constraint["a"]}


def closed_rows(scene, keys, atoms: list[np.ndarray] | None = None) -> dict[int, np.ndarray]:
    """Rows per camera index of the single-camera tracklets the rule closed: every detection of the tracklet
    (``atoms[camera index]`` per row, e.g. a round's ``atom_<camera>``; else the camera's raw tracklet) of each key.
    Nothing may learn an identity from them (``reid_finetune``): the rule says "a person", never who."""
    cameras = {camera.camera: camera for camera in scene.cameras}
    rows: dict[int, set] = {}
    for key in keys:
        try:
            name, frame, det = parse_det_key(key)
            camera = cameras[name]
            row = int(camera.detections.row(frame, det))
        except (KeyError, ValueError, IndexError):
            continue
        groups = atoms[camera.index] if atoms is not None else camera.raw_tracklet
        tracklet = int(groups[row]) if row < len(groups) else -1
        members = np.flatnonzero(np.asarray(groups) == tracklet) if tracklet >= 0 else [row]
        rows.setdefault(camera.index, set()).update(int(member) for member in members)
    return {camera_index: np.array(sorted(found), np.int64) for camera_index, found in rows.items()}

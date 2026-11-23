"""How each person has been answering on a dataset: for the admin only (owner, 2026-11-23).

Counts, not judgements: how many tasks of each type a person answered or set aside (skipped), how often they said
"unsure", how the Build people screens went (ruled in, ruled out, left; how often the check track - one that is
tracked at the same time as the person - was ruled in; crops flagged), and the pace (median seconds between two
answers less than ten minutes apart). Nothing here changes a label or what anybody is offered.
"""
from __future__ import annotations

import json
from statistics import median

PAUSE = 600.0  # a longer gap between two answers is a break, not the time a task took


def _unsure(answer: dict) -> bool:
    values = list((answer.get("candidates") or {}).values()) + [answer.get("choice"), answer.get("verdict")]
    return "unsure" in values or "keep_open" in values


def per_person(db) -> list[dict]:
    rows = db.query("SELECT type, status, answer, answered_by, answered FROM tasks "
                    "WHERE status IN ('answered', 'applied', 'skipped') AND answered_by IS NOT NULL ORDER BY answered")
    people: dict[str, dict] = {}
    for row in rows:
        who = people.setdefault(row["answered_by"], {
            "name": row["answered_by"], "answered": 0, "set_aside": 0, "unsure": 0, "by_type": {}, "times": [],
            "build": {"screens": 0, "in": 0, "out": 0, "left": 0, "check_shown": 0, "check_in": 0, "crops_flagged": 0},
            "reviews": {"tracks_taken_out": 0, "crops_marked": 0}})
        by_type = who["by_type"].setdefault(row["type"], {"answered": 0, "set_aside": 0})
        if row["status"] == "skipped":
            who["set_aside"] += 1
            by_type["set_aside"] += 1
            continue
        answer = json.loads(row["answer"]) if row["answer"] else {}
        who["answered"] += 1
        by_type["answered"] += 1
        if row["answered"]:
            who["times"].append(float(row["answered"]))
        if row["type"] == "cluster":
            build = who["build"]
            values = list((answer.get("candidates") or {}).values())
            build["screens"] += 1
            build["in"] += values.count("in")
            build["out"] += values.count("out")
            build["left"] += sum(1 for value in values if value not in ("in", "out"))
            decoys = answer.get("decoys") or {}
            build["check_shown"] += len(decoys.get("shown") or [])
            build["check_in"] += len(decoys.get("ruled_in") or [])
            build["crops_flagged"] += len(answer.get("images") or {})
        elif row["type"] == "person_review":
            who["reviews"]["tracks_taken_out"] += len(answer.get("removed") or [])
            who["reviews"]["crops_marked"] += len(answer.get("crops") or [])
        elif _unsure(answer):
            who["unsure"] += 1
    found = []
    for who in people.values():
        times = sorted(who.pop("times"))
        gaps = [b - a for a, b in zip(times, times[1:]) if 0 < b - a < PAUSE]
        who["median_seconds"] = round(median(gaps), 1) if gaps else None
        who["first"], who["last"] = (times[0], times[-1]) if times else (None, None)
        found.append(who)
    return sorted(found, key=lambda who: -who["answered"])

"""Replay of the pre-selection class on felix: which answered cross-camera matches would have opened with their
candidate pre-selected, and what did the reviewer answer?

    python experiments/task_creation/replay_preselect.py

Every answered ``cross_view_match`` task (scratch copy of the database) is put through the engine's own class
test (``stages/tasks.py: preselected``) on what the task showed: its candidates, how each was found and on how
many frames (read back from the captions the reviewer saw), and whether more candidates were held back. Then the
open ``association`` unknowns of today, from their stored detail.

Writes <scratch>/report_preselect.txt. Read-only on the workspace (no scene is loaded).
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

from data_engine.config import RECIPE  # noqa: E402
from data_engine.stages import tasks as tasks_stage  # noqa: E402


def shown_detail(payload: dict) -> dict:
    """The unknown's detail as far as the class test reads it, from the task as it was shown."""
    candidates = []
    for candidate in payload.get("candidates") or []:
        caption = candidate.get("caption") or ""
        entry = {"identity": candidate.get("track", -1), "component": candidate.get("component"), "keys": candidate.get("keys") or [],
                 "evidence": "projected 3D pose" if "projected 3D pose" in caption else "two-view geometry" if "two-view" in caption else "?"}
        for name in ("frames_matching", "frames_compared", "samples"):
            found = re.search(name.replace("_", " ") + r" (\d+)", caption)
            if found:
                entry[name] = int(found.group(1))
        candidates.append(entry)
    return {"candidates": candidates, "more_candidates": payload.get("more_candidates", 0)}


def answer_of(task: dict) -> str:
    values = [value for value in ((task["answer"] or {}).get("candidates") or {}).values() if value]
    if "same" in values:
        first = next(iter((task["answer"].get("candidates") or {})))
        return "the first candidate" if (task["answer"]["candidates"].get(first) == "same") else "another candidate"
    if "unsure" in values:
        return "unsure"
    return "none of the candidates" if values else "no verdict (flags only)"


def main() -> None:
    connection = common.read_only(common.database_copy())
    tasks = [task for task in common.tasks(connection) if task["type"] == "cross_view_match" and task["answer"]]
    inside, outside = Counter(), Counter()
    flags = Counter()
    for task in tasks:
        found = tasks_stage.preselected(shown_detail(task["payload"]))
        (inside if found else outside)[answer_of(task)] += 1
        if found:
            flags.update(flag.get("exclude") or "bad_pose" for flag in ((task["answer"] or {}).get("images") or {}).values()
                         if isinstance(flag, dict) and (flag.get("exclude") or flag.get("bad_pose")))
    open_now = [u for u in common.unknowns_open_after(connection, 10 ** 6) if u["kind"] == "association"]
    open_inside = sum(1 for unknown in open_now if tasks_stage.preselected(unknown["detail"]))
    asked = {task["subject"] for task in common.tasks(connection) if task["status"] in ("open", "answered")}
    lines = ["# Pre-selection class replayed on felix", "", f"Recipe: {RECIPE['preselect']}.", "",
             f"Answered cross-camera matches: {len(tasks)}.", "",
             "| | tasks | reviewer's answer |", "|---|---|---|",
             f"| in the class (would open pre-selected) | {sum(inside.values())} | " + ", ".join(f"{k} {v}" for k, v in inside.most_common()) + " |",
             f"| outside the class | {sum(outside.values())} | " + ", ".join(f"{k} {v}" for k, v in outside.most_common()) + " |", "",
             f"Image flags in the answers of the class (still given by the reviewer on a pre-selected task): {dict(flags) or 'none'}.",
             f"Open cross-camera unknowns today: {len(open_now)}, of them in the class: {open_inside} "
             f"({sum(1 for u in open_now if tasks_stage.preselected(u['detail']) and u['subject'] in asked)} already asked as tasks)."]
    common.write_report("report_preselect.txt", lines)


if __name__ == "__main__":
    main()

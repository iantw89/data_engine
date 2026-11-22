"""Replay of the single-camera triage rule on felix: what would it have decided, and what would it close now?

    python experiments/task_creation/replay_triage.py [warm-up ...]        (default: the recipe's, then 20 and 30)

Part 1, the answered triage tasks in the order they were answered. Each is placed on the solution of the round
it was created in (how much of its pieces is cut by the image border: ``solve/head.py: annotate``). Then the
rule is run over them as the engine would (``tasks/triage_rule.py``): until ``warmup`` answers in a row said "a
person" every question is the reviewer's; from then on a question is the reviewer's when its piece is cut by
the border or when it falls in the audit sample (the engine's own hash of dataset and subject), and the rule's
otherwise. A rule decision is "right" when the reviewer's recorded answer was "a person". An audit answered
anything else, or a "not a person", suspends the rule: the rest is the reviewer's again.

Part 2, the triage unknowns open now (after round 19), on the round-19 solution: closed by the rule, or left
to people and why.

Felix caveat: flags on single images before 2026-11-19 22:11 undercount; the verdicts do not.
Writes <scratch>/report_triage.txt. Read-only on the workspace.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

from data_engine.config import RECIPE  # noqa: E402
from data_engine.solve import head as head_module  # noqa: E402
from data_engine.tasks import triage_rule  # noqa: E402


class Rounds:
    """The head table and view of a stored round (the nearest earlier one that has a solution)."""

    def __init__(self, workspace, scene):
        self.workspace, self.scene, self.cache = workspace, scene, {}
        self.have = sorted(int(d.name[1:]) for d in workspace.path("rounds").glob("r[0-9]*") if (d / "solution.npz").is_file())

    def __call__(self, round_number: int):
        use = max([r for r in self.have if r <= round_number] or self.have[:1])
        if use not in self.cache:
            view = head_module.View.from_round(self.scene, self.workspace.path("rounds", f"r{use:03d}"))
            table = head_module.table(view, RECIPE["link_ranking"])
            self.cache = {use: (view, table, head_module.Index(view, table))}  # one round in memory at a time
        return self.cache[use]

    def triage(self, round_number: int, subject: str, keys: list[str]) -> dict | None:
        view, table, index = self(round_number)
        unknown = {"subject": subject, "detail": {"member_keys": keys}}
        head_module.annotate({"unassigned": [unknown]}, view, table, RECIPE["head"], index)
        return unknown["detail"].get("triage")


def simulate(tasks: list[dict], warmup: int) -> dict:
    agreeing, state = 0, "collecting"
    counts = Counter()
    wrong, suspended_at = [], None
    for task in tasks:
        said = triage_rule.outcome(task)
        cut = task["cut"]
        if state == "collecting" and agreeing >= warmup:
            state = "adopting"
        if state == "adopting" and not cut:
            if triage_rule.audit_sample(common.FELIX, task["subject"]):
                counts["audit (asked)"] += 1
                if said != "person":
                    state, suspended_at = "suspended", task["id"]
            else:
                counts["decided by the rule"] += 1
                if said != "person":
                    wrong.append((task["id"], said))
                continue  # the reviewer never sees it: it is no evidence
        elif state == "adopting":
            counts["border-cut (asked)"] += 1
        else:
            counts["asked (warm-up)" if state == "collecting" else "asked (rule suspended)"] += 1
        # every triage answer the reviewer gives is the rule's evidence (pieces cut by the border too)
        if said == "person":
            agreeing += 1
        elif said == "not_person":
            agreeing = 0
            if state == "adopting":
                state, suspended_at = "suspended", task["id"]
    return {"counts": counts, "wrong": wrong, "state": state, "suspended_at": suspended_at, "agreeing": agreeing}


def main() -> None:
    warmups = [int(value) for value in sys.argv[1:]] or [int(RECIPE["triage_rule"]["warmup"]), 20, 30]
    workspace, scene = common.open_scene()
    connection = common.read_only(common.database_copy())
    rounds = Rounds(workspace, scene)
    limit = float(RECIPE["triage_rule"]["max_border_cut_share"])
    answered = sorted((task for task in common.tasks(connection) if task["type"] == "detection_triage" and task["answer"]),
                      key=lambda task: (task["answered"] or 0, task["id"]))
    for task in sorted(answered, key=lambda task: task["round"]):
        keys = task["payload"].get("reference_keys") or []
        task["triage"] = rounds.triage(task["round"], task["subject"], keys)
        task["cut"] = bool(task["triage"]) and task["triage"]["border_cut_share"] > limit
    said = Counter(triage_rule.outcome(task) for task in answered)
    flags = Counter(flag.get("exclude") for task in answered for flag in ((task["answer"] or {}).get("images") or {}).values()
                    if isinstance(flag, dict) and flag.get("exclude"))
    lines = ["# Single-camera triage rule replayed on felix", "",
             f"Recipe: {RECIPE['triage_rule']}.", "",
             "## 1. The answered triage tasks, in answer order", "",
             f"{len(answered)} answered: " + ", ".join(f"{name} {n}" for name, n in said.most_common())
             + f". Image flags in them: {dict(flags) or 'none'}.",
             f"Pieces cut by the image border (more than {limit:.0%} of their detections): "
             f"{sum(task['cut'] for task in answered)} of {len(answered)} "
             f"(answers to them: {dict(Counter(triage_rule.outcome(task) for task in answered if task['cut']))}); "
             f"not placed on a solution: {sum(task['triage'] is None for task in answered)}.",
             "Border-cut share of the answered pieces: " + ", ".join(
                 f"{label} {n}" for label, n in sorted(Counter(
                     "0" if not task["triage"] or task["triage"]["border_cut_share"] == 0 else
                     "0-20%" if task["triage"]["border_cut_share"] <= 0.2 else
                     "20-50%" if task["triage"]["border_cut_share"] <= 0.5 else "over 50%" for task in answered).items())) + ".", "",
             "| Warm-up | bound 3/n | asked during warm-up | decided by the rule | of those, reviewer said 'a person' | audits asked | "
             "border-cut asked | asked after a suspension | state at the end |", "|---|---|---|---|---|---|---|---|---|"]
    for warmup in warmups:
        result = simulate(answered, warmup)
        counts = result["counts"]
        decided = counts["decided by the rule"]
        lines.append(f"| {warmup} | {1 - 0.05 ** (1 / warmup):.1%} | {counts['asked (warm-up)']} | {decided} | "
                     f"{decided - len(result['wrong'])} (others: {result['wrong'] or 'none'}) | {counts['audit (asked)']} | "
                     f"{counts['border-cut (asked)']} | {counts['asked (rule suspended)']} | {result['state']}"
                     + (f" (task #{result['suspended_at']})" if result["suspended_at"] else "") + " |")
    # ---- what it would close now
    last = max(rounds.have)
    view, table, index = rounds(last)
    open_now = [u for u in common.unknowns_open_after(connection, last) if u["kind"] == "unassigned"]
    head_module.annotate({"unassigned": open_now}, view, table, RECIPE["head"], index)
    answered_subjects = {task["subject"] for task in answered}
    outcome = Counter()
    for unknown in open_now:
        if not triage_rule.is_member(unknown):
            outcome["policy question (operator)"] += 1
        elif unknown["subject"] in answered_subjects:
            outcome["a person answered it (answer waits for the next round)"] += 1
        elif triage_rule.border_cut(unknown["detail"].get("triage")) is None:
            outcome["not placed on the solution"] += 1
        elif triage_rule.border_cut(unknown["detail"].get("triage")):
            outcome["left to people: cut by the image border"] += 1
        elif triage_rule.audit_sample(common.FELIX, unknown["subject"]):
            outcome["left to people: audit sample"] += 1
        else:
            outcome["closed by the rule"] += 1
    evidence = simulate(answered, 10 ** 9)  # every answer the reviewer's: the evidence as it stands today
    lines += ["", f"## 2. The triage unknowns open now (round {last} solution)", "",
              f"Evidence today: {evidence['agreeing']} triage answers 'a person' in a row, no exception; the recipe's warm-up is {RECIPE['triage_rule']['warmup']}, so the rule "
              + ("starts at the next round." if evidence["agreeing"] >= int(RECIPE["triage_rule"]["warmup"]) else "does not start yet."), "",
              "| Open unassigned unknowns | count |", "|---|---|"]
    lines += [f"| {name} | {n} |" for name, n in outcome.most_common()]
    lines += [f"| all | {len(open_now)} |"]
    common.write_report("report_triage.txt", lines)


if __name__ == "__main__":
    main()

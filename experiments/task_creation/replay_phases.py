"""Replay of the head-first task rule on felix rounds 18 and 19: which tasks would it have created, and what
were the head coverage and the people range at those rounds?

    python experiments/task_creation/replay_phases.py [round ...]          (default: 18 19)

For each round: the unknowns that were open when the round's tasks were chosen (scratch copy of the database),
placed on that round's stored solution (``rounds/rNNN/solution.npz``, ``tracks3d.npz``) with the engine's own
code - ``solve/head.py`` for the head detections, every unknown's stake and class, the settled share and the
people range; ``stages/tasks.py: decide_phase`` and ``choose`` for the phase and the selection. Compared with
the tasks the engine did create in that round.

Not replayed: "asked unsure with the same evidence" is recognised by the question's subject only; the triage
rule was not adopting in either round (50 triage answers applied by round 19, warm-up 60), so it closes nothing
here (``replay_triage.py`` replays it). Unknowns still open today carry the detail of the last solve; they are
placed by their detection keys, which do not change.

Writes <scratch>/report_phases.txt. Read-only on the workspace.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

from data_engine.config import RECIPE  # noqa: E402
from data_engine.solve import head as head_module  # noqa: E402
from data_engine.stages import tasks as tasks_stage  # noqa: E402

TASK_OF = {"association": "cross_view_match", "unassigned": "detection_triage", "identity_link": "reidentify",
           "identity_conflict": "reidentify", "identity_swap": "swap_check", "pose_ownership": "pose_ownership",
           "tracklet_purity": "continuity", "calibration": "calibration_review", "alignment": "operator_decision"}


def task_type(unknown: dict) -> str:
    detail = unknown["detail"]
    if detail.get("policy") or detail.get("policy_question"):
        return "operator_decision"
    return TASK_OF[unknown["kind"]]


def unsure_subjects(tasks: list[dict], round_number: int) -> set[str]:
    out = set()
    for task in tasks:
        if task["status"] != "applied" or (task["applied_round"] or 0) > round_number:
            continue
        answer = task["answer"] or {}
        values = list((answer.get("candidates") or {}).values()) + [answer.get("choice"), answer.get("verdict")]
        values += [flags.get("exclude") for flags in (answer.get("images") or {}).values() if isinstance(flags, dict)]
        if ("unsure" in values or "keep_open" in values) and "same" not in values:
            out.add(task["subject"])
    return out


def replay(round_number: int, scene, workspace, connection, tasks: list[dict]) -> list[str]:
    round_dir = workspace.path("rounds", f"r{round_number:03d}")
    view = head_module.View.from_round(scene, round_dir)
    table = head_module.table(view, RECIPE["link_ranking"])
    index = head_module.Index(view, table)
    unknowns = [u for u in common.unknowns_open_after(connection, round_number)]
    by_kind: dict[str, list[dict]] = {}
    for unknown in unknowns:
        by_kind.setdefault(unknown["kind"], []).append(unknown)
    named = head_module.annotate(by_kind, view, table, RECIPE["head"], index)
    with np.load(round_dir / "tracks3d.npz") as tracks:
        measured = (tracks["identity"], tracks["t"], tracks["root"])
    pairs = set()
    for row in connection.execute("select a, b from constraints where active = 1 and source = 'human' and kind in "
                                  "('different', 'split') and round <= ?", (round_number,)):
        first, second = set(index.linked_tracks(json.loads(row["a"]))), set(index.linked_tracks(json.loads(row["b"])))
        pairs.update((i, j) for i in first for j in second if i != j)
    people = head_module.people_range(index, measured, sorted(pairs), RECIPE)
    measure = head_module.coverage(index, table, named, RECIPE["head"], people)

    created = {task["subject"]: task for task in tasks if task["round"] == round_number}
    earlier = {task["subject"] for task in tasks if task["round"] < round_number
               and (task["status"] in ("open", "answered") or (task["applied_round"] or 0) > round_number)}
    unsure = unsure_subjects(tasks, round_number)
    candidates, rows = [], []
    for unknown in unknowns:
        if unknown["kind"] not in TASK_OF:
            continue
        info = unknown["detail"]["head"]
        row = {"subject": unknown["subject"], "kind": unknown["kind"], "task_type": task_type(unknown), "class": info["class"],
               "n_head": info["n_head"], "severity": unknown["severity"], "audit": False, "reopened": None,
               "created": unknown["subject"] in created}
        rows.append(row)
        if unknown["subject"] not in earlier and unknown["subject"] not in unsure:
            candidates.append(row)
    head_work = sum(1 for row in candidates if row["class"] == "head")
    measure["open_head_unknowns"] = sum(1 for row in rows if row["class"] == "head")
    phase, why = tasks_stage.decide_phase(measure, head_work, 0, RECIPE["task_phases"])
    counts = {"by_type": {}, "head": 0, "other": 0}
    chosen, held = tasks_stage.choose(candidates, phase, counts, RECIPE["task_phases"])
    legacy, _ = tasks_stage.choose(candidates, "tail", counts, RECIPE["task_phases"])
    chosen_subjects = {row["subject"] for row in chosen}
    actual = [row for row in rows if row["created"]]

    def line(label: str, selection: list[dict]) -> str:
        classes = Counter(row["class"] for row in selection)
        kinds = Counter(row["kind"] for row in selection)
        return (f"| {label} | {len(selection)} | {classes['head']} | {classes['tail']} | {classes['policy']} | "
                f"{sum(row['n_head'] for row in selection if row['class'] == 'head'):,} | {sum(row['n_head'] for row in selection):,} | "
                + ", ".join(f"{kind} {n}" for kind, n in kinds.most_common()) + " |")

    lines = [f"## Round {round_number}", "",
             f"Head detections: {measure['head']:,} of {measure['detections']:,} ({measure['head_share']:.1%}); "
             f"identities {measure['identities']} ({measure['identities_settled']} settled).",
             f"Head coverage (share of head detections in settled identities): {measure['settled_share']:.1%}; in identities "
             f"with an open head question: {measure['open_head_share']:.1%}; in identities with only other identity "
             f"questions open: {measure['open_other_share']:.1%}.",
             f"People range: {people['lower']} to {people['upper']} (most identities measured at one instant: "
             f"{people['at_once_max']}; identities with head detections: {people['identities_with_head']}; pairs that cannot "
             f"be one person: {people['pairs']}).",
             f"For comparison with the study - head in identities of 60 s / 300 s / 1200 s or more: "
             + " / ".join(f"{value:.1%}" for value in measure["in_identities_of"].values())
             + "; in the K largest identities: " + ", ".join(f"K = {k}: {value:.1%}" for k, value in measure["in_largest"].items()) + ".",
             f"Phase the rule decides: **{phase}** ({why}).", "",
             "| Kind | open | head | tail | policy | head detections at stake (head questions) | created by the engine (head / tail / policy) | "
             "the rule would create (head / tail / policy) |", "|---|---|---|---|---|---|---|---|"]
    for kind in TASK_OF:
        selection = [row for row in rows if row["kind"] == kind]
        if not selection:
            continue
        classes = Counter(row["class"] for row in selection)
        was = Counter(row["class"] for row in selection if row["created"])
        would = Counter(row["class"] for row in selection if row["subject"] in chosen_subjects)
        lines.append(f"| {kind} | {len(selection)} | {classes['head']} | {classes['tail']} | {classes['policy']} | "
                     f"{sum(row['n_head'] for row in selection if row['class'] == 'head'):,} | "
                     f"{was['head']} / {was['tail']} / {was['policy']} | {would['head']} / {would['tail']} / {would['policy']} |")
    lines += ["", "| Selection | tasks | head | tail | policy | head detections at stake, head questions | ... all questions | by kind |",
              "|---|---|---|---|---|---|---|---|",
              line("created by the engine in this round", actual),
              line(f"the new rule ({phase} phase)", chosen),
              line("the new rule's tail phase (per-type budgets, for reference)", legacy), "",
              f"Both the engine and the new rule ask {len(chosen_subjects & {row['subject'] for row in actual})} of the same unknowns. "
              f"Held back by the new rule: {len(held)} ("
              + ", ".join(f"{kind} {n}" for kind, n in Counter(row['kind'] for row in held).most_common()) + ").",
              f"Created tasks whose unknown is not in the reconstructed open set: "
              f"{len(set(created) - {row['subject'] for row in rows})} of {len(created)}.", ""]
    return lines


def main() -> None:
    rounds = [int(value) for value in sys.argv[1:]] or [18, 19]
    workspace, scene = common.open_scene()
    connection = common.read_only(common.database_copy())
    tasks = common.tasks(connection)
    lines = ["# Head-first task rule replayed on felix", "",
             f"Recipe: head {RECIPE['head']}; task_phases {RECIPE['task_phases']}.", ""]
    for round_number in rounds:
        lines += replay(round_number, scene, workspace, connection, tasks)
    common.write_report("report_phases.txt", lines)


if __name__ == "__main__":
    main()

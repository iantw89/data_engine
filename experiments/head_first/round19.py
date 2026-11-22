"""Measurement 2b (felix): the open unknowns at the end of round 19 - what the engine asked, what it held back, and
what a head-first choice with the same number of tasks would have asked.

    python experiments/head_first/round19.py

Every open unknown of the felix workspace (scratch copy of the database; the last round is 19, so the open set is
the set the round-19 tasks were chosen from) gets its detections at stake on the r019 solution and a head / tail
class (``human_work.StakeFinder``, ``human_work.classify``). Then:
  engine        the tasks open after round 19 (created in round 19 or earlier and not yet applied)
  head-first    the same number of tasks, filled by head detections at stake (largest first) over every kind, and
                tail kinds only when no head unknown is left; per-kind budgets ignored
Writes <scratch>/report_round19.txt.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
from human_work import StakeFinder, classify  # noqa: E402

TASK_OF = {"association": "cross_view_match", "unassigned": "detection_triage", "identity_link": "reidentify",
           "identity_conflict": "reidentify", "identity_swap": "swap_check", "pose_ownership": "pose_ownership",
           "tracklet_purity": "continuity"}


def main() -> None:
    table = common.detection_table("felix")
    ws, scene = common.open_scene("felix")
    final = common.round_view("felix", common.round_dirs("felix")[-1], table)
    head = table["clear"] & final["multi"]
    stake = StakeFinder(table, common.KeyIndex("felix", table), scene)
    db = common.database_copy("felix")
    asked = {}
    for task_id, subject, status, round_number in db.execute("select id, subject, status, round from tasks where status in ('open', 'answered')"):
        asked[subject] = (status, round_number)
    rows = []
    for uid, kind, subject, severity, detail in db.execute("select id, kind, subject, severity, detail from unknowns where status='open'"):
        detail = json.loads(detail)
        if kind not in TASK_OF:
            continue
        payload = {"reference_keys": detail.get("reference_keys") or detail.get("keys") or [],
                   "member_keys": detail.get("member_keys"), "time_seconds": (detail.get("t") or 0) / 10.0,
                   "candidates": [{"keys": detail.get(k) or []} for k in ("after_a_keys", "after_b_keys")]}
        if kind == "pose_ownership":
            payload["reference_keys"] = detail.get("keys") or []
        policy = bool(detail.get("policy") or detail.get("policy_question"))
        if policy:
            cls, n_head, n_total = "policy", 0, int(severity)
        else:
            at, _ = stake(kind, subject, payload, final)
            n_total, n_head = int(len(at)), int(head[at].sum()) if len(at) else 0
            cls = classify(n_head, n_total)
        rows.append({"kind": kind, "subject": subject, "severity": severity, "class": cls, "n_head": n_head,
                     "n_total": n_total, "asked": subject in asked, "status": asked.get(subject, (None,))[0]})
    lines = ["# Round 19: open unknowns, asked and held back (felix)", "",
             "| Kind | open | head | tail | policy | asked (head / tail) | held back (head / tail) | head detections at stake, held-back head unknowns |",
             "|---|---|---|---|---|---|---|---|"]
    for kind in TASK_OF:
        sel = [r for r in rows if r["kind"] == kind]
        if not sel:
            continue
        h = [r for r in sel if r["class"] == "head"]
        t = [r for r in sel if r["class"] == "tail"]
        p = [r for r in sel if r["class"] == "policy"]
        lines.append(f"| {kind} | {len(sel)} | {len(h)} | {len(t)} | {len(p)} | {sum(r['asked'] for r in h)} / {sum(r['asked'] for r in t)} | "
                     f"{sum(not r['asked'] for r in h)} / {sum(not r['asked'] for r in t)} | {sum(r['n_head'] for r in h if not r['asked']):,} |")
    engine = [r for r in rows if r["asked"]]
    n = len(engine)
    order = sorted((r for r in rows if r["class"] in ("head", "tail")), key=lambda r: (r["class"] != "head", -r["n_head"], -r["severity"]))
    choice = order[:n]
    lines += ["", f"Tasks open or answered-not-applied for these unknowns (the engine's choice): {n}; head {sum(r['class'] == 'head' for r in engine)}, "
              f"tail {sum(r['class'] == 'tail' for r in engine)}; head detections at stake {sum(r['n_head'] for r in engine):,}.",
              f"Head-first choice of {n}: head {sum(r['class'] == 'head' for r in choice)}, tail {sum(r['class'] == 'tail' for r in choice)}; "
              f"head detections at stake {sum(r['n_head'] for r in choice):,}; by kind {dict(Counter(r['kind'] for r in choice))}.",
              f"Both choose {len({r['subject'] for r in engine} & {r['subject'] for r in choice})} of the same unknowns."]
    common.write_report("report_round19.txt", lines)


if __name__ == "__main__":
    main()

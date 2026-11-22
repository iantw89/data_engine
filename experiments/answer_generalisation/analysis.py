"""Step 3: what the felix record says about (1) answers the solution does not honour, (2) answers implied by
earlier answers, (3) where image flags fall, (4) what each answer would force the engine to recompute,
(5) classes of questions whose answer is (almost) always the same and what an audit scheme would have cost,
(6) how many OPEN unknowns fall into those classes.

    .venv\\Scripts\\python.exe experiments\\answer_generalisation\\analysis.py  > <scratch>\\analysis.txt

Input: ``<scratch>/tasks.json`` (build_table.py), the scratch copy of the felix database, and the solutions of
rounds 18 and 19 (read-only).
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict

from common import EXHAUSTIVE_FLAGS_FROM, SCRATCH, Felix, database, rule_of_three, wilson


def audit_constraints(felix: Felix, db) -> None:
    print("== 1. human constraints against the solution of the round (is what a person said true in the labels?)")
    for round_number in (18, 19):
        rows = db.execute("select id, kind, a, b, detail, round from constraints where active=1 and round<=? and "
                          "kind in ('same','different','duplicate','split')", (round_number,)).fetchall()
        count = defaultdict(Counter)
        examples = defaultdict(list)
        for r in rows:
            detail = json.loads(r["detail"])
            a = [felix.identity(k, round_number) for k in json.loads(r["a"])]
            b = [felix.identity(k, round_number) for k in json.loads(r["b"])]
            name = f"{r['kind']} ({detail.get('task_type')}{', image flag' if detail.get('image_flag') else ''})"
            sa, sb = {i for i in a if i >= 0}, {i for i in b if i >= 0}
            if r["kind"] in ("same", "duplicate"):
                state = ("no identity on one side" if not sa or not sb else
                         "honoured" if len(sa | sb) == 1 else "VIOLATED: two identities")
            else:
                state = ("no identity on one side" if not sa or not sb else
                         "VIOLATED: one identity" if sa & sb else "honoured")
            count[name][state] += 1
            if state.startswith("VIOLATED") or (state.startswith("no identity") and r["kind"] == "same"):
                examples[name].append(r["id"])
        print(f"-- round {round_number}: {len(rows)} constraints")
        for name in sorted(count):
            print(f"   {name:45s} {dict(count[name])}  e.g. constraint ids {examples[name][:5]}")


def implied(table: list[dict]) -> None:
    print("\n== 2. verdicts implied by earlier answers of the same batch (identities as the question showed them)")
    print("   same: the two groups are already connected by earlier 'same' answers; different: an earlier 'different'")
    print("   stands between the two connected sets. Image flags are left out of the groups.")
    for basis in (17, 18, 19):
        rows = [t for t in table if t["basis"] == basis and t["type"] in ("reidentify", "cross_view_match", "swap_check")]
        parent: dict[int, int] = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        different: set[frozenset] = set()
        result = defaultdict(Counter)
        settled_tasks = Counter()
        for t in rows:
            flagged = {k for k, f in t["flags"].items() if f != "bad_pose"}
            ids = {gid: {i for k, i in zip(g["keys"], g["identity_basis"]) if i >= 0 and k not in flagged}
                   for gid, g in t["groups"].items()}
            predicted_all = True
            pending = []
            for gid, g in t["groups"].items():
                if gid == "A" or g.get("verdict") not in ("same", "different"):
                    continue
                a, c = ids["A"], ids[gid]
                if not a or not c:
                    predicted_all = False
                    continue
                ra, rc = {find(i) for i in a}, {find(i) for i in c}
                if ra & rc:
                    prediction = "same"
                elif any(frozenset((x, y)) in different for x in ra for y in rc):
                    prediction = "different"
                else:
                    prediction = None
                    predicted_all = False
                result[t["type"]][(prediction, g["verdict"])] += 1
                pending.append((a, c, g["verdict"]))
            for a, c, verdict in pending:
                if verdict == "same":
                    root = find(next(iter(a)))
                    for i in a | c:
                        parent[find(i)] = root
                else:
                    different.update(frozenset((find(x), find(y))) for x in a for y in c)
            different = {frozenset(find(x) for x in pair) for pair in different}
            if pending:
                settled_tasks[(t["type"], predicted_all)] += 1
        for kind, counts in result.items():
            total = sum(counts.values())
            known = {k: v for k, v in counts.items() if k[0] is not None}
            right = sum(v for k, v in known.items() if k[0] == k[1])
            print(f"   basis round {basis} {kind:17s} verdicts {total:3d}; implied by earlier answers {sum(known.values()):3d} "
                  f"(agreeing {right}, contradicting {sum(known.values()) - right}) {dict(known)}; whole question implied: "
                  f"{settled_tasks[(kind, True)]} of {settled_tasks[(kind, True)] + settled_tasks[(kind, False)]}")


def flags_and_crowding(table: list[dict]) -> None:
    print("\n== 3. image flags against how much of the box another person's box covers (answers with exhaustive flags)")
    bins = [(0, 0.001, "no overlap"), (0.001, 0.1, "< 10%"), (0.1, 0.3, "10-30%"), (0.3, 0.6, "30-60%"), (0.6, 1.01, "> 60%")]
    count = defaultdict(Counter)
    for t in table:
        if t["answered"] < EXHAUSTIVE_FLAGS_FROM or t["type"] == "continuity":
            continue
        for g in t["groups"].values():
            for key, crowd in zip(g["keys"], g["crowd"]):
                name = next(label for lo, hi, label in bins if lo <= crowd < hi)
                count[name]["images"] += 1
                if key in t["flags"]:
                    count[name][t["flags"][key]] += 1
    for _, _, label in bins:
        c = count[label]
        n = max(1, c["images"])
        print(f"   {label:11s} images {c['images']:4d}  someone else {c['other_person']:3d} ({c['other_person'] / n:5.1%})  "
              f"two people in one pose {c['mixed']:3d} ({c['mixed'] / n:5.1%})  bad pose {c['bad_pose']:3d} ({c['bad_pose'] / n:5.1%})  "
              f"not a person {c['not_person']:2d}  unsure {c['unsure']:2d}")
    print("   continuity strips: switches marked per strip and overlap of the crops")
    for t in table:
        if t["type"] != "continuity":
            continue
        g = t["groups"]["A"]
        strip = t.get("strip") or {}
        crowd = g["crowd"]
        who = strip.get("who") or {}
        print(f"     #{t['id']} t={t['t']:7.1f}s {g['cameras']} crops {len(g['keys']):2d} switches {strip.get('switches')} "
              f"who {who} crops over 30% covered: {sum(c >= 0.3 for c in crowd)}/{len(crowd)} seconds {t['seconds'] and round(t['seconds'])}")


def level(t: dict) -> tuple[str, bool]:
    """(what the answer forces the engine to redo, whether it changes any label)."""
    flags = set(t["flags"].values())
    kind, outcome = t["type"], t["outcome"]
    changes = True
    if kind == "reidentify":
        need, changes = "identity", outcome.startswith("same")
    elif kind == "swap_check":
        need, changes = ("identity", False) if outcome == "stay" else ("association", True)
    elif kind == "cross_view_match":
        need, changes = ("association", True) if outcome.startswith("same") else ("identity", False)
    elif kind == "detection_triage":
        need, changes = "none", False
    elif kind == "pose_ownership":
        need, changes = ("association", outcome == "duplicate")
    elif kind == "continuity":
        need, changes = ("association", outcome != "continuous")
    else:
        need, changes = "full", True
    if outcome == "unsure":
        need, changes = "none", False
    if "other_person" in flags:
        need, changes = ("association" if need in ("none", "identity") else need), True
    if flags & {"mixed", "not_person", "bad_pose"}:
        need, changes = "tracker_input", True
    return need, changes


def levels(table: list[dict]) -> None:
    print("\n== 4. what each answer would force the engine to redo (the least that is logically needed)")
    print("   none: closes a question only; identity: identity links / swap check (seconds on the kept association);")
    print("   association: detections join or leave a track (a time window of the association); tracker_input: a detection")
    print("   is rejected or loses its keypoints (Autofit's input and the tracklets change: today's full lap)")
    count, label_change = Counter(), Counter()
    by_type = defaultdict(Counter)
    for t in table:
        need, changes = level(t)
        count[need] += 1
        label_change[changes] += 1
        by_type[t["type"]][need] += 1
    print("   all answers:", dict(count), "| answers that change a label:", label_change[True], "of", len(table))
    for kind, c in by_type.items():
        print(f"     {kind:18s} {dict(c)}")
    order = {"none": 0, "identity": 1, "association": 2, "tracker_input": 3, "full": 3}
    for name, sessions in (("all", None),):
        runs, current = [], 0
        for t in table:
            if order[level(t)[0]] <= 1:
                current += 1
            else:
                runs.append(current)
                current = 0
        runs.append(current)
        print(f"   in the order answered: runs of consecutive answers needing identity at most: median "
              f"{sorted(runs)[len(runs) // 2]}, longest {max(runs)}, runs {len(runs)}")
    # a simple dynamic schedule: identity re-decided after every answer; association for a window once K such answers
    # are pending; tracker lap once M such answers are pending
    for k_assoc, k_lap in ((5, 20), (10, 40), (20, 80)):
        pend_a = pend_l = n_identity = n_assoc = n_lap = 0
        for t in table:
            need = order[level(t)[0]]
            if need >= 1:
                n_identity += 1
            if need == 2:
                pend_a += 1
            if need == 3:
                pend_l += 1
            if pend_l >= k_lap:
                n_lap += 1
                pend_l = pend_a = 0
            elif pend_a >= k_assoc:
                n_assoc += 1
                pend_a = 0
        print(f"   schedule: identity after every answer that needs it -> {n_identity} runs; association window after "
              f"{k_assoc} pending -> {n_assoc} runs; lap after {k_lap} tracker-input answers -> {n_lap} laps "
              f"(the record had 2 rounds for these answers, a third pending)")


def classes(table: list[dict], db) -> None:
    print("\n== 5. classes with (almost) one answer: what a warm-up + audit scheme would have cost on the record")
    why_open = {}
    for r in db.execute("select subject, detail from unknowns where kind='association'"):
        detail = json.loads(r["detail"])
        why_open[r["subject"]] = [c.get("why_open") for c in detail.get("candidates", [])]
    captions = json.loads((SCRATCH / "captions.json").read_text(encoding="utf-8"))
    title = {r["id"]: json.loads(r["payload"]).get("title", "") for r in db.execute("select id, payload from tasks")}

    def in_class(t: dict) -> str | None:
        kind = t["type"]
        if t["outcome"] in ("unsure", "flags_only"):
            return None
        if kind == "cross_view_match":
            caption = captions.get(str(t["id"]), [])
            m = re.search(r"projected 3D pose; frames matching (\d+), frames compared (\d+)", caption[0]) if len(caption) == 1 else None
            if m and int(m.group(2)) >= 10 and int(m.group(1)) >= 0.5 * int(m.group(2)):
                return "cross-view: one candidate, by projected 3D pose, >= 10 frames compared, >= 50% matching"
            return "cross-view: everything else"
        if kind == "detection_triage":
            return "triage: single-camera piece of 100+ detections"
        if kind == "swap_check":
            e = t["evidence"] or {}
            crossing = "came very close" in title[t["id"]]
            if crossing and e.get("tracklets contradicting", 0) == 0 and e.get("closest distance (m)", 0) >= 0.3:
                return "swap check: crossing, no 2D tracklet contradicting, closest >= 0.3 m"
            return "swap check: everything else"
        if kind == "pose_ownership":
            return "pose ownership: both poses in 2+ frames" if (t["evidence"] or {}).get("frames where both appear", 0) >= 2 \
                else "pose ownership: one frame"
        return None

    expected = {"cross_view_match": "same:1", "detection_triage": "person", "swap_check": "stay", "pose_ownership": "duplicate"}
    groups = defaultdict(list)
    for t in table:
        name = in_class(t)
        if name:
            groups[name].append(t)
    for name, rows in sorted(groups.items()):
        n = len(rows)
        ok = [t["outcome"] == expected[t["type"]] for t in rows]
        wrong = n - sum(ok)
        lo, hi = wilson(wrong, n)
        seconds = sum(t["seconds"] or 0 for t in rows)
        late = [t for t in rows if t["answered"] >= EXHAUSTIVE_FLAGS_FROM]
        ref_other = sum(1 for t in late if any(t["flags"].get(k) in ("other_person",) for k in t["groups"]["A"]["keys"]))
        any_other = sum(1 for t in late if "other_person" in t["flags"].values())
        rej = sum(1 for t in late if set(t["flags"].values()) & {"mixed", "not_person", "bad_pose"})
        repeats = n - len({t["subject"] for t in rows})
        print(f"-- {name}")
        print(f"   answers {n} ({repeats} of them repeats of an earlier question), expected answer {sum(ok)}, other {wrong} "
              f"({wrong / n:.1%}; 95% {lo:.1%}-{hi:.1%}); reviewer time {seconds / 60:.1f} min")
        print(f"   by-catch an automatic answer would not have produced (answers with exhaustive flags, {len(late)}): "
              f"'someone else' on a reference image in {ref_other}, on any image in {any_other}; a rejected or bad pose in {rej}")
        for warm, every in ((10, 5), (20, 10), (30, 10), (59, 10)):
            humans = autos = missed = caught = 0
            streak, adopted = 0, False
            for i, good in enumerate(ok):
                if not adopted:
                    humans += 1
                    streak = streak + 1 if good else 0
                    adopted = streak >= warm
                    continue
                if autos % every == every - 1:  # an audit: the person still answers this one
                    humans += 1
                    autos += 1
                    if not good:
                        caught += 1
                        adopted, streak = False, 0
                    continue
                autos += 1
                missed += not good
            print(f"     warm-up {warm:2d} agreeing answers, then audit 1 in {every:2d}: person answers {humans:3d} of {n}, "
                  f"automatic {n - humans:3d}, automatic and wrong {missed}, class suspended by an audit {caught} time(s)")
    print("   bound after n agreeing answers with no exception (95%):", {n: f"{rule_of_three(n):.1%}" for n in (10, 20, 30, 59, 92, 149, 299)})
    for p in (0.05, 0.02, 0.01):
        print(f"   answers without an exception needed for a 95% bound of {p:.0%}: {math.ceil(math.log(0.05) / math.log(1 - p))}")

    print("\n== 6. OPEN unknowns of round 19 in the same classes (what is still waiting behind the round budget)")
    rows = db.execute("select kind, subject, severity, detail from unknowns where status='open'").fetchall()
    asked = {r["subject"] for r in db.execute("select subject from tasks where answer is not null")}
    count = Counter()
    volume = Counter()
    for r in rows:
        detail = json.loads(r["detail"])
        kind = r["kind"]
        name = kind
        if kind == "association":
            c = detail.get("candidates", [])
            if len(c) == 1 and c[0].get("evidence") == "projected 3D pose" and c[0].get("frames_compared", 0) >= 10 \
                    and c[0].get("frames_matching", 0) >= 0.5 * c[0]["frames_compared"]:
                name = f"association: one candidate by projected pose, >= 10 frames, >= 50% matching (open because: {c[0].get('why_open')})"
            else:
                name = f"association: other ({len(c)} candidates)"
        elif kind == "identity_swap":
            cues = detail.get("cues", {})
            name = ("identity_swap: crossing, no tracklet contradicting, >= 0.3 m" if detail.get("moment") == "crossing"
                    and cues.get("tracklets_contradicting", 0) == 0 and (detail.get("min_distance_m") or 0) >= 0.3
                    else f"identity_swap: other ({detail.get('moment')})")
        elif kind == "unassigned":
            name = "unassigned: policy question" if detail.get("policy_question") else \
                ("unassigned: piece of 100+ detections" if detail.get("detections", 0) >= 100 else "unassigned: shorter piece")
        elif kind == "pose_ownership":
            name = "pose_ownership: 2+ frames" if detail.get("frames_shared", 0) >= 2 else "pose_ownership: one frame"
        count[(name, r["subject"] in asked)] += 1
        volume[name] += r["severity"]
    for name in sorted({k[0] for k in count}):
        print(f"   {name:110s} open {count[(name, False)] + count[(name, True)]:4d} (already answered once: {count[(name, True)]:3d})")


def main() -> None:
    table = json.loads((SCRATCH / "tasks.json").read_text(encoding="utf-8"))
    table = [t for t in table if t["type"] not in ("operator_decision", "calibration_review")]
    db = database()
    audit_constraints(Felix(), db)
    implied(table)
    flags_and_crowding(table)
    levels(table)
    classes(table, db)


if __name__ == "__main__":
    main()

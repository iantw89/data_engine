"""Step 2: how repetitive is the reviewer's work, and would the first answer of a group of similar questions
have predicted the rest?

    .venv\\Scripts\\python.exe experiments\\answer_generalisation\\clusters.py  > <scratch>\\clusters.txt

Input: ``<scratch>/tasks.json`` (build_table.py). Nothing else is read.

Sections printed:
  A  exact repeats: an answered question whose subject (or whose set of judged images) was answered before.
  B  situation clusters under several definitions of "the same situation again" (single linkage within a task
     type): tasks by cluster size, answers and reviewer seconds in them.
       people   the questions share a tracked person (identity in round 19 of an image of the reference or of a
                candidate called the same) and are at most TAU seconds of recording apart
       place    the reference images are measured within 1.5 m of each other (3D), or - without a 3D position -
                in the same camera with box centres within 150 px, at most TAU seconds apart
       camera   same reference camera, at most TAU seconds apart
  C  replay in the order of answering: once the first K answers of a cluster agree, their outcome is taken for
     every later member. Reproduced / contradicted, against the baseline "always the commonest outcome of the
     task type" (which needs no cluster at all).
  D  the same replay with the answers already given in the WHOLE recording as the class (no cluster):
     sequential adoption after N agreeing answers of a type, optionally within an evidence class.

Outcome compared per type: swap_check stay / not stay; cross_view_match "first candidate" / anything else;
pose_ownership duplicate / two people; detection_triage person / not; reidentify "a candidate is the person"
/ "none of these"; continuity one person / changes person.
"""
from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict

from common import SCRATCH, wilson

TYPES = ["reidentify", "cross_view_match", "swap_check", "detection_triage", "pose_ownership", "continuity"]


def coarse(task: dict) -> str | None:
    kind, outcome = task["type"], task["outcome"]
    if outcome in ("unsure", "flags_only"):
        return None
    if kind == "swap_check":
        return "stay" if outcome == "stay" else "not_stay"
    if kind == "cross_view_match":
        return "first" if outcome == "same:1" else "other"
    if kind == "reidentify":
        return "match" if outcome.startswith("same") else "none"
    if kind == "continuity":
        return "one_person" if outcome == "continuous" else "changes"
    return outcome


def people(task: dict) -> set[int]:
    out = set()
    for gid, group in task["groups"].items():
        if gid == "A" or group.get("verdict") == "same" or task["type"] == "swap_check":
            out.update(i for i in group["identity_last"] if i >= 0)
    return out


def near_place(a: dict, b: dict) -> bool:
    ga, gb = a["groups"].get("A"), b["groups"].get("A")
    if not ga or not gb:
        return False
    if ga["pos"] and gb["pos"]:
        return sum((x - y) ** 2 for x, y in zip(ga["pos"][:2], gb["pos"][:2])) ** 0.5 <= 1.5
    for ka, ca in zip(ga["keys"], ga["centre"]):
        for kb, cb in zip(gb["keys"], gb["centre"]):
            if ca and cb and ka.split("/")[0] == kb.split("/")[0] and ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5 <= 150:
                return True
    return False


def linked(a: dict, b: dict, how: str, tau: float) -> bool:
    if a["t"] is None or b["t"] is None or abs(a["t"] - b["t"]) > tau:
        return False
    if how == "people":
        return bool(people(a) & people(b))
    if how == "place":
        return near_place(a, b)
    if how == "camera":
        return bool(set(a["groups"]["A"]["cameras"]) & set(b["groups"]["A"]["cameras"]))
    raise ValueError(how)


def cluster(tasks: list[dict], how: str, tau: float) -> list[list[dict]]:
    parent = list(range(len(tasks)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(tasks)):
        for j in range(i):
            if linked(tasks[i], tasks[j], how, tau):
                parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i, task in enumerate(tasks):
        groups[find(i)].append(task)
    return [sorted(g, key=lambda t: t["answered"]) for g in groups.values()]


def main() -> None:
    table = [t for t in json.loads((SCRATCH / "tasks.json").read_text(encoding="utf-8")) if t["type"] in TYPES]
    median = {k: statistics.median([t["seconds"] for t in table if t["type"] == k and t["seconds"]]) for k in TYPES}
    for t in table:
        t["sec"] = t["seconds"] if t["seconds"] else median[t["type"]]
    total_sec = sum(t["sec"] for t in table)
    print(f"{len(table)} answered questions, {total_sec / 60:.0f} min of answering (pauses over 5 min replaced by the type's median)")
    for k in TYPES:
        rows = [t for t in table if t["type"] == k]
        print(f"  {k:18s} {len(rows):4d} answers  {sum(t['sec'] for t in rows) / 60:6.1f} min  median {median[k]:5.1f} s  "
              f"outcomes {dict(Counter(coarse(t) for t in rows))}")

    # ---------------------------------------------------------------- A: exact repeats
    print("\n== A. exact repeats (in order of answering)")
    seen_subject, seen_images = {}, {}
    for k in TYPES:
        rows = [t for t in table if t["type"] == k]
        same_subject = same_images = agree = disagree = 0
        seconds = 0.0
        for t in sorted(rows, key=lambda t: t["answered"]):
            images = frozenset(key for g in t["groups"].values() for key in g["keys"])
            reference = frozenset(t["groups"]["A"]["keys"]) if "A" in t["groups"] else frozenset()
            earlier = seen_subject.get((k, t["subject"]))
            if earlier is None and reference:
                earlier = next((e for (kk, ref), e in seen_images.items() if kk == k and ref & reference), None)
                same_images += earlier is not None
            elif earlier is not None:
                same_subject += 1
            if earlier is not None:
                seconds += t["sec"]
                if coarse(earlier) == coarse(t):
                    agree += 1
                else:
                    disagree += 1
                    print(f"     differs: {k} #{earlier['id']} {earlier['outcome']} -> #{t['id']} {t['outcome']}")
            seen_subject[(k, t["subject"])] = t
            if reference:
                seen_images[(k, reference)] = t
        print(f"  {k:18s} same subject as an earlier answered question: {same_subject:3d}; other question sharing a "
              f"reference image: {same_images:3d}; same outcome {agree}, different {disagree}; {seconds / 60:.1f} min")

    # ---------------------------------------------------------------- B + C: situation clusters
    print("\n== B/C. situation clusters and replay of the first answers")
    for how, tau in [("people", 30), ("people", 120), ("people", 600), ("place", 30), ("place", 120), ("place", 600),
                     ("camera", 30), ("camera", 120)]:
        print(f"\n-- definition: {how}, within {tau} s of recording")
        for k in TYPES:
            rows = [t for t in table if t["type"] == k and coarse(t) is not None]
            if not rows:
                continue
            clusters = cluster(rows, how, tau)
            sizes = Counter(min(len(c), 5) if len(c) < 5 else 5 for c in clusters)
            in_multi = sum(len(c) for c in clusters if len(c) > 1)
            sec_multi = sum(t["sec"] for c in clusters if len(c) > 1 for t in c)
            after_first = sum(len(c) - 1 for c in clusters)
            pure = sum(1 for c in clusters if len(c) > 1 and len({coarse(t) for t in c}) == 1)
            multi = sum(1 for c in clusters if len(c) > 1)
            common = Counter(coarse(t) for t in rows).most_common(1)[0]
            line = (f"  {k:18s} n={len(rows):3d} clusters={len(clusters):3d} size1/2/3/4/5+ = "
                    f"{sizes[1]}/{sizes[2]}/{sizes[3]}/{sizes[4]}/{sizes[5]}  in clusters>1: {in_multi} answers "
                    f"({sec_multi / 60:.1f} min); answers after a cluster's first: {after_first}; "
                    f"clusters>1 with one outcome: {pure}/{multi}")
            print(line)
            for need in (1, 2, 3):
                reproduced = contradicted = base_right = 0
                wrong = []
                for c in clusters:
                    if len(c) <= need:
                        continue
                    first = {coarse(t) for t in c[:need]}
                    if len(first) != 1:
                        continue
                    adopted = next(iter(first))
                    for t in c[need:]:
                        if coarse(t) == adopted:
                            reproduced += 1
                        else:
                            contradicted += 1
                            wrong.append((t["id"], adopted, t["outcome"]))
                        base_right += coarse(t) == common[0]
                n = reproduced + contradicted
                if n:
                    lo, hi = wilson(contradicted, n)
                    print(f"       adopt after {need}: {n:3d} later answers covered, reproduced {reproduced}, contradicted "
                          f"{contradicted} ({contradicted / n:.1%}, 95% {lo:.1%}-{hi:.1%}); always-'{common[0]}' would be "
                          f"right on {base_right}/{n}; contradictions {wrong[:8]}")

    # ---------------------------------------------------------------- D: the type as the class
    print("\n== D. the whole type as one class: adopt the commonest outcome after N agreeing answers in a row")
    for k in TYPES:
        rows = sorted([t for t in table if t["type"] == k and coarse(t) is not None], key=lambda t: t["answered"])
        common = Counter(coarse(t) for t in rows).most_common(1)[0][0]
        wrong = sum(coarse(t) != common for t in rows)
        lo, hi = wilson(wrong, len(rows))
        print(f"  {k:18s} n={len(rows)} commonest '{common}': {len(rows) - wrong} right, {wrong} wrong ({wrong / len(rows):.1%}, 95% {lo:.1%}-{hi:.1%})")

    # evidence classes
    print("\n== D2. evidence classes")
    rows = [t for t in table if t["type"] == "cross_view_match" and coarse(t) is not None]
    payloads = json.loads((SCRATCH / "captions.json").read_text(encoding="utf-8")) if (SCRATCH / "captions.json").is_file() else {}
    by = defaultdict(lambda: [0, 0, []])
    for t in rows:
        caption = payloads.get(str(t["id"]), [""])
        n_candidates = len(caption)
        m = re.search(r"projected 3D pose; frames matching (\d+), frames compared (\d+)", caption[0] if caption else "")
        if m and n_candidates == 1:
            share = int(m.group(1)) / max(1, int(m.group(2)))
            name = ("1 candidate, projected pose, matching >= 90%" if share >= 0.9 else
                    "1 candidate, projected pose, matching 50-90%" if share >= 0.5 else "1 candidate, projected pose, matching < 50%")
            name += ", >= 10 frames" if int(m.group(2)) >= 10 else ", < 10 frames"
        elif n_candidates == 1:
            name = "1 candidate, two-view geometry"
        else:
            name = "2+ candidates"
        by[name][0] += 1
        by[name][1] += coarse(t) == "first"
        if coarse(t) != "first":
            by[name][2].append(t["id"])
    for name, (n, first, ids) in sorted(by.items()):
        lo, hi = wilson(n - first, n)
        print(f"  cross_view_match / {name:55s} n={n:3d} first candidate confirmed {first:3d}; not: {n - first} "
              f"(95% upper bound {hi:.1%}) {ids}")
    rows = [t for t in table if t["type"] == "swap_check" and coarse(t) is not None]
    by = defaultdict(lambda: [0, 0, Counter()])
    for t in rows:
        e = t["evidence"] or {}
        contra, agree = e.get("tracklets contradicting", 0), e.get("tracklets agreeing", 0)
        d = e.get("closest distance (m)", 9)
        name = (f"tracklets contradicting {'0' if contra == 0 else '1+'}, agreeing {'0' if agree == 0 else '1+'}, "
                f"closest {'< 0.3 m' if d < 0.3 else '>= 0.3 m'}")
        by[name][0] += 1
        by[name][1] += coarse(t) == "stay"
        by[name][2][t["outcome"]] += 1
    for name, (n, stay, outcomes) in sorted(by.items()):
        lo, hi = wilson(n - stay, n)
        print(f"  swap_check / {name:62s} n={n:3d} stay {stay:3d} (not stay: 95% upper bound {hi:.1%}) {dict(outcomes)}")
    rows = [t for t in table if t["type"] == "pose_ownership" and coarse(t) is not None]
    by = defaultdict(lambda: [0, 0])
    for t in rows:
        e = t["evidence"] or {}
        name = f"frames where both appear {'1' if e.get('frames where both appear', 0) <= 1 else '2+'}"
        by[name][0] += 1
        by[name][1] += coarse(t) == "duplicate"
    for name, (n, dup) in sorted(by.items()):
        lo, hi = wilson(n - dup, n)
        print(f"  pose_ownership / {name:40s} n={n:3d} duplicate {dup:3d} (two people: 95% upper bound {hi:.1%})")


if __name__ == "__main__":
    main()

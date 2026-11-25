"""Measurement 2: where did the human work go on felix - head problems or tail problems?

    python experiments/head_first/human_work.py

Every task of the felix workspace (a scratch copy of its database) is placed on the solution the reviewer saw when
answering it (the latest round finished before the answer; unanswered tasks: the round they were created in), and
its *detections at stake* are found there:

  reidentify           the new track (component) the question is about
  cross_view_match     the single-camera piece (tracklet atom) in question
  detection_triage     every piece of the chain the answer covers
  swap_check           both identities from the moment of the crossing on, at most 5 minutes
  continuity           the stretch of the single-camera tracklet shown in the strip
  pose_ownership       the two detections
  operator_decision / calibration_review: policy or global, not classified

Head detections are those of ``common`` (clear view AND seen by 2+ cameras in the latest solution, r019). A task is a
HEAD task when at least 100 of its detections at stake are head detections (10 s of clear multi-view footage at
10 Hz) and they are at least half of them; otherwise TAIL. (Other thresholds are printed as a sensitivity check.)

Reviewer seconds: the time since the previous answer when it is under 10 minutes (a longer gap is a break; such an
answer gets the median of its type). Single-image flags before 2026-11-19 22:11 undercount (reviewer fatigue).

Writes <scratch>/report_human_work.txt and <scratch>/tasks_classified.json. Read-only on the workspace.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

HEAD_MIN = 100
HEAD_SHARE = 0.5
BREAK_S = 600.0
FLAGS_EXHAUSTIVE = datetime(2026, 11, 19, 22, 11).timestamp()


def classify(n_head: int, n_total: int, head_min: int = HEAD_MIN, share: float = HEAD_SHARE) -> str:
    return "head" if n_head >= head_min and n_head >= share * max(n_total, 1) else "tail"


class StakeFinder:
    """Detections at stake of a task or an unknown, on one round's solution."""

    def __init__(self, table, index, scene):
        self.table, self.index, self.scene = table, index, scene
        self._tracklet = None

    def tracklet(self) -> np.ndarray:
        if self._tracklet is None:
            out = np.full(len(self.table["t"]), -1, np.int64)
            for camera in self.scene.cameras:
                sel = np.flatnonzero(self.table["cam"] == camera.index)
                out[sel] = camera.raw_tracklet[self.table["row"][sel]]
            self._tracklet = out
        return self._tracklet

    def idx(self, keys) -> np.ndarray:
        found = [self.index(k) for k in keys or []]
        return np.array([k for k in found if k >= 0], np.int64)

    def __call__(self, kind: str, subject: str, payload: dict, view: dict) -> tuple[np.ndarray, dict]:
        """(table indices at stake, facts)."""
        facts: dict = {}
        ref = self.idx(payload.get("reference_keys"))
        if kind in ("identity_link", "reidentify"):
            if payload.get("conflict"):
                facts["conflict"] = True
            key = subject.split(":", 1)[1] if subject.startswith("identity_link:") else None
            anchor = self.idx([key]) if key else ref
            if not len(anchor):
                anchor = ref
            comps = view["component"][anchor]
            comps = comps[comps >= 0]
            if not len(comps):
                return ref, facts
            comp = Counter(comps.tolist()).most_common(1)[0][0]
            stake = np.flatnonzero(view["component"] == comp)
            facts["component"] = int(comp)
            facts["identity"] = int(view["identity"][stake[0]]) if len(stake) else -1
            return stake, facts
        if kind in ("association", "cross_view_match"):
            key = subject.split(":", 1)[1] if subject.startswith("association:") else None
            anchor = self.idx([key]) if key else ref
            if not len(anchor):
                anchor = ref
            atoms = np.unique(np.concatenate([view["atom"][anchor], view["atom"][ref]]) if len(ref) else view["atom"][anchor])
            atoms = atoms[atoms >= 0]
            return np.flatnonzero(np.isin(view["atom"], atoms)), facts
        if kind in ("unassigned", "detection_triage"):
            keys = payload.get("member_keys") or payload.get("reference_keys") or []
            anchor = self.idx(keys)
            atoms = np.unique(view["atom"][anchor])
            atoms = atoms[atoms >= 0]
            return np.flatnonzero(np.isin(view["atom"], atoms)), facts
        if kind in ("identity_swap", "swap_check"):
            ids = set(view["identity"][ref][view["identity"][ref] >= 0].tolist())
            for candidate in payload.get("candidates") or []:
                cand = self.idx(candidate.get("keys"))
                ids |= set(view["identity"][cand][view["identity"][cand] >= 0].tolist())
            t0 = int(round(float(payload.get("time_seconds") or 0) * 10))
            t = self.table["t"]
            stake = np.flatnonzero(np.isin(view["identity"], list(ids)) & (t >= t0) & (t <= t0 + 3000))
            facts["identities"] = sorted(int(i) for i in ids)
            return stake, facts
        if kind in ("tracklet_purity", "continuity"):
            if not len(ref):
                return ref, facts
            tracklet = self.tracklet()
            trk = tracklet[ref[0]]
            t = self.table["t"]
            lo, hi = t[ref].min(), t[ref].max()
            stake = np.flatnonzero((tracklet == trk) & (t >= lo) & (t <= hi)) if trk >= 0 else ref
            return stake, facts
        if kind in ("pose_ownership",):
            keys = subject.split(":", 1)[1].split("|") if ":" in subject else payload.get("reference_keys")
            return self.idx(keys), facts
        return np.zeros(0, np.int64), facts


def shown_keys(payload: dict) -> list[str]:
    keys = list(payload.get("reference_keys") or [])
    for candidate in payload.get("candidates") or []:
        keys.extend(candidate.get("keys") or [])
    for panel in payload.get("context_panels") or []:
        keys.extend(panel.get("highlight") or [])
    return keys


def outcome(task: dict) -> str:
    answer = task["answer"] or {}
    if task["type"] in ("reidentify", "cross_view_match", "swap_check"):
        values = list((answer.get("candidates") or {}).values())
        if "same" in values:
            return "same"
        if "unsure" in values:
            return "unsure"
        if values and all(v == "different" for v in values):
            return "none"
        return "no verdict (flags only)"
    if task["type"] == "detection_triage":
        return str(answer.get("verdict"))
    if task["type"] == "pose_ownership":
        return {"same": "one person", "different": "two people"}.get((answer.get("candidates") or {}).get("B"), "unsure")
    if task["type"] == "continuity":
        return str(answer.get("verdict"))
    return str(answer.get("choice"))


def spearman(a, b) -> float:
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    table = common.detection_table("felix")
    dirs = common.round_dirs("felix")
    ws, scene = common.open_scene("felix")
    db = common.database_copy("felix")
    rounds = {r: (s, f) for r, s, f in db.execute("select round, started, finished from rounds")}
    by_name = {int(d.name[1:]): d for d in dirs}
    views: dict[int, dict] = {}

    def view(r: int) -> dict:
        if r not in views:
            views[r] = common.round_view("felix", by_name[r], table)
        return views[r]

    final = view(max(by_name))
    head = table["clear"] & final["multi"]
    index = common.KeyIndex("felix", table)
    stake = StakeFinder(table, index, scene)
    tasks = common.load_tasks(db)

    def round_for(task: dict) -> int:
        moment = task["answered"] or task["created"]
        done = [r for r in by_name if rounds.get(r, (0, None))[1] is not None and rounds[r][1] <= moment]
        return max(done) if done else min(by_name)

    # reviewer seconds
    answered = sorted((t for t in tasks if t["answered"] is not None and t["answered_by"] != "ian"), key=lambda t: t["answered"])
    seconds = {}
    previous = None
    for task in answered:
        gap = task["answered"] - previous if previous is not None else None
        seconds[task["id"]] = gap if gap is not None and gap <= BREAK_S else None
        previous = task["answered"]
    medians = {}
    for kind in {t["type"] for t in answered}:
        values = [seconds[t["id"]] for t in answered if t["type"] == kind and seconds[t["id"]] is not None]
        medians[kind] = float(np.median(values)) if values else 30.0
    for task in answered:
        if seconds[task["id"]] is None:
            seconds[task["id"]] = medians[task["type"]]

    records = []
    for task in tasks:
        kind = task["payload"].get("unknown", {}).get("kind") or task["subject"].split(":")[0]
        subject = task["payload"].get("unknown", {}).get("subject") or task["subject"]
        r = round_for(task)
        if task["type"] in ("operator_decision", "calibration_review"):
            cls, at = "policy", np.zeros(0, np.int64)
            facts = {}
        else:
            at, facts = stake(task["type"], subject, task["payload"], view(r))
            cls = None
        n_total, n_head = int(len(at)), int(head[at].sum()) if len(at) else 0
        if cls is None:
            cls = classify(n_head, n_total)
            if facts.get("conflict"):
                cls = "conflict"
        shown = stake.idx(shown_keys(task["payload"]))
        flags = (task["answer"] or {}).get("images") or {}
        unsure_flags = sum(1 for f in flags.values() if isinstance(f, dict) and f.get("exclude") == "unsure")
        # identities involved (for "bears on"): of the reference and the candidates, on the same view
        v = view(r)
        involved = set()
        for keys in [task["payload"].get("reference_keys") or []] + [c.get("keys") or [] for c in task["payload"].get("candidates") or []]:
            ii = stake.idx(keys)
            involved |= set(int(x) for x in v["identity"][ii] if x >= 0)
        cand_spans = []
        for c in task["payload"].get("candidates") or []:
            ii = stake.idx(c.get("keys"))
            if len(ii):
                cand_spans.append(float(np.max(v["span_s"][ii])))
        span = float(np.max(v["span_s"][at])) if len(at) else 0.0
        records.append({
            "id": task["id"], "type": task["type"], "status": task["status"], "round": task["round"], "view": r,
            "priority": task["priority"], "answered": task["answered"], "batch": task["applied_round"] or (
                "pending" if task["answered"] else None),
            "class": cls, "n_total": n_total, "n_head": n_head, "span_s": span,
            "clear_share_at_stake": float(table["clear"][at].mean()) if len(at) else None,
            "multi_share_at_stake": float(final["multi"][at].mean()) if len(at) else None,
            "shown": int(len(shown)), "shown_clear": int(table["clear"][shown].sum()) if len(shown) else 0,
            "unsure_flags": unsure_flags, "flags": len(flags), "exhaustive_flags": bool(task["answered"] and task["answered"] >= FLAGS_EXHAUSTIVE),
            "outcome": outcome(task) if task["answer"] else None, "seconds": seconds.get(task["id"]),
            "identities": sorted(involved), "candidate_spans": cand_spans, **facts})
    (common.SCRATCH / "tasks_classified.json").write_text(json.dumps(records, indent=0), encoding="utf-8")

    done = [r for r in records if r["answered"] is not None]
    lines = ["# Where the human work went (felix)", "",
             f"Tasks: {len(records)}; answered: {len(done)} (applied in round 18: {sum(1 for r in done if r['batch'] == 18)}, "
             f"round 19: {sum(1 for r in done if r['batch'] == 19)}, pending: {sum(1 for r in done if r['batch'] == 'pending')}, "
             f"other: {sum(1 for r in done if r['batch'] not in (18, 19, 'pending'))}). Head task: >= {HEAD_MIN} head detections at "
             f"stake and >= {HEAD_SHARE:.0%} of them.", ""]
    lines += ["## By task type (answered tasks)", "",
              "| Type | created | answered | head | tail | other | reviewer min, head | reviewer min, tail | median detections at stake (head / tail) | median head share at stake (tail tasks) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    types = ["reidentify", "swap_check", "continuity", "cross_view_match", "detection_triage", "pose_ownership", "operator_decision", "calibration_review"]
    total = Counter()
    for kind in types:
        rows = [r for r in done if r["type"] == kind]
        created = sum(1 for r in records if r["type"] == kind)
        h = [r for r in rows if r["class"] == "head"]
        t = [r for r in rows if r["class"] == "tail"]
        o = [r for r in rows if r["class"] not in ("head", "tail")]
        sh, st = sum(r["seconds"] or 0 for r in h) / 60, sum(r["seconds"] or 0 for r in t) / 60
        mh = int(np.median([r["n_total"] for r in h])) if h else 0
        mt = int(np.median([r["n_total"] for r in t])) if t else 0
        share_t = np.median([r["n_head"] / max(r["n_total"], 1) for r in t]) if t else float("nan")
        lines.append(f"| {kind} | {created} | {len(rows)} | {len(h)} | {len(t)} | {len(o)} | {sh:.0f} | {st:.0f} | {mh:,} / {mt:,} | {share_t:.2f} |")
        total.update({"answered": len(rows), "head": len(h), "tail": len(t), "other": len(o), "sh": sh, "st": st})
    lines.append(f"| all | {len(records)} | {total['answered']} | {total['head']} | {total['tail']} | {total['other']} | {total['sh']:.0f} | {total['st']:.0f} | | |")
    lines += ["", "## By batch", "", "| Batch (applied in round) | answered | head | tail | other | reviewer min head / tail | head detections at stake, head tasks / tail tasks |", "|---|---|---|---|---|---|---|"]
    for batch in (18, 19, "pending"):
        rows = [r for r in done if r["batch"] == batch]
        h = [r for r in rows if r["class"] == "head"]
        t = [r for r in rows if r["class"] == "tail"]
        lines.append(f"| {batch} | {len(rows)} | {len(h)} | {len(t)} | {len(rows) - len(h) - len(t)} | "
                     f"{sum(r['seconds'] or 0 for r in h) / 60:.0f} / {sum(r['seconds'] or 0 for r in t) / 60:.0f} | "
                     f"{sum(r['n_head'] for r in h):,} / {sum(r['n_head'] for r in t):,} |")
    lines += ["", "Sensitivity of the split (answered tasks, head / tail):"]
    for head_min, share in ((30, 0.5), (100, 0.5), (300, 0.5), (100, 0.7), (1000, 0.5)):
        c = Counter(classify(r["n_head"], r["n_total"], head_min, share) for r in done if r["class"] in ("head", "tail"))
        lines.append(f"  >= {head_min} head detections and >= {share:.0%}: {c['head']} / {c['tail']}")
    lines += ["", "## What the reviewer was shown", "",
              "| Type | class | tasks | images shown | clear | 'unsure' flags per task (exhaustive batches) |", "|---|---|---|---|---|---|"]
    for kind in types[:6]:
        for cls in ("head", "tail"):
            rows = [r for r in done if r["type"] == kind and r["class"] == cls]
            if not rows:
                continue
            shown = sum(r["shown"] for r in rows)
            clear = sum(r["shown_clear"] for r in rows)
            ex = [r for r in rows if r["exhaustive_flags"]]
            uf = np.mean([r["unsure_flags"] for r in ex]) if ex else float("nan")
            lines.append(f"| {kind} | {cls} | {len(rows)} | {shown} | {100 * clear / max(shown, 1):.0f}% | {uf:.2f} (n={len(ex)}) |")
    lines += ["", "## Answers by class", ""]
    for kind in types[:6]:
        for cls in ("head", "tail"):
            rows = [r for r in done if r["type"] == kind and r["class"] == cls]
            if rows:
                lines.append(f"  {kind} {cls}: " + ", ".join(f"{k} {v}" for k, v in Counter(r["outcome"] for r in rows).most_common()))
    # order
    lines += ["", "## Order: priority (= detections at stake) against head detections at stake", "",
              "Spearman correlation of the engine's priority with the head detections at stake, among the tasks created in "
              "one round, per type; and how many of them were tail tasks.", "",
              "| Round | type | tasks created | rho(priority, head at stake) | tail tasks |", "|---|---|---|---|---|"]
    for rnd in sorted({r["round"] for r in records}):
        for kind in types[:6]:
            rows = [r for r in records if r["round"] == rnd and r["type"] == kind]
            if len(rows) < 3:
                continue
            rho = spearman([r["priority"] for r in rows], [r["n_head"] for r in rows])
            lines.append(f"| {rnd} | {kind} | {len(rows)} | {rho:.2f} | {sum(1 for r in rows if r['class'] == 'tail')} |")
    # tail tasks answered while a head task about the same identities was still open
    lines += ["", "## Tail tasks answered while a head task naming the same identities was unanswered", ""]
    for batch in (18, 19, "pending"):
        rows = [r for r in done if r["batch"] == batch]
        heads_open = [r for r in records if r["class"] == "head" and r["view"] == (rows[0]["view"] if rows else None)
                      and (r["answered"] is None or (rows and r["answered"] >= min(x["answered"] for x in rows)))]
        tails = [r for r in rows if r["class"] == "tail"]
        bearing = 0
        for t in tails:
            if any(set(t["identities"]) & set(h["identities"]) and (h["answered"] is None or h["answered"] > t["answered"])
                   for h in heads_open):
                bearing += 1
        unsettled = sum(1 for t in tails if t["candidate_spans"] and max(t["candidate_spans"]) < 300)
        lines.append(f"  batch {batch}: {len(tails)} tail tasks; {bearing} share an identity with a head task answered later "
                     f"or never; {unsettled} had only candidates in identities shorter than 5 min")
    common.write_report("report_human_work.txt", lines)


if __name__ == "__main__":
    main()

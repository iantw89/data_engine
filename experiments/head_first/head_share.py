"""Measurement 1: what is the head and what is the tail, and how much of the head is in long-lived tracks?

    python experiments/head_first/head_share.py golden|felix

Per kept detection on the timeline (``common.detection_table``): clear view (the engine's rule), multi-view (golden:
the reference person is labelled in 2+ cameras at that instant; felix: the detection's component in the LATEST
solution has detections in 2+ cameras at that instant), head = clear AND multi-view. Then, for every round that kept
its solution, the share of head (and tail) detections that are in an identity spanning >= 60 s / >= 300 s, and on
golden whether that identity is the reference person's main identity ("settled right").

For the latest round: what keeps the head detections that are NOT in a long-lived track out of one (no 3D component,
a short identity), and which open unknowns name their component.

Writes <scratch>/report_head_share_<name>.txt and <scratch>/head_share_<name>.json. Read-only on the workspaces.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402


def pct(a, b) -> str:
    return f"{100.0 * a / max(b, 1):.1f}%"


def main() -> None:
    name = sys.argv[1]
    table = common.detection_table(name)
    dirs = common.round_dirs(name)
    final = common.round_view(name, dirs[-1], table)
    lines = [f"# Head and tail, {name} (latest round with a solution: {dirs[-1].name})", ""]
    scope = table["labelled_frame"] & (table["person"] >= 0) if name == "golden" else np.ones(len(table["t"]), bool)
    multi = common.head_mask(name, table, final)
    head = table["clear"] & multi & scope
    reason = common.tail_reason(table, multi)
    n = int(scope.sum())
    lines.append(f"Detections in scope: {n:,}" + (" (golden: labelled frames, matched to a reference person; 2 Hz)"
                                                  if name == "golden" else " (felix: every kept detection on the timeline, 10 Hz)"))
    if name == "golden":
        unlabelled = table["labelled_frame"] & (table["person"] < 0)
        lines.append(f"Not in scope: {int(unlabelled.sum()):,} detections on labelled frames that match no reference person "
                     f"(false detections, or people the reference does not label); clear {pct(int((unlabelled & table['clear']).sum()), int(unlabelled.sum()))}; "
                     f"in a 3D identity of the latest round {pct(int((unlabelled & (final['identity'] >= 0)).sum()), int(unlabelled.sum()))}")
    lines.append("")
    lines.append("| Class (first failing reason) | Detections | Share |")
    lines.append("|---|---|---|")
    for r in ("head", "single", "cut", "small", "partial", "overlapped"):
        k = int(((reason == r) & scope).sum())
        lines.append(f"| {r} | {k:,} | {pct(k, n)} |")
    # non-exclusive breakdown of the tail
    tail = scope & ~head
    lines.append("")
    lines.append("Tail, not exclusive (a detection can fail several):")
    for label, mask in (("single-view", ~multi), ("small < 96 px", table["height"] < 96), ("< 64 px", table["height"] < 64),
                        ("< 13 joints", table["joints"] < 13), ("cut by border", table["cut"]),
                        ("overlap > 0.2", table["overlap"] > 0.2), ("unclear (any)", ~table["clear"])):
        lines.append(f"  {label}: {int((mask & tail).sum()):,} ({pct(int((mask & tail).sum()), int(tail.sum()))} of the tail, "
                     f"{pct(int((mask & scope).sum()), n)} of all)")
    cut = table["cut"] & scope
    lines.append(f"  border-cut detections: {int(cut.sum()):,} ({pct(int(cut.sum()), n)} of all); of them "
                 f"{pct(int((cut & (table['joints'] >= 13)).sum()), int(cut.sum()))} still have >= 13 joints 'found' "
                 f"(a skeleton fitted into what is visible), {pct(int((cut & multi).sum()), int(cut.sum()))} are multi-view, "
                 f"{pct(int((cut & (final['identity'] >= 0)).sum()), int(cut.sum()))} are in a 3D identity of the latest round")
    if name == "golden":
        # the same with the engine's multi-view (final round) instead of the reference, for comparison with felix
        engine_head = table["clear"] & final["multi"] & scope
        lines.append(f"  head by the engine's own multi-view (latest round) instead of the reference: "
                     f"{int(engine_head.sum()):,} ({pct(int(engine_head.sum()), n)}); both agree on "
                     f"{pct(int((engine_head == head)[scope].sum()), n)}")
    # people: is anyone never in the head?
    if name == "golden":
        per_person = Counter(table["person"][scope].tolist())
        head_person = Counter(table["person"][head].tolist())
        lines.append("")
        lines.append("Golden people and their head share (labelled detections):")
        for p, k in sorted(per_person.items()):
            lines.append(f"  person {p}: {k:,} detections, head {pct(head_person.get(p, 0), k)}")
    lines.append("")
    lines.append("## Head (and tail) in long-lived identities, per round")
    lines.append("")
    header = ("| Round | identities (3D) | head in 3D identity | head in >= 60 s | head in >= 300 s | head in >= 600 s | "
              "head in >= 1200 s | head in the 20 / 30 largest identities | tail in >= 60 s | tail in >= 300 s |")
    if name == "golden":
        header += " head settled right (person's main identity) | head in >= 60 s identity of the right person |"
    lines.append(header)
    lines.append("|" + "---|" * (header.count("|") - 1))
    rounds = {}
    for directory in dirs:
        view = final if directory == dirs[-1] else common.round_view(name, directory, table)
        has = view["identity"] >= 0
        n_id = len(np.unique(view["identity"][has]))
        long60, long300 = view["span_s"] >= 60, view["span_s"] >= 300
        h = int(head.sum())
        long600, long1200 = view["span_s"] >= 600, view["span_s"] >= 1200
        # person-long tracks: the owner expects 20-30 people in the felix hour (17 on golden); the share of the head
        # in the K identities holding the most head detections is an upper bound of "head in person-long tracks"
        per_identity = Counter(view["identity"][head & has].tolist())
        top = {k: sum(c for _, c in per_identity.most_common(k)) for k in (20, 30)}
        row = (f"| {directory.name} | {n_id} | {pct(int((head & has).sum()), h)} | {pct(int((head & long60).sum()), h)} | "
               f"{pct(int((head & long300).sum()), h)} | {pct(int((head & long600).sum()), h)} | "
               f"{pct(int((head & long1200).sum()), h)} | {pct(top[20], h)} / {pct(top[30], h)} | "
               f"{pct(int((tail & long60).sum()), int(tail.sum()))} | "
               f"{pct(int((tail & long300).sum()), int(tail.sum()))} |")
        record = {"identities": n_id, "head": h, "head_in_3d": int((head & has).sum()), "head_60": int((head & long60).sum()),
                  "head_300": int((head & long300).sum()), "head_600": int((head & long600).sum()),
                  "head_1200": int((head & long1200).sum()), "head_top20": top[20], "head_top30": top[30],
                  "tail": int(tail.sum()), "tail_60": int((tail & long60).sum()),
                  "tail_300": int((tail & long300).sum())}
        if name == "golden":
            person = table["person"]
            sel = scope & has
            counts = defaultdict(Counter)
            for i, p in zip(view["identity"][sel], person[sel]):
                counts[int(p)][int(i)] += 1
            main = {p: c.most_common(1)[0][0] for p, c in counts.items()}
            majority = defaultdict(Counter)
            for i, p in zip(view["identity"][sel], person[sel]):
                majority[int(i)][int(p)] += 1
            major = {i: c.most_common(1)[0][0] for i, c in majority.items()}
            ident = view["identity"]
            settled = np.array([bool(has[k]) and main.get(int(person[k])) == int(ident[k]) and major.get(int(ident[k])) == int(person[k])
                                for k in range(len(person))])
            right_long = np.array([bool(has[k]) and long60[k] and major.get(int(ident[k])) == int(person[k])
                                   for k in range(len(person))])
            row += f" {pct(int((head & settled).sum()), h)} | {pct(int((head & right_long).sum()), h)} |"
            record.update({"head_settled": int((head & settled).sum()), "head_long_right": int((head & right_long).sum())})
        lines.append(row)
        rounds[directory.name] = record
        print(row, flush=True)
    # what blocks the rest (latest round)
    lines.append("")
    lines.append(f"## Head detections not in a >= 60 s identity, latest round ({dirs[-1].name})")
    lines.append("")
    out = head & ~(final["span_s"] >= 60)
    no3d = out & (final["identity"] < 0)
    short = out & (final["identity"] >= 0)
    lines.append(f"  {int(out.sum()):,} of {int(head.sum()):,} head detections ({pct(int(out.sum()), int(head.sum()))}): "
                 f"{int(no3d.sum()):,} in no 3D identity (no component, or a single-camera one), {int(short.sum()):,} in an "
                 f"identity shorter than 60 s")
    spans = final["span_s"][short]
    if len(spans):
        lines.append(f"  spans of those short identities (per detection): median {np.median(spans):.1f} s, "
                     f"p25 {np.percentile(spans, 25):.1f}, p75 {np.percentile(spans, 75):.1f}")
    ids_short = np.unique(final["identity"][short])
    lines.append(f"  distinct short identities holding them: {len(ids_short)}")
    # open unknowns naming those components
    if name == "felix" or name == "golden":
        db = common.database_copy(name)
        index = common.KeyIndex(name, table)
        comp_of_unknown = defaultdict(set)
        for kind, subject, detail in db.execute("select kind, subject, detail from unknowns where status='open'"):
            detail = json.loads(detail)
            keys = []
            if kind == "identity_link":
                keys = detail.get("reference_keys") or []
            elif kind in ("association", "unassigned"):
                keys = detail.get("reference_keys") or []
            elif kind == "identity_swap":
                keys = detail.get("reference_keys") or []
            for key in keys:
                k = index(key)
                if k >= 0 and final["component"][k] >= 0:
                    comp_of_unknown[int(final["component"][k])].add(kind)
        blocked = Counter()
        for k in np.flatnonzero(out):
            kinds = comp_of_unknown.get(int(final["component"][k]), set()) if final["component"][k] >= 0 else set()
            blocked[",".join(sorted(kinds)) or "(no open unknown names its component)"] += 1
        lines.append("  open unknowns that name the component of those head detections (detections):")
        for key, k in blocked.most_common():
            lines.append(f"    {key}: {k:,}")
    common.write_report(f"report_head_share_{name}.txt", lines)
    (common.SCRATCH / f"head_share_{name}.json").write_text(json.dumps(rounds, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

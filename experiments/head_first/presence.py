"""Measurement 3a (golden): once the head is settled, how many tail items does "who could be where" decide?

    python experiments/head_first/presence.py [round, default: latest]

The golden reference stands in for a settled head. Every 3D component of the engine's solution (the round's
``tracks3d.npz``) is given the reference person most of its labelled detections show; a person's SETTLED TRACK is the
union of the measured 3D poses of all its components (what perfect head answers would give). Variant "settled, long
only": only components of identities spanning >= 60 s are linked (head solved, tail fragments not).

Tail items (truth: the reference person most of their labelled detections show, or "nobody" when most are labelled
by no reference person):
  piece      a single-camera tracklet piece of >= 5 detections that is in no 3D identity
  fragment   a 3D identity spanning < 60 s (its own components are left out of every candidate's track)

For each item and each candidate track (a settled person, or - as today - an engine identity), at up to 40 instants of
the item: a candidate measured at that instant must project onto the item's box (piece: IoU of the projected joints'
box >= 0.05, else "elsewhere") or be within 1 m of it (fragment); a candidate unmeasured at that instant must have been
able to reach the item from its last position before and its next position after (speed v, plus 0.5 m; piece: distance
of its root to the camera ray through the box centre). A candidate is EXCLUDED when at least max(2, 10%) of the instants
say so. What is left is FEASIBLE. Nothing here uses appearance.

Reported per pool (today's identities / settled persons / settled long only) and speed (12 m/s: the engine's candidate
gate; 2.5 m/s): feasible candidates per item, how often the true person is feasible (an exclusion rule must never
remove it), how often exactly one is feasible and whether that one is right, and the same for "nobody" items.

Writes <scratch>/report_presence.txt and <scratch>/presence_items.json (feasible sets, used by gallery.py).
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

INCH = 0.0254
SAMPLES = 40
MIN_PIECE = 5
NEAR_FRAMES = 2


class Track:
    def __init__(self, t: np.ndarray, root: np.ndarray, xyz: np.ndarray):
        order = np.argsort(t, kind="stable")
        t, root, xyz = t[order], root[order], xyz[order]
        keep = np.isfinite(root[:, 0])
        t, root, xyz = t[keep], root[keep], xyz[keep]
        uniq, first = np.unique(t, return_index=True)
        self.t, self.root, self.xyz = uniq, root[first].astype(np.float64), xyz[first].astype(np.float64)


def build_tracks(frames: dict, groups: dict[int, list[int]], exclude: set[int] = frozenset()) -> dict[int, Track]:
    """groups: track id -> components; frames: component -> (t, root, xyz)."""
    out = {}
    for key, comps in groups.items():
        comps = [c for c in comps if c not in exclude and c in frames]
        if not comps:
            continue
        t = np.concatenate([frames[c][0] for c in comps])
        root = np.concatenate([frames[c][1] for c in comps])
        xyz = np.concatenate([frames[c][2] for c in comps])
        track = Track(t, root, xyz)
        if len(track.t):
            out[key] = track
    return out


def iou(a: np.ndarray, b: np.ndarray) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(union, 1e-9)


def ray_distance(point: np.ndarray, origin: np.ndarray, direction: np.ndarray) -> float:
    v = point - origin
    s = float(v @ direction)
    return float(np.linalg.norm(v if s < 0 else v - s * direction))


def judge(track: Track, samples: list[dict], speed_mps: float, cams, kind: str) -> tuple[int, int, int]:
    """(instants excluding, instants measured and consistent, instants judged)."""
    excl = cons = 0
    reach_in = speed_mps / INCH
    slack_in = 0.5 / INCH
    for s in samples:
        t = s["t"]
        j = int(np.searchsorted(track.t, t))
        near = None
        for k in (j - 1, j):
            if 0 <= k < len(track.t) and abs(int(track.t[k]) - t) <= NEAR_FRAMES:
                near = k if near is None or abs(int(track.t[k]) - t) < abs(int(track.t[near]) - t) else near
        if near is not None:
            if kind == "piece":
                cam = cams[s["cam"]]
                projected = cam.project(track.xyz[near])
                ok = np.isfinite(projected).all(axis=1)
                if ok.sum() < 3:
                    excl += 1
                    continue
                p = projected[ok]
                box = np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])
                value = iou(box, s["box"])
                if value < 0.05:
                    excl += 1
                elif value >= 0.3:
                    cons += 1
            else:
                distance = float(np.linalg.norm(track.root[near] - s["root"])) * INCH
                if distance > 1.0:
                    excl += 1
                elif distance <= 0.5:
                    cons += 1
            continue
        bad = False
        for k, sign in ((j - 1, 1), (j, -1)):
            if not 0 <= k < len(track.t):
                continue
            dt = abs(t - int(track.t[k])) / common.FPS
            if kind == "piece":
                d = ray_distance(track.root[k], s["origin"], s["ray"])
            else:
                d = float(np.linalg.norm(track.root[k] - s["root"]))
            if d > reach_in * dt + slack_in:
                bad = True
        excl += bad
    return excl, cons, len(samples)


def main() -> None:
    table = common.detection_table("golden")
    dirs = common.round_dirs("golden")
    directory = dirs[-1] if len(sys.argv) < 2 else next(d for d in dirs if d.name == sys.argv[1])
    view = common.round_view("golden", directory, table)
    ws, scene = common.open_scene("golden")
    cams = [camera.cam for camera in scene.cameras]
    with np.load(directory / "tracks3d.npz") as tr:
        comp3, ident3, t3 = tr["component"].astype(np.int64), tr["identity"].astype(np.int64), tr["t"].astype(np.int64)
        root3, xyz3 = tr["root"].astype(np.float64), tr["xyz"].astype(np.float64)
    order = np.argsort(comp3, kind="stable")
    frames = {}
    comps, starts = np.unique(comp3[order], return_index=True)
    ends = np.append(starts[1:], len(order))
    for c, a, b in zip(comps, starts, ends):
        rows = order[a:b]
        frames[int(c)] = (t3[rows], root3[rows], xyz3[rows])
    comp_identity = {int(c): int(i) for c, i in zip(comp3, ident3)}
    # reference person per 3D component (labelled detections)
    person = table["person"]
    labelled = table["labelled_frame"]
    votes = defaultdict(Counter)
    for c, p, lab in zip(view["component"], person, labelled):
        if c >= 0 and lab and int(c) in frames:
            votes[int(c)][int(p)] += 1
    comp_person = {}
    for c, count in votes.items():
        p, k = count.most_common(1)[0]
        if p >= 0 and k >= 3 and k >= 0.6 * sum(count.values()):
            comp_person[c] = p
    identity_span = {}
    for i in np.unique(ident3):
        sel = ident3 == i
        identity_span[int(i)] = (t3[sel].max() - t3[sel].min()) / common.FPS
    groups_person = defaultdict(list)
    groups_long = defaultdict(list)
    for c, p in comp_person.items():
        groups_person[p].append(c)
        if identity_span.get(comp_identity[c], 0) >= 60:
            groups_long[p].append(c)
    groups_identity = defaultdict(list)
    for c, i in comp_identity.items():
        groups_identity[i].append(c)

    # ---- items
    items = []
    t = table["t"]
    atoms = view["atom"]
    piece_rows = defaultdict(list)
    for k in np.flatnonzero((view["identity"] < 0) & (atoms >= 0)):
        piece_rows[int(atoms[k])].append(k)
    for atom, rows in piece_rows.items():
        rows = np.array(sorted(rows, key=lambda k: t[k]))
        if len(rows) < MIN_PIECE:
            continue
        lab = rows[labelled[rows]]
        if len(lab) < 2:
            continue
        count = Counter(person[lab].tolist())
        p, k = count.most_common(1)[0]
        if k < 0.5 * len(lab):
            continue
        cam = int(table["cam"][rows[0]])
        pick = rows[np.unique(np.linspace(0, len(rows) - 1, min(SAMPLES, len(rows))).round().astype(int))]
        samples = []
        for r in pick:
            box = scene.cameras[cam].detections.boxes[table["row"][r], :4].astype(np.float64)
            center = np.array([[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]])
            ray = cams[cam].rays(center)[0]
            if not np.isfinite(ray).all():
                continue
            samples.append({"t": int(t[r]), "cam": cam, "box": box, "origin": cams[cam].center, "ray": ray})
        if len(samples) < 2:
            continue
        items.append({"kind": "piece", "id": f"piece:{atom}", "truth": int(p), "camera": cam, "detections": int(len(rows)),
                      "t0": int(t[rows[0]]), "t1": int(t[rows[-1]]), "samples": samples, "own": set(),
                      "clear_share": float(table["clear"][rows].mean()),
                      "median_height": float(np.median(table["height"][rows])), "rows": rows.tolist()})
    for i, span in identity_span.items():
        if span >= 60:
            continue
        own = set(groups_identity[i])
        sel = np.isin(view["component"], list(own)) & labelled
        count = Counter(person[sel].tolist())
        if not count:
            continue
        p, k = count.most_common(1)[0]
        if k < 0.5 * sum(count.values()):
            continue
        tt = np.concatenate([frames[c][0] for c in own])
        rr = np.concatenate([frames[c][1] for c in own])
        ok = np.isfinite(rr[:, 0])
        tt, rr = tt[ok], rr[ok]
        if len(tt) < 2:
            continue
        pick = np.unique(np.linspace(0, len(tt) - 1, min(SAMPLES, len(tt))).round().astype(int))
        samples = [{"t": int(tt[j]), "root": rr[j]} for j in pick]
        rows = np.flatnonzero(np.isin(view["component"], list(own)))
        items.append({"kind": "fragment", "id": f"fragment:{i}", "truth": int(p), "detections": int(len(rows)),
                      "t0": int(tt.min()), "t1": int(tt.max()), "samples": samples, "own": own,
                      "clear_share": float(table["clear"][rows].mean()) if len(rows) else 0.0,
                      "median_height": float(np.median(table["height"][rows])) if len(rows) else 0.0,
                      "rows": rows.tolist()})
    print(f"items: {Counter(x['kind'] for x in items)}", flush=True)

    pools = {"today (engine identities)": groups_identity, "settled (all components linked)": groups_person,
             "settled, long only": groups_long}
    results = defaultdict(list)
    out_items = []
    for item in items:
        record = {k: v for k, v in item.items() if k not in ("samples", "own")}
        for pool_name, groups in pools.items():
            exclude = item["own"]
            tracks = build_tracks(frames, groups, exclude)
            truth_key = None
            if pool_name.startswith("today"):
                # today's right answer: identities whose components are mostly the true person
                good = {i for i, cs in groups.items() if any(comp_person.get(c) == item["truth"] for c in cs if c not in exclude)}
            else:
                good = {item["truth"]} if item["truth"] >= 0 else set()
            for speed in (12.0, 2.5):
                feasible, explains = [], []
                for key, track in tracks.items():
                    excl, cons, n = judge(track, item["samples"], speed, cams, item["kind"])
                    if excl >= max(2, 0.1 * n):
                        continue
                    feasible.append(key)
                    if cons:
                        explains.append(key)
                res = {"n": len(feasible), "truth_feasible": bool(good & set(feasible)) if good else None,
                       "unique": len(feasible) == 1, "unique_right": len(feasible) == 1 and feasible[0] in good,
                       "explained": len(explains)}
                results[(item["kind"], pool_name, speed, item["truth"] >= 0)].append(res)
                record[f"{pool_name}|{speed}"] = {"feasible": [int(x) for x in feasible], **res}
        out_items.append(record)
    (common.SCRATCH / "presence_items.json").write_text(json.dumps(out_items, default=int), encoding="utf-8")

    lines = [f"# Who could be where (golden, {directory.name}): tail items against settled tracks", "",
             f"Components with a reference person: {len(comp_person)} of {len(frames)}; persons with a settled track: "
             f"{len(groups_person)}; engine identities: {len(groups_identity)}.",
             f"Items: {dict(Counter(x['kind'] for x in items))}; of them 'nobody' (most labelled detections match no reference "
             f"person): {sum(1 for x in items if x['truth'] < 0)}.", "",
             "| Item | truth | pool | speed m/s | items | median feasible | mean feasible | truth feasible | exactly one feasible | ... and it is right | ... and it is wrong |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (kind, pool_name, speed, real), rows in sorted(results.items(), key=lambda kv: (kv[0][0], not kv[0][3], kv[0][1], -kv[0][2])):
        n = len(rows)
        tf = [r["truth_feasible"] for r in rows if r["truth_feasible"] is not None]
        uniq = sum(r["unique"] for r in rows)
        right = sum(r["unique_right"] for r in rows)
        lines.append(f"| {kind} | {'person' if real else 'nobody'} | {pool_name} | {speed:g} | {n} | "
                     f"{np.median([r['n'] for r in rows]):.0f} | {np.mean([r['n'] for r in rows]):.1f} | "
                     f"{(f'{100 * np.mean(tf):.0f}%' if tf else '-')} | {uniq} | {right} | {uniq - right} |")
    common.write_report("report_presence.txt", lines)


if __name__ == "__main__":
    main()

"""Step 4: with the golden reference as the truth - how far may one statement about a detection be spread, and
are the automatic decisions the engine could propose right?

    .venv\\Scripts\\python.exe experiments\\answer_generalisation\\golden.py [golden|felix]  > <scratch>\\golden.txt

golden (default; the reference says who every labelled detection is):
  G1  neighbours inside one single-camera tracklet: how often are two consecutive detections two different people,
      by how much of the box another person's box covers, and by whether the solver already cut between them
      (different pieces). Purity of "clear runs" (the stretch an answer about one detection is spread over when
      it becomes a hint for Autofit: no overlap above ``safe_overlap``, no gap above ``max_gap_frames``), of
      the solver's pieces, and of whole tracklets. Tracklets that alternate (3+ changes of person).
  G2  the engine's open questions against the reference: is the first / only candidate the right person?
felix (no reference): the same structure counted on the labels of round 19 - tracklets whose detections
      alternate between identities - and how many answered questions touch such stretches (root cause check).

Read-only: the workspace database is copied through a read-only connection; nothing is written to a workspace.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

import numpy as np

from common import FELIX, GOLDEN, SCRATCH, database, parse_key, wilson

from data_engine.config import RECIPE  # noqa: E402
from data_engine.solve.scene import load_scene  # noqa: E402
from data_engine.workspace import Workspace  # noqa: E402

STORE = r"C:\Users\iantw\git\data_management\data\labels"
BINS = [(0, 0.001, "no overlap"), (0.001, 0.2, "< 20%"), (0.2, 0.5, "20-50%"), (0.5, 1.01, "> 50%")]


def crowding(camera) -> np.ndarray:
    """Per row: largest share of the box covered by another kept box of the same frame."""
    out = np.zeros(len(camera.kept), np.float32)
    boxes = camera.detections.boxes[:, :4]
    start = camera.detections.start
    for frame in range(camera.detections.frame_count):
        lo, hi = int(start[frame]), int(start[frame + 1])
        rows = np.arange(lo, hi)[camera.kept[lo:hi]]
        if len(rows) < 2:
            continue
        b = boxes[rows]
        w = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
        h = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
        area = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-6)
        share = w * h / area[:, None]
        np.fill_diagonal(share, 0)
        out[rows] = share.max(axis=1)
    return out


def latest_solution(root) -> dict:
    path = sorted(root.glob("rounds/r*/solution.npz"))[-1]
    with np.load(path) as z:
        return {name: z[name] for name in z.files}


def neighbours(scene, person, atom, name: str) -> dict:
    """``person``: per camera the label compared (reference person on golden, identity of round 19 on felix)."""
    safe, gap = RECIPE["autofit_replay"]["safe_overlap"], RECIPE["autofit_replay"]["max_gap_frames"]
    pair = defaultdict(lambda: [0, 0])
    runs = Counter()
    pieces = Counter()
    tracklets = Counter()
    alternating = []
    for camera in scene.cameras:
        crowd = crowding(camera)
        who, piece = person[camera.index], atom[camera.index]
        ok = np.flatnonzero((camera.raw_tracklet >= 0) & (camera.t >= 0) & camera.kept)
        order = ok[np.lexsort((camera.t[ok], camera.raw_tracklet[ok]))]
        for part in np.split(order, np.flatnonzero(np.diff(camera.raw_tracklet[order])) + 1):
            if len(part) < 2:
                continue
            p, c, t, a = who[part], crowd[part], camera.t[part], piece[part]
            known = p >= 0
            # consecutive labelled detections (the reference labels a subset of the frames)
            kp0, kc0, kt0, ka0 = p[known], c[known], t[known], a[known]
            both = np.diff(kt0) <= 2 * gap
            changed = kp0[:-1] != kp0[1:]
            worst = np.maximum(kc0[:-1], kc0[1:])
            same_piece = ka0[:-1] == ka0[1:]
            for lo, hi, label in BINS:
                for cut, cut_label in ((same_piece, "same piece"), (~same_piece, "pieces differ")):
                    use = both & (worst >= lo) & (worst < hi) & cut
                    pair[(label, cut_label)][0] += int(use.sum())
                    pair[(label, cut_label)][1] += int((use & changed).sum())
            # clear runs: what one answer about a detection is spread over as a tracker hint
            clear = c <= safe
            breaks = np.flatnonzero(~(clear[:-1] & clear[1:] & (np.diff(t) <= gap))) + 1
            for run in np.split(np.arange(len(part)), breaks):
                if not clear[run[0]] or len(run) < 2:
                    continue
                people = p[run][p[run] >= 0]
                if len(people) < 2:
                    continue
                counts = Counter(people.tolist())
                runs["runs"] += 1
                runs["detections"] += len(people)
                if len(counts) > 1:
                    runs["mixed runs"] += 1
                    runs["minority detections"] += len(people) - counts.most_common(1)[0][1]
            # the solver's pieces and the whole tracklet
            for labels, table in ((a, pieces), (np.zeros(len(part), int), tracklets)):
                for value in np.unique(labels):
                    people = p[(labels == value) & known]
                    if len(people) < 2 or value < 0:
                        continue
                    counts = Counter(people.tolist())
                    table["units"] += 1
                    table["detections"] += len(people)
                    if len(counts) > 1:
                        table["mixed units"] += 1
                        table["minority detections"] += len(people) - counts.most_common(1)[0][1]
            kp, kt, kc = p[known], t[known], c[known]
            changes = np.flatnonzero(kp[:-1] != kp[1:])
            if len(changes) >= 3:
                alternating.append({"camera": camera.camera, "tracklet": int(camera.raw_tracklet[part[0]]),
                                    "t": [int(kt[0]), int(kt[-1])], "detections": int(known.sum()),
                                    "changes": int(len(changes)), "people": int(len(set(kp.tolist()))),
                                    "t_changes": [int(kt[changes[0]]), int(kt[changes[-1] + 1])],
                                    "covered_20_at_changes": float(np.mean(np.maximum(kc[changes], kc[changes + 1]) > 0.2))})
    print(f"-- {name}: consecutive detections of one single-camera tracklet (labelled ones, at most {2 * gap} frames apart)")
    for (label, cut_label), (n, changed) in sorted(pair.items()):
        lo, hi = wilson(changed, n)
        print(f"   overlap {label:10s} {cut_label:13s} pairs {n:8d}  different people {changed:6d} ({changed / max(1, n):.3%}; 95% {lo:.3%}-{hi:.3%})")
    r = runs
    print(f"   clear runs (overlap <= {safe}): {r['runs']} runs, {r['detections']} detections; mixed runs {r['mixed runs']} "
          f"({r['mixed runs'] / max(1, r['runs']):.2%}), detections not of the run's main person {r['minority detections']} "
          f"({r['minority detections'] / max(1, r['detections']):.3%})")
    for label, table in (("solver pieces", pieces), ("whole tracklets", tracklets)):
        print(f"   {label}: {table['units']} units, {table['detections']} detections; mixed {table['mixed units']} "
              f"({table['mixed units'] / max(1, table['units']):.2%}), detections not of the main person "
              f"{table['minority detections']} ({table['minority detections'] / max(1, table['detections']):.3%})")
    total_changes = sum(x["changes"] for x in alternating)
    print(f"   tracklets with 3+ changes of person: {len(alternating)}, holding {sum(x['detections'] for x in alternating)} "
          f"detections and {total_changes} changes; mean share of their changes at more than 20% overlap: "
          f"{np.mean([x['covered_20_at_changes'] for x in alternating]) if alternating else float('nan'):.0%}; "
          f"people involved {dict(Counter(x['people'] for x in alternating))}")
    return {"alternating": alternating}


def golden() -> None:
    from data_engine.evaluation import load_reference

    ws = Workspace(GOLDEN.name)
    scene = load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"])
    reference = load_reference(scene, STORE, GOLDEN.name.split("@")[0])
    solution = latest_solution(GOLDEN)
    atom = [solution[f"atom_{camera.camera}"] for camera in scene.cameras]
    print("== G1. golden: spreading a statement inside a tracklet (truth: the reference)")
    neighbours(scene, reference.person, atom, "golden")

    print("\n== G2. golden: the engine's open questions against the reference")
    identity = {camera.camera: solution[f"identity_{camera.camera}"] for camera in scene.cameras}
    component = {camera.camera: solution[f"component_{camera.camera}"] for camera in scene.cameras}
    index = {camera.camera: camera for camera in scene.cameras}
    votes: dict[int, Counter] = defaultdict(Counter)
    piece_votes: dict[tuple[str, int], Counter] = defaultdict(Counter)
    for camera in scene.cameras:
        who = reference.person[camera.index]
        use = who >= 0
        for i, p in zip(identity[camera.camera][use], who[use]):
            if i >= 0:
                votes[int(i)][int(p)] += 1
        for a, p in zip(atom[camera.index][use], who[use]):
            if a >= 0:
                piece_votes[(camera.camera, int(a))][int(p)] += 1
    person_of = {i: c.most_common(1)[0][0] for i, c in votes.items()}

    def piece_person(keys: list[str]):
        found = Counter()
        for key in keys:
            camera, frame, det = parse_key(key)
            row = index[camera].detections.row(frame, det)
            found.update(piece_votes.get((camera, int(atom[index[camera].index][row])), Counter()))
        return found.most_common(1)[0][0] if found else None

    db = database(GOLDEN, "golden")
    result = defaultdict(Counter)
    for r in db.execute("select kind, subject, detail from unknowns where status='open'"):
        detail = json.loads(r["detail"])
        if r["kind"] == "association":
            truth = piece_person(detail["reference_keys"])
            candidates = detail.get("candidates", [])
            first = candidates[0] if candidates else None
            name = "association: other"
            if len(candidates) == 1 and first.get("evidence") == "projected 3D pose" and first.get("frames_compared", 0) >= 10 \
                    and first.get("frames_matching", 0) >= 0.5 * first["frames_compared"]:
                name = "association: one candidate by projected pose, >= 10 frames, >= 50% matching"
            verdict = ("no reference for the piece" if truth is None else
                       "first candidate right" if first and person_of.get(first["identity"]) == truth else
                       "another candidate right" if any(person_of.get(c["identity"]) == truth for c in candidates) else
                       "no candidate right")
            result[name][verdict] += 1
        elif r["kind"] == "identity_link" and "candidates" in detail:
            truth = piece_person(detail["reference_keys"])
            candidates = detail["candidates"]
            verdict = ("no reference" if truth is None else
                       "first candidate right" if candidates and person_of.get(candidates[0]["identity"]) == truth else
                       "another candidate right" if any(person_of.get(c["identity"]) == truth for c in candidates) else
                       "none of the shown is right")
            result["identity_link (first = the ranking's first)"][verdict] += 1
        elif r["kind"] == "unassigned" and not detail.get("policy_question"):
            keys = detail.get("reference_keys") or [r["subject"].split(":", 1)[1]]
            try:
                truth = piece_person(keys)
            except (KeyError, ValueError):
                truth = None
            size = "100+ detections" if detail.get("detections", 0) >= 100 else "shorter"
            result[f"unassigned piece, {size}"]["a reference person" if truth is not None else "no reference label (not labelled, or not a person)"] += 1
    for name, counts in sorted(result.items()):
        print(f"   {name:80s} {dict(counts)}")
    swaps = sorted(GOLDEN.glob("rounds/r*/swap_check.json"))
    if swaps:
        entries = json.loads(swaps[-1].read_text(encoding="utf-8"))["entries"]
        print(f"   swap check moments on golden: {dict(Counter((e['kind'], e['status']) for e in entries))} "
              "(the reference has no track-level swap in this solution: experiments/switches/REPORT.md)")


def felix() -> None:
    ws = Workspace(FELIX.name)
    scene = load_scene(ws, joint_peak=RECIPE["geometry"]["joint_peak"])
    solution = latest_solution(FELIX)
    identity = [solution[f"identity_{camera.camera}"] for camera in scene.cameras]
    atom = [solution[f"atom_{camera.camera}"] for camera in scene.cameras]
    print("== F1. felix: the same counts with round 19's identities in place of a reference (NOT a truth: a change "
          "of identity inside a tracklet is where the solver cut it, rightly or not)")
    found = neighbours(scene, identity, atom, "felix")["alternating"]
    (SCRATCH / "felix_alternating.json").write_text(json.dumps(found), encoding="utf-8")
    # which answered questions touch an alternating tracklet (any image of the question lies in it)
    table = json.loads((SCRATCH / "tasks.json").read_text(encoding="utf-8"))
    by_tracklet = {(x["camera"], x["tracklet"]): x for x in found}
    touched = Counter()
    seconds = Counter()
    total = Counter()
    members = defaultdict(set)
    for task in table:
        total[task["type"]] += 1
        hit = None
        for group in task["groups"].values():
            for key, tracklet, sync in zip(group["keys"], group["tracklet"], group["sync"]):
                entry = by_tracklet.get((key.split("/")[0], tracklet))
                if entry and entry["t_changes"][0] - 50 <= sync <= entry["t_changes"][1] + 50:
                    hit = (key.split("/")[0], tracklet)
        if hit:
            touched[task["type"]] += 1
            seconds[task["type"]] += task["seconds"] or 0
            members[hit].add(task["id"])
    print("   answered questions with an image inside the alternating stretch of such a tracklet (5 s margin):")
    for kind in sorted(total):
        print(f"     {kind:18s} {touched[kind]:3d} of {total[kind]:3d}  ({seconds[kind] / 60:.1f} min)")
    sizes = Counter(min(len(v), 5) for v in members.values())
    print(f"   alternating tracklets touched by questions: {len(members)}; questions per tracklet 1/2/3/4/5+: "
          f"{sizes[1]}/{sizes[2]}/{sizes[3]}/{sizes[4]}/{sizes[5]}")


if __name__ == "__main__":
    felix() if len(sys.argv) > 1 and sys.argv[1] == "felix" else golden()

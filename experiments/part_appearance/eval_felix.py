"""Evaluation on the felix hour against the reviewer's answers (the realistic truth).

    python experiments/part_appearance/eval_felix.py groups       # swap checks, re-identification, cross-view matches
    python experiments/part_appearance/eval_felix.py continuity   # answered continuity strips: where is the change?
    python experiments/part_appearance/eval_felix.py pairs        # judged pairs inside one single-camera tracklet
    python experiments/part_appearance/eval_felix.py flags        # images flagged "someone else" against their group
    (each with --only kpr: just the methods whose name contains "kpr", plus reid and parts_occ3d)

Needs ``felix_rows.py`` -> ``extract_crops.py felix`` -> ``describe.py felix`` -> ``reid_variants.py felix``.
The answers are read from a scratch copy of the engine database. A *group* is the set of images a question showed
for one person (one per camera). Each image stands for a short window of its single-camera tracklet: the
detections of the same tracklet and the same solver piece within 4 s (for swap checks only on the image's own side
of the moment: before for "before" groups, after for "after" groups), every second frame. From a window up to six
crops per camera are used: ``any`` (every box at least 48 px tall), ``clear`` (the engine's clear views) or
``shown`` (only the image the reviewer saw). Two groups seen by a common camera are compared there, otherwise
their views are pooled across cameras - the engine's rule (``link_ranking.similarity``).

Methods: reid = fast-reid on the box crop, recomputed through the crop store (``fr_plain``: the engine's own model
and preprocessing; cosine 0.98 to the engine's cached vectors); fr_noother / fr_own / parts_* as on golden;
<name>:plain etc. = fine-tuned models (``finetune_reid.py``), where they exist.
"""
from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import change  # noqa: E402
import common  # noqa: E402
import descriptors as D  # noqa: E402
import parts  # noqa: E402

from data_engine.config import RECIPE  # noqa: E402
from data_engine.solve import link_ranking  # noqa: E402
from data_engine.store import parse_det_key  # noqa: E402

REACH, PER_CAMERA = 40, 6
EXHAUSTIVE_FROM = datetime.datetime(2026, 11, 19, 22, 11).timestamp()  # image flags are complete from here on
GATES = {"any": {"min_joints": 0, "max_overlap": 9.0, "min_height_px": 48, "border_px": -1.0},
         "clear": dict(RECIPE["link_ranking"])}
KERNEL = D.smooth_kernel(0.7)


class Felix:
    def __init__(self):
        self.ws, self.scene = common.open_workspace("felix")
        self.db = common.database_copy("felix")
        self.by_name = {camera.camera: camera for camera in self.scene.cameras}
        self.sizes = common.image_sizes(self.scene)
        with np.load(common.latest_round_file(self.ws, "solution.npz")) as solution:
            self.atom = [solution[f"atom_{camera.camera}"] for camera in self.scene.cameras]
        self.tables: dict[str, object] = {}
        base = common.SCRATCH / "emb" / "felix"
        for key, name in (("plain", "reid"), ("noother", "fr_noother"), ("own", "fr_own"), ("pool_noother", "fr_pool_noother")):
            self.tables[name] = D.EmbeddingTable(self.scene, base, key)
        for suffix, directory in common.embedding_dirs(self.scene, "felix"):
            for key in ("plain", "noother") if suffix else ():
                self.tables[f"{suffix}:{key}"] = D.EmbeddingTable(self.scene, directory, key)
        for mode in ("plain", "occ3d"):
            self.tables[f"parts_{mode}"] = D.PartTable(self.scene, "felix", mode)
        for variant in D.KprTable.available(self.scene, "felix"):  # KPR (kpr_embed.py): own comparison and plain cosines
            self.tables[f"kpr_{variant}"] = D.KprTable(self.scene, "felix", variant)
            for kind in ("fg", "cat"):
                self.tables[f"kpr_{variant}_{kind}"] = D.KprVectors(self.tables[f"kpr_{variant}"], kind)
        if "--only" in sys.argv:  # e.g. --only kpr: just the methods whose name contains this (plus reid, parts_occ3d)
            wanted = sys.argv[sys.argv.index("--only") + 1]
            self.tables = {name: t for name, t in self.tables.items() if wanted in name or name in ("reid", "parts_occ3d")}
        self.have = [self.tables["parts_occ3d"].slot[c.index] >= 0 for c in self.scene.cameras]
        self._order = []
        for camera in self.scene.cameras:
            rows = np.flatnonzero(self.have[camera.index] & (camera.t >= 0))
            self._order.append(rows[np.argsort(camera.t[rows], kind="stable")])

    def row(self, key: str) -> tuple[int, int] | None:
        camera, frame, det = parse_det_key(key)
        try:
            cam = self.by_name[camera]
            row = cam.detections.row(frame, det)
        except (KeyError, IndexError):
            return None
        return (cam.index, row) if self.have[cam.index][row] else None

    def window(self, camera_index: int, row: int, side: str, gate: str, reach: int = REACH) -> np.ndarray:
        """Rows standing for a judged image: its tracklet piece around it. ``side``: both / before / after."""
        if gate == "shown":
            return np.array([row])
        camera = self.scene.cameras[camera_index]
        t0, tracklet, atom = int(camera.t[row]), int(camera.raw_tracklet[row]), int(self.atom[camera_index][row])
        if t0 < 0 or tracklet < 0:
            return np.array([row])
        order = self._order[camera_index]
        lo, hi = np.searchsorted(camera.t[order], [t0 - (0 if side == "after" else reach), t0 + (0 if side == "before" else reach) + 1])
        rows = order[lo:hi]
        rows = rows[(camera.raw_tracklet[rows] == tracklet) & (self.atom[camera_index][rows] == atom)]
        quality = link_ranking.view_quality(camera, rows, self.sizes[camera_index], self.scene.joint_peak, 4.0)
        g = GATES[gate]
        if g["border_px"] < 0:
            quality["cut"] = np.zeros(len(rows), bool)
        rows = rows[link_ranking.clear_view(quality, g)]
        if len(rows) > PER_CAMERA:
            rows = rows[np.unique(np.linspace(0, len(rows) - 1, PER_CAMERA).round().astype(int))]
        return rows

    def group(self, keys: list[str], side: str, gate: str) -> dict[int, np.ndarray]:
        out: dict[int, list] = {}
        for key in keys:
            found = self.row(key)
            if found is None:
                continue
            rows = self.window(found[0], found[1], side, gate)
            if len(rows):
                out.setdefault(found[0], []).append(rows)
        return {camera: np.unique(np.concatenate(parts_)) for camera, parts_ in out.items()}

    def similarity(self, name: str, first: dict[int, np.ndarray], second: dict[int, np.ndarray]) -> tuple[float, str] | None:
        table = self.tables[name]
        if not first or not second:
            return None
        shared = sorted(set(first) & set(second))
        if isinstance(table, D.PartTable):
            def pooled(views: dict[int, np.ndarray], cameras):
                hist, visible = zip(*[table.get(c, views[c]) for c in cameras])
                return D.pool(np.concatenate(hist), np.concatenate(visible), KERNEL)
            if shared:
                values = []
                for c in shared:
                    s, used = D.part_similarity(pooled(first, [c]), [pooled(second, [c])])
                    if used:
                        values.append(float(s[0]))
                if values:
                    return float(np.mean(values)), "same_camera"
            s, used = D.part_similarity(pooled(first, sorted(first)), [pooled(second, sorted(second))])
            return (float(s[0]), "cross_camera") if used else None
        if isinstance(table, D.KprTable):
            first = {c: rows[table.has(c, rows)] for c, rows in first.items()}
            second = {c: rows[table.has(c, rows)] for c, rows in second.items()}

            def pooled_kpr(views: dict[int, np.ndarray], cameras):
                emb, vis = zip(*[table.get(c, views[c]) for c in cameras if len(views[c])])
                return D.kpr_pool(np.concatenate(emb), np.concatenate(vis))
            values = [D.kpr_similarity(pooled_kpr(first, [c]), pooled_kpr(second, [c])) for c in shared
                      if len(first[c]) and len(second[c])]
            values = [v for v in values if v is not None]
            if values:
                return float(np.mean(values)), "same_camera"
            if not any(len(r) for r in first.values()) or not any(len(r) for r in second.values()):
                return None
            value = D.kpr_similarity(pooled_kpr(first, sorted(first)), pooled_kpr(second, sorted(second)))
            return None if value is None else (value, "cross_camera")
        a = {c: table.mean(c, rows) for c, rows in first.items()}
        b = {c: table.mean(c, rows) for c, rows in second.items()}
        found = link_ranking.similarity({c: v for c, v in a.items() if v is not None}, {c: v for c, v in b.items() if v is not None})
        return None if found is None else (found["similarity"], found["mode"])


def excluded(answer: dict) -> set[str]:
    return {key for key, flags in (answer.get("images") or {}).items() if flags.get("exclude")}


# --------------------------------------------------------------------------- groups
def group_pairs(felix: Felix) -> list[dict]:
    """Every (reference group, candidate group) a reviewer called the same or different, per question type."""
    pairs = []
    for task_id, task_type, payload, answer, answered in felix.db.execute(
            "select id, type, payload, answer, answered from tasks where answer is not null and type in "
            "('swap_check', 'reidentify', 'cross_view_match') order by id"):
        payload, answer = json.loads(payload), json.loads(answer)
        if "images" not in answer:
            continue
        out = excluded(answer)
        reference = [key for key in payload.get("reference_keys") or [] if key not in out]
        for candidate in payload.get("candidates") or []:
            verdict = (answer.get("candidates") or {}).get(candidate["id"])
            keys = [key for key in candidate.get("keys") or [] if key not in out]
            if verdict in ("same", "different") and reference and keys:
                pairs.append({"task": task_id, "type": task_type, "reference": reference, "candidate": keys, "same": verdict == "same",
                              "sides": ("before", "after") if task_type == "swap_check" else ("both", "both"),
                              "continuation": bool(candidate.get("continuation")), "answered": answered})
    return pairs


def auc_line(same: list[float], different: list[float]) -> str:
    if len(same) < 3 or len(different) < 3:
        return f"n/a ({len(same)} / {len(different)})"
    return f"{common.auc(same, different):.3f} ({len(same)} / {len(different)})"


def groups() -> None:
    felix = Felix()
    pairs = group_pairs(felix)
    names = list(felix.tables)
    result = []
    for gate in ("clear", "any", "shown"):
        for pair in pairs:
            first = felix.group(pair["reference"], pair["sides"][0], gate)
            second = felix.group(pair["candidate"], pair["sides"][1], gate)
            entry = {"task": pair["task"], "type": pair["type"], "same": pair["same"], "gate": gate, "continuation": pair["continuation"],
                     "crops": [int(sum(len(v) for v in first.values())), int(sum(len(v) for v in second.values()))]}
            for name in names:
                found = felix.similarity(name, first, second)
                entry[name] = None if found is None else [round(found[0], 5), found[1]]
            result.append(entry)
        print(gate, "done", flush=True)
    suffix = "_" + sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else ""
    (common.SCRATCH / f"felix_groups{suffix}.json").write_text(json.dumps(result), encoding="utf-8")
    report_groups(result, names)


def report_groups(result: list[dict], names: list[str]) -> None:
    for task_type, title in (("swap_check", "Swap checks"), ("reidentify", "Re-identification"), ("cross_view_match", "Cross-view matches")):
        for gate in ("clear", "any", "shown"):
            mine = [e for e in result if e["type"] == task_type and e["gate"] == gate]
            tasks = sorted({e["task"] for e in mine})
            print(f"\n{title}, crops: {gate} - {len(mine)} judged pairs ({sum(e['same'] for e in mine)} same) in {len(tasks)} questions")
            print("| method | AUC same camera (same / different) | AUC cross camera | not comparable | questions with a same and a different: "
                  "the best-scored candidate is a same | a same above a different (pairs) |")
            print("|---|---|---|---|---|---|")
            for name in names:
                cells = []
                for mode in ("same_camera", "cross_camera"):
                    cells.append(auc_line([e[name][0] for e in mine if e[name] and e[name][1] == mode and e["same"]],
                                          [e[name][0] for e in mine if e[name] and e[name][1] == mode and not e["same"]]))
                missing = sum(1 for e in mine if e[name] is None)
                first = total = wins = pairs_total = 0
                for task in tasks:
                    entries = [e for e in mine if e["task"] == task and e[name] is not None]
                    if not any(e["same"] for e in entries) or not any(not e["same"] for e in entries):
                        continue
                    total += 1
                    first += int(max(entries, key=lambda e: e[name][0])["same"])
                    for a in entries:
                        for b in entries:
                            if a["same"] and not b["same"]:
                                pairs_total += 1
                                wins += 1.0 if a[name][0] > b[name][0] else 0.5 if a[name][0] == b[name][0] else 0.0
                print(f"| {name} | {cells[0]} | {cells[1]} | {missing} | {first} / {total} | "
                      f"{100 * wins / max(pairs_total, 1):.0f}% of {pairs_total} |")


# --------------------------------------------------------------------------- continuity
def strip_runs(n: int, answer: dict) -> list[tuple[int, int]] | None:
    """Runs (start, stop) of crops between the marked switches; None when the strip was not answered 'break'."""
    if answer.get("verdict") != "break":
        return None
    switches = sorted(set(answer.get("switches") or ([answer["first_different"]] if answer.get("first_different") is not None else [])))
    edges = [0] + [s for s in switches if 0 < s < n] + [n]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def continuity() -> None:
    felix = Felix()
    scorers = {}
    for name, table in felix.tables.items():
        if isinstance(table, D.PartTable):
            scorers[name] = change.PartScorer(table)
        elif isinstance(table, D.KprTable):
            scorers[name] = change.KprScorer(table)
        else:
            scorers[name] = change.EmbeddingScorer(table)
    combos = [(a, "parts_occ3d") for a in scorers if not a.startswith("parts") and (a in ("reid", "fr_noother", "kpr_posneg") or ":" in a)]
    stretches, intervals = [], []  # change stretches; (task, rows, is change) intervals between neighbouring crops
    for task_id, payload, answer in felix.db.execute("select id, payload, answer from tasks where type='continuity' and answer is not null"):
        payload, answer = json.loads(payload), json.loads(answer)
        keys = [panel["highlight"][0] for panel in payload["panels"]]
        found = [felix.row(key) for key in keys]
        if any(f is None for f in found):
            continue
        camera_index = found[0][0]
        camera = felix.scene.cameras[camera_index]
        crop_rows = np.array([f[1] for f in found])
        out = set(answer.get("unclear") or []) | set(answer.get("not_person") or []) | set(answer.get("mixed") or [])
        ids = set(int(x) for x in camera.raw_tracklet[crop_rows]) - {-1}
        order = felix._order[camera_index]
        dense = order[np.isin(camera.raw_tracklet[order], sorted(ids))]
        frames = camera.detections.frame_of_row

        def between(i: int, j: int) -> np.ndarray:
            return dense[(frames[dense] >= frames[crop_rows[i]]) & (frames[dense] <= frames[crop_rows[j]])]

        runs = strip_runs(len(keys), answer)
        if runs is None:
            if answer.get("verdict") == "continuous":
                clear = [i for i in range(len(keys)) if i not in out]
                intervals += [(task_id, camera_index, between(a, b), False) for a, b in zip(clear[:-1], clear[1:])]
            continue
        for (a0, a1), (b0, b1) in zip(runs[:-1], runs[1:]):
            left = [i for i in range(a0, a1) if i not in out]
            right = [i for i in range(b0, b1) if i not in out]
            if not left or not right:
                continue
            rows = between(left[0], right[-1])
            lo = int(np.searchsorted(frames[rows], frames[crop_rows[left[-1]]], side="right"))  # first boundary after the last crop of A
            hi = int(np.searchsorted(frames[rows], frames[crop_rows[right[0]]], side="left"))   # boundary just before the first crop of B
            if len(rows) >= 4 and hi >= lo:
                stretches.append({"task": task_id, "camera": camera_index, "rows": rows, "lo": lo, "hi": max(hi, lo),
                                  "crops": (len(left), len(right)), "single": len(runs) == 2})
            intervals.append((task_id, camera_index, between(left[-1], right[0]), True))
        for a0, a1 in runs:
            mine = [i for i in range(a0, a1) if i not in out]
            intervals += [(task_id, camera_index, between(a, b), False) for a, b in zip(mine[:-1], mine[1:])]
    tasks = sorted({s["task"] for s in stretches})
    blind = np.mean([(s["hi"] - s["lo"] + 1) / max(len(s["rows"]) - 1, 1) for s in stretches])
    length = np.median([len(s["rows"]) for s in stretches])
    print(f"change stretches: {len(stretches)} (two neighbouring runs of crops) from {len(tasks)} strips; median {length:.0f} detections; "
          f"the true interval (between two shown crops) is {100 * blind:.0f}% of a stretch on average: the blind-guess rate")
    print("\nA. Is the guessed change inside the interval the reviewer marked? (detections at 10 Hz, k = 8 for the window guess)")
    single = [s for s in stretches if s["single"]]
    blind_single = np.mean([(s["hi"] - s["lo"] + 1) / max(len(s["rows"]) - 1, 1) for s in single]) if single else float("nan")
    print(f"strips with exactly one marked change (the whole strip is the stretch): {len(single)}, median "
          f"{np.median([len(s['rows']) for s in single]) if single else 0:.0f} detections, blind-guess rate {100 * blind_single:.0f}%")
    print("| method | window guess | ends guess (change.segment_guess) | ... within 0.5 s of the interval | one-change strips: ends guess |")
    print("|---|---|---|---|---|")
    for name in list(scorers) + [f"{a} + {b}" for a, b in combos]:
        used = [scorers[n] for n in name.split(" + ")]
        weights = [1.0] if len(used) == 1 else [1 / 0.25, 1 / 0.4]
        window = ends = near = ends_single = 0
        for s in stretches:
            total = np.zeros(len(s["rows"]))
            for scorer, weight in zip(used, weights):
                total = total + weight * np.nan_to_num(change.boundary_scores(scorer, s["camera"], s["rows"], 8), nan=0.0)
            total[0] = -np.inf
            guess = int(np.argmax(total))
            window += s["lo"] <= guess <= s["hi"]
            guess = change.segment_guess(used, weights, s["camera"], s["rows"], anchor=5)
            ends += s["lo"] <= guess <= s["hi"]
            ends_single += s["single"] and s["lo"] <= guess <= s["hi"]
            near += s["lo"] - 5 <= guess <= s["hi"] + 5
        n = len(stretches)
        print(f"| {name} | {window} / {n} ({100 * window / n:.0f}%) | {ends} / {n} ({100 * ends / n:.0f}%) | {near} / {n} ({100 * near / n:.0f}%) | "
              f"{ends_single} / {len(single)} |")
    print("\nB. Intervals between two neighbouring crops: the highest change score inside, change intervals against "
          "one-person intervals (AUC; k = 8)")
    usable = [(task, camera, rows, is_change) for task, camera, rows, is_change in intervals if len(rows) >= 2]
    print(f"change intervals {sum(1 for *_, c in usable if c)}, one-person intervals {sum(1 for *_, c in usable if not c)}")
    cache = {}
    for name in list(scorers) + [f"{a} + {b}" for a, b in combos]:
        used = [scorers[n] for n in name.split(" + ")]
        weights = [1.0] if len(used) == 1 else [1 / 0.25, 1 / 0.4]
        values = {True: [], False: []}
        for task, camera_index, rows, is_change in usable:
            camera = felix.scene.cameras[camera_index]
            # score the whole tracklet neighbourhood once, then read the interval's boundaries
            order = felix._order[camera_index]
            ids = set(int(x) for x in camera.raw_tracklet[rows]) - {-1}
            key = (name, camera_index, tuple(sorted(ids)), task)
            if key not in cache:
                frames = camera.detections.frame_of_row
                dense = order[np.isin(camera.raw_tracklet[order], sorted(ids))]
                total = np.zeros(len(dense))
                for scorer, weight in zip(used, weights):
                    total = total + weight * np.nan_to_num(change.boundary_scores(scorer, camera_index, dense, 8), nan=0.0)
                cache[key] = (dense, total)
            dense, total = cache[key]
            position = np.flatnonzero(np.isin(dense, rows))
            if len(position) >= 2:
                values[is_change].append(float(total[position[1:]].max()))
        print(f"  {name}: AUC {auc_line(values[True], values[False])}")


# --------------------------------------------------------------------------- pairs inside one tracklet
def pairs() -> None:
    felix = Felix()
    found = {"same": [], "different": []}
    seen = set()
    for kind, a, b, detail in felix.db.execute("select kind, a, b, detail from constraints where source='human' and active=1 and "
                                               "kind in ('same', 'different', 'split')"):
        label = "same" if kind == "same" else "different"
        for key_a in json.loads(a):
            for key_b in json.loads(b or "[]"):
                ra, rb = felix.row(key_a), felix.row(key_b)
                if ra is None or rb is None or ra[0] != rb[0] or ra[1] == rb[1]:
                    continue
                camera = felix.scene.cameras[ra[0]]
                if camera.raw_tracklet[ra[1]] < 0 or camera.raw_tracklet[ra[1]] != camera.raw_tracklet[rb[1]]:
                    continue
                pair = (ra[0], min(ra[1], rb[1]), max(ra[1], rb[1]))
                if pair in seen:
                    continue
                seen.add(pair)
                found[label].append((ra, rb, json.loads(detail).get("task_type")))
    print(f"judged pairs inside one single-camera tracklet: {len(found['same'])} same, {len(found['different'])} different")
    print("windows: the detections of the tracklet within 0.6 s of each judged image (every second frame), any box >= 48 px")
    print("| method | AUC, same against different | not comparable |")
    print("|---|---|---|")
    for name in felix.tables:
        values, missing = {"same": [], "different": []}, 0
        for label, items in found.items():
            for ra, rb, _ in items:
                wa = {ra[0]: felix.window(ra[0], ra[1], "both", "any", reach=6)}
                wb = {rb[0]: felix.window(rb[0], rb[1], "both", "any", reach=6)}
                wa = {c: r for c, r in wa.items() if len(r)}
                wb = {c: r for c, r in wb.items() if len(r)}
                s = felix.similarity(name, wa, wb)
                if s is None:
                    missing += 1
                else:
                    values[label].append(s[0])
        print(f"| {name} | {auc_line(values['same'], values['different'])} | {missing} |")


# --------------------------------------------------------------------------- flagged images
def flags() -> None:
    felix = Felix()
    items = []  # (image key, other keys of its group, flagged someone else, exhaustive batch)
    for task_id, task_type, payload, answer, answered in felix.db.execute(
            "select id, type, payload, answer, answered from tasks where answer is not null and type in "
            "('swap_check', 'reidentify', 'cross_view_match')"):
        payload, answer = json.loads(payload), json.loads(answer)
        if "images" not in answer:
            continue
        marks = {key: flags_.get("exclude") for key, flags_ in answer["images"].items()}
        groups_ = [payload.get("reference_keys") or []] + [c.get("keys") or [] for c in payload.get("candidates") or []]
        groups_.append((payload.get("other_before") or {}).get("keys") or [])
        for keys in groups_:
            good = [key for key in keys if not marks.get(key)]
            for key in keys:
                if marks.get(key) == "other_person" and good:
                    items.append((key, good, True, answered >= EXHAUSTIVE_FROM))
                elif not marks.get(key) and len(good) >= 2:
                    items.append((key, [k for k in good if k != key], False, answered >= EXHAUSTIVE_FROM))
    seen, unique = set(), []
    for item in items:
        signature = (item[0], tuple(sorted(item[1])), item[2])
        if signature not in seen:
            seen.add(signature)
            unique.append(item)
    for exhaustive_only in (True, False):
        mine = [i for i in unique if i[3] or not exhaustive_only]
        print(f"\nImage against the rest of its group ({'answers with exhaustive flags only' if exhaustive_only else 'all answers'}): "
              f"{sum(1 for i in mine if i[2])} flagged 'someone else', {sum(1 for i in mine if not i[2])} unflagged")
        print("| method | crops | AUC (unflagged image more like its group than a flagged one) | not comparable |")
        print("|---|---|---|---|")
        for gate in ("any", "shown"):
            for name in felix.tables:
                values, missing = {True: [], False: []}, 0
                for key, rest, flagged, _ in mine:
                    s = felix.similarity(name, felix.group([key], "both", gate), felix.group(rest, "both", gate))
                    if s is None:
                        missing += 1
                    else:
                        values[flagged].append(s[0])
                print(f"| {name} | {gate} | {auc_line(values[False], values[True])} | {missing} |")


if __name__ == "__main__":
    {"groups": groups, "continuity": continuity, "pairs": pairs, "flags": flags}[sys.argv[1]]()

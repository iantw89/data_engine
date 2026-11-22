"""The appearance cue of the swap check, with part colours instead of fast-reid: thresholds and the effect on the
engine's own check.

    python experiments/part_appearance/swap_cue.py thresholds     # golden: cue values of untouched and exchanged
                                                                  # encounters -> flag / stay thresholds per cue
    python experiments/part_appearance/swap_cue.py rows felix     # the detections the engine's check would embed
                                                                  # -> <scratch>/felix_swap_rows.npz
        then: extract_crops.py felix <scratch>/felix_swap_rows.npz --name felix_swap
              describe.py felix --name felix_swap
              reid_variants.py felix --name felix_swap --out swapcheck_felix --only plain
    python experiments/part_appearance/swap_cue.py run felix [--inject 100]
                                                                  # the engine's check (``solve/swap_check.py``,
                                                                  # unchanged) without appearance, with fast-reid,
                                                                  # with part colours

The cue is the engine's: for two identities a and b and a moment, "labels exchanged" minus "labels kept" - how much
more each one's crops after the moment look like the OTHER one's crops before it (``swap_check.cue_appearance``).
Windows and crops are the engine's (10 s either side, up to six crops per camera, boxes at least 48 px tall).
fast-reid: cosine of the windows' mean vectors over all cameras. Part colours: part agreement camera by camera
(cameras that saw the person in both windows), pooled over cameras otherwise.

``thresholds`` builds encounters from the golden reference: two reference people who are candidates of each other
in ``decisions_golden.pkl`` (their boxes are neighbours in some camera), one encounter per pair and 5 s. The
thresholds follow the engine's rule (``RECIPE["swap_check"]``): flag = 98th percentile of the untouched encounters,
stay = 2nd percentile of the exchanged ones - on the first 300 s; the last 300 s check them.
"""
from __future__ import annotations

import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import descriptors as D  # noqa: E402

from data_engine.config import RECIPE  # noqa: E402
from data_engine.solve import swap_check  # noqa: E402

KERNEL = D.smooth_kernel(0.7)
WINDOW, PER_WINDOW, MIN_HEIGHT = 100, 6, 48.0


# --------------------------------------------------------------------------- similarity of two windows
def embedding_similarity(table: D.EmbeddingTable, first: dict[int, np.ndarray], second: dict[int, np.ndarray]) -> float | None:
    """The engine's: every crop of every camera in one mean vector per window; at least two crops per window."""
    means = []
    for views in (first, second):
        vectors = [table.get(c, rows[table.has(c, rows)]) for c, rows in views.items()]
        vectors = np.concatenate(vectors) if vectors else np.zeros((0, 1))
        if len(vectors) < 2:
            return None
        total = vectors.astype(np.float64).sum(axis=0)
        means.append(total / max(np.linalg.norm(total), 1e-9))
    return float(means[0] @ means[1])


def part_similarity(table: D.PartTable, first: dict[int, np.ndarray], second: dict[int, np.ndarray]) -> float | None:
    first = {c: rows[table.has(c, rows)] for c, rows in first.items()}
    second = {c: rows[table.has(c, rows)] for c, rows in second.items()}
    if sum(len(r) for r in first.values()) < 2 or sum(len(r) for r in second.values()) < 2:
        return None

    def pooled(views, cameras):
        hist, visible = zip(*[table.get(c, views[c]) for c in cameras if len(views[c])])
        return D.pool(np.concatenate(hist), np.concatenate(visible), KERNEL)

    values = []
    for c in sorted(set(first) & set(second)):
        if len(first[c]) and len(second[c]):
            s, used = D.part_similarity(pooled(first, [c]), [pooled(second, [c])])
            if used:
                values.append(float(s[0]))
    if values:
        return float(np.mean(values))
    s, used = D.part_similarity(pooled(first, sorted(first)), [pooled(second, sorted(second))])
    return float(s[0]) if used else None


def cue(similarity, before: dict, after: dict) -> float:
    """``before[name]`` / ``after[name]`` = {camera: rows} for name in ("a", "b"). Swap minus stay, as the engine."""
    total, count = 0.0, 0
    for name, other in (("a", "b"), ("b", "a")):
        mine, theirs = similarity(before[name], after[name]), similarity(before[other], after[name])
        if mine is not None and theirs is not None:
            total += theirs - mine
            count += 1
    return total / count if count else float("nan")


# --------------------------------------------------------------------------- golden: thresholds
def thresholds() -> None:
    _, scene = common.open_workspace("golden")
    reference = common.golden_reference(scene)
    with open(common.SCRATCH / "decisions_golden.pkl", "rb") as handle:
        queries = pickle.load(handle)
    encounters = sorted({(min(q["person"], q["candidates"][1][0]), max(q["person"], q["candidates"][1][0]), q["t"] // 50)
                         for q in queries if q["cover"] > 0})
    methods = {"fast-reid (engine cue)": D.EmbeddingTable(scene, common.GOLDEN_EMBEDDINGS)}
    for suffix, directory in common.embedding_dirs(scene, "golden"):
        if not suffix:
            methods["fast-reid, other people blanked"] = D.EmbeddingTable(scene, directory, "noother")
    methods["part colours (occ3d)"] = D.PartTable(scene, "golden", "occ3d")
    have = methods["part colours (occ3d)"]
    rows_of = {}
    for camera in scene.cameras:
        rows = np.flatnonzero((have.slot[camera.index] >= 0) & (reference.person[camera.index] >= 0) & (camera.t >= 0))
        boxes = camera.detections.boxes[rows]
        rows = rows[(boxes[:, 3] - boxes[:, 1]) >= MIN_HEIGHT]
        rows_of[camera.index] = (rows, reference.person[camera.index][rows], camera.t[rows])

    def window(person: int, lo: int, hi: int) -> dict[int, np.ndarray]:
        out = {}
        for camera, (rows, who, t) in rows_of.items():
            mine = rows[(who == person) & (t >= lo) & (t <= hi)]
            if len(mine) > PER_WINDOW:
                mine = mine[np.unique(np.linspace(0, len(mine) - 1, PER_WINDOW).round().astype(int))]
            if len(mine):
                out[camera] = mine
        return out

    values = {name: [] for name in methods}
    halves = []
    for a, b, bucket in encounters:
        t = bucket * 50 + 25
        before = {"a": window(a, t - WINDOW, t - 1), "b": window(b, t - WINDOW, t - 1)}
        after = {"a": window(a, t + 1, t + WINDOW), "b": window(b, t + 1, t + WINDOW)}
        if not all(before.values()) or not all(after.values()):
            continue
        exchanged = {"a": after["b"], "b": after["a"]}
        halves.append(int(t >= 3000))
        for name, table in methods.items():
            similarity = (lambda x, y, table=table: part_similarity(table, x, y)) if isinstance(table, D.PartTable) \
                else (lambda x, y, table=table: embedding_similarity(table, x, y))
            values[name].append((cue(similarity, before, after), cue(similarity, before, exchanged)))
    halves = np.array(halves)
    print(f"encounters: {len(halves)} (tuning {int((halves == 0).sum())}, test {int((halves == 1).sum())})")
    print("| cue | flag (98th pct untouched, tuning) | stay (2nd pct exchanged, tuning) | test: untouched with a stay cue | "
          "test: untouched with a swap cue | test: exchanged with a swap cue | test: exchanged with a stay cue |")
    print("|---|---|---|---|---|---|---|")
    out = {}
    for name, pairs in values.items():
        v = np.array(pairs)
        known = np.isfinite(v).all(axis=1)
        tune, test = known & (halves == 0), known & (halves == 1)
        flag, stay = float(np.quantile(v[tune, 0], 0.98)), float(np.quantile(v[tune, 1], 0.02))
        # the engine's judge: a value above flag is a swap cue, otherwise below stay a stay cue
        def cues(x):
            return x > flag, (x <= flag) & (x < stay)
        us, ut = cues(v[test, 0])
        es, et = cues(v[test, 1])
        n = int(test.sum())
        print(f"| {name} | {flag:.3f} | {stay:.3f} | {int(ut.sum())} / {n} ({100 * ut.mean():.0f}%) | {int(us.sum())} / {n} | "
              f"{int(es.sum())} / {n} ({100 * es.mean():.0f}%) | {int(et.sum())} / {n} |")
        out[name] = {"flag": flag, "stay": stay, "encounters_tuning": int(tune.sum()), "encounters_test": n}
    (common.SCRATCH / "swap_cue_thresholds.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


# --------------------------------------------------------------------------- felix: the engine's check
def load(workspace: str):
    ws, scene = common.open_workspace(workspace)
    tracks = dict(np.load(common.latest_round_file(ws, "tracks3d.npz")))
    solution = dict(np.load(common.latest_round_file(ws, "solution.npz")))
    row_identity = [solution[f"identity_{camera.camera}"].astype(np.int64) for camera in scene.cameras]
    return ws, scene, row_identity, tracks


def rows(workspace: str) -> None:
    ws, scene, row_identity, tracks = load(workspace)
    recipe = RECIPE["swap_check"]
    probe = swap_check.Index.build(scene, row_identity, tracks["identity"].astype(np.int64), tracks["t"], tracks["root"], tracks["xyz"],
                                   window=recipe["window_frames"])
    found, summary = swap_check.moments(probe, scene.T, recipe)
    wanted = swap_check.appearance_rows(probe, found)
    np.savez(common.SCRATCH / f"{workspace}_swap_rows.npz", **{scene.cameras[c].camera: r for c, r in wanted.items()})
    print(f"{len(found)} moments; crops: {sum(len(r) for r in wanted.values())}", summary)


def run(workspace: str) -> None:
    import run_swap_check as injection  # experiments/switches: only its label-exchange helper is used

    inject = int(sys.argv[sys.argv.index("--inject") + 1]) if "--inject" in sys.argv else 0
    ws, scene, row_identity, tracks = load(workspace)
    recipe = RECIPE["swap_check"]
    identity = tracks["identity"].astype(np.int64)
    fitted = json.loads((common.SCRATCH / "swap_cue_thresholds.json").read_text(encoding="utf-8"))
    store = f"{workspace}_swap"
    variants = {
        "no appearance cue": (None, recipe),
        "fast-reid (engine cue and thresholds)": (D.EmbeddingTable(scene, common.SCRATCH / "emb" / f"swapcheck_{workspace}", "plain"), recipe),
        "part colours": (D.PartTable(scene, store, "occ3d"), json.loads(json.dumps(recipe))),
    }
    variants["part colours"][1]["flag"]["appearance"] = fitted["part colours (occ3d)"]["flag"]
    variants["part colours"][1]["stay"]["appearance"] = fitted["part colours (occ3d)"]["stay"]

    def patched(index, table, a, b, s, e):
        """``swap_check.cue_appearance`` with this experiment's tables (the engine passes its embeddings here)."""
        if table is None:
            return float("nan")

        def views(who, lo, hi):
            cams, rows_, _ = index.rows(who, lo, hi)
            out = {}
            for camera in index.scene.cameras:
                mine = rows_[cams == camera.index]
                boxes = camera.detections.boxes[mine]
                mine = mine[(boxes[:, 3] - boxes[:, 1]) >= MIN_HEIGHT] if len(mine) else mine
                if len(mine) > PER_WINDOW:
                    mine = mine[np.unique(np.linspace(0, len(mine) - 1, PER_WINDOW).round().astype(int))]
                mine = mine[table.has(camera.index, mine)] if len(mine) else mine
                if len(mine):
                    out[camera.index] = mine
            return out

        before = {"a": views(a, s - index.window, s - 1), "b": views(b, s - index.window, s - 1)}
        after = {"a": views(a, e + 1, e + index.window), "b": views(b, e + 1, e + index.window)}
        similarity = (lambda x, y: part_similarity(table, x, y)) if isinstance(table, D.PartTable) \
            else (lambda x, y: embedding_similarity(table, x, y))
        return cue(similarity, before, after)

    original = swap_check.cue_appearance
    swap_check.cue_appearance = patched
    try:
        full = swap_check.Index.build(scene, row_identity, identity, tracks["t"], tracks["root"], tracks["xyz"], window=recipe["window_frames"])
        print("| | " + " | ".join(variants) + " |")
        print("|---|" + "---|" * len(variants))
        lines: dict[str, list[str]] = {}
        results = {}
        for name, (table, variant_recipe) in variants.items():
            result = swap_check.check(scene, row_identity, identity, tracks["t"], tracks["root"], tracks["xyz"], variant_recipe,
                                      embeddings=table)
            entries = result["entries"]
            results[name] = entries
            status = Counter(e["status"] for e in entries)
            lines.setdefault("Moments (crossing / exchange / ending)", []).append(
                f"{len(entries)} ({sum(e['kind'] == 'crossing' for e in entries)} / {sum(e['kind'] == 'exchange' for e in entries)} / "
                f"{sum(e['kind'] == 'ending' for e in entries)})")
            lines.setdefault("Verified by two independent cues", []).append(str(status["verified"]))
            lines.setdefault("Review questions (flagged / unverified)", []).append(
                f"{status['flagged'] + status['unverified']} ({status['flagged']} / {status['unverified']})")
            lines.setdefault("Moments with an appearance value", []).append(
                str(sum(1 for e in entries if e["cues"].get("appearance") is not None)))
            lines.setdefault("... appearance says stay / says swap", []).append(
                f"{sum('appearance' in e['stay_cues'] for e in entries)} / {sum('appearance' in e['swap_cues'] for e in entries)}")
            if inject:
                rng = np.random.default_rng(0)
                crossings = [e for e in entries if e["kind"] == "crossing"]
                picks = [crossings[i] for i in rng.choice(len(crossings), size=min(inject, len(crossings)), replace=False)]
                for takeover in (False, True):
                    outcome = Counter()
                    for entry in picks:  # as experiments/switches/run_swap_check.py: the same moment, labels exchanged
                        start, end = entry["t"]
                        index = injection.exchanged_index(scene, row_identity, tracks, entry["a"], entry["b"], (start + end + 1) // 2,
                                                          takeover, full)
                        verdict = swap_check.evaluate(index, {"kind": "crossing", "a": entry["a"], "b": entry["b"], "t": (start, end)},
                                                      variant_recipe, table)
                        outcome["missed" if verdict["status"] == "verified" else "reviewed"] += 1
                    lines.setdefault(f"Injected {'takeover' if takeover else 'swap'} at a crossing: verified (missed)", []).append(
                        f"{outcome['missed']} / {len(picks)}")
        for title, cells in lines.items():
            print(f"| {title} | " + " | ".join(cells) + " |")
        (common.SCRATCH / f"{workspace}_swap_check_variants.json").write_text(json.dumps(
            {name: [{k: e[k] for k in ("kind", "status", "a", "b", "t", "cues", "swap_cues", "stay_cues")} for e in entries]
             for name, entries in results.items()}, default=str), encoding="utf-8")
    finally:
        swap_check.cue_appearance = original


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "switches"))
    if sys.argv[1] == "thresholds":
        thresholds()
    else:
        {"rows": rows, "run": run}[sys.argv[1]](sys.argv[2])

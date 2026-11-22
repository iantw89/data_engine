"""Evaluation 3 (golden): re-identification across a gap - is the right earlier track ranked first?

    python experiments/part_appearance/eval_reid.py [--half 1] [--people odd|even] [--only kpr]
                                                    # --half 1: only windows of the last 300 s; --people: only those

The protocol of ``experiments/links/ranking.py synthetic`` (the measurement behind the engine's current ranking):
every labelled person in 10 s windows; each window against every window at least 10 s earlier; per window and
camera up to 6 crops chosen by a gate (``clear`` = the engine's clear views; ``unclear`` = only crops that are NOT
clear; ``any`` = every box at least 48 px tall). Two windows seen by the same camera are compared there
(``same camera``), otherwise their views are pooled (``cross camera``). "Gallery": a window against the windows of
all people at one earlier time; the right person should be first. "The person moved": the two windows' boxes are
more than one box height apart in the camera they are compared in (so the background in the crop is different).

Methods: reid (cached engine embeddings), fr_* (``reid_variants.py``), parts_* (``describe.py``), sums of two.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import descriptors as D  # noqa: E402
import parts  # noqa: E402

from data_engine.solve import link_ranking  # noqa: E402

WINDOW = 100
MOVED = 1.0  # box heights between the two windows' mean box centres: the person is somewhere else in the image
GATES = {
    "any": {"min_joints": 0, "max_overlap": 9.0, "min_height_px": 48, "border_px": -1.0},
    "clear": {"min_joints": 13, "max_overlap": 0.2, "min_height_px": 96, "border_px": 4.0},
}
GATES["unclear"] = dict(GATES["clear"], invert=True)


def fit_curve(same_values: np.ndarray, different_values: np.ndarray) -> tuple[float, float]:
    """(slope, midpoint) of the log-likelihood ratio same : different as ``slope * (similarity - midpoint)``, fitted
    as ``experiments/links/ranking.py`` fits the engine's curve (logistic regression at prior odds 1)."""
    from scipy.optimize import minimize

    x = np.concatenate([same_values, different_values])
    y = np.concatenate([np.ones(len(same_values)), np.zeros(len(different_values))])
    w = np.concatenate([np.full(len(same_values), 0.5 / len(same_values)), np.full(len(different_values), 0.5 / len(different_values))])

    def loss(p):
        z = p[0] * (x - p[1])
        return float(np.sum(w * (np.logaddexp(0, z) - y * z)))

    fit = minimize(loss, [10.0, float(np.median(x))], method="Nelder-Mead").x
    return float(fit[0]), float(fit[1])


def kpr_matrix(desc: np.ndarray, known: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """KPR's comparison for every pair of pooled descriptors ((n, 9, 512) unit vectors, (n, 9) part known):
    (1 - mean part distance / 2 over the parts known on both sides, number of such parts)."""
    dot = np.einsum("apk,bpk->abp", desc, desc)
    similarity = 1.0 - np.sqrt(np.maximum(2.0 - 2.0 * dot, 0.0)) / 2.0
    both = known[:, None, :] & known[None, :, :]
    shared = both.sum(axis=2)
    return (similarity * both).sum(axis=2) / np.maximum(shared, 1), shared


def main() -> None:
    options = {sys.argv[i][2:]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
    only_half = int(options["half"]) if "half" in options else None
    _, scene = common.open_workspace("golden")
    reference = common.golden_reference(scene)
    sizes = common.image_sizes(scene)
    reid_table = D.EmbeddingTable(scene, common.GOLDEN_EMBEDDINGS)
    tables: dict[str, object] = {"reid": reid_table}
    for suffix, directory in common.embedding_dirs(scene, "golden"):
        for key in ("own", "noother", "pool_noother") if not suffix else ("plain", "noother"):
            tables[("fr_" if not suffix else f"{suffix}:") + key] = D.EmbeddingTable(scene, directory, key)
    for mode in ("plain", "occ3d"):
        tables[f"parts_{mode}"] = D.PartTable(scene, "golden", mode)
    for variant in D.KprTable.available(scene, "golden"):  # KPR (kpr_embed.py): its own comparison, and plain cosines
        tables[f"kpr_{variant}"] = D.KprTable(scene, "golden", variant)
        for kind in ("fg", "cat"):
            tables[f"kpr_{variant}_{kind}"] = D.KprVectors(tables[f"kpr_{variant}"], kind)
    if "only" in options:  # e.g. --only kpr: just the methods whose name contains this (plus reid and parts_occ3d)
        tables = {name: t for name, t in tables.items() if options["only"] in name or name in ("reid", "parts_occ3d")}
    kernel = D.smooth_kernel(0.7)

    rows_of, quality, fragment_of = [], [], []
    for camera in scene.cameras:
        rows = np.flatnonzero((reid_table.slot[camera.index] >= 0) & (reference.person[camera.index] >= 0) & (camera.t >= 0))
        if only_half is not None:
            rows = rows[(camera.t[rows] >= 3000) == bool(only_half)]
        if "people" in options:  # hold-out by person (golden_person_split.py)
            rows = rows[reference.person[camera.index][rows] % 2 == {"even": 0, "odd": 1}[options["people"]]]
        rows_of.append(rows)
        quality.append(link_ranking.view_quality(camera, rows, sizes[camera.index], scene.joint_peak, 4.0))
        fragment_of.append(reference.person[camera.index][rows].astype(np.int64) * 10000 + camera.t[rows] // WINDOW)
    fragments = np.unique(np.concatenate(fragment_of))
    person, window = fragments // 10000, fragments % 10000
    later, earlier = np.nonzero(window[:, None] - window[None, :] >= 2)
    same = person[later] == person[earlier]
    n = len(fragments)
    print(f"windows {n} of {len(np.unique(person))} people; pairs {len(later)} ({int(same.sum())} same person)"
          + ("" if only_half is None else f"; half {only_half} only"))

    results: dict[tuple[str, str], dict] = {}
    for gate_name, gate in GATES.items():
        chosen = []  # per camera: {fragment index: rows}
        for camera in scene.cameras:
            rows, q = rows_of[camera.index], quality[camera.index]
            if gate_name == "any":
                q = dict(q, cut=np.zeros(len(rows), bool))
            ok = link_ranking.clear_view(q, gate)
            if gate.get("invert"):
                ok = ~ok & (q["height"] >= 48)
            ids = fragment_of[camera.index]
            mine = {}
            for f in np.unique(ids[ok]):
                picked = rows[ok & (ids == f)]
                if len(picked) > 6:
                    picked = picked[np.unique(np.linspace(0, len(picked) - 1, 6).round().astype(int))]
                mine[int(np.searchsorted(fragments, f))] = picked
            chosen.append(mine)
        # how far the person moved in the image between two windows (box centres, in box heights; shared cameras)
        moved_sum, moved_n = np.zeros((n, n)), np.zeros((n, n))
        for camera in scene.cameras:
            centre, height, has = np.zeros((n, 2)), np.ones(n), np.zeros(n, bool)
            for f, rows in chosen[camera.index].items():
                boxes = camera.detections.boxes[rows, :4]
                centre[f] = [(boxes[:, 0] + boxes[:, 2]).mean() / 2, (boxes[:, 1] + boxes[:, 3]).mean() / 2]
                height[f], has[f] = (boxes[:, 3] - boxes[:, 1]).mean(), True
            both = has[:, None] & has[None, :]
            shift = np.linalg.norm(centre[:, None, :] - centre[None, :, :], axis=2) / ((height[:, None] + height[None, :]) / 2)
            moved_sum += np.where(both, shift, 0.0)
            moved_n += both
        moved = (moved_sum / np.maximum(moved_n, 1)) > MOVED
        sims = {}
        for name, table in tables.items():
            total, count = np.zeros((n, n)), np.zeros((n, n))
            if isinstance(table, D.PartTable):
                pooled_hist = np.zeros((n, parts.N_PARTS, parts.HIST))
                for camera in scene.cameras:
                    dist = np.zeros((n, parts.N_PARTS, parts.HIST), np.float32)
                    known = np.zeros((n, parts.N_PARTS), bool)
                    for f, rows in chosen[camera.index].items():
                        hist, visible = table.get(camera.index, rows)
                        pooled_hist[f] += (hist * visible[:, :, None]).sum(axis=0)
                        dist[f], known[f] = D.pool(hist, visible, kernel)
                    root = np.sqrt(dist)
                    agree = np.einsum("apk,bpk->abp", root, root)
                    both = known[:, None, :] & known[None, :, :]
                    shared = both.sum(axis=2)
                    value = (agree * both).sum(axis=2) / np.maximum(shared, 1)
                    total += np.where(shared > 0, value, 0.0)
                    count += shared > 0
                mass = pooled_hist.sum(axis=2)
                known = mass > 0
                root = np.sqrt((pooled_hist / np.maximum(mass, 1e-9)[:, :, None]) @ kernel)
                agree = np.einsum("apk,bpk->abp", root, root)
                both = known[:, None, :] & known[None, :, :]
                shared = both.sum(axis=2)
                cross = (agree * both).sum(axis=2) / np.maximum(shared, 1)
                cross_known = shared > 0
            elif isinstance(table, D.KprTable):
                pooled_sum = np.zeros((n, 9, 512), np.float32)
                for camera in scene.cameras:
                    desc, known = np.zeros((n, 9, 512), np.float32), np.zeros((n, 9), bool)
                    for f, rows in chosen[camera.index].items():
                        emb, vis = table.get(camera.index, rows)
                        pooled_sum[f] += (emb * vis[:, :, None]).sum(axis=0)
                        desc[f], known[f] = D.kpr_pool(emb, vis)
                    value, shared = kpr_matrix(desc, known)
                    total += np.where(shared > 0, value, 0.0)
                    count += shared > 0
                norm = np.linalg.norm(pooled_sum, axis=2)
                cross, shared = kpr_matrix(pooled_sum / np.maximum(norm, 1e-9)[:, :, None], norm > 1e-9)
                cross_known = shared > 0
            else:
                dim = table.vectors[0].shape[1]
                pooled = np.zeros((n, dim))
                for camera in scene.cameras:
                    desc, has = np.zeros((n, dim)), np.zeros(n, bool)
                    for f, rows in chosen[camera.index].items():
                        v = table.get(camera.index, rows).astype(np.float64).sum(axis=0)
                        desc[f], has[f] = v / max(np.linalg.norm(v), 1e-9), True
                    pooled += desc
                    both = has[:, None] & has[None, :]
                    total += np.where(both, desc @ desc.T, 0.0)
                    count += both
                norm = np.linalg.norm(pooled, axis=1)
                unit = pooled / np.maximum(norm, 1e-9)[:, None]
                cross = unit @ unit.T
                cross_known = (norm > 1e-9)[:, None] & (norm > 1e-9)[None, :]
            same_camera = count > 0
            sims[name] = (np.where(same_camera, total / np.maximum(count, 1), np.where(cross_known, cross, np.nan)), same_camera,
                          cross_known & ~same_camera)

        # sums: standardised by the spread of different-person similarities of the first method's mode
        def standard(name):
            value, same_cam, cross_cam = sims[name]
            out = np.full_like(value, np.nan)
            for mask in (same_cam, cross_cam):
                pick = mask[later, earlier] & ~same
                values = value[later, earlier][pick]
                if len(values) > 10:
                    out[mask] = (value[mask] - values.mean()) / max(values.std(), 1e-9)
            return out

        for a, b in (("reid", "parts_occ3d"), ("fr_noother", "parts_occ3d"), ("kpr_posneg", "parts_occ3d")):
            if a not in sims or b not in sims:
                continue
            za, zb = standard(a), standard(b)
            both = np.isfinite(za) & np.isfinite(zb)
            sims[f"{a} + {b}"] = (np.where(both, za + zb, np.where(np.isfinite(za), za, zb)), sims[a][1] | sims[b][1],
                                  (sims[a][2] | sims[b][2]) & ~(sims[a][1] | sims[b][1]))
        by_window = {w: np.flatnonzero(window == w) for w in np.unique(window)}
        for name, (value, same_cam, cross_cam) in sims.items():
            entry = {"known": float(np.isfinite(value[later, earlier]).mean()), "fit": {}}
            for mode, mask in (("same", same_cam), ("cross", cross_cam)):
                pick = mask[later, earlier] & np.isfinite(value[later, earlier])
                a, b = value[later, earlier][pick & same], value[later, earlier][pick & ~same]
                entry[mode] = (common.auc(a, b), len(a), len(b)) if len(a) >= 20 and len(b) >= 20 else (float("nan"), len(a), len(b))
                if len(a) >= 20 and len(b) >= 20 and "+" not in name:
                    entry["fit"][mode] = fit_curve(a, b)
            hits = asked = decidable = 0
            hits_same = decidable_same = hits_moved = asked_moved = 0
            for i in range(n):
                for w, members in by_window.items():
                    if window[i] - w < 2 or len(members) < 4:
                        continue
                    true = members[person[members] == person[i]]
                    if not len(true):
                        continue
                    asked += 1
                    scores = value[i, members]
                    if np.isnan(value[i, true[0]]):
                        continue
                    decidable += 1
                    hit = int(np.nanargmax(scores) == np.flatnonzero(members == true[0])[0])
                    hits += hit
                    if same_cam[i, true[0]]:
                        decidable_same += 1
                        hits_same += hit
                        if moved[i, true[0]]:
                            asked_moved += 1
                            hits_moved += hit
            entry["gallery"] = (hits / max(decidable, 1), decidable, asked, hits_same / max(decidable_same, 1), decidable_same)
            pick = same_cam[later, earlier] & np.isfinite(value[later, earlier])
            a = value[later, earlier][pick & same & moved[later, earlier]]
            b = value[later, earlier][pick & ~same]
            entry["moved"] = (common.auc(a, b) if len(a) >= 20 else float("nan"), len(a), hits_moved / max(asked_moved, 1), asked_moved)
            results[(gate_name, name)] = entry
        print(gate_name, "done", flush=True)

    names = list(dict.fromkeys(name for _, name in results))
    for gate_name in GATES:
        print(f"\nCrops: {gate_name}")
        print("| method | AUC same camera (same / different pairs) | AUC cross camera | right person first in the gallery | "
              "... when compared in the same camera | galleries decidable | the person moved: AUC same camera (same pairs) | "
              "the person moved: right person first |")
        print("|---|---|---|---|---|---|---|---|")
        for name in names:
            e = results[(gate_name, name)]
            print(f"| {name} | {e['same'][0]:.3f} ({e['same'][1]} / {e['same'][2]}) | {e['cross'][0]:.3f} ({e['cross'][1]} / {e['cross'][2]}) | "
                  f"{100 * e['gallery'][0]:.1f}% | {100 * e['gallery'][3]:.1f}% of {e['gallery'][4]} | {e['gallery'][1]} of {e['gallery'][2]} | "
                  f"{e['moved'][0]:.3f} ({e['moved'][1]}) | {100 * e['moved'][2]:.1f}% of {e['moved'][3]} |")


    print("\nLog-likelihood ratio curves, slope * (similarity - midpoint), per kind of comparison")
    print("| crops | method | same camera | cross camera |")
    print("|---|---|---|---|")
    for gate_name in GATES:
        for name in names:
            fit = results[(gate_name, name)]["fit"]
            if fit:
                cells = [f"{fit[m][0]:.1f} * (s - {fit[m][1]:.3f})" if m in fit else "" for m in ("same", "cross")]
                print(f"| {gate_name} | {name} | {cells[0]} | {cells[1]} |")
    return


if __name__ == "__main__":
    main()

"""Measurement 3b (golden): with galleries from the settled head, how well can TAIL detections be assigned?

    python experiments/head_first/gallery.py

Truth and settled head as in ``presence.py``: every 3D component of the latest golden round is given its reference
person; a person's settled track is the union of those components' measured poses. Queries: every detection on a
labelled frame (2 Hz); scored where a reference person owns it (tail, and head for comparison); the others are used
only by the whole-item vote at the end ("nobody" items of presence.py).

For each query in camera c, each candidate person p gets a similarity from:
  head gallery           p's HEAD detections (clear view, seen by 2+ cameras) in camera c, at least 30 s away from the
                         query: cosine of the query embedding with the gallery's mean embedding (part colours: pooled
                         part histograms, mean Bhattacharyya agreement over the parts visible in the query and in every
                         candidate's gallery). Any query crop is used, unclear or not.
  head gallery, range    the same, only gallery crops within a factor 1.5 of the query's box height (when p has none,
                         p's smallest third of head crops)
  today (window)         p's CLEAR detections in camera c 3-60 s before or after the query (what a pairwise comparison
                         around a gap has), and only if the query itself is a clear view (the engine's rule; otherwise
                         appearance is "unknown")
Methods: fast-reid (the engine's general model, cached), part colours (occlusion-aware, ``experiments/part_appearance``),
the golden-specific fine-tune ``ft_g0`` with the others blanked (trained on the engine's own tracks of the first 300 s,
no reference; evaluated on queries of the last 300 s only).

Candidates: (closed) every person with a gallery in camera c; (presence) only the persons whose settled track allows
them here (unmeasured at that instant, or measured and projecting onto the query box with IoU >= 0.05).
Accuracy = the true person scores highest. Binned by box height, distance to the camera, joints, border cut, overlap,
single-view, camera. Writes <scratch>/report_gallery.txt and <scratch>/gallery_scores.npz.
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402

PA = Path(r"C:\data_engine_data\_scratch\part_appearance")
FASTREID = Path(r"C:\data_engine_data\_scratch\reid\golden_fastreid")
AWAY = 300           # gallery crops at least 30 s from the query
WINDOW = (30, 600)   # today: candidate's clear crops 3-60 s from the query
RANGE = 1.5
INCH = 0.0254
MIN_SHARE, MIN_PIXELS = 0.4, 24  # part visibility (experiments/part_appearance/parts.py)


def smooth_kernel(sigma: float = 0.7) -> np.ndarray:
    grid = np.stack(np.meshgrid(np.arange(6), np.arange(7), np.arange(7), indexing="ij"), axis=-1).reshape(-1, 3).astype(float)
    d2 = ((grid[:, None, :] - grid[None, :, :]) ** 2).sum(axis=-1)
    kernel = np.exp(-d2 / (2 * sigma * sigma))
    return (kernel / kernel.sum(axis=1, keepdims=True)).astype(np.float32)


def load_vectors(table, scene, directory: Path, key: str) -> tuple[np.ndarray, np.ndarray]:
    """(has (N,), unit vectors (N, D)) for the detection table."""
    has = np.zeros(len(table["t"]), bool)
    out = None
    for camera in scene.cameras:
        path = directory / f"{camera.camera}.npz"
        if not path.is_file():
            continue
        with np.load(path) as data:
            rows, vectors = data["rows"].astype(np.int64), data[key].astype(np.float32)
        if out is None:
            out = np.zeros((len(table["t"]), vectors.shape[1]), np.float32)
        sel = np.flatnonzero(table["cam"] == camera.index)
        lookup = np.full(max(int(rows.max()), int(table["row"][sel].max())) + 1, -1, np.int64)
        lookup[rows] = np.arange(len(rows))
        slot = lookup[table["row"][sel]]
        ok = slot >= 0
        v = vectors[slot[ok]]
        out[sel[ok]] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        has[sel[ok]] = True
    return has, out


def load_parts(table, scene) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(has, hist (N, 7, 294) uint16 masked to visible parts, visible (N, 7))."""
    has = np.zeros(len(table["t"]), bool)
    hist = np.zeros((len(table["t"]), 7, 294), np.uint16)
    vis = np.zeros((len(table["t"]), 7), bool)
    for camera in scene.cameras:
        path = PA / "desc" / "golden" / f"{camera.camera}.npz"
        with np.load(path) as data:
            rows, h, share = data["rows"].astype(np.int64), data["hist_occ3d"], data["share_occ3d"]
        sel = np.flatnonzero(table["cam"] == camera.index)
        lookup = np.full(max(int(rows.max()), int(table["row"][sel].max())) + 1, -1, np.int64)
        lookup[rows] = np.arange(len(rows))
        slot = lookup[table["row"][sel]]
        ok = slot >= 0
        v = (h[slot[ok]].sum(axis=2) >= MIN_PIXELS) & (share[slot[ok]] >= MIN_SHARE)
        hist[sel[ok]] = h[slot[ok]] * v[:, :, None]
        vis[sel[ok]] = v
        has[sel[ok]] = True
    return has, hist, vis


def main() -> None:
    table = common.detection_table("golden")
    dirs = common.round_dirs("golden")
    view = common.round_view("golden", dirs[-1], table)
    ws, scene = common.open_scene("golden")
    cams = [camera.cam for camera in scene.cameras]
    person = table["person"]
    t = table["t"].astype(np.int64)
    head = table["clear"] & (table["ref_views"] >= 2)
    query = table["labelled_frame"]  # every detection on a labelled frame; truth only where a reference person owns it

    # ---- settled tracks: reference person per 3D component, projected boxes per person, instant and camera
    with np.load(dirs[-1] / "tracks3d.npz") as tr:
        comp3, t3, root3, xyz3 = tr["component"], tr["t"].astype(np.int64), tr["root"], tr["xyz"]
    votes = defaultdict(Counter)
    for c, p, lab in zip(view["component"], person, table["labelled_frame"]):
        if c >= 0 and lab:
            votes[int(c)][int(p)] += 1
    comp_person = {c: cnt.most_common(1)[0][0] for c, cnt in votes.items()
                   if cnt.most_common(1)[0][0] >= 0 and cnt.most_common(1)[0][1] >= 3
                   and cnt.most_common(1)[0][1] >= 0.6 * sum(cnt.values())}
    who3 = np.array([comp_person.get(int(c), -1) for c in comp3])
    ok3 = (who3 >= 0) & np.isfinite(root3[:, 0])
    T = scene.T
    people = sorted(set(who3[ok3].tolist()))
    measured = np.zeros((max(people) + 1, T), bool)
    root_at = np.full((max(people) + 1, T, 3), np.nan)
    pbox = np.full((max(people) + 1, T, len(cams), 4), np.nan, np.float32)
    for p in people:
        sel = np.flatnonzero(ok3 & (who3 == p))
        tt, first = np.unique(t3[sel], return_index=True)
        sel = sel[first]
        measured[p, tt] = True
        root_at[p, tt] = root3[sel]
        for c, cam in enumerate(cams):
            proj = cam.project(xyz3[sel].astype(np.float64))  # (n, 17, 2)
            fin = np.isfinite(proj).all(axis=2)
            enough = fin.sum(axis=1) >= 3
            big = np.where(fin[:, :, None], proj, np.nan)
            with np.errstate(all="ignore"):
                box = np.stack([np.nanmin(big[:, :, 0], 1), np.nanmin(big[:, :, 1], 1), np.nanmax(big[:, :, 0], 1),
                                np.nanmax(big[:, :, 1], 1)], axis=1)
            box[~enough] = np.nan
            pbox[p, tt, c] = box
    # dilate "measured" by +-2 frames for the presence test
    near = measured.copy()
    for d in (1, 2):
        near[:, d:] |= measured[:, :-d]
        near[:, :-d] |= measured[:, d:]

    boxes = np.zeros((len(t), 4))
    for camera in scene.cameras:
        sel = np.flatnonzero(table["cam"] == camera.index)
        boxes[sel] = camera.detections.boxes[table["row"][sel], :4]

    def iou_many(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        w = np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0])
        h = np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1])
        inter = np.clip(w, 0, None) * np.clip(h, 0, None)
        union = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
        return np.where(np.isfinite(inter), inter / np.maximum(union, 1e-9), 0.0)

    Q = np.flatnonzero(query)
    feasible = np.zeros((len(Q), max(people) + 1), bool)
    for p in people:
        unmeasured = ~near[p, t[Q]]
        # nearest measured instant within +-2 for the projection
        box_p = np.full((len(Q), 4), np.nan)
        for d in (0, -1, 1, -2, 2):
            tt = np.clip(t[Q] + d, 0, T - 1)
            cand = pbox[p, tt, table["cam"][Q]]
            fill = np.isnan(box_p[:, 0]) & np.isfinite(cand[:, 0])
            box_p[fill] = cand[fill]
        overlap = iou_many(box_p, boxes[Q])
        feasible[:, p] = unmeasured | (overlap >= 0.05)
    distance = np.full(len(Q), np.nan)
    has_root = measured[np.clip(person[Q], 0, None), t[Q]] & (person[Q] >= 0)
    centres = np.stack([cams[c].center for c in range(len(cams))])
    distance[has_root] = np.linalg.norm(root_at[person[Q][has_root], t[Q][has_root]] - centres[table["cam"][Q][has_root]], axis=1) * INCH

    # ---- appearance
    methods = {}
    has, vec = load_vectors(table, scene, FASTREID, "embedding")
    methods["fast-reid"] = ("vec", has, vec)
    has, vec = load_vectors(table, scene, PA / "emb" / "golden_ft_g0", "noother")
    methods["ft_g0 (recording model)"] = ("vec", has, vec)
    has_p, hist, vis = load_parts(table, scene)
    kernel = smooth_kernel()
    # smoothing is linear and keeps the mass, so crops are smoothed once and pooled afterwards
    mass_all = hist.sum(axis=2).astype(np.float32)
    smoothed = np.zeros(hist.shape, np.float32)
    for a in range(0, len(hist), 20000):
        smoothed[a:a + 20000] = hist[a:a + 20000].astype(np.float32) @ kernel
    del hist
    methods["part colours"] = ("parts", has_p, (smoothed, mass_all, vis))

    galleries = ("head gallery", "head gallery, range", "today (window)")
    scores = {(m, g): np.full((len(Q), max(people) + 1), np.nan, np.float32) for m in methods for g in galleries}
    qpos = {int(k): i for i, k in enumerate(Q)}
    for camera in scene.cameras:
        qc = Q[table["cam"][Q] == camera.index]
        qi = np.array([qpos[int(k)] for k in qc])
        if not len(qc):
            continue
        hq = table["height"][qc].astype(np.float64)
        for p in people:
            base = (table["cam"] == camera.index) & (person == p)
            g_head = np.flatnonzero(base & head)
            g_clear = np.flatnonzero(base & table["clear"])
            masks = {}
            if len(g_head):
                away = np.abs(t[qc][:, None] - t[g_head][None, :]) >= AWAY
                masks["head gallery"] = (g_head, away)
                ratio = table["height"][g_head][None, :] / hq[:, None]
                inrange = away & (ratio <= RANGE) & (ratio >= 1 / RANGE)
                smallest = table["height"][g_head] <= np.percentile(table["height"][g_head], 33)
                fallback = ~inrange.any(axis=1)
                inrange[fallback] = away[fallback] & smallest[None, :]
                masks["head gallery, range"] = (g_head, inrange)
            if len(g_clear):
                dt = np.abs(t[qc][:, None] - t[g_clear][None, :])
                window = (dt >= WINDOW[0]) & (dt <= WINDOW[1]) & table["clear"][qc][:, None]
                masks["today (window)"] = (g_clear, window)
            for gname, (g, mask) in masks.items():
                m = mask.astype(np.float32)
                count = m.sum(axis=1)
                for mname, (kind, mhas, data) in methods.items():
                    if kind == "vec":
                        mm = m * mhas[g][None, :]
                        total = mm @ data[g]
                        norm = np.linalg.norm(total, axis=1)
                        sim = np.einsum("ij,ij->i", data[qc], total) / np.maximum(norm, 1e-9)
                        ok = (mm.sum(axis=1) > 0) & mhas[qc]
                    else:
                        smooth_all, mass_crop, vis_all = data
                        mm = m * mhas[g][None, :]
                        pooled = (mm @ smooth_all[g].reshape(len(g), -1)).reshape(len(qc), 7, -1)
                        mass = mm @ mass_crop[g]
                        dist = pooled / np.maximum(mass, 1e-9)[:, :, None]
                        qd = smooth_all[qc] / np.maximum(mass_crop[qc], 1e-9)[:, :, None]
                        agree = np.sqrt(np.clip(qd * dist, 0, None)).sum(axis=2)  # (q, parts)
                        known = (mass > 0) & vis_all[qc]
                        # store per-part agreement; parts shared by all candidates are chosen at decision time
                        sim = np.where(known, agree, np.nan)
                        ok = (mm.sum(axis=1) > 0) & mhas[qc]
                        key = (mname, gname)
                        if key not in scores or scores[key].ndim == 2:
                            scores[key] = np.full((len(Q), max(people) + 1, 7), np.nan, np.float32)
                        scores[key][qi[ok], p] = sim[ok]
                        continue
                    scores[(mname, gname)][qi[ok], p] = sim[ok]
        print(f"{camera.camera}: {len(qc)} queries", flush=True)

    def decide(key, candidates_mask) -> tuple[np.ndarray, np.ndarray]:
        """(comparable, right) per query: comparable when the truth and at least one other candidate have a score."""
        s = scores[key]
        if s.ndim == 3:  # parts: mean agreement over the parts known for the query and every scored candidate
            scored = np.isfinite(s).any(axis=2) & candidates_mask
            shared = np.where(scored[:, :, None], np.isfinite(s), True).all(axis=1)  # (q, parts)
            s = np.where(shared[:, None, :], s, np.nan)
            with np.errstate(all="ignore"):
                s = np.nanmean(s, axis=2)
            s[~shared.any(axis=1)] = np.nan
        s = np.where(candidates_mask, s, np.nan)
        truth = person[Q]
        n_scored = np.isfinite(s).sum(axis=1)
        truth_score = s[np.arange(len(Q)), np.clip(truth, 0, None)]
        comparable = np.isfinite(truth_score) & (n_scored >= 2) & (truth >= 0)
        with np.errstate(all="ignore"):
            best = np.nanargmax(np.where(np.isfinite(s), s, -np.inf), axis=1)
        right = comparable & (best == truth)
        return comparable, right

    closed = np.zeros((len(Q), max(people) + 1), bool)
    closed[:, people] = True
    real = person[Q] >= 0
    tailq = real & ~head[Q]
    second = t[Q] >= 3000
    lines = ["# Assigning tail detections with galleries from the settled head (golden, reference truth)", "",
             f"Queries: {int(real.sum()):,} labelled detections ({int(tailq.sum()):,} tail, {int(head[Q].sum()):,} head); last 300 s: "
             f"{int((second & real).sum()):,}. Persons: {len(people)}. Candidates per query: closed set {len(people)}; by presence "
             f"median {np.median(feasible.sum(axis=1)):.0f} (mean {feasible.sum(axis=1).mean():.1f}); the true person "
             f"is feasible for {100 * feasible[np.arange(len(Q)), np.clip(person[Q], 0, None)][real].mean():.1f}% of the queries.", ""]
    results = {}
    lines += ["## Tail queries, last 300 s (every method held out)", "",
              "| Method | gallery | candidates | comparable | right of comparable | right of all tail queries | chance (1 / candidates) |",
              "|---|---|---|---|---|---|---|"]
    for mname in methods:
        for gname in galleries:
            for cname, cmask in (("closed", closed), ("presence", feasible & closed)):
                comparable, right = decide((mname, gname), cmask)
                results[(mname, gname, cname)] = (comparable, right)
                sel = tailq & second
                chance = np.mean(1.0 / np.maximum(cmask[sel].sum(axis=1), 1))
                lines.append(f"| {mname} | {gname} | {cname} | {100 * comparable[sel].mean():.0f}% | "
                             f"{100 * right[sel].sum() / max(comparable[sel].sum(), 1):.1f}% | {100 * right[sel].mean():.1f}% | {100 * chance:.0f}% |")
    lines += ["", "Head queries, last 300 s, for comparison:"]
    for mname in methods:
        comparable, right = results[(mname, "head gallery", "presence")]
        sel = head[Q] & second
        lines.append(f"  {mname}, head gallery, presence: right {100 * right[sel].sum() / max(comparable[sel].sum(), 1):.1f}% of "
                     f"{int(comparable[sel].sum()):,} comparable")

    def binned(title: str, values: np.ndarray, edges: list, labels: list[str], subset: np.ndarray):
        lines.extend(["", f"## Tail queries by {title} (head gallery, presence candidates; all 600 s for the training-free "
                          f"methods, last 300 s for ft_g0)", "",
                      "| " + title + " | queries | " + " | ".join(f"{m}: right of comparable (comparable)" for m in methods) + " | chance |",
                      "|---" * (len(methods) + 3) + "|"])
        for lo, hi, label in zip(edges[:-1], edges[1:], labels):
            sel = subset & (values >= lo) & (values < hi)
            if sel.sum() < 20:
                continue
            cells = []
            for mname in methods:
                comparable, right = results[(mname, "head gallery", "presence")]
                s2 = sel & second if mname.startswith("ft_g0") else sel
                cells.append(f"{100 * right[s2].sum() / max(comparable[s2].sum(), 1):.1f}% ({int(comparable[s2].sum()):,})")
            chance = np.mean(1.0 / np.maximum((feasible & closed)[sel].sum(axis=1), 1))
            lines.append(f"| {label} | {int(sel.sum()):,} | " + " | ".join(cells) + f" | {100 * chance:.0f}% |")

    hq = table["height"][Q]
    binned("box height (px)", hq, [0, 64, 96, 128, 192, 256, 1e9], ["< 64", "64-96", "96-128", "128-192", "192-256", ">= 256"], tailq)
    binned("distance to the camera (m; person measured)", np.nan_to_num(distance, nan=-1),
           [0, 3, 5, 7, 10, 1e9], ["< 3", "3-5", "5-7", "7-10", ">= 10"], tailq & np.isfinite(distance))
    binned("joints found", table["joints"][Q].astype(float), [0, 9, 13, 18], ["< 9", "9-12", "13-17"], tailq)
    binned("border cut", table["cut"][Q].astype(float), [0, 0.5, 2], ["not cut", "cut"], tailq)
    binned("overlap by another box", table["overlap"][Q].astype(float), [0, 1e-6, 0.2, 0.5, 0.8, 9], ["0", "0-0.2", "0.2-0.5", "0.5-0.8", "> 0.8"], tailq)
    binned("cameras seeing the person", table["ref_views"][Q].astype(float), [1, 2, 9], ["single-view", "2+ views"], tailq)
    binned("camera", table["cam"][Q].astype(float), list(range(len(cams) + 1)), [c.camera for c in scene.cameras], tailq)
    # ---- whole tail items of presence.py (single-camera pieces, short fragments): one vote over their labelled detections
    import json
    path = common.SCRATCH / "presence_items.json"
    if path.is_file():
        items = json.loads(path.read_text(encoding="utf-8"))
        lines += ["", "## Whole tail items (presence.py): mean similarity over the item's labelled detections, head gallery", "",
                  "Candidates: the persons feasible by presence for the item (settled, 12 m/s). 'nobody' items: most of their "
                  "labelled detections match no reference person; any assignment is wrong. Open set: the item is left "
                  "unassigned when its best mean similarity is below a threshold (the largest threshold that keeps every "
                  "right 'person' item of this set assigned, i.e. fitted here, not held out).", "",
                  "| Method | person items | right (best feasible) | nobody items | nobody items assigned at the threshold | threshold |",
                  "|---|---|---|---|---|---|"]
        for mname in methods:
            key = (mname, "head gallery")
            s = scores[key]
            if s.ndim == 3:
                with np.errstate(all="ignore"):
                    s = np.nanmean(s, axis=2)
            best_person, best_nobody = [], []
            n_person = right = 0
            for item in items:
                rows = [qpos[r] for r in item["rows"] if r in qpos]
                feas = item.get("settled (all components linked)|12.0", {}).get("feasible", [])
                if not rows or not feas:
                    continue
                with np.errstate(all="ignore"):
                    mean = np.nanmean(s[np.ix_(rows, feas)], axis=0)
                if not np.isfinite(mean).any():
                    continue
                k = int(np.nanargmax(mean))
                if item["truth"] >= 0:
                    n_person += 1
                    ok = feas[k] == item["truth"]
                    right += ok
                    if ok:
                        best_person.append(float(mean[k]))
                else:
                    best_nobody.append(float(mean[k]))
            threshold = min(best_person) if best_person else float("nan")
            assigned = sum(1 for v in best_nobody if v >= threshold)
            lines.append(f"| {mname} | {n_person} | {right} | {len(best_nobody)} | {assigned} | {threshold:.3f} |")
    common.write_report("report_gallery.txt", lines)
    np.savez_compressed(common.SCRATCH / "gallery_scores.npz", Q=Q, feasible=feasible, distance=distance,
                        **{f"{m}|{g}|{c}|right": r for (m, g, c), (_, r) in results.items()},
                        **{f"{m}|{g}|{c}|comparable": cp for (m, g, c), (cp, _) in results.items()})


if __name__ == "__main__":
    main()

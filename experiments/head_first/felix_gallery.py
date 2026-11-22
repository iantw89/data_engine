"""Measurement 3b (felix): do galleries from long (settled) tracks pick the reviewer's answer better than today's
comparison around the gap?

    python experiments/head_first/felix_gallery.py

Tasks: every answered cross-view, re-identification and swap question with at least one "same" and one "different"
candidate (the reviewer's verdicts are the truth). Each is placed on the solution the reviewer saw (as in
``human_work.py``) and classified head / tail as there.

Query: the reference group's detections that have a crop (judged detections and their 4 s tracklet windows,
``experiments/part_appearance/felix_rows.py``): any crop, unclear or not, except for "window".
Candidate galleries (detections with a crop; at least 30 s from every query detection, except "window"):
  window       the candidate's CLEAR views within 10 s of its shown images, and only CLEAR query views - what the
               engine's ranking compares today (``solve/link_ranking.py``)
  fragment     every HEAD detection of the candidate's identity in the solution the reviewer saw
  settled      every HEAD detection of the candidate's identity in the LATEST solution (r019: every answer applied),
               minus every detection of the reference's identity in the solution the reviewer saw (so that this
               task's own answer cannot carry the reference into the right candidate's gallery)
Comparison per camera where both sides have crops (mean over those cameras), else pooled (cross-camera).
Methods: fast-reid (general), part colours (occlusion-aware), the felix fine-tune ``ft17`` (trained on round 17's
solution before identity answers, judged windows excluded: ``experiments/part_appearance`` section 8).

Writes <scratch>/report_felix_gallery.txt. Read-only on the workspace.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
from gallery import MIN_PIXELS, MIN_SHARE, smooth_kernel  # noqa: E402
from human_work import StakeFinder  # noqa: E402

PA = Path(r"C:\data_engine_data\_scratch\part_appearance")
AWAY = 300
NEAR = 100


def load(table, scene, directory: Path, key: str):
    has = np.zeros(len(table["t"]), bool)
    out = None
    for camera in scene.cameras:
        with np.load(directory / f"{camera.camera}.npz") as data:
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


def load_parts(table, scene):
    kernel = smooth_kernel()
    has = np.zeros(len(table["t"]), bool)
    index_of = np.full(len(table["t"]), -1, np.int64)
    chunks_h, chunks_m = [], []
    offset = 0
    for camera in scene.cameras:
        with np.load(PA / "desc" / "felix" / f"{camera.camera}.npz") as data:
            rows, h, share = data["rows"].astype(np.int64), data["hist_occ3d"], data["share_occ3d"]
        vis = (h.sum(axis=2) >= MIN_PIXELS) & (share >= MIN_SHARE)
        h = h.astype(np.float32) * vis[:, :, None]
        sel = np.flatnonzero(table["cam"] == camera.index)
        lookup = np.full(max(int(rows.max()), int(table["row"][sel].max())) + 1, -1, np.int64)
        lookup[rows] = np.arange(len(rows))
        slot = lookup[table["row"][sel]]
        ok = slot >= 0
        chunks_h.append((h[slot[ok]] @ kernel).astype(np.float32))
        chunks_m.append(h[slot[ok]].sum(axis=2))
        index_of[sel[ok]] = offset + np.arange(int(ok.sum()))
        has[sel[ok]] = True
        offset += int(ok.sum())
    return has, index_of, np.concatenate(chunks_h), np.concatenate(chunks_m)


def main() -> None:
    table = common.detection_table("felix")
    ws, scene = common.open_scene("felix")
    dirs = common.round_dirs("felix")
    by_name = {int(d.name[1:]): d for d in dirs}
    views = {}

    def view(r):
        if r not in views:
            views[r] = common.round_view("felix", by_name[r], table)
        return views[r]

    final = view(max(by_name))
    head = table["clear"] & final["multi"]
    index = common.KeyIndex("felix", table)
    stake = StakeFinder(table, index, scene)
    records = {r["id"]: r for r in json.loads((common.SCRATCH / "tasks_classified.json").read_text(encoding="utf-8"))}
    db = common.database_copy("felix")
    tasks = [t for t in common.load_tasks(db) if t["answer"] and t["type"] in ("cross_view_match", "reidentify", "swap_check")]
    methods = {}
    methods["fast-reid"] = ("vec",) + load(table, scene, PA / "emb" / "felix", "plain")
    methods["ft17 (recording model)"] = ("vec",) + load(table, scene, PA / "emb" / "felix_ft17", "noother")
    methods["part colours"] = ("parts",) + load_parts(table, scene)
    t = table["t"].astype(np.int64)
    cam = table["cam"]

    def describe(method, rows):
        """per camera: descriptor of a set of detections (only those with a crop)."""
        kind = method[0]
        out = {}
        if kind == "vec":
            has, vec = method[1], method[2]
            rows = rows[has[rows]]
            for c in np.unique(cam[rows]):
                v = vec[rows[cam[rows] == c]].astype(np.float64).sum(axis=0)
                out[int(c)] = v / max(np.linalg.norm(v), 1e-9)
        else:
            has, index_of, hs, mass = method[1], method[2], method[3], method[4]
            rows = rows[has[rows]]
            for c in np.unique(cam[rows]):
                ii = index_of[rows[cam[rows] == c]]
                pooled, m = hs[ii].sum(axis=0), mass[ii].sum(axis=0)
                out[int(c)] = (pooled / np.maximum(m, 1e-9)[:, None], m > 0)
        return out

    def similarity(method, a: dict, b: dict) -> float | None:
        if not a or not b:
            return None
        shared = sorted(set(a) & set(b))
        if method[0] == "vec":
            if shared:
                return float(np.mean([a[c] @ b[c] for c in shared]))
            x, y = np.sum(list(a.values()), axis=0), np.sum(list(b.values()), axis=0)
            return float(x @ y / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-9))
        def agree(p, q):
            known = p[1] & q[1]
            if not known.any():
                return None
            return float(np.sqrt(np.clip(p[0] * q[0], 0, None)).sum(axis=1)[known].mean())
        if shared:
            values = [v for v in (agree(a[c], b[c]) for c in shared) if v is not None]
            return float(np.mean(values)) if values else None
        def pool(d):
            dist = np.mean([x[0] for x in d.values()], axis=0)
            return dist, np.any([x[1] for x in d.values()], axis=0)
        return agree(pool(a), pool(b))

    results = defaultdict(lambda: Counter())
    for task in tasks:
        rec = records.get(task["id"])
        if rec is None or rec["class"] not in ("head", "tail"):
            continue
        verdicts = (task["answer"].get("candidates") or {})
        cands = [c for c in task["payload"].get("candidates") or [] if verdicts.get(c["id"]) in ("same", "different")]
        if not any(verdicts[c["id"]] == "same" for c in cands) or not any(verdicts[c["id"]] == "different" for c in cands):
            continue
        v = view(rec["view"])
        ref_keys = stake.idx(task["payload"].get("reference_keys"))
        if not len(ref_keys):
            continue
        # query: the reference group's detections with a crop near the shown images (their 4 s windows)
        ref_comp = set(v["component"][ref_keys][v["component"][ref_keys] >= 0].tolist())
        ref_atom = set(v["atom"][ref_keys][v["atom"][ref_keys] >= 0].tolist())
        lo, hi = t[ref_keys].min() - 40, t[ref_keys].max() + 40
        same_piece = np.isin(v["atom"], list(ref_atom)) | np.isin(v["component"], list(ref_comp))
        query = np.flatnonzero(same_piece & (t >= lo) & (t <= hi))
        ref_ident = set(v["identity"][ref_keys][v["identity"][ref_keys] >= 0].tolist())
        qt_lo, qt_hi = t[query].min(), t[query].max()
        for gname in ("window", "fragment", "settled"):
            for mname, method in methods.items():
                q = query if gname != "window" else query[table["clear"][query]]
                qd = describe(method, q)
                scored = []
                for c in cands:
                    keys = stake.idx(c.get("keys"))
                    if not len(keys):
                        continue
                    if gname == "window":
                        comp = set(v["component"][keys][v["component"][keys] >= 0].tolist())
                        k_lo, k_hi = t[keys].min() - NEAR, t[keys].max() + NEAR
                        g = np.flatnonzero(np.isin(v["component"], list(comp)) & (t >= k_lo) & (t <= k_hi) & table["clear"])
                    else:
                        src = v if gname == "fragment" else final
                        ident = set(src["identity"][keys][src["identity"][keys] >= 0].tolist())
                        g = np.isin(src["identity"], list(ident)) & head & ((t < qt_lo - AWAY) | (t > qt_hi + AWAY))
                        if gname == "settled":
                            g &= ~np.isin(v["identity"], list(ref_ident))
                        g = np.flatnonzero(g)
                    s = similarity(method, qd, describe(method, g))
                    if s is not None:
                        scored.append((s, verdicts[c["id"]]))
                key = (task["type"], rec["class"], gname, mname)
                results[key]["tasks"] += 1
                sames = [s for s, w in scored if w == "same"]
                diffs = [s for s, w in scored if w == "different"]
                if sames and diffs:
                    results[key]["comparable"] += 1
                    results[key]["top_is_same"] += max(scored)[1] == "same"
                    results[key]["pairs"] += len(sames) * len(diffs)
                    results[key]["pairs_right"] += sum(1 for a in sames for b in diffs if a > b)
    lines = ["# Felix: the reviewer's answers against appearance galleries", "",
             "Tasks with a 'same' and a 'different' candidate. 'comparable': both a same and a different candidate got a "
             "score. Top = the best-scored candidate is a 'same'. Pairs = (same, different) pairs in the right order.", "",
             "| Type | class | gallery | method | tasks | comparable | top is a 'same' | pairs right |",
             "|---|---|---|---|---|---|---|---|"]
    for key in sorted(results):
        r = results[key]
        lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {r['tasks']} | {r['comparable']} | "
                     f"{r['top_is_same']} ({100 * r['top_is_same'] / max(r['comparable'], 1):.0f}%) | "
                     f"{r['pairs_right']} / {r['pairs']} ({100 * r['pairs_right'] / max(r['pairs'], 1):.0f}%) |")
    common.write_report("report_felix_gallery.txt", lines)


def single_candidate() -> None:
    """Cross-view questions with ONE candidate (the engine's only hypothesis, not confirmed by other views): would an
    appearance gate - the candidate's head gallery is the best match among every identity's head gallery in that
    camera - separate the reviewer's 'same' from 'none'? Galleries: the latest solution's identities, minus the query
    piece itself (after an applied 'same' the piece is part of the candidate's identity)."""
    table = common.detection_table("felix")
    ws, scene = common.open_scene("felix")
    dirs = common.round_dirs("felix")
    by_name = {int(d.name[1:]): d for d in dirs}
    views = {}

    def view(r):
        if r not in views:
            views[r] = common.round_view("felix", by_name[r], table)
        return views[r]

    final = view(max(by_name))
    head = table["clear"] & final["multi"]
    stake = StakeFinder(table, common.KeyIndex("felix", table), scene)
    records = {r["id"]: r for r in json.loads((common.SCRATCH / "tasks_classified.json").read_text(encoding="utf-8"))}
    db = common.database_copy("felix")
    tasks = [t for t in common.load_tasks(db) if t["answer"] and t["type"] == "cross_view_match"
             and len(t["payload"].get("candidates") or []) == 1]
    cam = table["cam"]
    t = table["t"].astype(np.int64)
    vec_methods = {"fast-reid": load(table, scene, PA / "emb" / "felix", "plain"),
                   "ft17 (recording model)": load(table, scene, PA / "emb" / "felix_ft17", "noother")}
    lines = ["", "## Cross-view questions with one candidate: an appearance gate", "",
             "Rank of the candidate's identity among every identity's head gallery in the piece's camera (cosine of mean "
             "embeddings; the query = the piece's detections with a crop). The reviewer's verdict is the truth.", "",
             "| Method | verdict | tasks | candidate ranked 1st | ranked <= 3 | ranked <= 10 | median rank | median similarity margin to the best other | ranks |",
             "|---|---|---|---|---|---|---|---|---|"]
    for mname, (has, vec) in vec_methods.items():
        gal = head & has & (final["identity"] >= 0)
        sums = defaultdict(lambda: np.zeros(vec.shape[1]))
        for c in range(len(scene.cameras)):
            sel = np.flatnonzero(gal & (cam == c))
            ids = final["identity"][sel]
            for i in np.unique(ids):
                sums[(int(i), c)] = vec[sel[ids == i]].astype(np.float64).sum(axis=0)
        out = defaultdict(list)
        for task in tasks:
            rec = records[task["id"]]
            verdict = list((task["answer"].get("candidates") or {}).values())
            verdict = "same" if "same" in verdict else "none" if verdict and all(v == "different" for v in verdict) else None
            if verdict is None:
                continue
            v = view(rec["view"])
            ref = stake.idx(task["payload"].get("reference_keys"))
            atoms = set(v["atom"][ref][v["atom"][ref] >= 0].tolist())
            piece = np.flatnonzero(np.isin(v["atom"], list(atoms)))
            q = piece[has[piece]]
            if not len(q):
                continue
            c = int(cam[q[0]])
            qv = vec[q].astype(np.float64).sum(axis=0)
            qv /= max(np.linalg.norm(qv), 1e-9)
            keys = stake.idx(task["payload"]["candidates"][0].get("keys"))
            cand_ids = set(final["identity"][keys][final["identity"][keys] >= 0].tolist())
            removed = piece[gal[piece] & (cam[piece] == c)]
            scores = {}
            for (i, cc), s in sums.items():
                if cc != c:
                    continue
                s = s.copy()
                inside = removed[final["identity"][removed] == i]
                if len(inside):
                    s -= vec[inside].astype(np.float64).sum(axis=0)
                n = np.linalg.norm(s)
                if n > 1e-6:
                    scores[i] = float(qv @ s / n)
            cand = [scores[i] for i in cand_ids if i in scores]
            if not cand:
                continue
            best_cand = max(cand)
            others = [s for i, s in scores.items() if i not in cand_ids]
            rank = 1 + sum(1 for s in others if s > best_cand)
            margin = best_cand - (max(others) if others else 0.0)
            out[verdict].append((rank, margin, rec["class"]))
        for verdict in ("same", "none"):
            rows = out.get(verdict, [])
            if rows:
                lines.append(f"| {mname} | {verdict} | {len(rows)} | {sum(1 for r in rows if r[0] == 1)} | "
                             f"{sum(1 for r in rows if r[0] <= 3)} | {sum(1 for r in rows if r[0] <= 10)} | "
                             f"{np.median([r[0] for r in rows]):.0f} | {np.median([r[1] for r in rows]):+.3f} | "
                             f"{sorted(r[0] for r in rows) if verdict == 'none' else ''} |")
    path = common.SCRATCH / "report_felix_gallery.txt"
    text = path.read_text(encoding="utf-8").split("\n## Cross-view questions with one candidate")[0].rstrip("\n")
    common.write_report("report_felix_gallery.txt", text.splitlines() + lines)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "single":
        single_candidate()
    else:
        main()

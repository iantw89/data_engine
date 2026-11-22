"""Evaluation 1 (golden): accuracy of two/three-candidate decisions, by how much the candidate's box covers the query.

    python experiments/part_appearance/eval_decisions.py scores     # every method -> scores_golden.npz
    python experiments/part_appearance/eval_decisions.py kpr        # adds KPR's scores (after kpr_embed.py golden)
    python experiments/part_appearance/eval_decisions.py report     # tables for the test half (--half 0: tuning half;
                                                                    # --people odd|even: only those people)

Methods (a query against each candidate's gallery of clear views, see ``build_decisions.py``):
    reid            fast-reid on the box crop, cosine to the mean of the gallery: the engine's comparison, from the
                    cached GPU embeddings of the engine's own extraction (the baseline)
    fr_plain        the same through this experiment's crop store (shows what the crop store costs)
    fr_own          fast-reid on crops masked to the person's own body region (query and gallery)
    fr_noother      fast-reid on crops with the other people's body regions blanked (query and gallery)
    fr_pool_own     fast-reid feature map of the plain crop, pooled over the own region only
    fr_pool_noother ... pooled over everything but the other people
    fr_updown       pooled upper body and lower body compared separately, over the halves visible on both sides
    <name>@<weights> the same vectors from a fine-tuned model (``finetune_reid.py``), when they exist
    boxhist         colour histograms of three stripes of the box (no pose)
    parts_<mode>    part colour agreement over the parts visible in the query and in every candidate
                    (plain = keypoints found; occ2d = pixels under any other skeleton dropped; occ3d = pixels under a
                    skeleton nearer to the camera dropped)
    vote_<mode>     per-decision pixel vote on the same parts
    A + B           sum of two methods' scores with a weight fitted on the tuning half (logistic regression on margins)
Scores are per candidate [true, other 1, other 2]; a decision is right when the true person's score is the highest.
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import descriptors as D  # noqa: E402
import parts  # noqa: E402

BINS = ((0.0, 1e-9, "apart (0)"), (1e-9, 0.2, "0-0.2"), (0.2, 0.5, "0.2-0.5"), (0.5, 0.8, "0.5-0.8"), (0.8, 1.01, "0.8-1"))
SIGMA = 0.7  # histogram smoothing over neighbouring Lab bins
MIN_CELLS = 6.0  # feature-map cells a body half must cover to be compared (fr_updown)
FR = ("plain", "own", "noother", "pool_own", "pool_noother")


def load_queries() -> list[dict]:
    with open(common.SCRATCH / "decisions_golden.pkl", "rb") as handle:
        return pickle.load(handle)


def embedding_scores(scene, queries, directory: Path, prefix: str, result: dict) -> None:
    n = len(queries)
    with np.load(directory / f"{scene.cameras[0].camera}.npz") as data:
        present = set(data.files)
    for key in FR:
        if key not in present:
            continue
        table = D.EmbeddingTable(scene, directory, key)
        out = np.full((n, 3), np.nan)
        for i, q in enumerate(queries):
            vector = table.get(q["camera"], np.array([q["row"]]))[0]
            for k, (_, rows) in enumerate(q["candidates"]):
                out[i, k] = float(vector @ table.mean(q["camera"], np.array(rows)))
        result[f"S_{prefix}{key}"] = out
    if "pool_upper" not in present:
        return
    upper, lower = D.EmbeddingTable(scene, directory, "pool_upper"), D.EmbeddingTable(scene, directory, "pool_lower")
    area = []
    for camera in scene.cameras:
        with np.load(directory / f"{camera.camera}.npz") as data:
            a = np.zeros((len(camera.kept), 2), np.float32)
            a[data["rows"], 0], a[data["rows"], 1] = data["area_upper"], data["area_lower"]
        area.append(a)
    out3, out2 = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
    for i, q in enumerate(queries):
        c = q["camera"]
        row = np.array([q["row"]])
        have_q = area[c][q["row"]] >= MIN_CELLS
        sims, have = [], []
        for _, rows in q["candidates"]:
            rows = np.array(rows)
            s, h = [], []
            for half, table in enumerate((upper, lower)):
                good = rows[area[c][rows, half] >= MIN_CELLS]
                h.append(len(good) > 0)
                s.append(float(table.get(c, row)[0] @ table.mean(c, good)) if len(good) else np.nan)
            sims.append(s), have.append(h)
        sims, have = np.array(sims), np.array(have)
        for out, count in ((out2, 2), (out3, len(sims))):
            use = have_q & have[:count].all(axis=0)
            if use.any():
                out[i, :count] = sims[:count][:, use].mean(axis=1)
    result[f"S_{prefix}updown"], result[f"P_{prefix}updown"] = out3, out2


def scores() -> None:
    _, scene = common.open_workspace("golden")
    queries = load_queries()
    n = len(queries)
    kernel = D.smooth_kernel(SIGMA)
    result: dict[str, np.ndarray] = {}
    timing = {}
    started = time.process_time()
    reid_table = D.EmbeddingTable(scene, common.GOLDEN_EMBEDDINGS)
    out = np.full((n, 3), np.nan)
    for i, q in enumerate(queries):
        vector = reid_table.get(q["camera"], np.array([q["row"]]))[0]
        for k, (_, rows) in enumerate(q["candidates"]):
            out[i, k] = float(vector @ reid_table.mean(q["camera"], np.array(rows)))
    result["S_reid"] = out
    timing["reid"] = time.process_time() - started
    for suffix, directory in common.embedding_dirs(scene, "golden"):
        embedding_scores(scene, queries, directory, "fr_" if not suffix else f"{suffix}:", result)
        print("embeddings", directory.name, "done", flush=True)
    for mode in parts.MODES:
        table = D.PartTable(scene, "golden", mode, load_box=(mode == "plain"))
        started = time.process_time()
        s3, s2, v3, v2, box = (np.full((n, 3), np.nan) for _ in range(5))
        used = np.zeros(n, np.int8)
        for i, q in enumerate(queries):
            c = q["camera"]
            count = len(q["candidates"])
            hist, visible = table.get(c, np.array([q["row"]]))
            query = D.pool(hist, visible, kernel)
            candidates = [D.pool(*table.get(c, np.array(rows)), kernel) for _, rows in q["candidates"]]
            s2[i, :2], used[i] = D.part_similarity(query, candidates[:2])
            s3[i, :count] = D.part_similarity(query, candidates)[0]
            raw = (hist[0] / np.maximum(hist[0].sum(axis=1, keepdims=True), 1e-9), query[1])
            v2[i, :2] = D.part_vote(raw, candidates[:2])[0]
            v3[i, :count] = D.part_vote(raw, candidates)[0]
            if mode == "plain":
                b = table.get_box(c, np.array([q["row"]]))[0]
                b = (b / np.maximum(b.sum(axis=1, keepdims=True), 1e-9)) @ kernel
                for k, (_, rows) in enumerate(q["candidates"]):
                    g = table.get_box(c, np.array(rows)).sum(axis=0)
                    g = (g / np.maximum(g.sum(axis=1, keepdims=True), 1e-9)) @ kernel
                    box[i, k] = float(np.sqrt(b * g).sum(axis=1).mean())
        timing[f"parts_{mode}"] = time.process_time() - started
        result[f"S_parts_{mode}"], result[f"P_parts_{mode}"] = s3, s2
        result[f"S_vote_{mode}"], result[f"P_vote_{mode}"] = v3, v2
        result[f"used_{mode}"] = used
        if mode == "plain":
            result["S_boxhist"] = box
        print(mode, "done", flush=True)
    meta = {name: np.array([q[name] for q in queries]) for name in ("camera", "row", "person", "t", "half", "overlap", "cover",
                                                                    "hidden", "joints", "height", "clear")}
    meta["n_candidates"] = np.array([len(q["candidates"]) for q in queries])
    meta["rival"] = np.array([q["candidates"][1][0] for q in queries])
    np.savez(common.SCRATCH / "scores_golden.npz", **result, **meta)
    print("CPU seconds for", n, "queries:", {k: round(v, 1) for k, v in timing.items()})


def kpr() -> None:
    """KPR's scores (``kpr_embed.py``), added to scores_golden.npz. Per prompt variant (posneg / pos / none):
    kpr_<v>        its own comparison (mean part distance over the parts visible on both sides) to the gallery pooled
                   per part;  kpr_<v>_pairs  the same against every gallery crop, averaged;
    kpr_<v>_fg     cosine of the foreground embedding alone;  kpr_<v>_cat  cosine of all nine embeddings concatenated."""
    _, scene = common.open_workspace("golden")
    queries = load_queries()
    n = len(queries)
    path = common.SCRATCH / "scores_golden.npz"
    result = dict(np.load(path))
    for variant in D.KprTable.available(scene, "golden"):
        table = D.KprTable(scene, "golden", variant)
        pooled, pairs = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
        for i, q in enumerate(queries):
            c = q["camera"]
            emb, vis = table.get(c, np.array([q["row"]]))
            query = (emb[0], vis[0])
            for k, (_, rows) in enumerate(q["candidates"]):
                g_emb, g_vis = table.get(c, np.array(rows))
                value = D.kpr_similarity(query, D.kpr_pool(g_emb, g_vis))
                pooled[i, k] = np.nan if value is None else value
                each = [D.kpr_similarity(query, (g_emb[j], g_vis[j])) for j in range(len(rows))]
                each = [x for x in each if x is not None]
                pairs[i, k] = np.mean(each) if each else np.nan
        result[f"S_kpr_{variant}"], result[f"S_kpr_{variant}_pairs"] = pooled, pairs
        for kind in ("fg", "cat"):
            vectors = D.KprVectors(table, kind)
            out = np.full((n, 3), np.nan)
            for i, q in enumerate(queries):
                vector = vectors.get(q["camera"], np.array([q["row"]]))[0]
                for k, (_, rows) in enumerate(q["candidates"]):
                    out[i, k] = float(vector @ vectors.mean(q["camera"], np.array(rows)))
            result[f"S_kpr_{variant}_{kind}"] = out
        print("kpr", variant, "done", flush=True)
    np.savez(path, **result)


# --------------------------------------------------------------------------- report
def two(data: dict, name: str) -> np.ndarray:
    """Scores [true, nearest other] of the two-candidate decision."""
    return (data[f"P_{name}"] if f"P_{name}" in data else data[f"S_{name}"])[:, :2]


def margin(scores: np.ndarray) -> np.ndarray:
    """True person's score minus the best other's; NaN when the true score or every other score is unknown."""
    with np.errstate(all="ignore"):
        return scores[:, 0] - np.nanmax(scores[:, 1:], axis=1)


def accuracy(m: np.ndarray) -> tuple[float, int, int]:
    known = np.isfinite(m)
    m = m[known]
    if not len(m):
        return float("nan"), 0, int((~known).sum())
    return float(((m > 0).sum() + 0.5 * (m == 0).sum()) / len(m)), int(len(m)), int((~known).sum())


def fuse(data: dict, a: str, b: str, pick) -> tuple:
    """Weight of ``b`` relative to ``a`` (logistic regression on the two-candidate margins of the tuning half)."""
    from scipy.optimize import minimize

    ma, mb = margin(pick(data, a)), margin(pick(data, b))
    use = (data["half"] == 0) & np.isfinite(ma) & np.isfinite(mb)
    x = np.stack([ma[use], mb[use]], axis=1)

    def loss(w):
        return float(np.mean(np.logaddexp(0, -(x @ w))))  # every row is "true minus other": the label is 1

    return tuple(minimize(loss, np.array([10.0, 10.0]), method="Nelder-Mead").x)


def table(data: dict, margins: dict[str, np.ndarray], use: np.ndarray, title: str) -> None:
    print(f"\n{title}")
    print("| method | " + " | ".join(label for *_, label in BINS) + " | >= 0.2 | all |")
    print("|" + "---|" * (len(BINS) + 3))
    cover = data["cover"]
    spans = list(BINS) + [(0.2, 1.01, ">= 0.2"), (0.0, 1.01, "all")]
    print("| queries | " + " | ".join(str(int((use & (cover >= lo) & (cover < hi)).sum())) for lo, hi, _ in spans) + " |")
    for name, m in margins.items():
        cells = []
        for lo, hi, _ in spans:
            acc, decided, undecided = accuracy(m[use & (cover >= lo) & (cover < hi)])
            cells.append(f"{100 * acc:.1f}" + (f" ({undecided} n/a)" if undecided else ""))
        print(f"| {name} | " + " | ".join(cells) + " |")


def all_margins(data: dict, pick) -> dict[str, np.ndarray]:
    names = [key[2:] for key in data if key.startswith("S_")]
    order = ["reid"] + [n for n in names if n.startswith("fr_")] + [n for n in names if ":" in n] + ["boxhist"] \
        + [f"{kind}_{mode}" for kind in ("parts", "vote") for mode in parts.MODES] + sorted(n for n in names if n.startswith("kpr_"))
    margins = {name: margin(pick(data, name)) for name in order if name in names}
    pairs = [("reid", "parts_occ3d"), ("fr_noother", "parts_occ3d")] + [(n, "parts_occ3d") for n in names if n.endswith(":noother")]
    pairs += [("kpr_posneg", "parts_occ3d"), ("kpr_posneg", "reid")]
    for a, b in pairs:
        if a in names and b in names:
            wa, wb = fuse(data, a, b, two)
            sa, sb = pick(data, a), pick(data, b)
            margins[f"{a} + {b} (w {wb / wa:.2f})"] = margin(wa * sa + wb * sb)
    return margins


def report() -> None:
    data = dict(np.load(common.SCRATCH / "scores_golden.npz"))
    half = int(sys.argv[sys.argv.index("--half") + 1]) if "--half" in sys.argv else 1
    use = data["half"] == half
    label = "test half (300-600 s)" if half else "tuning half (0-300 s)"
    if "--people" in sys.argv:  # hold-out by person: only decisions between people of one parity (see golden_person_split.py)
        parity = {"even": 0, "odd": 1}[sys.argv[sys.argv.index("--people") + 1]]
        use &= (data["person"] % 2 == parity) & (data["rival"] % 2 == parity)
        label += f", decisions between {'odd' if parity else 'even'}-numbered people only"
    m2 = all_margins(data, two)
    m3 = all_margins(data, lambda d, name: d[f"S_{name}"])
    table(data, m2, use, f"Two candidates (true person vs the nearest other), {label}: accuracy % by the share of the query box "
                         "covered by the other candidate's box")
    table(data, m3, use & (data["n_candidates"] == 3), f"Three candidates, {label}")
    short = {k: v for k, v in m2.items() if k in ("reid", "fr_noother", "fr_pool_noother", "fr_own", "boxhist", "parts_plain", "parts_occ3d")
             or "+" in k or k.endswith((":plain", ":noother")) or k.startswith("kpr_")}
    table(data, short, use & ~data["clear"].astype(bool), f"Two candidates, {label}, the query is NOT a clear view")
    table(data, short, use & (data["hidden"] >= 0.2), f"Two candidates, {label}, a person in front hides >= 20% of the query's part regions")
    # Queries are frames of the same few encounters: intervals by resampling whole (camera, person, other person) groups.
    group = data["camera"].astype(np.int64) * 10000 + data["person"] * 100 + data["rival"]
    rng = np.random.default_rng(0)
    print(f"\nTwo candidates, {label}: accuracy % with a 95% interval from resampling encounters (camera, person, other person)")
    print("| method | cover >= 0.2 | cover >= 0.5 |")
    print("|---|---|---|")
    for name, m in short.items():
        cells = []
        for low in (0.2, 0.5):
            pick = use & (data["cover"] >= low) & np.isfinite(m)
            ids, inverse = np.unique(group[pick], return_inverse=True)
            right = np.bincount(inverse, weights=(m[pick] > 0).astype(float), minlength=len(ids))
            count = np.bincount(inverse, minlength=len(ids)).astype(float)
            draws = rng.integers(0, len(ids), (1000, len(ids)))
            values = right[draws].sum(axis=1) / count[draws].sum(axis=1)
            cells.append(f"{100 * right.sum() / count.sum():.1f} ({100 * np.quantile(values, 0.025):.1f}-{100 * np.quantile(values, 0.975):.1f}; "
                         f"{len(ids)} encounters)")
        print(f"| {name} | {cells[0]} | {cells[1]} |")
    both = np.isfinite(m2["reid"]) & np.isfinite(m2["parts_occ3d"]) & use & (data["cover"] >= 0.2)
    wrong_reid, wrong_parts = m2["reid"][both] <= 0, m2["parts_occ3d"][both] <= 0
    print(f"\ncover >= 0.2, {label}: reid wrong {int(wrong_reid.sum())}, parts_occ3d wrong {int(wrong_parts.sum())}, both wrong "
          f"{int((wrong_reid & wrong_parts).sum())} of {int(both.sum())}")


if __name__ == "__main__":
    {"scores": scores, "kpr": kpr, "report": report}[sys.argv[1]]()

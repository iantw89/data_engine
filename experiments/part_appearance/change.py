"""Where does a single-camera tracklet change person? Scoring functions shared by the golden and felix evaluations.

Not a script. A tracklet is a time-ordered list of detection rows of one camera. For every boundary between two
neighbouring detections a *change score* compares the ``k`` detections before with the ``k`` after:

    reid-like   1 - cosine of the two windows' mean embeddings
    parts       1 - mean colour agreement of the parts visible in both windows
    A + B       weighted sum

The guess of where the tracklet changes person is the boundary with the highest score.
"""
from __future__ import annotations

import numpy as np

import descriptors as D


class EmbeddingScorer:
    def __init__(self, table: D.EmbeddingTable):
        self.table = table

    def prepare(self, camera: int, rows: np.ndarray):
        has = self.table.has(camera, rows)
        vectors = np.zeros((len(rows), self.table.vectors[camera].shape[1]), np.float32)
        vectors[has] = self.table.get(camera, rows[has])
        return vectors, has

    @staticmethod
    def distance(state, left: np.ndarray, right: np.ndarray) -> float:
        vectors, has = state
        a, b = vectors[left[has[left]]].sum(axis=0), vectors[right[has[right]]].sum(axis=0)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-9 or nb < 1e-9:
            return float("nan")
        return 1.0 - float(a @ b / (na * nb))


class PartScorer:
    def __init__(self, table: D.PartTable, sigma: float = 0.7):
        self.table, self.kernel = table, D.smooth_kernel(sigma)

    def prepare(self, camera: int, rows: np.ndarray):
        has = self.table.has(camera, rows)
        hist = np.zeros((len(rows),) + self.table.hist[camera].shape[1:], np.float32)
        visible = np.zeros((len(rows), hist.shape[1]), bool)
        if has.any():
            hist[has], visible[has] = self.table.get(camera, rows[has])
        return hist, visible

    def distance(self, state, left: np.ndarray, right: np.ndarray) -> float:
        hist, visible = state
        a, b = D.pool(hist[left], visible[left], self.kernel), D.pool(hist[right], visible[right], self.kernel)
        s, used = D.part_similarity(a, [b])
        return 1.0 - float(s[0]) if used else float("nan")


def boundary_scores(scorer, camera: int, rows: np.ndarray, k: int, *, gap: int = 0, contrast: bool = False) -> np.ndarray:
    """Score of every boundary: element b is the boundary between rows[b - 1] and rows[b] (b = 1 .. n - 1);
    element 0 is NaN. Windows are shorter at the ends of the tracklet.

    ``gap``: detections left out on either side of the boundary (the moment of the change itself is where the two
    people overlap). ``contrast``: the distance between the two sides minus the larger distance between the two
    halves of one side - a person who merely turns, or is hidden for a moment, differs from themselves too."""
    n = len(rows)
    state = scorer.prepare(camera, rows)
    out = np.full(n, np.nan)
    index = np.arange(n)
    for b in range(1, n):
        left, right = index[max(0, b - gap - k):max(0, b - gap)], index[b + gap:b + gap + k]
        if not len(left) or not len(right):
            continue
        value = scorer.distance(state, left, right)
        if contrast and np.isfinite(value):
            inner = [scorer.distance(state, side[:len(side) // 2], side[len(side) // 2:]) for side in (left, right) if len(side) >= 2]
            inner = [x for x in inner if np.isfinite(x)]
            if inner:
                value -= max(inner)
        out[b] = value
    return out


def fill(scores: np.ndarray) -> np.ndarray:
    """Unknown scores (no shared part, no embedding) count as the lowest: no evidence of a change."""
    out = scores.copy()
    out[~np.isfinite(out)] = -np.inf
    return out


def peaks(scores: np.ndarray, threshold: float, separation: int) -> list[int]:
    """Boundaries whose score exceeds ``threshold`` and is the highest within ``separation`` boundaries."""
    s = fill(scores)
    found = []
    for b in np.argsort(-s):
        if s[b] <= threshold:
            break
        if all(abs(int(b) - other) > separation for other in found):
            found.append(int(b))
    return sorted(found)


# --------------------------------------------------------------------------- one change in a known stretch
def toward_second(scorer, state, n: int, first: np.ndarray, second: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Per detection: how much more it looks like the detections ``second`` than like ``first`` (0 = no evidence)."""
    if isinstance(scorer, KprScorer):
        return scorer.toward_second(state, n, first, second, scale)
    if isinstance(scorer, PartScorer):
        hist, visible = state
        (da, ka), (db, kb) = D.pool(hist[first], visible[first], scorer.kernel), D.pool(hist[second], visible[second], scorer.kernel)
        query = hist / np.maximum(hist.sum(axis=2, keepdims=True), 1e-9)
        if scorer.kernel is not None:
            query = query @ scorer.kernel
        root = np.sqrt(query)
        use = visible & (ka & kb)[None, :]
        difference = (root * np.sqrt(db)[None]).sum(axis=2) - (root * np.sqrt(da)[None]).sum(axis=2)
        return scale * (difference * use).sum(axis=1) / np.maximum(use.sum(axis=1), 1)
    vectors, has = state
    a, b = vectors[first[has[first]]].sum(axis=0), vectors[second[has[second]]].sum(axis=0)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return np.zeros(n)
    return scale * np.where(has, vectors @ (b / nb) - vectors @ (a / na), 0.0)


def best_cut(evidence: np.ndarray) -> int:
    """The boundary b (1 .. n - 1) that best splits per-detection evidence (negative = first person, positive =
    second person): detections before b count against, from b on count for."""
    total = np.cumsum(evidence)
    # value(b) = -sum(evidence[:b]) + sum(evidence[b:]) = total[-1] - 2 * total[b - 1]
    return int(np.argmin(total[:-1])) + 1


def segment_guess(scorers: list, weights: list[float], camera: int, rows: np.ndarray, *, anchor: int = 3, rounds: int = 2) -> int:
    """Where a stretch that starts with one person and ends with another changes: every detection is compared with
    the first ``anchor`` and the last ``anchor`` detections, the cut is the best split of that evidence, and the two
    sides are then re-described from everything on each side of the cut (``rounds`` times). Several scorers add up."""
    n = len(rows)
    states = [scorer.prepare(camera, rows) for scorer in scorers]
    index = np.arange(n)
    first, second = index[:min(anchor, n // 2)], index[n - min(anchor, n // 2):]
    cut = n // 2
    for _ in range(rounds + 1):
        evidence = np.zeros(n)
        for scorer, state, weight in zip(scorers, states, weights):
            evidence += toward_second(scorer, state, n, first, second, weight)
        cut = best_cut(evidence)
        first, second = index[:max(1, cut - 1)], index[min(n - 1, cut + 1):]
    return cut


# --------------------------------------------------------------------------- KPR
class KprScorer:
    """Change scores from KPR's part embeddings, compared its own way (``descriptors.kpr_similarity``)."""

    def __init__(self, table: D.KprTable):
        self.table = table

    def prepare(self, camera: int, rows: np.ndarray):
        has = self.table.has(camera, rows)
        emb = np.zeros((len(rows), 9, 512), np.float32)
        vis = np.zeros((len(rows), 9), bool)
        if has.any():
            emb[has], vis[has] = self.table.get(camera, rows[has])
        return emb, vis

    @staticmethod
    def distance(state, left: np.ndarray, right: np.ndarray) -> float:
        emb, vis = state
        s = D.kpr_similarity(D.kpr_pool(emb[left], vis[left]), D.kpr_pool(emb[right], vis[right]))
        return float("nan") if s is None else 1.0 - s

    @staticmethod
    def toward_second(state, n: int, first: np.ndarray, second: np.ndarray, scale: float = 1.0) -> np.ndarray:
        emb, vis = state
        out = np.zeros(n)
        sims = []
        for side in (first, second):
            pooled, known = D.kpr_pool(emb[side], vis[side])
            distance = np.sqrt(np.maximum(2.0 - 2.0 * (emb * pooled[None]).sum(axis=2), 0.0)) / 2.0
            both = vis & known[None]
            sims.append(np.where(both.any(axis=1), 1.0 - (distance * both).sum(axis=1) / np.maximum(both.sum(axis=1), 1), np.nan))
        difference = sims[1] - sims[0]
        out[np.isfinite(difference)] = difference[np.isfinite(difference)]
        return scale * out

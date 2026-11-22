"""Loading descriptors and comparing them (not a script).

``PartTable``    part colour histograms of a crop store (``describe.py``), per camera and row.
``part_similarity`` / ``part_vote``   the two heuristics: part-wise histogram agreement over the parts visible on
                 both sides, and a per-decision pixel vote (which candidate's colours explain the query's pixels).
``EmbeddingTable``  unit vectors per camera and row (fast-reid caches, or the CPU variants of ``reid_variants.py``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import common
import parts


def smooth_kernel(sigma: float) -> np.ndarray | None:
    """Mixing matrix (HIST, HIST) that spreads each Lab bin over its neighbours (a Gaussian over bin indices)."""
    if sigma <= 0:
        return None
    grid = np.stack(np.meshgrid(np.arange(6), np.arange(7), np.arange(7), indexing="ij"), axis=-1).reshape(-1, 3).astype(float)
    d2 = ((grid[:, None, :] - grid[None, :, :]) ** 2).sum(axis=-1)
    kernel = np.exp(-d2 / (2 * sigma * sigma))
    return (kernel / kernel.sum(axis=1, keepdims=True)).astype(np.float32)


class PartTable:
    def __init__(self, scene, store_name: str, mode: str = "occ3d", *, load_box: bool = False):
        self.mode = mode
        self.slot, self.hist, self.share, self.mean, self.box = [], [], [], [], []
        self.seconds, self.count = 0.0, 0
        for camera in scene.cameras:
            slot = np.full(len(camera.kept), -1, np.int32)
            path = common.SCRATCH / "desc" / store_name / f"{camera.camera}.npz"
            if not path.is_file():
                self.slot.append(slot), self.hist.append(None), self.share.append(None), self.mean.append(None)
                self.box.append(None)
                continue
            with np.load(path) as data:
                rows = data["rows"]
                slot[rows] = np.arange(len(rows), dtype=np.int32)
                self.hist.append(data[f"hist_{mode}"])
                self.share.append(data[f"share_{mode}"])
                self.mean.append(data[f"mean_{mode}"])
                self.box.append(data["box_hist"] if load_box else None)
                self.seconds += float(data["seconds"])
                self.count += len(rows)
            self.slot.append(slot)

    def has(self, camera: int, rows: np.ndarray) -> np.ndarray:
        return self.slot[camera][rows] >= 0

    def get(self, camera: int, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(hist (n, parts, HIST) float32 pixel counts, visible (n, parts) bool)."""
        slots = self.slot[camera][np.asarray(rows, np.int64)]
        hist = self.hist[camera][slots].astype(np.float32)
        return hist, parts.visible(hist.sum(axis=2), self.share[camera][slots])

    def get_box(self, camera: int, rows: np.ndarray) -> np.ndarray:
        return self.box[camera][self.slot[camera][np.asarray(rows, np.int64)]].astype(np.float32)


def pool(hist: np.ndarray, visible: np.ndarray, kernel: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """One descriptor of a set of crops: per part the normalised sum of the histograms of the crops in which the
    part is visible. Returns (distribution (parts, HIST), part known (parts,))."""
    total = (hist * visible[:, :, None]).sum(axis=0)
    mass = total.sum(axis=1)
    known = mass > 0
    dist = total / np.maximum(mass, 1e-9)[:, None]
    if kernel is not None:
        dist = dist @ kernel
    return dist, known


def part_agreement(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bhattacharyya coefficient per part of two (parts, HIST) distributions (1 = same colours)."""
    return np.sqrt(a * b).sum(axis=1)


def part_similarity(query: tuple, candidates: list[tuple], weights: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Similarity of a query to each candidate over the parts known in the query AND in every candidate (so the
    candidates are compared on the same evidence). Returns (similarity per candidate, parts used)."""
    use = query[1].copy()
    for _, known in candidates:
        use &= known
    if not use.any():
        return np.full(len(candidates), np.nan), 0
    w = np.ones(parts.N_PARTS) if weights is None else np.asarray(weights, float)
    w = w * use
    if w.sum() <= 0:
        return np.full(len(candidates), np.nan), 0
    return np.array([float((part_agreement(query[0], dist) * w).sum() / w.sum()) for dist, _ in candidates]), int(use.sum())


def part_vote(query: tuple, candidates: list[tuple], eps: float = 0.02, weights: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Per-decision pixel vote: mean log-probability of the query's part pixels under each candidate's colour
    distribution of the same part, averaged over the shared parts. Only differences between candidates matter."""
    use = query[1].copy()
    for _, known in candidates:
        use &= known
    if not use.any():
        return np.full(len(candidates), np.nan), 0
    w = np.ones(parts.N_PARTS) if weights is None else np.asarray(weights, float)
    w = w * use
    if w.sum() <= 0:
        return np.full(len(candidates), np.nan), 0
    out = []
    for dist, _ in candidates:
        log = np.log(dist + eps)
        out.append(float(((query[0] * log).sum(axis=1) * w).sum() / w.sum()))
    return np.array(out), int(use.sum())


class EmbeddingTable:
    def __init__(self, scene, directory: Path, key: str = "embedding"):
        self.slot, self.vectors = [], []
        for camera in scene.cameras:
            slot = np.full(len(camera.kept), -1, np.int32)
            vectors = np.zeros((0, 1), np.float32)
            path = Path(directory) / f"{camera.camera}.npz"
            if path.is_file():
                with np.load(path) as data:
                    rows = data["rows"]
                    vectors = data[key].astype(np.float32)
                slot[rows] = np.arange(len(rows), dtype=np.int32)
                vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)
            self.slot.append(slot), self.vectors.append(vectors)

    def has(self, camera: int, rows: np.ndarray) -> np.ndarray:
        return self.slot[camera][np.asarray(rows, np.int64)] >= 0

    def get(self, camera: int, rows: np.ndarray) -> np.ndarray:
        return self.vectors[camera][self.slot[camera][np.asarray(rows, np.int64)]]

    def mean(self, camera: int, rows: np.ndarray) -> np.ndarray | None:
        rows = np.asarray(rows, np.int64)
        rows = rows[self.has(camera, rows)]
        if not len(rows):
            return None
        total = self.get(camera, rows).astype(np.float64).sum(axis=0)
        return total / max(np.linalg.norm(total), 1e-9)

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


# --------------------------------------------------------------------------- KPR (kpr_embed.py)
KPR_VARIANTS = ("posneg", "pos", "none")


class KprTable:
    """KPR's foreground + eight part embeddings (unit vectors) and part visibility per detection."""

    def __init__(self, scene, store_name: str, variant: str):
        self.variant = variant
        self.slot, self.emb, self.vis = [], [], []
        for camera in scene.cameras:
            slot = np.full(len(camera.kept), -1, np.int32)
            emb, vis = np.zeros((0, 9, 512), np.float16), np.zeros((0, 9), bool)
            path = common.SCRATCH / "kpr_emb" / store_name / variant / f"{camera.camera}.npz"
            if path.is_file():
                with np.load(path) as data:
                    rows, emb, vis = data["rows"], data["emb"], data["vis"] > 0.5
                slot[rows] = np.arange(len(rows), dtype=np.int32)
            self.slot.append(slot), self.emb.append(emb), self.vis.append(vis)

    @staticmethod
    def available(scene, store_name: str) -> list[str]:
        return [v for v in KPR_VARIANTS if all((common.SCRATCH / "kpr_emb" / store_name / v / f"{c.camera}.npz").is_file()
                                               for c in scene.cameras)]

    def has(self, camera: int, rows: np.ndarray) -> np.ndarray:
        return self.slot[camera][np.asarray(rows, np.int64)] >= 0

    def get(self, camera: int, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        slots = self.slot[camera][np.asarray(rows, np.int64)]
        if (slots < 0).any():
            raise KeyError("a detection without a KPR embedding (filter with has() first)")
        return self.emb[camera][slots].astype(np.float32), self.vis[camera][slots]


def kpr_pool(emb: np.ndarray, vis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One descriptor of several crops: per part the mean embedding over the crops in which KPR sees the part,
    renormalised. Returns ((9, 512), part known (9,))."""
    total = (emb * vis[:, :, None]).sum(axis=0)
    norm = np.linalg.norm(total, axis=1)
    return total / np.maximum(norm, 1e-9)[:, None], norm > 1e-9


def kpr_similarity(a: tuple, b: tuple) -> float | None:
    """KPR's own comparison (``compute_distance_matrix_using_bp_features`` with binary visibility): the mean
    Euclidean distance of the unit embeddings over the parts visible on both sides; returned as 1 - distance / 2."""
    both = a[1] & b[1]
    if not both.any():
        return None
    distance = np.sqrt(np.maximum(2.0 - 2.0 * (a[0][both] * b[0][both]).sum(axis=1), 0.0))
    return 1.0 - float(distance.mean()) / 2.0


class KprVectors(EmbeddingTable):
    """A plain vector per detection from a ``KprTable``, compared by cosine like any embedding: ``fg`` = the
    foreground embedding alone, ``cat`` = all nine embeddings concatenated (visibility ignored)."""

    def __init__(self, table: KprTable, kind: str):
        self.slot, self.kind = table.slot, kind
        self.vectors = [emb[:, 0] if kind == "fg" else emb.reshape(len(emb), -1) for emb in table.emb]

    def get(self, camera: int, rows: np.ndarray) -> np.ndarray:
        slots = self.slot[camera][np.asarray(rows, np.int64)]
        if (slots < 0).any():
            raise KeyError("a detection without a KPR embedding (filter with has() first)")
        vectors = self.vectors[camera][slots].astype(np.float32)
        return vectors if self.kind == "fg" else vectors / 3.0  # nine unit vectors: norm 3

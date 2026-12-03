"""The clear-view rule: is a detection a clear view of one person (enough confident joints inside the image, not cut
by the border, tall enough, not overlapped by another kept box of its frame)?

The rule and its parameters are the retired engine's (``data_engine.solve.link_ranking.clear_view`` with
``RECIPE["link_ranking"]``); ``clear_views`` computes the qualities for every row of one camera. Used by the grouping's
inputs (``det["clear"]``), the recovery and redetect.
"""
from __future__ import annotations

import numpy as np

from data_engine.solve import link_ranking


def _overlap_kept(boxes: np.ndarray, frame_of_row: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """Per row: the largest share of its box covered by another KEPT box of the same frame (the kept
    detections of one instant; one instant shows one frame of a camera)."""
    n = len(boxes)
    out = np.zeros(n)
    kept_rows = np.flatnonzero(kept)
    if not n or not len(kept_rows):
        return out
    kept_frame = frame_of_row[kept_rows]
    first = np.searchsorted(kept_frame, frame_of_row, side="left")
    last = np.searchsorted(kept_frame, frame_of_row, side="right")
    area = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1e-9)
    index = np.arange(n)
    for k in range(int((last - first).max(initial=0))):
        position = first + k
        ok = position < last
        partner = np.where(ok, kept_rows[np.minimum(position, len(kept_rows) - 1)], -1)
        ok &= partner != index
        if not ok.any():
            continue
        i, j = index[ok], partner[ok]
        w = np.minimum(boxes[i, 2], boxes[j, 2]) - np.maximum(boxes[i, 0], boxes[j, 0])
        h = np.minimum(boxes[i, 3], boxes[j, 3]) - np.maximum(boxes[i, 1], boxes[j, 1])
        np.maximum.at(out, i, np.clip(w, 0, None) * np.clip(h, 0, None) / area[i])
    return out


def clear_views(boxes: np.ndarray, keypoints: np.ndarray, frame_of_row: np.ndarray, kept: np.ndarray,
                size: tuple[int, int], joint_peak: float, recipe: dict) -> np.ndarray:
    """The old engine's clear-view rule (``solve/link_ranking.clear_view`` with ``RECIPE["link_ranking"]``, the
    qualities computed as the retired engine's head table did) for every row of one camera."""
    width, height = size
    boxes = boxes[:, :4].astype(np.float64)
    inside = (keypoints[:, :, 0] >= 0) & (keypoints[:, :, 0] < width) & (keypoints[:, :, 1] >= 0) \
        & (keypoints[:, :, 1] < height)
    border = float(recipe["border_px"])
    quality = {
        "joints": ((keypoints[:, :, 2] >= joint_peak) & inside).sum(axis=1),
        "overlap": _overlap_kept(boxes, frame_of_row, kept),
        "cut": (boxes[:, 0] <= border) | (boxes[:, 1] <= border) | (boxes[:, 2] >= width - border)
               | (boxes[:, 3] >= height - border),
        "height": boxes[:, 3] - boxes[:, 1]}
    return np.asarray(link_ranking.clear_view(quality, recipe), dtype=bool)

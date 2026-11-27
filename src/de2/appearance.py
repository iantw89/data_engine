"""Appearance vectors per detection, taken from the old workspace's embedding caches (read-only).

The old engine embedded crops on demand into ``evidence/<dir>/<camera>.npz`` (``rows``: raw store rows of the camera,
``embedding``: float16 (n, 2048)):

* generic fast-reid model: ``appearance`` (questions) and ``appearance_links`` (link ranking, data_engine/appearance.py);
* the recording's own fine-tuned model (reid_finetune): ``appearance_cluster`` (solve/cluster_index.py) and
  ``appearance_links_recording`` (stages/solve.link_appearance).

The old engine has no dense pass in any workspace; de2's is ``de2.embed`` (``python -m de2 embed``: every clear view in
a tracklet, both models), and ``load`` prefers its vectors per model. ``build`` maps
the rows to det ids (row -> (frame, idx) of the generation-0 store -> the generation-0 det there, through
``de2.detstore``), keeps one unit vector per det and model and
writes ``cache/appearance/<model>.{det,vec}.npy``; ``load`` memory-maps them (building them first when needed).
The importer can call ``build(workspace, state.cameras, det_cam)`` right after creating the State.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

MODELS = {"recording": ("appearance_links_recording", "appearance_cluster"),
          "generic": ("appearance_links", "appearance")}


def _dir(ws) -> Path:
    return Path(ws.cache) / "appearance"


def build(ws, cameras: list, det_cam: np.ndarray) -> dict:
    """Collect the old caches into ``cache/appearance``; returns {model: number of detections with a vector}."""
    from .detstore import DetStore

    old = Path(ws.source()["old_workspace"]) / "evidence"
    ds = DetStore.of(ws)
    out_dir = _dir(ws)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts, sources = {}, {}
    for model, dirs in MODELS.items():
        dets, vecs = [], []
        for name in dirs:  # first listed wins a det embedded twice
            for c, cam in enumerate(cameras):
                p = old / name / f"{cam}.npz"
                if not p.is_file():
                    continue
                with np.load(p) as z:
                    rows, emb = z["rows"].astype(np.int64), z["embedding"]
                    sources.setdefault(model, {})[f"{name}/{cam}"] = str(z["model"]) if "model" in z.files else \
                        str(z["weights_sha256"]) if "weights_sha256" in z.files else None
                # the old caches name raw rows of the generation-0 store: (frame, idx) -> the det of generation 0
                # there (a detection replaced since has another observation: its old vector does not apply)
                try:
                    frame, idx = ds.store_keys(cam, 0, rows)
                    d = ds.find(c, frame, idx, gen=0, store=0)
                except (KeyError, OSError):  # no store named: the import's layout (camera offset + row)
                    cam_col = np.asarray(det_cam)
                    lo = int(np.searchsorted(cam_col, c)) if (np.diff(cam_col) >= 0).all() else 0
                    d = np.where(rows + lo < len(cam_col), rows + lo, -1)
                dets.append(d[d >= 0])
                vecs.append(emb[d >= 0])
        if not dets:
            counts[model] = 0
            continue
        det = np.concatenate(dets)
        vec = np.concatenate(vecs).astype(np.float32)
        det, first = np.unique(det, return_index=True)
        vec = vec[first]
        vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)
        for stem, arr in (("det", det), ("vec", vec.astype(np.float16))):
            tmp = out_dir / f"{model}.{stem}.tmp.npy"
            np.save(tmp, arr)
            os.replace(tmp, out_dir / f"{model}.{stem}.npy")
        counts[model] = int(len(det))
    (out_dir / "sources.json").write_text(json.dumps({"counts": counts, "models": sources}, indent=1), encoding="utf-8")
    return counts


def load(state) -> dict:
    """{model: (det (k,) int64, vectors (k, D))} per model: the dense pass's vectors (``de2.embed``: every clear view
    in a tracklet; lazily memory-mapped, its ranking copy when there is one; det in (camera, frame) order) where they
    exist, else the sparse cache above (det sorted, float16 memory map; built on first use)."""
    from . import embed

    out = embed.load_dense(state.ws, state.det)
    if all(m in out for m in MODELS):
        return out
    d = _dir(state.ws)
    if not (d / "sources.json").is_file():
        try:
            build(state.ws, state.cameras, state.det["cam"])
        except (FileNotFoundError, KeyError):
            return out
    for model in MODELS:
        p = d / f"{model}.det.npy"
        if model not in out and p.is_file():
            out[model] = (np.load(p), np.load(d / f"{model}.vec.npy", mmap_mode="r"))
    return out

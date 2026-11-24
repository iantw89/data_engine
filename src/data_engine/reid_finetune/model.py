"""The recording's own model: training it for a workspace, and embedding with it as the engine does.

``<workspace>/reid_finetune/model.pt`` + ``model.json`` are written by ``train_workspace`` (the command
``data-engine reid-finetune``). ``embedder`` has ``appearance.embedder``'s interface; its input for a detection
is the box with the other people of the frame blanked (``regions``).

Two things are kept under ``<workspace>/evidence``: the crops with their masks (``reid_crops``: they cost a
decoding pass and do not depend on the model, so a newly trained model embeds them again in seconds) and the
embeddings of the current model (tied to its hash: another model starts them again).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import crops, sample, train
from .context import FrameContext
from .regions import INPUT_HW, model_input

DIRECTORY = "reid_finetune"
DIM = 2048
_MODELS: dict[tuple[str, str], object] = {}  # (state file hash, device) -> model


def device() -> str:
    """Where the recording's model runs: the GPU when torch sees one, else the CPU (the one place that decides)."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def manifest(workspace) -> dict | None:
    """What the workspace's model was trained on, or None when it has none."""
    path = workspace.path(DIRECTORY, "model.json")
    if not path.is_file() or not workspace.path(DIRECTORY, "model.pt").is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


class CropStore:
    """Crops and other-people masks of detections, per camera: ``<directory>/<camera>.{rows,images,others}.npy``.

    ``rows`` is sorted; a row whose box could not be cut is remembered with an all-zero crop and ``valid`` False
    so that it is not tried again."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)

    def _paths(self, camera: str) -> dict[str, Path]:
        return {name: self.directory / f"{camera}.{name}.npy" for name in ("rows", "valid", "images", "others")}

    def rows(self, camera: str) -> np.ndarray:
        path = self._paths(camera)["rows"]
        return np.load(path) if path.is_file() else np.zeros(0, np.int64)

    def missing(self, camera: str, rows: np.ndarray) -> np.ndarray:
        return np.setdiff1d(np.asarray(rows, np.int64), self.rows(camera))

    def add(self, camera: str, rows: np.ndarray, images: np.ndarray, others: np.ndarray, valid: np.ndarray) -> None:
        if not len(rows):
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        paths = self._paths(camera)
        held = self.rows(camera)
        if len(held):
            rows = np.concatenate([held, rows])
            valid = np.concatenate([np.load(paths["valid"]), valid])
            images = np.concatenate([np.load(paths["images"]), images])
            others = np.concatenate([np.load(paths["others"]), others])
        order = np.argsort(rows, kind="stable")
        for name, value in (("images", images[order]), ("others", others[order]), ("valid", valid[order]),
                            ("rows", rows[order].astype(np.int64))):  # rows last: they say what the other files hold
            temporary = paths[name].with_suffix(".tmp.npy")
            np.save(temporary, value)
            os.replace(temporary, paths[name])

    def usable(self, camera: str) -> np.ndarray:
        """Rows whose crop is held and could be cut."""
        paths = self._paths(camera)
        rows = self.rows(camera)
        return rows[np.load(paths["valid"])] if len(rows) else rows

    def get(self, camera: str, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(images, others, valid) of ``rows`` (all must be held)."""
        paths = self._paths(camera)
        index = np.searchsorted(self.rows(camera), np.asarray(rows, np.int64))
        return (np.load(paths["images"], mmap_mode="r")[index], np.load(paths["others"], mmap_mode="r")[index],
                np.load(paths["valid"])[index])

    def ensure(self, workspace, scene, context_of: Callable[[], FrameContext], rows_by_camera: dict[int, np.ndarray],
               log: Callable[[str], None] = print) -> int:
        """Cut what is not held yet (one decoding pass, cameras side by side). Returns how many were cut."""
        need = {index: self.missing(scene.cameras[index].camera, rows) for index, rows in rows_by_camera.items()}
        need = {index: rows for index, rows in need.items() if len(rows)}
        if not need:
            return 0
        picked = np.concatenate([np.stack([np.full(len(rows), index), rows], axis=1) for index, rows in need.items()]).astype(np.int64)
        images, others, valid = crops.cut(workspace, scene, context_of(), picked, log=log)
        for index in need:
            mine = picked[:, 0] == index
            self.add(scene.cameras[index].camera, picked[mine, 1], images[mine], others[mine], valid[mine])
        return int(len(picked))


def _load_model(workspace, state_file: Path, sha: str, where: str = "cuda"):
    import torch

    if (sha, where) not in _MODELS:
        model = train.base_model(workspace, where)
        model.load_state_dict(torch.load(state_file, map_location="cpu", weights_only=True), strict=False)
        _MODELS[(sha, where)] = model.to(where).eval()
    return _MODELS[(sha, where)]


def embed_crops(model, images: np.ndarray, others: np.ndarray | None, *, batch: int = 512, half: bool = True,
                where: str = "cuda") -> np.ndarray:
    """Unit vectors (n, 2048) float16 of stored crops: uint8 BGR (n, 384, 128, 3), with the other people blanked
    where ``others`` (uint8 (n, 384, 128)) is given.

    ``regions.model_input`` for a whole batch on the device (the crops go up as bytes), and half precision on a GPU:
    the vectors are kept as float16 anyway. Measured 2026-11-23 against the per-crop input built on the CPU at full
    precision: see ``experiments/reid_tracking/CHECK.md``."""
    import torch

    from .regions import MEAN_BGR

    n = len(images)
    out = np.zeros((n, DIM), np.float16)
    mean = torch.from_numpy(np.asarray(MEAN_BGR, np.float32)).to(where).view(1, 1, 1, 3)
    half = bool(half) and where == "cuda"
    with torch.inference_mode():
        for start in range(0, n, batch):
            x = torch.from_numpy(np.ascontiguousarray(images[start:start + batch])).to(where).float()
            if others is not None:
                weight = torch.from_numpy(np.ascontiguousarray(others[start:start + batch])).to(where).float().unsqueeze(-1) / 255.0
                x = x * (1.0 - weight) + mean * weight
            x = x.flip(-1).permute(0, 3, 1, 2).contiguous()  # RGB, channels first
            with torch.autocast(where, enabled=half):
                z = model(x)
            out[start:start + len(x)] = torch.nn.functional.normalize(z.float(), dim=1).cpu().numpy().astype(np.float16)
    return out


def embedder(workspace, scene, log: Callable[[str], None] = print, *, directory: str = "appearance_recording",
             state_file: Path | None = None, tracks3d: Path | dict | None = None, bad_pose=(),
             batch: int = 128, allow_cpu: bool = False) -> Callable | None:
    """``embed(rows by camera index) -> [(row -> slot or -1, unit vectors)] per camera`` with the recording's model,
    or None when the workspace has no such model, no GPU or no fast-reid (the reason is logged).

    The device is ``device()``. Without a GPU the model is not used, unless ``allow_cpu``: what embeds a few
    thousand crops once per round (the cluster index) can afford the CPU; what a solve embeds cannot.

    ``tracks3d`` says who is in front of whom when a crop is cut (default: the latest round's); the skeletons of
    ``bad_pose`` ((camera index, row), reported wrong by a reviewer) draw nothing. A crop is cut once and kept, so
    a pose reported after that does not change it."""
    state_file = Path(state_file) if state_file is not None else workspace.path(DIRECTORY, "model.pt")
    if not state_file.is_file():
        return None
    try:
        where = device()
        if where != "cuda" and not allow_cpu:
            log("recording's appearance model: no GPU; not used")
            return None
    except ImportError:
        log("recording's appearance model: torch is not installed; not used")
        return None
    site = workspace.site
    if not Path(site.repo("fast_reid")).is_dir() or not Path(site.model("reid_fastreid")).is_file():
        log("recording's appearance model: fast-reid or its weights not found; not used")
        return None
    sha = hashlib.sha256(state_file.read_bytes()).hexdigest()
    store = CropStore(workspace.path("evidence", "reid_crops"))
    out_dir = workspace.path("evidence", directory)
    state = {}

    def context() -> FrameContext:
        if "context" not in state:
            state["context"] = FrameContext(scene, tracks3d if tracks3d is not None
                                            else workspace.latest_round_file("tracks3d.npz"), bad_pose)
        return state["context"]

    def embed(rows_by_camera: dict[int, np.ndarray]):
        import torch

        wanted = {int(index): np.unique(np.asarray(rows, np.int64)) for index, rows in rows_by_camera.items() if len(rows)}
        started = time.time()
        cut = store.ensure(workspace, scene, context, wanted, log)
        embedded, result = 0, []
        for camera in scene.cameras:
            path = out_dir / f"{camera.camera}.npz"
            rows, vectors = np.zeros(0, np.int64), np.zeros((0, DIM), np.float16)
            if path.is_file():
                with np.load(path) as old:
                    if "weights_sha256" in old.files and str(old["weights_sha256"]) == sha:  # else: another model
                        rows, vectors = old["rows"].astype(np.int64), old["embedding"]
            need = np.setdiff1d(wanted.get(camera.index, np.zeros(0, np.int64)), rows)
            if len(need):
                images, others, valid = store.get(camera.camera, need)
                need, images, others = need[valid], images[valid], others[valid]
            if len(need):
                model = _load_model(workspace, state_file, sha, where)
                new = np.zeros((len(need), DIM), np.float16)
                step = batch if where == "cuda" else min(batch, 32)
                with torch.inference_mode():
                    for start in range(0, len(need), step):
                        x = np.stack([model_input(images[i], others[i]) for i in range(start, min(start + step, len(need)))])
                        z = torch.nn.functional.normalize(model(torch.from_numpy(x).to(where)).float(), dim=1)
                        new[start:start + len(x)] = z.cpu().numpy().astype(np.float16)
                rows, vectors = np.concatenate([rows, need]), np.concatenate([vectors, new])
                order = np.argsort(rows, kind="stable")
                rows, vectors = rows[order], vectors[order]
                out_dir.mkdir(parents=True, exist_ok=True)
                temporary = out_dir / f"{camera.camera}.tmp.npz"
                np.savez(temporary, rows=rows, embedding=vectors, weights_sha256=sha, input_hw=np.array(INPUT_HW))
                os.replace(temporary, path)
                embedded += len(need)
            slot = np.full(len(camera.kept), -1, np.int32)
            slot[rows] = np.arange(len(rows), dtype=np.int32)
            table = vectors.astype(np.float32)
            result.append((slot, table / np.maximum(np.linalg.norm(table, axis=1, keepdims=True), 1e-12)))
        if cut or embedded:
            log(f"recording's appearance model: {cut} crops cut, {embedded} embedded in {time.time() - started:.0f} s")
        return result

    return embed


def train_workspace(workspace, scene, recipe: dict, *, round_dir: Path, human_different=(), seed: int = 0,
                    out_dir: Path | None = None, exclude=None, t_range=None, bad_pose=(),
                    log: Callable[[str], None] = print) -> dict:
    """Fine-tune on the solution of ``round_dir`` and write the model. Returns its manifest. ``seed`` is the
    training's; which detections are trained on does not depend on it."""
    started = time.time()
    chosen = sample.from_round(scene, round_dir, recipe, exclude=exclude, human_different=human_different,
                               t_range=t_range)
    log(f"reid fine-tune: {chosen.counts()}")
    store = CropStore(workspace.path("evidence", "reid_crops"))
    by_camera = {camera.index: chosen.picked[chosen.picked[:, 0] == camera.index, 1] for camera in scene.cameras}
    by_camera = {index: rows for index, rows in by_camera.items() if len(rows)}
    store.ensure(workspace, scene, lambda: FrameContext(scene, Path(round_dir) / "tracks3d.npz", bad_pose), by_camera, log)
    images = np.zeros((len(chosen.picked), INPUT_HW[0], INPUT_HW[1], 3), np.uint8)
    others = np.zeros((len(chosen.picked), INPUT_HW[0], INPUT_HW[1]), np.uint8)
    valid = np.zeros(len(chosen.picked), bool)
    for index, rows in by_camera.items():
        mine = chosen.picked[:, 0] == index
        images[mine], others[mine], valid[mine] = store.get(scene.cameras[index].camera, rows)
    cut_seconds = time.time() - started
    model = train.base_model(workspace)
    result = train.finetune(model, images[valid], others[valid], chosen.label[valid], chosen.picked[valid, 3],
                            chosen.different, recipe, seed=seed, log=log)
    site = workspace.site
    info = {"dataset": workspace.dataset_id, "labels_from": str(Path(round_dir).name),
            "base_weights_sha256": hashlib.sha256(Path(site.model("reid_fastreid")).read_bytes()).hexdigest(),
            "recipe": recipe, **chosen.counts(), "crops_used": int(valid.sum()),
            "human_different_pairs": len(human_different),
            "rows_left_out_by_review": int(sum(len(rows) for rows in (exclude or {}).values())),
            "cut_seconds": round(cut_seconds, 1), **result,
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    train.save(out_dir or workspace.path(DIRECTORY), model, info)
    return info

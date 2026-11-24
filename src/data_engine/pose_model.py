"""Which pose refiner (ViTPose ONNX) a workspace reads with, and what that model *is*.

Two rules (owner's decision 2026-11-23: the engine moves to ViTPose-Huge; existing datasets must not be mixed):

* **A model is all of its bytes.** A large export keeps its weights outside the ``.onnx`` file (ONNX "external
  data": hundreds of files next to a graph of a megabyte). The identity recorded with a run is therefore a hash
  over the ``.onnx`` *and* every weight file it names; for a single-file model it is the file's SHA-256, as it
  always was. A released model has a directory of its own (``<release>/model.onnx`` + weights +
  ``manifest.json``): data_management's TensorRT cache is keyed by the ``.onnx`` file alone and kept in
  ``<model directory>/.cache``, so one directory per release is what keeps two releases with the same graph from
  sharing an engine.
* **A workspace keeps the model its detections were made with.** The detect stage pins it
  (``detections/pose_model.json``: path and content hash) and every stage that runs the refiner (detect when it
  resumes, recover) reads with the pinned model - or refuses, clearly, if that model is gone or has changed. The
  site's ``models.vitpose_onnx`` is only the model of datasets that have no detections yet. A workspace from
  before the pin has detections and no pin: it reads with ``models.vitpose_onnx_legacy`` (curated v6; where a
  site names none, ``models.vitpose_onnx``), and where its detect run recorded a hash the model must have it.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .workspace import file_sha256

PIN = ("detections", "pose_model.json")
# The key of an ONNX external-data entry (StringStringEntryProto: field 1 = "location", field 2 = the file name).
_LOCATION = b"\x0a\x08location\x12"


class PoseModelUnavailable(RuntimeError):
    """The model a workspace must read with cannot be used; the message says which and why."""


@dataclass(frozen=True)
class PoseModel:
    path: Path
    sha256: str
    files: int  # the .onnx and its weight files
    source: str  # "pinned" | "legacy" | "site"


def external_files(onnx: Path) -> list[str]:
    """The weight files an ``.onnx`` names (empty for a model that holds its weights itself)."""
    data = onnx.read_bytes()
    names, at = set(), data.find(_LOCATION)
    while at >= 0:
        cursor, length, shift = at + len(_LOCATION), 0, 0
        while True:  # a protobuf varint
            byte = data[cursor]
            length |= (byte & 0x7F) << shift
            cursor, shift = cursor + 1, shift + 7
            if not byte & 0x80:
                break
        names.add(data[cursor:cursor + length].decode("utf-8", "replace"))
        at = data.find(_LOCATION, cursor + length)
    return sorted(names)


@lru_cache(maxsize=8)
def _content(onnx: str, stamp: tuple) -> tuple[str, int]:
    path = Path(onnx)
    names = external_files(path)
    if not names:
        return file_sha256(path), 1
    digest = hashlib.sha256()
    digest.update(f"{path.name} {file_sha256(path)}\n".encode())
    for name in names:
        weight = path.parent / name
        if Path(name).name != name or not weight.is_file():
            raise PoseModelUnavailable(f"model file missing: {weight} (a weight file of {path})")
        digest.update(f"{name} {file_sha256(weight)}\n".encode())
    return digest.hexdigest(), 1 + len(names)


def identity(onnx: Path) -> tuple[str, int]:
    """(content hash, number of files) of a model: the ``.onnx`` and every weight file it names."""
    onnx = Path(onnx)
    if not onnx.is_file():
        raise PoseModelUnavailable(f"model file missing: {onnx}")
    stamp = tuple(sorted((entry.name, entry.stat().st_size, entry.stat().st_mtime_ns)
                         for entry in onnx.parent.iterdir() if entry.is_file())) if onnx.stat().st_size < (64 << 20) else \
        ((onnx.name, onnx.stat().st_size, onnx.stat().st_mtime_ns),)
    sha, files = _content(str(onnx), stamp)
    manifest = onnx.parent / "manifest.json"
    if manifest.is_file():
        declared = json.loads(manifest.read_text(encoding="utf-8")).get("content_sha256")
        if declared and declared != sha:
            raise PoseModelUnavailable(f"{onnx} is not the model its manifest describes (content {sha[:16]}..., "
                                       f"manifest {declared[:16]}...): files were changed after the release")
    return sha, files


def pinned(workspace) -> dict | None:
    path = workspace.path(*PIN)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def recorded_sha(workspace) -> str | None:
    """The pose model hash a detect run of this workspace recorded when it processed frames (newest such run)."""
    for run in reversed(workspace.db.stage_runs()):
        if run["stage"] != "detect" or not run.get("manifest"):
            continue
        path = workspace.path(run["manifest"])
        if path.is_file():
            sha = json.loads(path.read_text(encoding="utf-8")).get("inputs", {}).get("vitpose_onnx_sha256")
            if sha:
                return str(sha)
    return None


def has_detections(workspace) -> bool:
    root = workspace.detections_dir
    return root.is_dir() and any(root.glob("*/[0-9]*.npz"))


def choice(workspace) -> tuple[Path, str]:
    """(path, source) of the model this workspace reads with, without looking at the files."""
    pin = pinned(workspace)
    if pin is not None:
        return Path(pin["path"]), "pinned"
    models = workspace.site.values.get("models", {})
    if not has_detections(workspace):
        return Path(models["vitpose_onnx"]), "site"
    return Path(models.get("vitpose_onnx_legacy") or models["vitpose_onnx"]), "legacy"


def resolve(workspace) -> PoseModel:
    """The model this workspace reads with. Raises ``PoseModelUnavailable`` rather than fall back to another."""
    site = workspace.site
    pin = pinned(workspace)
    if pin is not None:
        path = Path(pin["path"])
        try:
            sha, files = identity(path)
        except PoseModelUnavailable as exc:
            raise PoseModelUnavailable(f"{exc}. This workspace's detections were made with that pose model "
                                       f"(content {pin['sha256'][:16]}...); it is not read with another one") from exc
        if sha != pin["sha256"]:
            raise PoseModelUnavailable(f"the pose model at {path} has changed (content {sha[:16]}...) since this workspace's "
                                       f"detections were made with it ({pin['sha256'][:16]}...); it is not read with another one")
        return PoseModel(path, sha, files, "pinned")
    models = site.values.get("models", {})
    if not has_detections(workspace):
        path = Path(models["vitpose_onnx"])
        sha, files = identity(path)
        return PoseModel(path, sha, files, "site")
    path = Path(models.get("vitpose_onnx_legacy") or models["vitpose_onnx"])
    sha, files = identity(path)
    recorded = recorded_sha(workspace)
    if recorded is not None and recorded != sha:
        raise PoseModelUnavailable(
            f"this workspace's detections were made with a pose model of content {recorded[:16]}..., and {path} "
            f"(models.vitpose_onnx_legacy) is {sha[:16]}...: name the right model there; it is not read with another one")
    return PoseModel(path, sha, files, "legacy")


def pin(workspace, model: PoseModel, by: str) -> None:
    """Record the model with the workspace's detections (once; a pin is never rewritten)."""
    path = workspace.path(*PIN)
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"path": str(model.path), "sha256": model.sha256, "files": model.files,
                                "source": model.source, "recorded_by": by,
                                "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1), encoding="utf-8")

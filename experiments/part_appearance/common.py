"""Shared helpers of the part-appearance experiments (read-only on the workspaces).

Not a script. Everything is written under ``C:\\data_engine_data\\_scratch\\part_appearance`` (``SCRATCH``).

* ``open_workspace(name)``     workspace + scene; the engine database is never opened (use ``database_copy``).
* ``CropStore``                JPEG crops of chosen detections with the geometry needed to map keypoints into them.
* ``frame_reader(ws)``         sequential, time-verified frame access that never writes a frame-index cache into
                               the workspace (the caches are copied to the scratch directory first).
* ``golden_reference(scene)``  reference person per detection row (scoring only).
"""
from __future__ import annotations

import shutil
import sqlite3
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from data_engine.config import RECIPE  # noqa: E402
from data_engine.solve.scene import Scene, load_scene  # noqa: E402
from data_engine.workspace import Workspace  # noqa: E402

SCRATCH = Path(r"C:\data_engine_data\_scratch\part_appearance")
WORKSPACES = {"golden": "golden_20250505071549_20250505080000@first600s", "felix": "felix_20251223173052_20251223183103"}
STORE = Path(r"C:\Users\iantw\git\data_management\data\labels")
GOLDEN_EMBEDDINGS = Path(r"C:\data_engine_data\_scratch\reid\golden_fastreid")  # fast-reid, every labelled frame
JOINT_PEAK = RECIPE["geometry"]["joint_peak"]


def open_workspace(name: str, *, rays: bool = False) -> tuple[Workspace, Scene]:
    ws = Workspace(WORKSPACES.get(name, name))
    scene = load_scene(ws, joint_peak=JOINT_PEAK, rays=rays)
    return ws, scene


def image_sizes(scene: Scene) -> list[tuple[int, int]]:
    cameras = scene.workspace.dataset.cameras
    return [(int(cameras[c.camera].width), int(cameras[c.camera].height)) for c in scene.cameras]


def database_copy(name: str) -> sqlite3.Connection:
    """A scratch copy of the workspace's engine database (taken through a read-only connection)."""
    ws = Workspace(WORKSPACES.get(name, name))
    target_path = SCRATCH / f"db_{name}.sqlite3"
    if not target_path.is_file():
        source = sqlite3.connect(f"file:{ws.path('engine.sqlite3')}?mode=ro", uri=True)
        target = sqlite3.connect(str(target_path))
        source.backup(target)
        target.close(), source.close()
    return sqlite3.connect(f"file:{target_path}?mode=ro", uri=True)


def golden_reference(scene: Scene):
    from data_engine.evaluation import load_reference
    return load_reference(scene, STORE, WORKSPACES["golden"].split("@")[0])


def latest_round_file(ws: Workspace, name: str) -> Path:
    rounds = sorted(ws.path("rounds").glob("r[0-9]*"), reverse=True)
    for directory in rounds:
        if (directory / name).is_file():
            return directory / name
    raise FileNotFoundError(name)


# --------------------------------------------------------------------------- frames
def index_dir(ws: Workspace) -> Path:
    """The workspace's frame-time caches, copied to scratch (a missing cache is then written there, not in
    the workspace)."""
    target = SCRATCH / "frame_index"
    target.mkdir(parents=True, exist_ok=True)
    for source in ws.path("frame_index").glob("*.npy"):
        if not (target / source.name).is_file():
            shutil.copy2(source, target / source.name)
    return target


def iterate_frames(ws: Workspace, camera: str, frames):
    """Yield (native frame, BGR image) for sorted ``frames`` of one camera."""
    from data_engine.video import ExactReader, frame_times

    directory = index_dir(ws)
    cam = ws.dataset.cameras[camera]
    reader, current = None, None
    try:
        for frame in frames:
            path, local = cam.locate(int(frame))
            if path != current:
                if reader is not None:
                    reader.close()
                reader, current = ExactReader(path, frame_times(path, directory)), path
            yield int(frame), reader.read(local)
    finally:
        if reader is not None:
            reader.close()


# --------------------------------------------------------------------------- crops
MARGIN = 0.12  # the stored crop is the box widened by this share of its width / height on every side
MAX_BOX_HEIGHT = 320  # taller boxes are stored reduced to this height (fast-reid's input is 384 px tall)


class CropStore:
    """``<dir>/<camera>.bin`` (concatenated JPEGs) + ``<camera>.npz`` (rows, offsets, geometry).

    ``geometry[i] = (x0, y0, scale)``: a native pixel (x, y) is at ((x - x0) * scale, (y - y0) * scale) in crop i.
    """

    def __init__(self, directory: Path, camera: str):
        self.directory, self.camera = Path(directory), camera
        with np.load(self.directory / f"{camera}.npz") as index:
            self.rows = index["rows"].astype(np.int64)
            self.offset = index["offset"].astype(np.int64)
            self.geometry = index["geometry"].astype(np.float64)
        self.slot = {int(row): i for i, row in enumerate(self.rows)}
        self._blob = np.memmap(self.directory / f"{camera}.bin", dtype=np.uint8, mode="r")

    def __contains__(self, row: int) -> bool:
        return int(row) in self.slot

    def image(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        """(BGR crop, (x0, y0, scale))."""
        import cv2

        i = self.slot[int(row)]
        data = np.asarray(self._blob[self.offset[i]:self.offset[i + 1]])
        return cv2.imdecode(data, cv2.IMREAD_COLOR), self.geometry[i]

    @staticmethod
    def cut(image: np.ndarray, box) -> tuple[np.ndarray, tuple[float, float, float]] | None:
        import cv2

        height, width = image.shape[:2]
        bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
        if bw < 4 or bh < 8:
            return None
        x0, y0 = max(0, int(np.floor(box[0] - MARGIN * bw))), max(0, int(np.floor(box[1] - MARGIN * bh)))
        x1, y1 = min(width, int(np.ceil(box[2] + MARGIN * bw))), min(height, int(np.ceil(box[3] + MARGIN * bh)))
        crop = image[y0:y1, x0:x1]
        scale = min(1.0, MAX_BOX_HEIGHT / bh)
        if scale < 1.0:
            crop = cv2.resize(crop, (max(2, int(round((x1 - x0) * scale))), max(2, int(round((y1 - y0) * scale)))),
                              interpolation=cv2.INTER_AREA)
            # the exact scale per axis differs by rounding; one number is kept (error under one pixel)
        return crop, (float(x0), float(y0), scale)

    @staticmethod
    def write(directory: Path, camera: str, rows, blobs, geometry) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        offset = np.concatenate(([0], np.cumsum([len(b) for b in blobs]))).astype(np.int64)
        with open(directory / f"{camera}.bin.tmp", "wb") as handle:
            for blob in blobs:
                handle.write(blob)
        np.savez(directory / f"{camera}.tmp.npz", rows=np.asarray(rows, np.int64), offset=offset,
                 geometry=np.asarray(geometry, np.float64).reshape(-1, 3))
        (directory / f"{camera}.bin.tmp").replace(directory / f"{camera}.bin")
        (directory / f"{camera}.tmp.npz").replace(directory / f"{camera}.npz")


def extract_crops(ws: Workspace, scene: Scene, camera_index: int, rows: np.ndarray, directory: Path, log=print) -> None:
    """One sequential decoding pass over a camera: the crops of ``rows``."""
    import cv2

    camera = scene.cameras[camera_index]
    detections = camera.detections
    rows = np.unique(np.asarray(rows, np.int64))
    frame_of = detections.frame_of_row[rows]
    order = np.argsort(frame_of, kind="stable")
    rows, frame_of = rows[order], frame_of[order]
    frames, starts = np.unique(frame_of, return_index=True)
    ends = np.append(starts[1:], len(rows))
    kept_rows, blobs, geometry = [], [], []
    for (frame, image), a, b in zip(iterate_frames(ws, camera.camera, frames), starts, ends):
        for row in rows[a:b]:
            found = CropStore.cut(image, detections.boxes[row, :4])
            if found is None:
                continue
            ok, data = cv2.imencode(".jpg", found[0], [cv2.IMWRITE_JPEG_QUALITY, 93])
            if ok:
                kept_rows.append(int(row)), blobs.append(data.tobytes()), geometry.append(found[1])
    CropStore.write(directory, camera.camera, kept_rows, blobs, geometry)
    log(f"{camera.camera}: {len(kept_rows)} crops of {len(frames)} frames, {sum(len(b) for b in blobs) / 1e6:.0f} MB")


def load_embedding_table(directory: Path, scene: Scene) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per camera (row -> slot or -1, unit vectors) from a directory of ``<camera>.npz`` (rows, embedding)."""
    from data_engine import reid

    result = []
    for camera in scene.cameras:
        slot = np.full(len(camera.kept), -1, np.int32)
        vectors = np.zeros((0, 1), np.float32)
        path = Path(directory) / f"{camera.camera}.npz"
        if path.is_file():
            rows, vectors = reid.load_embeddings(directory, camera.camera)
            slot[rows] = np.arange(len(rows), dtype=np.int32)
            vectors = reid.l2_normalize(vectors)
        result.append((slot, vectors))
    return result


def auc(same, different) -> float:
    from data_engine import reid

    return reid.roc_auc(np.asarray(same, float), np.asarray(different, float))


def embedding_dirs(scene: Scene, store_name: str) -> list[tuple[str, Path]]:
    """(suffix, directory) of every finished ``<scratch>/emb/<store_name>[_suffix]`` (all cameras written);
    the suffix is "" for the pretrained model and the model's name for a fine-tuned one."""
    out = []
    for directory in sorted((SCRATCH / "emb").glob(f"{store_name}*")):
        suffix = directory.name[len(store_name):]
        if suffix and not suffix.startswith("_"):
            continue
        if all((directory / f"{camera.camera}.npz").is_file() for camera in scene.cameras):
            out.append((suffix.lstrip("_"), directory))
    return out

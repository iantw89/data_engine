"""Body parts of a detection in the image, which of their pixels are the person's own, and colour descriptors.

Not a script (``describe.py`` runs it over a crop store; ``python parts.py sheet golden`` renders a check sheet).

Parts (left and right merged: clothing is symmetric and the pose model confuses sides):
    0 head, 1 torso, 2 upper arms, 3 forearms, 4 thighs, 5 shins, 6 feet
Each part is a region around its keypoints, sized by the person's torso length in the image. A pixel of a part is
dropped when another detection of the same frame covers it with its own body region and that person is in front
(or the order is unknown), depending on the occlusion mode:

    "plain"  nobody else is looked at: a part is used when its keypoints were found (peak >= 0.3, inside the image)
    "occ2d"  pixels inside ANY other skeleton's body region are dropped (no depth order)
    "occ3d"  pixels inside the body region of a person who is nearer to the camera (3D track roots; where either has
             no 3D position: the lower box bottom is taken as nearer) are dropped; a person behind does not hide us

A part is *visible* when enough of its region is left (``MIN_SHARE`` and ``MIN_PIXELS``).
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

PARTS = ["head", "torso", "upper_arms", "forearms", "thighs", "shins", "feet"]
N_PARTS = len(PARTS)
LIMBS = {2: ((5, 7), (6, 8)), 3: ((7, 9), (8, 10)), 4: ((11, 13), (12, 14)), 5: ((13, 15), (14, 16))}
WIDTH = {2: 0.24, 3: 0.20, 4: 0.30, 5: 0.22}  # limb thickness as a share of the torso length
DRAW_ORDER = (1, 4, 5, 6, 2, 3, 0)  # later parts are in front where regions overlap (arms over the torso)
PEAK = 0.3
MIN_SHARE, MIN_PIXELS = 0.4, 24
WORK_HEIGHT = 160  # crops are reduced so that the box is at most this tall before colours are read
MODES = ("plain", "occ2d", "occ3d")

# Lab histogram: 6 lightness bins x 7 x 7 colour bins (fine near neutral, where gym clothing lives).
L_EDGES = np.array([43, 85, 128, 170, 213], np.float32)
AB_EDGES = np.array([112, 120, 126, 131, 137, 145], np.float32)
HIST = 6 * 7 * 7


def body_scale(points: np.ndarray, box) -> float:
    """Torso length in pixels (shoulder middle to hip middle), bounded by the box so that a foreshortened or
    half-found torso still gives usable region sizes."""
    ok = points[:, 2] >= PEAK
    side = max(float(box[2] - box[0]), float(box[3] - box[1]))
    low, high = 0.16 * side, 0.45 * side
    length = 0.0
    if (ok[5] or ok[6]) and (ok[11] or ok[12]):
        shoulders = points[[5, 6]][ok[[5, 6]], :2].mean(axis=0)
        hips = points[[11, 12]][ok[[11, 12]], :2].mean(axis=0)
        length = float(np.linalg.norm(shoulders - hips))
    if ok[5] and ok[6]:
        length = max(length, 1.1 * float(np.linalg.norm(points[5, :2] - points[6, :2])))
    return float(np.clip(length, low, high))


def _ok(points: np.ndarray, size: tuple[int, int] | None) -> np.ndarray:
    ok = points[:, 2] >= PEAK
    if size is not None:
        ok &= (points[:, 0] >= 0) & (points[:, 0] < size[0]) & (points[:, 1] >= 0) & (points[:, 1] < size[1])
    return ok


def draw_parts(shape: tuple[int, int], points: np.ndarray, scale: float, ok: np.ndarray, *, grow: float = 1.0) -> np.ndarray:
    """Label image (0 = none, part + 1) of one skeleton. ``points`` are in the label image's coordinates."""
    label = np.zeros(shape, np.uint8)
    p = points[:, :2].astype(np.float64)

    def pt(v):
        return int(round(float(v[0]))), int(round(float(v[1])))

    for part in DRAW_ORDER:
        value = part + 1
        if part == 1:
            if (ok[5] or ok[6]) and (ok[11] or ok[12]):
                shoulders, hips = p[[5, 6]][ok[[5, 6]]].mean(axis=0), p[[11, 12]][ok[[11, 12]]].mean(axis=0)
                widths = [np.linalg.norm(p[a] - p[b]) for a, b in ((5, 6), (11, 12)) if ok[a] and ok[b]]
                width = float(np.clip(0.7 * min(widths) if widths else 0.0, 0.4 * scale, 0.8 * scale))
                a, b = shoulders + 0.12 * (hips - shoulders), hips - 0.08 * (hips - shoulders)
                cv2.line(label, pt(a), pt(b), value, max(1, int(round(width * grow))))
        elif part in LIMBS:
            thickness = max(1, int(round(WIDTH[part] * scale * grow)))
            for a, b in LIMBS[part]:
                if ok[a] and ok[b]:
                    cv2.line(label, pt(p[a]), pt(p[b]), value, thickness)
        elif part == 6:
            for ankle, knee in ((15, 13), (16, 14)):
                if ok[ankle]:
                    down = p[ankle] - p[knee] if ok[knee] else np.array([0.0, 1.0])
                    down = down / max(np.linalg.norm(down), 1e-6)
                    cv2.circle(label, pt(p[ankle] + 0.10 * scale * down), max(1, int(round(0.16 * scale * grow))), value, -1)
        elif part == 0:
            face = ok[:5]
            if ok[0] or (ok[3] and ok[4]) or face.sum() >= 2:
                centre = p[:5][face].mean(axis=0)
                cv2.circle(label, pt(centre), max(1, int(round(0.26 * scale * grow))), value, -1)
    return label


def body_mask(shape: tuple[int, int], points: np.ndarray, scale: float, ok: np.ndarray, grow: float = 1.15) -> np.ndarray:
    """Everything a skeleton covers (its parts, slightly grown, plus the neck and the hands)."""
    mask = draw_parts(shape, points, scale, ok, grow=grow) > 0
    canvas = mask.astype(np.uint8)
    p = points[:, :2]
    for wrist in (9, 10):
        if ok[wrist]:
            cv2.circle(canvas, (int(round(p[wrist, 0])), int(round(p[wrist, 1]))), max(1, int(round(0.12 * scale))), 1, -1)
    if ok[0] and (ok[5] or ok[6]):
        shoulders = p[[5, 6]][ok[[5, 6]]].mean(axis=0)
        cv2.line(canvas, (int(round(p[0, 0])), int(round(p[0, 1]))), (int(round(shoulders[0])), int(round(shoulders[1]))), 1,
                 max(1, int(round(0.2 * scale))))
    return canvas > 0


class Person:
    """A detection as the part code needs it: keypoints and box in native pixels, and where it is in depth."""

    __slots__ = ("points", "box", "depth", "bottom")

    def __init__(self, points: np.ndarray, box: np.ndarray, depth: float = float("nan")):
        self.points, self.box, self.depth = np.asarray(points, np.float64), np.asarray(box, np.float64), float(depth)
        ok = self.points[:, 2] >= PEAK
        self.bottom = float(max(self.box[3], self.points[ok, 1].max() if ok.any() else self.box[3]))


def in_front(other: Person, me: Person) -> bool | None:
    """Is ``other`` nearer to the camera than ``me``? None when it cannot be told."""
    if np.isfinite(other.depth) and np.isfinite(me.depth):
        return bool(other.depth < me.depth)
    return None


def in_front_2d(other: Person, me: Person) -> bool:
    return other.bottom > me.bottom  # the lower feet are nearer (cameras look down on one floor)


def analyse(image: np.ndarray, geometry, me: Person, others: list[Person], image_size: tuple[int, int] | None = None,
            modes=MODES, work_height: int = WORK_HEIGHT) -> dict:
    """Part regions of ``me`` in a crop and the pixels that survive under each occlusion mode.

    ``image``: BGR crop; ``geometry = (x0, y0, scale)`` maps native pixels into it. Returns
    ``{"image": reduced crop, "label": part label image, "keep": {mode: bool image}, "others": bool image,
       "transform": (x0, y0, scale) of the reduced crop, "joints": keypoints found}``.
    """
    x0, y0, s = geometry
    box_height = (me.box[3] - me.box[1]) * s
    reduce = min(1.0, work_height / max(box_height, 1.0))
    if reduce < 1.0:
        image = cv2.resize(image, (max(2, int(round(image.shape[1] * reduce))), max(2, int(round(image.shape[0] * reduce)))),
                           interpolation=cv2.INTER_AREA)
        s = s * reduce
    shape = image.shape[:2]

    def local(person: Person) -> np.ndarray:
        points = person.points.copy()
        points[:, 0], points[:, 1] = (points[:, 0] - x0) * s, (points[:, 1] - y0) * s
        return points

    mine = local(me)
    ok = _ok(me.points, image_size)
    scale = body_scale(me.points, me.box) * s
    label = draw_parts(shape, mine, scale, ok)
    keep = {"plain": np.ones(shape, bool)}
    any_other = np.zeros(shape, bool)
    front_other = np.zeros(shape, bool)
    for other in others:
        mask = body_mask(shape, local(other), body_scale(other.points, other.box) * s, _ok(other.points, image_size))
        any_other |= mask
        order = in_front(other, me)
        if order is None:
            order = in_front_2d(other, me)
        if order:
            front_other |= mask
    keep["occ2d"], keep["occ3d"] = ~any_other, ~front_other
    return {"image": image, "label": label, "keep": {mode: keep[mode] for mode in modes}, "others": any_other,
            "front": front_other, "transform": (x0, y0, s), "joints": ok, "scale": scale}


def lab_bins(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    index = (np.searchsorted(L_EDGES, lab[..., 0]) * 49 + np.searchsorted(AB_EDGES, lab[..., 1]) * 7
             + np.searchsorted(AB_EDGES, lab[..., 2])).astype(np.int32)
    return index, lab


def describe(found: dict) -> dict:
    """Per occlusion mode: ``hist`` (parts, HIST) pixel counts per colour bin, ``mean`` (parts, 3) Lab mean,
    ``pixels`` (parts,) own pixels left, ``share`` (parts,) of the part's region; plus the whole-box histograms."""
    index, lab = lab_bins(found["image"])
    label = found["label"]
    out = {}
    region = np.bincount(label.ravel(), minlength=N_PARTS + 1)[1:].astype(np.float64)
    for mode, keep in found["keep"].items():
        own = label * keep
        flat = (own.astype(np.int32) - 1) * HIST + index
        hist = np.bincount(flat[own > 0], minlength=N_PARTS * HIST).reshape(N_PARTS, HIST).astype(np.float32)
        pixels = hist.sum(axis=1)
        mean = np.zeros((N_PARTS, 3), np.float32)
        for part in range(N_PARTS):
            if pixels[part] > 0:
                mean[part] = lab[own == part + 1].mean(axis=0)
        out[mode] = {"hist": hist, "mean": mean, "pixels": pixels, "share": pixels / np.maximum(region, 1.0)}
    return out


def visible(pixels: np.ndarray, share: np.ndarray) -> np.ndarray:
    return (pixels >= MIN_PIXELS) & (share >= MIN_SHARE)


def box_histograms(image_bgr: np.ndarray, geometry, box, stripes: int = 3) -> np.ndarray:
    """(stripes, HIST) colour histograms of horizontal stripes of the plain box: the no-pose heuristic."""
    x0, y0, s = geometry
    a, b = int(round((box[0] - x0) * s)), int(round((box[1] - y0) * s))
    c, d = int(round((box[2] - x0) * s)), int(round((box[3] - y0) * s))
    crop = image_bgr[max(b, 0):d, max(a, 0):c]
    out = np.zeros((stripes, HIST), np.float32)
    if crop.shape[0] < stripes or crop.shape[1] < 2:
        return out
    index, _ = lab_bins(crop)
    edges = np.linspace(0, crop.shape[0], stripes + 1).round().astype(int)
    for i in range(stripes):
        out[i] = np.bincount(index[edges[i]:edges[i + 1]].ravel(), minlength=HIST)
    return out


# --------------------------------------------------------------------------- check sheet
COLOURS = np.array([[0, 0, 0], [255, 255, 0], [0, 200, 0], [255, 128, 0], [255, 0, 255], [0, 128, 255], [0, 255, 255],
                    [255, 255, 255]], np.uint8)


def render(found: dict, mode: str = "occ3d", height: int = 200) -> np.ndarray:
    image = found["image"]
    overlay = image.copy()
    own = found["label"] * found["keep"][mode]
    overlay[own > 0] = (0.5 * overlay[own > 0] + 0.5 * COLOURS[own[own > 0]][:, ::-1]).astype(np.uint8)
    hidden = (found["label"] > 0) & ~found["keep"][mode]
    overlay[hidden] = (0.3 * overlay[hidden] + 0.7 * np.array([0, 0, 255])).astype(np.uint8)
    pair = np.concatenate([image, overlay], axis=1)
    scale = height / pair.shape[0]
    return cv2.resize(pair, (max(2, int(round(pair.shape[1] * scale))), height))


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "sheet":
    sys.path.insert(0, str(Path(__file__).parent))
    import common
    from context import FrameContext

    name = sys.argv[2]
    ws, scene = common.open_workspace(name)
    context = FrameContext(scene, common.latest_round_file(ws, "tracks3d.npz"))
    sizes = common.image_sizes(scene)
    rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    tiles = []
    for camera in scene.cameras:
        store = common.CropStore(common.SCRATCH / "crops" / name, camera.camera)
        overlap = context.overlap(camera.index, store.rows)
        for row in rng.choice(store.rows[overlap > 0.3], 6, replace=False):
            image, geometry = store.image(row)
            me, others = context.people(camera.index, int(row))
            tiles.append(render(analyse(image, geometry, me, others, sizes[camera.index])))
    rows_ = []
    for start in range(0, len(tiles), 7):
        strip = tiles[start:start + 7]
        width = sum(t.shape[1] for t in strip)
        rows_.append((np.concatenate(strip, axis=1), width))
    width = max(w for _, w in rows_)
    sheet = np.concatenate([np.pad(r, ((0, 0), (0, width - w), (0, 0))) for r, w in rows_], axis=0)
    target = common.SCRATCH / f"sheet_parts_{name}.jpg"
    cv2.imwrite(str(target), sheet)
    print(target)

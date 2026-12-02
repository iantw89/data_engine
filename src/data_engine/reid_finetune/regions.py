"""Body regions of a skeleton in the image, and the model input of a detection with the OTHER people blanked.

A detection's box often holds parts of other people. The pose says where they are: every skeleton of the frame
is drawn as a body region (limbs as thick lines, head and feet as discs, sized by the torso length), and in the
crop of one detection the regions of the others are replaced by the mean colour - except where the person's own
region lies. The background stays. (Measured in the retired engine's experiments, git history before the prune: this, not the model, is what
keeps a comparison right when another person covers more than half of the box.)

Parts (left and right merged): 0 head, 1 torso, 2 upper arms, 3 forearms, 4 thighs, 5 shins, 6 feet.
"""
from __future__ import annotations

import cv2
import numpy as np

N_PARTS = 7
LIMBS = {2: ((5, 7), (6, 8)), 3: ((7, 9), (8, 10)), 4: ((11, 13), (12, 14)), 5: ((13, 15), (14, 16))}
WIDTH = {2: 0.24, 3: 0.20, 4: 0.30, 5: 0.22}  # limb thickness as a share of the torso length
DRAW_ORDER = (1, 4, 5, 6, 2, 3, 0)  # later parts are in front where regions overlap (arms over the torso)
PEAK = 0.3  # a keypoint is used when its peak is at least this

INPUT_HW = (384, 128)  # the model's input (fast-reid)
MEAN_BGR = np.array([103.53, 116.28, 123.675], np.float32)
MARGIN = 0.12  # the regions are drawn on the box widened by this share of its width / height on every side
MAX_BOX_HEIGHT = 320  # taller boxes are reduced to this height before the regions are drawn


class Person:
    """A detection as the region code needs it: keypoints (17, 3) and box in native pixels, depth in the camera
    (NaN when the engine has no 3D position for it)."""

    __slots__ = ("points", "box", "depth", "bottom")

    def __init__(self, points: np.ndarray, box: np.ndarray, depth: float = float("nan")):
        self.points, self.box, self.depth = np.asarray(points, np.float64), np.asarray(box, np.float64), float(depth)
        ok = self.points[:, 2] >= PEAK
        self.bottom = float(max(self.box[3], self.points[ok, 1].max() if ok.any() else self.box[3]))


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


def found_joints(points: np.ndarray, size: tuple[int, int] | None) -> np.ndarray:
    """Keypoints that were found: peak high enough and inside the image (``size`` = width, height)."""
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


def in_front(other: Person, me: Person) -> bool:
    """Is ``other`` nearer to the camera than ``me``? By the engine's 3D positions where both have one, else the
    lower feet are nearer (the cameras look down on one floor)."""
    if np.isfinite(other.depth) and np.isfinite(me.depth):
        return bool(other.depth < me.depth)
    return other.bottom > me.bottom


def crop_and_mask(frame_bgr: np.ndarray, me: Person, others: list[Person]) -> tuple[np.ndarray, np.ndarray] | None:
    """The detection's box as the model sees it and where other people are in it.

    Returns (crop uint8 (384, 128, 3) BGR, others uint8 (384, 128): 255 where another person's body region lies
    outside the person's own region), or None for a box too small to use. ``frame_bgr`` is the native frame."""
    height, width = frame_bgr.shape[:2]
    size = (width, height)
    bw, bh = float(me.box[2] - me.box[0]), float(me.box[3] - me.box[1])
    if bw < 4 or bh < 8:
        return None
    x0, y0 = max(0, int(np.floor(me.box[0] - MARGIN * bw))), max(0, int(np.floor(me.box[1] - MARGIN * bh)))
    x1, y1 = min(width, int(np.ceil(me.box[2] + MARGIN * bw))), min(height, int(np.ceil(me.box[3] + MARGIN * bh)))
    image = frame_bgr[y0:y1, x0:x1]
    s = min(1.0, MAX_BOX_HEIGHT / bh)
    if s < 1.0:
        image = cv2.resize(image, (max(2, int(round((x1 - x0) * s))), max(2, int(round((y1 - y0) * s)))),
                           interpolation=cv2.INTER_AREA)
    shape = image.shape[:2]

    def local(person: Person) -> np.ndarray:
        points = person.points.copy()
        points[:, 0], points[:, 1] = (points[:, 0] - x0) * s, (points[:, 1] - y0) * s
        return points

    a, b = max(0, int(np.floor((me.box[0] - x0) * s))), max(0, int(np.floor((me.box[1] - y0) * s)))
    c, d = min(shape[1], int(np.ceil((me.box[2] - x0) * s))), min(shape[0], int(np.ceil((me.box[3] - y0) * s)))
    if c - a < 3 or d - b < 6:
        return None
    crop = cv2.resize(image[b:d, a:c], (INPUT_HW[1], INPUT_HW[0]), interpolation=cv2.INTER_LINEAR)
    if not others:
        return crop, np.zeros(INPUT_HW, np.uint8)
    scale = body_scale(me.points, me.box) * s
    own_parts = draw_parts(shape, local(me), scale, found_joints(me.points, size)) > 0
    any_other, front_other = np.zeros(shape, bool), np.zeros(shape, bool)
    for other in others:
        mask = body_mask(shape, local(other), body_scale(other.points, other.box) * s, found_joints(other.points, size))
        any_other |= mask
        if in_front(other, me):
            front_other |= mask
    own_parts &= ~front_other  # a person in front hides what they cover
    grow = max(1, int(round(0.12 * scale)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    own = cv2.dilate(own_parts.astype(np.uint8), kernel) > 0
    own &= ~(front_other & ~own_parts)
    others_mask = (any_other & ~own)[b:d, a:c].astype(np.float32)
    soft = cv2.resize(others_mask, (INPUT_HW[1], INPUT_HW[0]), interpolation=cv2.INTER_LINEAR)
    return crop, np.clip(soft * 255.0 + 0.5, 0, 255).astype(np.uint8)


def model_input(crop_bgr: np.ndarray, others: np.ndarray | None) -> np.ndarray:
    """(3, 384, 128) RGB float32 0..255: the crop, with the other people blanked when ``others`` is given."""
    x = crop_bgr.astype(np.float32)
    if others is not None:
        weight = others.astype(np.float32)[..., None] / 255.0
        x = x * (1.0 - weight) + MEAN_BGR * weight
    return np.ascontiguousarray(x[..., ::-1].transpose(2, 0, 1))

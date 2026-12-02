"""Crop window and drawing constants that de2's image server (``de2.web.images``) uses.

A crop is a window around a person's box with a margin, its aspect kept sane, inside the frame; skeleton joints are
drawn only where the raw peak is >= ``JOINT_PEAK``.
"""

from __future__ import annotations

JOINT_PEAK = 0.3
COLORS_BGR = {  # bright, readable on gym footage
    "green": (90, 230, 90), "magenta": (230, 60, 230), "cyan": (240, 230, 40),
    "yellow": (40, 225, 250), "orange": (30, 150, 255),
}
GREY = (150, 150, 150)
PADDING = 0.25
MAX_UPSCALE = 4.0


def crop_window(box, width: int, height: int, *, pad: float = PADDING, min_side: float = 96.0,
                aspect: tuple[float, float] = (0.6, 1.7)) -> tuple[int, int, int, int]:
    """Window (x0, y0, x1, y1) around ``box`` with ``pad`` margin, aspect kept sane, inside the frame."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = bw * (1 + 2 * pad), bh * (1 + 2 * pad)
    w, h = max(w, min_side), max(h, min_side)
    if w / h < aspect[0]:
        w = h * aspect[0]
    elif w / h > aspect[1]:
        h = w / aspect[1]
    w, h = min(w, float(width)), min(h, float(height))
    left = min(max(cx - w / 2, 0.0), width - w)
    top = min(max(cy - h / 2, 0.0), height - h)
    return int(round(left)), int(round(top)), int(round(left + w)), int(round(top + h))

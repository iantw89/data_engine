"""Contact sheet of the two looks of chosen people (the recording model's 2-way split of their tracklet means): one row
per look, up to 8 crops of different tracklets spread over the look's time, captioned with camera and minute.

    .venv/Scripts/python.exe experiments/reid_outfit_change/sheet.py <dataset> <identity> [...] --out sheet.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).parent))
import measure  # noqa: E402
from de2.web.images import Images  # noqa: E402

H = 200
PER_ROW = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("people", nargs="+", type=int)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = measure.load(a.dataset, "recording")
    ws = measure.ROOT / a.dataset
    det = np.load(ws / "arrays" / "det.npz")
    tracklet_of = np.load(ws / "arrays" / "tracklet_of.npy")
    clear, t_all = det["clear"], det["t"]
    images = Images(measure.ROOT)
    rows = []
    for p in a.people:
        sel = np.flatnonzero(D["ident"] == p)
        x, w = measure.unit(D["sum"][sel]), D["n"][sel].astype(float)
        g = measure.two_groups(x, w)
        if g is None:
            continue
        lab, c, sep, share = g
        for side in (0, 1):
            s = sel[lab == side]
            s = s[np.argsort(D["t"][s])]
            pick = s[np.linspace(0, len(s) - 1, min(PER_ROW, len(s))).astype(int)] if len(s) else s
            pick = list(dict.fromkeys(pick.tolist()))
            tiles = []
            for i in pick:
                tl = int(D["tracklet"][i])
                ds = np.flatnonzero(tracklet_of == tl)
                cd = ds[clear[ds]] if clear[ds].any() else ds
                d = int(cd[len(cd) // 2])
                img = cv2.imdecode(np.frombuffer(images.crop(a.dataset, d, H, 0.15), np.uint8), cv2.IMREAD_COLOR)
                img = cv2.resize(img, (int(img.shape[1] * H / img.shape[0]), H))
                cv2.putText(img, f"{D['cam'][i][-4:]} {t_all[d] / 600:.1f}m", (3, H - 6), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (0, 255, 255), 1, cv2.LINE_AA)
                tiles.append(img)
            label = np.full((H, 190, 3), 30, np.uint8)
            for k, txt in enumerate([f"person {p}", f"look {'AB'[side]} ({(1 - share) if side == 0 else share:.0%})",
                                     f"{D['t'][s].min() / 60:.1f}-{D['t'][s].max() / 60:.1f} min",
                                     f"sep {sep:.2f}"]):
                cv2.putText(label, txt, (6, 30 + 34 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                            cv2.LINE_AA)
            rows.append(np.hstack([label] + tiles))
        rows.append(np.full((8, 10, 3), 255, np.uint8))
    width = max(r.shape[1] for r in rows)
    sheet = np.vstack([np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows])
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(a.out, sheet.shape)


if __name__ == "__main__":
    main()

"""Camera golden-6 around the hand-over: the scene itself at a few instants, every kept detection drawn with its
reference person (ref) and its engine identity (id), so that who stands where can be seen."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"C:\Users\iantw\git\data_engine\experiments\reid_tracking")
import common  # noqa: E402

from data_engine.reid import _frame_iterator  # noqa: E402

OUT = Path(r"C:\data_engine_data\_scratch\reid_check")
SHOW = Path(sys.argv[1])
CAMERA = int(sys.argv[2])
TIMES = [int(x) for x in sys.argv[3].split(",")]
X0, Y0, X1, Y1 = [int(x) for x in sys.argv[4].split(",")]
ws, scene = common.open_golden()
picked, slot_of = common.slots(scene)
person = np.load(OUT / "person.npy")
camera = scene.cameras[CAMERA]
with np.load(ws.path("rounds", "r008", "solution.npz")) as solution:
    identity = solution[f"identity_{camera.camera}"]
frame_of_row = camera.detections.frame_of_row
boxes = camera.detections.boxes
wanted = {}
for t in TIMES:
    rows = np.flatnonzero((camera.t == t) & camera.kept)
    if len(rows):
        wanted[int(frame_of_row[rows[0]])] = (t, rows)
tiles = []
for frame, image in _frame_iterator(ws, camera.camera, sorted(wanted)):
    t, rows = wanted[frame]
    view = image[Y0:Y1, X0:X1].copy()
    view = cv2.resize(view, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    for r in rows:
        x1, y1, x2, y2 = boxes[r, :4]
        if x2 < X0 or x1 > X1 or y2 < Y0 or y1 > Y1:
            continue
        slot = slot_of[CAMERA][r]
        ref = int(person[slot]) if slot >= 0 else -1
        colour = (0, 255, 0) if ref == 14 else (0, 128, 255) if ref == 16 else (200, 200, 200)
        a, b = (int((x1 - X0) * 2), int((y1 - Y0) * 2)), (int((x2 - X0) * 2), int((y2 - Y0) * 2))
        cv2.rectangle(view, a, b, colour, 2)
        cv2.putText(view, f"ref {ref} id {int(identity[r])}", (a[0], max(12, a[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
    cv2.putText(view, f"t {t}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    tiles.append(view)
per_row = 4
rows_of = [np.concatenate(tiles[i:i + per_row] + [np.zeros_like(tiles[0])] * (per_row - len(tiles[i:i + per_row])), axis=1)
           for i in range(0, len(tiles), per_row)]
cv2.imwrite(str(SHOW), np.concatenate(rows_of, axis=0))
print("montage", SHOW, len(tiles))

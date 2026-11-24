"""Contact sheets of the suspicions of a workspace, to look at a sample (2026-11-23).

    set DATA_ENGINE_CONFIG=<site file of a scratch data root>
    python experiments/inconsistencies/sheets.py DATASET OUT_DIR [kind ...]

One row per item: for an answer, the crops of its two sides (A | B); for a track, earlier | later; for a crop, the
crop | others of its track. Reads the scratch copy only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

SIDE, PER = 150, 5


def main() -> None:
    from data_engine import render
    from data_engine.tasks import cluster, inconsistency
    from data_engine.workspace import Workspace

    ws = Workspace(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    kinds = set(sys.argv[3:])
    index = cluster.load_index(ws)
    items, by_id = inconsistency.found(ws, index)

    def tile(panel: dict) -> np.ndarray:
        try:
            data, _ = render._render(ws, {**panel, "others": False, "context": False}, SIDE, False, False)
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            image = None
        canvas = np.full((SIDE, SIDE, 3), 40, np.uint8)
        if image is not None:
            scale = min(SIDE / image.shape[0], SIDE / image.shape[1])
            small = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))))
            canvas[:small.shape[0], :small.shape[1]] = small
        return canvas

    def strip(panels: list[dict]) -> np.ndarray:
        tiles = [tile(panel) for panel in panels[:PER]]
        tiles += [np.full((SIDE, SIDE, 3), 20, np.uint8)] * (PER - len(tiles))
        return np.concatenate(tiles, axis=1)

    rows, names = [], []
    for n, item in enumerate(items):
        if kinds and item["kind"] not in kinds:
            continue
        seen = inconsistency.view(ws, item["id"], admin=True)
        if item["kind"] in ("clash", "appearance", "same_time"):
            answer = seen["answers"][0]
            left, right = answer["a"]["panels"], answer["b"]["panels"]
            text = (f"{n} {item['kind']} {answer['kind']}{'(flag)' if answer['flag'] else ''} by {answer['task_type']} tracks {answer['tracks']} "
                    f"own {answer['own']} gen {answer['generic']} clashes {item['clashes']} looks {item['looks']}")
        elif item["kind"] == "two_people":
            left, right = seen["track_view"]["before"]["panels"], seen["track_view"]["after"]["panels"]
            text = f"{n} two_people track {item['track']} score {item['score']} cut {item['cut']}"
        else:
            left, right = seen["crop_view"]["crop"]["panels"], seen["crop_view"]["others"]["panels"]
            text = f"{n} odd_crop track {item['track']} {item['crop']} score {item['score']}"
        row = np.concatenate([strip(left), np.full((SIDE, 12, 3), 255, np.uint8), strip(right)], axis=1)
        bar = np.full((22, row.shape[1], 3), 0, np.uint8)
        cv2.putText(bar, text[:150], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.concatenate([bar, row], axis=0))
        names.append(item["id"])
        print(text, flush=True)
    for page in range(0, len(rows), 6):
        cv2.imwrite(str(out / f"sheet_{'_'.join(sorted(kinds)) or 'all'}_{page // 6:02d}.jpg"), np.concatenate(rows[page:page + 6], axis=0),
                    [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(len(rows), "rows")


if __name__ == "__main__":
    main()

"""The comparison's images at the recordings' native resolution (2048x1536), for a detector fine-tuned at full size.

    <engine venv, PYTHONPATH=src> make_native.py

curated v8 stores every image scaled by 0.625 (1280x960). Here each one is decoded again from its video:
  active-learning images (491): ``source_video`` at ``native_frame``;
  gym images (180, recording 20250505071549, cameras 0-6, session frames 0..300): no frame number of the video is
    stored, so the frame is FOUND - the first 420 frames of the camera's video (golden workspace) are compared with
    the stored image and the best match is taken.
The training images are the frames' centred crop 2040x1520 (``CROP``, 4 px off the left and right, 8 px off the top
and bottom: multiples of 40, so that nothing is resized or padded); the full frames stay in ``native/``.
Every decoded frame is checked: scaled to 1280x960 (INTER_AREA) its mean absolute grey difference to the stored image
must be small (``LIMIT``); any image failing that stops the script. Boxes and ignore regions are scaled by 1 / 0.625 and shifted by the crop (make_data.coco clips them to it).
Output: ``<scratch>/native/<stem>.png``, ``<scratch>/native/match.json`` (frame used, difference, runner-up),
``<scratch>/data_coco_native`` (same layout and parts as ``data_coco``, ``make_data.py``).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from data_engine.video import ExactReader, frame_times

import common
import make_data

SCALE = 1 / 0.625
LIMIT = 6.0  # grey levels
GYM_VIDEOS = Path(r"G:\My Drive\FitnessData\videos\20250505071549")
GYM_SEARCH = 420


def grey_small(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(image, (1280, 960), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)


def difference(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


CROP = (4, 8, 2044, 1528)  # predict.crop_box(2048, 1536): the training images are cut as inference cuts the frames


def native_record(record: dict, path: Path) -> dict:
    left, top = CROP[0], CROP[1]

    def scale(box):
        x1, y1, x2, y2 = (v * SCALE for v in box)
        return [x1 - left, y1 - top, x2 - left, y2 - top]
    return {**record, "image": str(path), "width": CROP[2] - CROP[0], "height": CROP[3] - CROP[1],
            "targets": [{**t, "box": scale(t["box"])} for t in record["targets"]],
            "ignore_regions": [{**g, "box": scale(g["box"])} for g in record.get("ignore_regions", [])]}


def main() -> None:
    out = common.SCRATCH / "native"
    out.mkdir(parents=True, exist_ok=True)
    index_dir = out / "frame_index"
    match_file = out / "match.json"
    matches = json.loads(match_file.read_text()) if match_file.is_file() else {}
    parts = common.parts()
    records = [r for part in parts.values() for r in part]
    started = time.time()

    # active-learning images: decode at the stored frame, check against the stored image (and its neighbours)
    by_video: dict[str, list[dict]] = {}
    for r in records:
        if "source_video" in r and Path(r["image"]).stem not in matches:
            by_video.setdefault(r["source_video"], []).append(r)
    for video, group in by_video.items():
        reader = ExactReader(video, frame_times(video, index_dir))
        for r in sorted(group, key=lambda r: r["native_frame"]):
            stored = grey_small(cv2.imread(r["image"]))
            f = int(r["native_frame"])
            scores = {}
            for g in range(max(0, f - 2), f + 3):
                image = reader.read(g)
                scores[g] = difference(grey_small(image), stored)
                if g == f:
                    native = image
            ranked = sorted(scores, key=scores.get)
            best = ranked[0]
            if best != f:
                native = reader.read(best)
            cv2.imwrite(str(out / f"{Path(r['image']).stem}.png"), native, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            matches[Path(r["image"]).stem] = {"video": video, "stored_frame": f, "frame": best, "difference": scores[best],
                                              "runner_up": scores[ranked[1]]}
        reader.close()
        match_file.write_text(json.dumps(matches, indent=0), encoding="utf-8")
        print(Path(video).name, len(group), "images", f"{time.time() - started:.0f} s", flush=True)

    # gym images: search the first frames of the camera's video
    gym: dict[int, list[dict]] = {}
    for r in records:
        if "source_video" not in r and Path(r["image"]).stem not in matches:
            gym.setdefault(int(r["camera"]), []).append(r)
    for camera, group in gym.items():
        video = str(GYM_VIDEOS / f"{camera}.mp4")
        capture = cv2.VideoCapture(video)
        frames = []
        for _ in range(GYM_SEARCH):
            ok, image = capture.read()
            if not ok:
                break
            frames.append(grey_small(image)[::4, ::4])
        capture.release()
        frames = np.stack(frames)
        reader = ExactReader(video, frame_times(video, index_dir))
        for r in group:
            stored = grey_small(cv2.imread(r["image"]))
            coarse = np.abs(frames - stored[::4, ::4][None]).mean(axis=(1, 2))
            ranked = np.argsort(coarse)
            best = int(ranked[0])
            native = reader.read(best)
            fine = difference(grey_small(native), stored)
            cv2.imwrite(str(out / f"{Path(r['image']).stem}.png"), native, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            matches[Path(r["image"]).stem] = {"video": video, "stored_frame": int(r["session_frame"]), "frame": best,
                                              "difference": fine, "runner_up": float(coarse[ranked[1]]),
                                              "coarse": float(coarse[best])}
        reader.close()
        match_file.write_text(json.dumps(matches, indent=0), encoding="utf-8")
        print(f"gym camera {camera}", len(group), "images", f"{time.time() - started:.0f} s", flush=True)

    # adjacent frames of a still scene are nearly equal, so the runner-up is reported, not tested
    bad = {k: v for k, v in matches.items() if v["difference"] > LIMIT}
    d = np.array([v["difference"] for v in matches.values()])
    shift = sum(v["frame"] != v["stored_frame"] for v in matches.values())
    print(f"{len(matches)} images; difference median {np.median(d):.2f}, max {d.max():.2f}; frame differs from the stored number: {shift}")
    if bad:
        print("UNCERTAIN MATCHES:", json.dumps(bad, indent=0))
        raise SystemExit(1)

    cropped = common.SCRATCH / "native_crop"
    cropped.mkdir(exist_ok=True)
    for r in records:
        target = cropped / f"{Path(r['image']).stem}.png"
        if not target.is_file():
            image = cv2.imread(str(out / target.name))
            cv2.imwrite(str(target), image[CROP[1]:CROP[3], CROP[0]:CROP[2]], [cv2.IMWRITE_PNG_COMPRESSION, 1])
    native = {name: [native_record(r, cropped / f"{Path(r['image']).stem}.png") for r in part] for name, part in parts.items()}
    valid = native["val_gym"] + native["val_felix"]
    root = common.SCRATCH / "data_coco_native"
    summary = {"train": make_data.coco(native["train"], root / "train", True), "valid": make_data.coco(valid, root / "valid", False),
               "test": make_data.coco(valid, root / "test", False)}
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

"""The two training sets of the comparison, both from curated v8 with the recording-disjoint parts of ``common.py``.

    python experiments/rfdetr/make_data.py

``<scratch>/data_coco``  for RF-DETR (the Roboflow COCO layout): ``train`` = the 440 training images, ``valid`` =
    val_gym + val_felix (129 images, what both detectors are selected on), ``test`` = the SAME 129 images again (the
    package evaluates a ``test`` folder at the end of training; the real test images are never given to it).
    One class, person. An ignore region of the pose data set (a person whose joints were too few for a pose label)
    is a person with a box, so here it is a training box - otherwise a set-prediction loss would teach it as
    background, where YOLO's regional loss simply looks away. Scoring ignores those regions for every detector.
``<scratch>/data_yolo``  for cvat_labeling's own YOLOv8x-pose-p6 recipe: the same 440 / 129 images with the label
    files of curated v8 and a ``records.json`` whose paths point at the copies (the recipe's regional loss finds its
    ignore regions by image path).
Images are hard links (or copies) of curated v8's; nothing is written into cvat_labeling.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import yaml

import common


def link(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def coco(records: list[dict], folder: Path, with_ignored: bool) -> dict:
    images, annotations = [], []
    for image_id, record in enumerate(records):
        source = Path(record["image"])
        link(source, folder / source.name)
        images.append({"id": image_id, "file_name": source.name, "width": record["width"], "height": record["height"]})
        boxes = [t["box"] for t in record["targets"]]
        if with_ignored:
            boxes += [g["box"] for g in record.get("ignore_regions", [])]
        for x1, y1, x2, y2 in boxes:
            x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, record["width"]), min(y2, record["height"])
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            annotations.append({"id": len(annotations), "image_id": image_id, "category_id": 1, "iscrowd": 0,
                                "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1)})
    # RF-DETR's loader reads Roboflow exports: a supercategory entry 0 and the classes after it
    data = {"info": {}, "licenses": [], "images": images, "annotations": annotations,
            "categories": [{"id": 0, "name": "people", "supercategory": "none"},
                           {"id": 1, "name": "person", "supercategory": "people"}]}
    (folder / "_annotations.coco.json").write_text(json.dumps(data), encoding="utf-8")
    return {"images": len(images), "boxes": len(annotations)}


def main() -> None:
    parts = common.parts()
    summary = {name: {"images": len(part), "people": sum(len(r["targets"]) for r in part),
                      "ignore_regions": sum(len(r.get("ignore_regions", [])) for r in part)} for name, part in parts.items()}
    valid = parts["val_gym"] + parts["val_felix"]
    root = common.SCRATCH / "data_coco"
    summary["coco"] = {"train": coco(parts["train"], root / "train", True), "valid": coco(valid, root / "valid", False),
                       "test": coco(valid, root / "test", False)}

    yolo = common.SCRATCH / "data_yolo"
    records = []
    for split, group in (("train", parts["train"]), ("val", valid)):
        for record in group:
            source = Path(record["image"])
            target = yolo / "images" / split / source.name
            link(source, target)
            label = common.DATA / "labels" / record["split"] / (source.stem + ".txt")
            link(label, yolo / "labels" / split / label.name)
            records.append({**record, "image": str(target), "split": split, "v8_split": record["split"]})
    (yolo / "records.json").write_text(json.dumps(records), encoding="utf-8")
    config = yaml.safe_load((common.DATA / "dataset.yaml").read_text())
    config.update({"path": str(yolo), "train": "images/train", "val": "images/val", "ignore_records": str(yolo / "records.json"),
                   "evaluation_policy": "experiments/rfdetr: 440 training images; val_gym + val_felix (129) select; test never seen"})
    (yolo / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    summary["yolo"] = {"train": len(parts["train"]), "val": len(valid)}
    (common.SCRATCH / "data_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

"""Person recall of the detector variants on the reviewed images that no detector here trained or selected on.

    python experiments/rfdetr/evaluate.py NAME [NAME ...] [--baseline NAME] [--montage]

Predictions: ``<scratch>/predictions/NAME.json`` (``predict.py``). Reviewed people: curated v8, parts test_old +
test_new (102 images, 818 people); validation (val_gym + val_felix) is used only to set thresholds.

Operating point. The engine keeps a YOLO box with score >= 0.2 (``RECIPE["postfilter"]``, equal to
``cvat_labeling/prelabel_policy.json``: YOLO at 0.1 / NMS 0.7, then score floor 0.2). Scores of two architectures
are not on one scale, so every other variant is read at the score where it makes as many false positives per image
ON THE VALIDATION IMAGES as the baseline does at 0.2 there ("matched"). Also reported: recall at fixed numbers of
false positives per test image, the largest recall at any score, and AP50.

A prediction is right when it is the best-scoring one that overlaps a not yet matched reviewed box with IoU >= 0.5 (``--iou``; 0.3 is also reported);
an unmatched prediction centred in an ignore region counts as nothing; any other unmatched one is a false positive
(the images are fully reviewed). Intervals: bootstrap over IMAGES, 2000 draws, paired where two variants are compared.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import common

FLOOR = 0.2
LEVELS = (0.1, 0.25, 0.5, 1.0, 2.0)


IOU = 0.5


def table(name: str, records: list[dict]) -> dict:
    """Per image: scores, whether right, ignored, the reviewed person each prediction took, its IoU."""
    predictions = common.load_predictions(name)
    out = []
    for record in records:
        found = predictions[Path(record["image"]).name]
        target_of, ignored, iou_of = common.match(record, found["boxes"], found["scores"], IOU)
        out.append({"scores": found["scores"], "target": target_of, "ignored": ignored, "iou": iou_of, "boxes": found["boxes"],
                    "people": len(record["targets"])})
    return out


def counts_at(rows: list[dict], threshold: float):
    """Per image (found people, false positives) at a score threshold."""
    found = np.array([int(((r["scores"] >= threshold) & (r["target"] >= 0)).sum()) for r in rows])
    false = np.array([int(((r["scores"] >= threshold) & (r["target"] < 0) & ~r["ignored"]).sum()) for r in rows])
    return found, false


def threshold_for_false_positives(rows: list[dict], per_image: float) -> float:
    """The lowest score threshold with at most ``per_image`` false positives per image."""
    scores = np.concatenate([r["scores"][(r["target"] < 0) & ~r["ignored"]] for r in rows])
    allowed = int(np.floor(per_image * len(rows)))
    if len(scores) <= allowed:
        return 0.0
    ordered = np.sort(scores)[::-1]
    return float(np.nextafter(ordered[allowed], 1.0)) if allowed < len(ordered) else 0.0


def average_precision(rows: list[dict]) -> float:
    scores = np.concatenate([r["scores"][~r["ignored"] | (r["target"] >= 0)] for r in rows])
    right = np.concatenate([(r["target"] >= 0)[~r["ignored"] | (r["target"] >= 0)] for r in rows])
    people = sum(r["people"] for r in rows)
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(right[order])
    fp = np.cumsum(~right[order])
    recall, precision = tp / max(people, 1), tp / np.maximum(tp + fp, 1)
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    grid = np.linspace(0, 1, 101)
    return float(np.mean([precision[np.searchsorted(recall, g, side="left")] if g <= (recall[-1] if len(recall) else 0) else 0.0 for g in grid]))


def found_mask(rows: list[dict], records: list[dict], threshold: float) -> list[np.ndarray]:
    """Per image, per reviewed person: found at this threshold; and the IoU of the box that found them."""
    masks, ious = [], []
    for row, record in zip(rows, records):
        mask, iou = np.zeros(len(record["targets"]), bool), np.zeros(len(record["targets"]))
        take = (row["scores"] >= threshold) & (row["target"] >= 0)
        mask[row["target"][take]] = True
        iou[row["target"][take]] = row["iou"][take]
        masks.append(mask)
        ious.append(iou)
    return masks, ious


def interval(values_per_image, weights_per_image, rng, draws=2000):
    values, weights = np.asarray(values_per_image, float), np.asarray(weights_per_image, float)
    pick = rng.integers(0, len(values), (draws, len(values)))
    stat = values[pick].sum(axis=1) / np.maximum(weights[pick].sum(axis=1), 1e-9)
    return float(np.percentile(stat, 2.5)), float(np.percentile(stat, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--baseline", default="yolo_v6_1280")
    parser.add_argument("--montage", action="store_true")
    parser.add_argument("--out", default="evaluation.json")
    parser.add_argument("--floor", type=float, default=0.2, help="the baseline's score threshold (0.2: the engine's)")
    parser.add_argument("--iou", type=float, default=0.5, help="overlap with the reviewed box that counts as found")
    args = parser.parse_args()
    global IOU
    IOU = args.iou
    globals()["FLOOR"] = args.floor
    parts = common.parts()
    valid = parts["val_gym"] + parts["val_felix"]
    test = parts["test_old"] + parts["test_new"]
    people = np.array([len(r["targets"]) for r in test])
    attrs = [common.attributes(r) for r in test]
    groups = {"all": [np.ones(len(a["height"]), bool) for a in attrs],
              "height < 100 px": [a["height"] < 100 for a in attrs],
              "height 100-200 px": [(a["height"] >= 100) & (a["height"] < 200) for a in attrs],
              "height >= 200 px": [a["height"] >= 200 for a in attrs],
              "half or more of the labelled body joints occluded": [np.nan_to_num(a["occluded"]) >= 0.5 for a in attrs],
              "cut by the image border": [a["cut"] for a in attrs],
              "crowded (another reviewed box at IoU >= 0.2)": [a["crowded"] for a in attrs],
              "test_old": [np.full(len(a["height"]), i < len(parts["test_old"])) for i, a in enumerate(attrs)],
              "test_new": [np.full(len(a["height"]), i >= len(parts["test_old"])) for i, a in enumerate(attrs)]}
    rng = np.random.default_rng(0)
    names = list(dict.fromkeys([args.baseline] + args.names))
    base_valid = table(args.baseline, valid)
    _, base_false_valid = counts_at(base_valid, FLOOR)
    matched_rate = float(base_false_valid.mean())
    report = {"test": {"images": len(test), "people": int(people.sum())}, "baseline": args.baseline, "iou": IOU,
              "baseline_false_positives_per_validation_image_at_0.2": matched_rate, "variants": {},
              "groups": {g: int(sum(m.sum() for m in masks)) for g, masks in groups.items()}}
    keep = {}
    for name in names:
        rows_valid, rows = table(name, valid), table(name, test)
        threshold = FLOOR if name == args.baseline else threshold_for_false_positives(rows_valid, matched_rate)
        found, false = counts_at(rows, threshold)
        masks, ious = found_mask(rows, test, threshold)
        entry = {"threshold": threshold, "recall": float(found.sum() / people.sum()), "recall_interval": interval(found, people, rng),
                 "false_positives_per_image": float(false.mean()),
                 "false_positives_interval": interval(false, np.ones(len(false)), rng),
                 "validation_false_positives_per_image": float(counts_at(rows_valid, threshold)[1].mean()),
                 "validation_recall": float(counts_at(rows_valid, threshold)[0].sum() / sum(r["people"] for r in rows_valid)),
                 "ap50": average_precision(rows), "validation_ap50": average_precision(rows_valid),
                 "recall_any_score": float(counts_at(rows, 0.0)[0].sum() / people.sum()),
                 "recall_at_false_positives_per_image": {}, "groups": {}}
        for level in LEVELS:
            at = threshold_for_false_positives(rows, level)
            entry["recall_at_false_positives_per_image"][str(level)] = float(counts_at(rows, at)[0].sum() / people.sum())
        for group, selection in groups.items():
            total = sum(int(s.sum()) for s in selection)
            entry["groups"][group] = float(sum(int((m & s).sum()) for m, s in zip(masks, selection)) / max(total, 1))
        report["variants"][name] = entry
        keep[name] = (rows, masks, ious, threshold)
    base_masks, base_ious = keep[args.baseline][1], keep[args.baseline][2]
    for name in names:
        if name == args.baseline:
            continue
        masks, ious = keep[name][1], keep[name][2]
        diff = np.array([int(m.sum()) - int(b.sum()) for m, b in zip(masks, base_masks)])
        only_new = sum(int((m & ~b).sum()) for m, b in zip(masks, base_masks))
        only_base = sum(int((~m & b).sum()) for m, b in zip(masks, base_masks))
        both = [m & b for m, b in zip(masks, base_masks)]
        iou_new = np.concatenate([i[s] for i, s in zip(ious, both)])
        iou_base = np.concatenate([i[s] for i, s in zip(base_ious, both)])
        per_image = np.array([float((i[s] - j[s]).sum()) for i, j, s in zip(ious, base_ious, both)])
        entry = report["variants"][name]
        entry["against_baseline"] = {
            "recall_difference": float(diff.sum() / people.sum()), "recall_difference_interval": interval(diff, people, rng),
            "people_only_this_finds": only_new, "people_only_baseline_finds": only_base,
            "found_by_both": int(sum(s.sum() for s in both)),
            "iou_with_reviewed_box_this": {"mean": float(iou_new.mean()), "median": float(np.median(iou_new)),
                                           "at_least_0.75": float((iou_new >= .75).mean()), "at_least_0.9": float((iou_new >= .9).mean())},
            "iou_with_reviewed_box_baseline": {"mean": float(iou_base.mean()), "median": float(np.median(iou_base)),
                                               "at_least_0.75": float((iou_base >= .75).mean()), "at_least_0.9": float((iou_base >= .9).mean())},
            "iou_difference_mean": float((iou_new - iou_base).mean()),
            "iou_difference_interval": interval(per_image, [int(s.sum()) for s in both], rng),
            "groups_difference": {g: float(sum(int((m & s).sum()) - int((b & s).sum()) for m, b, s in zip(masks, base_masks, sel))
                                           / max(sum(int(s.sum()) for s in sel), 1)) for g, sel in groups.items()}}
    (common.SCRATCH / args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")

    print(f"found = IoU >= {IOU} with the reviewed box")
    print(f"test: {len(test)} images, {int(people.sum())} people; baseline {args.baseline} at score {FLOOR}: "
          f"{matched_rate:.3f} false positives per validation image")
    head = "| variant | score | recall [95%] | FP/image | recall at 0.25 / 0.5 / 1 FP/image | any score | AP50 | vs baseline [95%] | only this / only baseline |"
    print(head)
    print("|" + "---|" * (head.count("|") - 1))
    for name in names:
        e = report["variants"][name]
        levels = " / ".join(f"{e['recall_at_false_positives_per_image'][k]:.3f}" for k in ("0.25", "0.5", "1.0"))
        against = e.get("against_baseline")
        tail = (f"{against['recall_difference'] * 100:+.1f} [{against['recall_difference_interval'][0] * 100:+.1f}, "
                f"{against['recall_difference_interval'][1] * 100:+.1f}] | {against['people_only_this_finds']} / {against['people_only_baseline_finds']}"
                if against else "- | -")
        print(f"| {name} | {e['threshold']:.3f} | {e['recall']:.3f} [{e['recall_interval'][0]:.3f}, {e['recall_interval'][1]:.3f}] | "
              f"{e['false_positives_per_image']:.2f} | {levels} | {e['recall_any_score']:.3f} | {e['ap50']:.3f} | {tail} |")
    print()
    print("| group (people) | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for group in groups:
        print(f"| {group} ({report['groups'][group]}) | " + " | ".join(f"{report['variants'][n]['groups'][group]:.3f}" for n in names) + " |")
    print()
    for name in names:
        against = report["variants"][name].get("against_baseline")
        if against:
            a, b = against["iou_with_reviewed_box_this"], against["iou_with_reviewed_box_baseline"]
            print(f"box quality, {name} against {args.baseline}, {against['found_by_both']} people both find: IoU mean {a['mean']:.3f} vs {b['mean']:.3f} "
                  f"(difference {against['iou_difference_mean']:+.3f} [{against['iou_difference_interval'][0]:+.3f}, {against['iou_difference_interval'][1]:+.3f}]); "
                  f"IoU >= 0.75: {a['at_least_0.75']:.3f} vs {b['at_least_0.75']:.3f}; >= 0.9: {a['at_least_0.9']:.3f} vs {b['at_least_0.9']:.3f}")

    if args.montage:
        import cv2

        for name in names:
            if name == args.baseline:
                continue
            masks = keep[name][1]
            for label, pick in ((f"only_{name}", lambda m, b: m & ~b), (f"only_{args.baseline}_not_{name}", lambda m, b: ~m & b)):
                tiles = []
                for record, m, b in zip(test, masks, base_masks):
                    chosen = np.flatnonzero(pick(m, b))
                    if not len(chosen):
                        continue
                    image = cv2.imread(record["image"])
                    for k in chosen:
                        x1, y1, x2, y2 = common.boxes_of(record)[k]
                        w, h = x2 - x1, y2 - y1
                        a0, b0 = int(max(x1 - 0.6 * w - 10, 0)), int(max(y1 - 0.3 * h - 10, 0))
                        a1, b1 = int(min(x2 + 0.6 * w + 10, image.shape[1])), int(min(y2 + 0.3 * h + 10, image.shape[0]))
                        crop = image[b0:b1, a0:a1].copy()
                        cv2.rectangle(crop, (int(x1 - a0), int(y1 - b0)), (int(x2 - a0), int(y2 - b0)), (0, 255, 255), 1)
                        scale = 200 / crop.shape[0]
                        crop = cv2.resize(crop, (max(int(crop.shape[1] * scale), 20), 200))
                        tiles.append(crop[:, :260])
                if not tiles:
                    continue
                rows_of, row, width = [], [], 0
                for tile in tiles[:120]:
                    if width + tile.shape[1] > 1800:
                        rows_of.append(row)
                        row, width = [], 0
                    row.append(tile)
                    width += tile.shape[1]
                rows_of.append(row)
                canvas = [np.concatenate(r + [np.zeros((200, 1800 - sum(t.shape[1] for t in r), 3), np.uint8)], axis=1) for r in rows_of]
                target = common.SCRATCH / "montage" / f"{label}.jpg"
                target.parent.mkdir(exist_ok=True)
                cv2.imwrite(str(target), np.concatenate(canvas, axis=0))
                print("montage", target, len(tiles), "people")


if __name__ == "__main__":
    main()

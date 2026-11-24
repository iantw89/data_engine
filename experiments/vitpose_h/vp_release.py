"""The ViTPose fine-tune the engine switches to (2026-11-23): curated v8, recording-disjoint validation, resumable.

Same recipe as ``vp_experiment.py`` (the crop, augmentation, loss, optimizer and schedule of
cvat_labeling/finetuning/vitpose/experiment.py; ViTPose+ with the body expert only; a batch of 16 as accumulated
parts). What differs, and was fixed before any run:

* **Data** ``cvat_labeling/finetuning/data/curated_v8_al``: curated v6 plus the ten accepted active-learning jobs
  (v7 had five). One site throughout (the gym): curated v6 is 180 images of the first 30 s of the recording
  20250505071549; the active-learning images are single frames of ten later recordings (felix cameras).
* **Splits** (images are never shared; ``sets()`` asserts it):
    train      curated v8 train without the two recordings held out for validation
    val_gym    curated v6 validation (42 images of 20250505071549, frames 240..300)
    val_felix  the active-learning images of two development recordings, held out whole: HOLD below (one hour-long
               recording of December 2025, one short clip of April 2026)
    test_old   the 55 audit images of curated v7 (448 people; two recordings no model here trains or selects on)
    test_new   the audit images of the five newly accepted jobs (same two recordings; never trained or selected on)
* **Checkpoint rule**: the epoch with the lowest masked heatmap MSE over val_gym + val_felix together (reviewed
  boxes); training stops after 10 epochs without a lower one, at most 40 epochs. The test sets are read once, at
  the end. (The recipe's own rule - highest PCK@.10 on the detector's boxes - is dominated by the people the
  detector misses and moved by single joints; it picked epoch 1 of a run in the comparison.)
* **Resumable**: ``resume.pt`` (model, optimizer, schedule, random states, history) after every epoch;
  ``--resume`` continues a stopped run. Every epoch's validation metrics are kept in ``history.json``.

    vp_release.py train --model DIR --name NAME [--accumulate 2] [--resume]   -> runs8/NAME/{best,history.json,eval_best}
    vp_release.py eval  --model DIR --name NAME                               -> runs8/eval_NAME
    vp_release.py table NAME ...                                              -> tables, paired intervals over images
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import VitPoseForPoseEstimation, VitPoseImageProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vp_experiment as vp  # noqa: E402
from vp_experiment import ex  # noqa: E402

RUNS = vp.SCRATCH / "runs8"
DATA = vp.FT / "data" / "curated_v8_al"
HOLD = ("felix_20251213100019_20251213110029", "felix_20260425205028_20260425205221")
EVAL = ("val_gym", "val_felix", "test_old", "test_new")
RULE = "lowest masked heatmap MSE over val_gym + val_felix (reviewed boxes); stop after 10 epochs without a lower one"


def sets():
    records = json.loads((DATA / "records.json").read_text())
    old_test = {r["image_sha256"] for r in json.loads((vp.FT / "data" / "curated_v7_al" / "records.json").read_text())
                if r["split"] == "test"}
    out = {"train": [r for r in records if r["split"] == "train" and r.get("recording") not in HOLD],
           "val_gym": [r for r in records if r["split"] == "val"],
           "val_felix": [r for r in records if r["split"] == "train" and r.get("recording") in HOLD],
           "test_old": [r for r in records if r["split"] == "test" and r["image_sha256"] in old_test],
           "test_new": [r for r in records if r["split"] == "test" and r["image_sha256"] not in old_test]}
    assert sum(len(v) for v in out.values()) == len(records)
    hashes = {name: {r["image_sha256"] for r in part} for name, part in out.items()}
    names = list(out)
    assert all(not hashes[a] & hashes[b] for i, a in enumerate(names) for b in names[i + 1:]), "an image in two splits"
    assert hashes["test_old"] == old_test and len(out["test_old"]) == 55
    recordings = {name: {r.get("recording", "20250505071549") for r in part} for name, part in out.items()}
    test = recordings["test_old"] | recordings["test_new"]
    assert not test & (recordings["train"] | recordings["val_gym"] | recordings["val_felix"]), "a test recording is trained or selected on"
    assert not recordings["val_felix"] & recordings["train"], "a validation recording is trained on"
    return out


def fixed_boxes(parts):
    """The curated v6 YOLO's boxes for every evaluation image (the same for every pose model), cached by image."""
    path = RUNS / "yolo_v8_eval_boxes.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    assert not cache or cache["detector_sha256"] == ex.digest(vp.DETECTOR)
    boxes = cache.get("boxes", {})
    missing = [r for name in EVAL for r in parts[name] if r["image_sha256"] not in boxes]
    if missing:
        found = vp.detector_outputs(missing, vp.DETECTOR)
        boxes.update({r["image_sha256"]: b for r, b in zip(missing, found["boxes"], strict=True)})
        RUNS.mkdir(parents=True, exist_ok=True)
        ex.save_json(path, {"detector_sha256": ex.digest(vp.DETECTOR), "settings": "conf .25, IoU .3, 1280", "boxes": boxes})
    return {name: [boxes[r["image_sha256"]] for r in parts[name]] for name in EVAL}


def rows(records, result):
    """Per scored joint: joint, visibility, px, normalized, person height, border, image index, person index."""
    out, person = [], 0
    samples = iter(result["samples"])
    for image, record in enumerate(records):
        for target in record["targets"]:
            sample = next(samples)
            x0, y0, x1, y1 = target["box"]
            border = x0 <= 2 or y0 <= 2 or x1 >= record["width"] - 3 or y1 >= record["height"] - 3
            for joint, visible, error, normalized in zip(sample["joint_indices"], sample["visibility"], sample["errors_px"],
                                                         sample["normalized_errors"], strict=True):
                out.append((joint, visible, error, normalized, y1 - y0, border, image, person))
            person += 1
    return np.array(out, np.float64).reshape(-1, 8)


def evaluate(model, processor, parts, images, fixed, out: Path | None = None, names=EVAL, protocols=("oracle", "fixed")):
    report = {}
    for name in names:
        records = parts[name]
        reviewed = [[t["box"] for t in r["targets"]] for r in records]
        for protocol in protocols:
            boxes = reviewed if protocol == "oracle" else fixed[name]
            result = ex.metrics(records, boxes, vp.predict(model, processor, images[name], boxes))
            data = rows(records, result)
            report[f"{name}_{protocol}"] = {"overall": result["overall"], "groups": groups(data)}
            if out is not None:
                np.save(out / f"joints_{name}_{protocol}.npy", data)
    return report


def groups(data):
    def stat(mask):
        part = data[mask]
        if not len(part):
            return {"joints": 0}
        return {"joints": int(len(part)), "pck_0.10": float((part[:, 3] <= .1).mean()), "pck_0.05": float((part[:, 3] <= .05).mean()),
                "mean_px": float(part[:, 2].mean()), "median_px": float(np.median(part[:, 2]))}

    out = {"all": stat(np.ones(len(data), bool)), "visible": stat(data[:, 1] == 2), "occluded": stat(data[:, 1] == 1),
           "height_under_100px": stat(data[:, 4] < 100), "height_100_200px": stat((data[:, 4] >= 100) & (data[:, 4] < 200)),
           "height_200px_up": stat(data[:, 4] >= 200), "box_at_border": stat(data[:, 5] == 1), "box_inside": stat(data[:, 5] == 0)}
    for name, pair in vp.JOINTS.items():
        out[name] = stat(np.isin(data[:, 0], pair))
    return out


def brief(report):
    return {k: {"pck10": round(v["overall"]["pck_0.10_matched"], 4), "e2e": round(v["overall"]["pck_0.10_end_to_end"], 4),
                "px": round(v["overall"]["mean_error_px_matched"], 2)} for k, v in report.items()}


def load(model_dir):
    model = VitPoseForPoseEstimation.from_pretrained(model_dir, local_files_only=True)
    parameters = sum(p.numel() for p in model.parameters())
    removed = vp.prune_experts(model)
    return model.to(vp.DEVICE), removed, parameters


def run(args):
    vp.seed_everything(args.seed)
    parts = sets()
    fixed = fixed_boxes(parts)
    images = {name: [ex.read_rgb(r["image"]) for r in parts[name]] for name in EVAL}
    processor = VitPoseImageProcessor.from_pretrained(vp.VIT / "pretrained", local_files_only=True)
    model, removed, parameters = load(args.model)
    info = {"model": str(args.model), "name": args.name, "parameters": parameters,
            "parameters_used": sum(p.numel() for p in model.parameters()),
            "weights_sha256": ex.digest(args.model / "model.safetensors"), "seed": args.seed, "command": sys.argv,
            "data": DATA.name, "records_sha256": ex.digest(DATA / "records.json"),
            "split": {name: {"images": len(part), "people": sum(len(r["targets"]) for r in part)} for name, part in parts.items()},
            "held_out_for_validation": list(HOLD)}
    if args.mode == "eval":
        out = RUNS / f"eval_{args.name}"
        out.mkdir(parents=True, exist_ok=True)
        model.eval()
        report = evaluate(model, processor, parts, images, fixed, out)
        ex.save_json(out / "metrics.json", {**info, "report": report})
        print("EVAL", args.name, json.dumps(brief(report)), flush=True)
        return

    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "resume.pt"
    if (out / "provenance.json").exists() and not (args.resume and state_path.exists()):
        raise FileExistsError("this run exists: use --resume to continue it, or a new name")
    ex.save_json(out / "provenance.json", {
        **info, "training": {"max_epochs": args.epochs, "patience": args.patience, "batch": args.batch, "accumulate": args.accumulate,
                             "optimizer": "AdamW", "backbone_lr": 2e-5, "head_lr": 2e-4, "weight_decay": .01,
                             "schedule": "cosine decay to 10% initial LR", "precision": "bfloat16 autocast; fp32 MSE and weights",
                             "recipe": "cvat_labeling/finetuning/vitpose/experiment.py", "selection": RULE},
        "script_sha256": ex.digest(__file__), "recipe_script_sha256": ex.digest(vp.VIT / "experiment.py")})
    val_names = ("val_gym", "val_felix")
    train_loader = DataLoader(ex.People(parts["train"], True), batch_size=args.batch, shuffle=True, num_workers=0)
    val_loaders = {name: DataLoader(ex.People(parts[name], False), batch_size=args.batch, shuffle=False, num_workers=0) for name in val_names}
    optimizer = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": 2e-5},
                                   {"params": model.head.parameters(), "lr": 2e-4}], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: .1 + .9 * (1 + math.cos(math.pi * epoch / args.epochs)) / 2)
    best_loss, stale, history, first = float("inf"), 0, [], 1
    if args.resume and state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best_loss, stale, history, first = state["best_loss"], state["stale"], state["history"], state["epoch"] + 1
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        torch.cuda.set_rng_state_all(state["cuda"])
        del state
        print("RESUMED after epoch", first - 1, flush=True)
    else:
        model.eval()
        before = evaluate(model, processor, parts, images, fixed, names=val_names, protocols=("oracle",))
        print("BASELINE", json.dumps(brief(before)), flush=True)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(first, args.epochs + 1):
        if stale >= args.patience:
            break
        epoch_start = time.perf_counter()
        model.train()
        train_sum, train_count = 0., 0
        for pixels, expected, mask in train_loader:
            pixels, expected, mask = pixels.cuda(), expected.cuda(), mask.cuda()
            optimizer.zero_grad(set_to_none=True)
            total, value = mask.sum().clamp_min(1), 0.
            for part in torch.arange(len(pixels), device=pixels.device).chunk(args.accumulate):
                if not len(part) or not mask[part].sum():
                    continue
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    piece = ex.masked_loss(vp.heatmaps(model, pixels[part]), expected[part], mask[part]) * (mask[part].sum() / total)
                if not torch.isfinite(piece):
                    raise RuntimeError("nonfinite training loss")
                piece.backward()
                value += piece.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            train_sum += value * mask.sum().item()
            train_count += mask.sum().item()
        model.eval()
        sums = {}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for name, loader in val_loaders.items():
                total_loss, count = 0., 0
                for pixels, expected, mask in loader:
                    expected, mask = expected.cuda(), mask.cuda()
                    maps = torch.cat([vp.heatmaps(model, part) for part in pixels.cuda().chunk(args.accumulate)])
                    total_loss += ex.masked_loss(maps, expected, mask).item() * mask.sum().item()
                    count += mask.sum().item()
                sums[name] = (total_loss, count)
        val_loss = sum(s for s, _ in sums.values()) / sum(c for _, c in sums.values())
        scored = evaluate(model, processor, parts, images, fixed, names=val_names, protocols=("oracle",))
        improved = val_loss < best_loss
        if improved:
            best_loss, stale = val_loss, 0
            vp.save(model, removed, out / "best")
            processor.save_pretrained(out / "best")
            ex.save_json(out / "selection.json", {"epoch": epoch, "val_mse": val_loss, "rule": RULE})
        else:
            stale += 1
        item = {"epoch": epoch, "train_mse": train_sum / train_count, "val_mse": val_loss,
                **{f"{name}_mse": s / c for name, (s, c) in sums.items()}, **{k: v for k, v in brief(scored).items()},
                "selected": improved, "seconds": time.perf_counter() - epoch_start, "loss_patience_used": stale}
        history.append(item)
        ex.save_json(out / "history.json", history)
        print("EPOCH", json.dumps(item), flush=True)
        scheduler.step()
        temporary = out / "resume.tmp"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "epoch": epoch, "best_loss": best_loss, "stale": stale, "history": history, "python": random.getstate(),
                    "numpy": np.random.get_state(), "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}, temporary)
        os.replace(temporary, state_path)
    ex.save_json(out / "training_summary.json", {
        "seconds_this_process": time.perf_counter() - started, "epochs": len(history),
        "stopping": "loss_patience" if stale >= args.patience else "epoch_bound", "best_val_mse": best_loss,
        "selected_epoch": json.loads((out / "selection.json").read_text())["epoch"],
        "max_gpu_memory_bytes": torch.cuda.max_memory_allocated()})
    del optimizer, scheduler
    torch.cuda.empty_cache()
    from safetensors.torch import load_file

    weights = load_file(out / "best" / "model.safetensors")
    model.load_state_dict({key: value for key, value in weights.items() if key in model.state_dict()})
    del weights
    model.eval()
    target = out / "eval_best"
    target.mkdir(exist_ok=True)
    report = evaluate(model, processor, parts, images, fixed, target)
    ex.save_json(target / "metrics.json", {**info, "checkpoint": "best", "report": report})
    print("FINAL", json.dumps(brief(report)), flush=True)
    state_path.unlink(missing_ok=True)  # 8 GB for H; the run is complete
    print("COMPLETE", flush=True)


def find(name):
    for candidate in (RUNS / f"eval_{name}", RUNS / name / "eval_best"):
        if (candidate / "metrics.json").exists():
            return candidate
    raise FileNotFoundError(name)


def table(names):
    paths = {name: find(name) for name in names}
    reports = {name: json.loads((path / "metrics.json").read_text())["report"] for name, path in paths.items()}
    print("oracle (reviewed boxes): PCK@.10 / PCK@.05 / mean px;  det: PCK@.10 on the detector's boxes, missed people included\n")
    print("| model | " + " | ".join(f"{s} .10 | {s} .05 | {s} px | {s} det" for s in EVAL) + " |")
    print("|---|" + "---:|" * (4 * len(EVAL)))
    for name, report in reports.items():
        cells = []
        for s in EVAL:
            o, f = report[f"{s}_oracle"]["overall"], report[f"{s}_fixed"]["overall"]
            cells += [f"{o['pck_0.10_matched']:.4f}", f"{o['pck_0.05_matched']:.4f}", f"{o['mean_error_px_matched']:.2f}", f"{f['pck_0.10_end_to_end']:.4f}"]
        print(f"| {name} | " + " | ".join(cells) + " |")
    for s in ("test_old", "test_new", "val_felix"):
        print(f"\n{s}, oracle, by group: PCK@.10 / mean px")
        first = next(iter(reports.values()))[f"{s}_oracle"]["groups"]
        print("| group | joints | " + " | ".join(reports) + " |")
        print("|---|---:|" + "---|" * len(reports))
        for group, item in first.items():
            if item.get("joints"):
                print(f"| {group} | {item['joints']} | " + " | ".join(
                    f"{r[f'{s}_oracle']['groups'][group]['pck_0.10']:.3f} / {r[f'{s}_oracle']['groups'][group]['mean_px']:.2f}" for r in reports.values()) + " |")
    rng = np.random.default_rng(0)
    base = names[0]
    for s in ("test_old", "test_new", "test_all", "val_felix", "val_gym"):
        def joints(name):
            if s == "test_all":
                a, b = (np.load(paths[name] / f"joints_{part}_oracle.npy") for part in ("test_old", "test_new"))
                b = b.copy()
                b[:, 6] += a[:, 6].max() + 1
                return np.concatenate([a, b])
            return np.load(paths[name] / f"joints_{s}_oracle.npy")

        data = {name: joints(name) for name in names}
        image = data[base][:, 6].astype(int)
        count = np.bincount(image).astype(float)
        people = len(np.unique(data[base][:, 7])) if s != "test_all" else None
        print(f"\n{s}, oracle, paired on the same {len(image)} joints of {len(count)} images"
              + (f" / {people} people" if people else "") + " (95% interval: 2000 bootstrap draws of images):")
        draws = rng.integers(0, len(count), (2000, len(count)))
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                da, db = data[a], data[b]
                assert np.array_equal(da[:, [0, 6, 7]], db[:, [0, 6, 7]])
                hit = np.bincount(image, (db[:, 3] <= .1).astype(float) - (da[:, 3] <= .1)) + 0 * count
                px = np.bincount(image, db[:, 2] - da[:, 2]) + 0 * count
                weight = count[draws].sum(1)
                boot_hit, boot_px = hit[draws].sum(1) / weight, px[draws].sum(1) / weight
                lost, gained = int(((da[:, 3] <= .1) & ~(db[:, 3] <= .1)).sum()), int((~(da[:, 3] <= .1) & (db[:, 3] <= .1)).sum())
                print(f"  {b} minus {a}: PCK@.10 {100 * hit.sum() / len(image):+.2f} points [{100 * np.percentile(boot_hit, 2.5):+.2f}, "
                      f"{100 * np.percentile(boot_hit, 97.5):+.2f}]; mean px {px.sum() / len(image):+.3f} [{np.percentile(boot_px, 2.5):+.3f}, "
                      f"{np.percentile(boot_px, 97.5):+.3f}]; joints lost / gained {lost} / {gained}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("eval", "train", "table", "split"))
    parser.add_argument("names", nargs="*")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261029)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.mode == "table":
        table(args.names)
    elif args.mode == "split":
        parts = sets()
        for name, part in parts.items():
            recordings = sorted({r.get("recording", "20250505071549") for r in part})
            print(name, len(part), "images", sum(len(r["targets"]) for r in part), "people;", len(recordings), "recordings:", ", ".join(recordings))
    else:
        run(args)


if __name__ == "__main__":
    main()

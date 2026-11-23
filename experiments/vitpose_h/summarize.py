"""Tables from the evaluation runs: overall, by group, and paired differences on the reviewed boxes (oracle)."""
import json
import sys
from pathlib import Path

import numpy as np

RUNS = Path(r"C:\data_engine_data\_scratch\vitpose_h\runs")
ORDER = sys.argv[1:] or ["b_pretrained", "b_ft_v6", "h_plus_pretrained", "h_plus_ft_v6", "b_ft_v7", "h_plus_ft_v7"]


def find(name):
    if "@" in name:  # run@best_loss: the lowest-validation-loss checkpoint of a fine-tune
        run, which = name.split("@")
        return RUNS / run / f"eval_{which}" if (RUNS / run / f"eval_{which}" / "metrics.json").exists() else None
    for candidate in (RUNS / f"eval_{name}", RUNS / name / "eval_best"):
        if (candidate / "metrics.json").exists():
            return candidate
    return None


runs = {name: find(name) for name in ORDER}
runs = {name: path for name, path in runs.items() if path is not None}
reports = {name: json.loads((path / "metrics.json").read_text()) for name, path in runs.items()}
print("| model | params | " + " | ".join(f"{s} {p}" for s in ("val", "test") for p in ("oracle PCK.10", "oracle PCK.05", "oracle mean px", "fixed PCK.10 e2e")) + " |")
print("|---|---:|" + "---:|" * 8)
for name, report in reports.items():
    cells = []
    for s in ("val", "test"):
        o, f = report["report"][f"{s}_oracle"]["overall"], report["report"][f"{s}_fixed"]["overall"]
        cells += [f"{o['pck_0.10_matched']:.4f}", f"{o['pck_0.05_matched']:.4f}", f"{o['mean_error_px_matched']:.2f}", f"{f['pck_0.10_end_to_end']:.4f}"]
    print(f"| {name} | {report['parameters'] / 1e6:.0f}M | " + " | ".join(cells) + " |")

for s in ("val", "test"):
    print(f"\n{s} oracle, by group: PCK@.10 / mean px (joints)")
    groups = list(next(iter(reports.values()))["report"][f"{s}_oracle"]["groups"])
    print("| group | joints | " + " | ".join(reports) + " |")
    print("|---|---:|" + "---|" * len(reports))
    for group in groups:
        first = next(iter(reports.values()))["report"][f"{s}_oracle"]["groups"][group]
        if not first.get("joints"):
            continue
        cells = []
        for report in reports.values():
            g = report["report"][f"{s}_oracle"]["groups"][group]
            cells.append(f"{g['pck_0.10']:.3f} / {g['mean_px']:.2f}")
        print(f"| {group} | {first['joints']} | " + " | ".join(cells) + " |")

rng = np.random.default_rng(0)
for s in ("val", "test"):
    data = {name: np.load(path / f"joints_{s}_oracle.npy") for name, path in runs.items()}
    names = list(data)
    print(f"\n{s} oracle, paired on the same {len(data[names[0]])} joints (bootstrap over joints, 2000 draws):")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            da, db = data[a], data[b]
            assert len(da) == len(db) and np.array_equal(da[:, 0], db[:, 0])
            hit_a, hit_b = da[:, 3] <= .1, db[:, 3] <= .1
            diff_px = db[:, 2] - da[:, 2]
            draws = rng.integers(0, len(da), (2000, len(da)))
            boot_pck = (hit_b[draws].mean(axis=1) - hit_a[draws].mean(axis=1))
            boot_px = diff_px[draws].mean(axis=1)
            print(f"  {b} minus {a}: PCK@.10 {hit_b.mean() - hit_a.mean():+.4f} [{np.percentile(boot_pck, 2.5):+.4f}, {np.percentile(boot_pck, 97.5):+.4f}]; "
                  f"mean px {diff_px.mean():+.3f} [{np.percentile(boot_px, 2.5):+.3f}, {np.percentile(boot_px, 97.5):+.3f}]; "
                  f"only {a} within .10: {int((hit_a & ~hit_b).sum())}, only {b}: {int((~hit_a & hit_b).sum())}")

# How far the test labels sit from each model's own output (labels are reviewed prelabels of the curated v6 models)
for s in ("val", "test"):
    print(f"\n{s} oracle: share of joints within 0.5 / 1 / 2 px of the label")
    for name, path in runs.items():
        px = np.load(path / f"joints_{s}_oracle.npy")[:, 2]
        print(f"  {name}: {np.mean(px <= .5):.3f} / {np.mean(px <= 1):.3f} / {np.mean(px <= 2):.3f}   median {np.median(px):.2f} px")

"""A recording-specific appearance model trained on labels the engine has for free (GPU).

    python experiments/part_appearance/finetune_reid.py golden --half 0 --out ft_g0     # first 300 s of golden only
    python experiments/part_appearance/finetune_reid.py felix --out ft_felix            # the felix training sample
    options: --arch fastreid|small   fine-tune the engine's fast-reid model (default) or train a small CNN from scratch
             --steps 1500 --batch 64 --lr 1e-4 --max-crops 14000 --device cuda --seed 0
             --exclude ROWS.npz      rows (per camera) that must not be trained on (the judged detections of felix)
             --round r017            labels from that round's solution.npz / tracks3d.npz instead of the latest: on felix
                                     the latest solution already contains the reviewer's answers, round 17 none of them

Labels (no reviewer answer and no reference label is read):
    same        two detections of one identity of the engine's current solution (``solution.npz``), any camera, any
                time - only detections that are clear enough to trust the label (box overlap <= 0.2, 9+ joints,
                64+ px tall);
    different   detections of two identities the engine measures at the same instant somewhere in the recording
                (``tracks3d.npz``): two tracks that coexist are two people;
    unknown     identities that never coexist (they may be one person whose track broke): never used as "different".
Loss: contrastive over a batch of 16 identities x 4 crops (identities alive within a minute of each other), each
anchor against its positives and its known negatives only. Half of the crops are shown with the other people in the
box blanked (``reid_variants.py``'s "noother" input), half as they are; random erasing imitates occlusion.
fast-reid: stem, layer1 and layer2 are frozen, batch-norm statistics are kept, layer3, layer4 and the neck are
trained. small: a 1.6 M-parameter residual CNN on 192 x 64 crops, trained from scratch.

Writes <scratch>/models/<out>.pt (state dict) and <out>.json (settings, loss curve, label counts, seconds).
Then: ``reid_variants.py golden --weights <scratch>/models/<out>.pt --out golden_<out>`` (fast-reid only;
``--arch small`` weights: the same with ``--arch small``).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import parts  # noqa: E402
import reid_variants  # noqa: E402
from context import FrameContext  # noqa: E402

from data_engine.solve import link_ranking  # noqa: E402

H, W = reid_variants.H, reid_variants.W
TRAIN_GATE = {"min_joints": 9, "max_overlap": 0.2, "min_height_px": 64, "border_px": -1.0}


LABEL_ROUND: str | None = None  # e.g. "r017": take the labels from that round's solution instead of the latest


def label_file(ws, name: str) -> Path:
    return ws.path("rounds", LABEL_ROUND, name) if LABEL_ROUND else common.latest_round_file(ws, name)


def training_rows(ws, scene, workspace: str, store_name: str, half: int | None, exclude: dict | None, max_crops: int, seed: int):
    """(camera index, row, identity, t) of the trusted training detections, and the coexistence of identities."""
    sizes = common.image_sizes(scene)
    picked = []
    with np.load(label_file(ws, "solution.npz")) as solution:
        identity_of = {camera.index: solution[f"identity_{camera.camera}"] for camera in scene.cameras}
    for camera in scene.cameras:
        if not (common.SCRATCH / "crops" / store_name / f"{camera.camera}.npz").is_file():
            continue
        store = common.CropStore(common.SCRATCH / "crops" / store_name, camera.camera)
        rows = store.rows[(identity_of[camera.index][store.rows] >= 0) & (camera.t[store.rows] >= 0)]
        if half is not None:
            rows = rows[(camera.t[rows] >= 3000) == bool(half)]
        if exclude is not None and camera.camera in exclude:
            rows = rows[~np.isin(rows, exclude[camera.camera])]
        quality = link_ranking.view_quality(camera, rows, sizes[camera.index], scene.joint_peak, 4.0)
        quality["cut"] = np.zeros(len(rows), bool)
        rows = rows[link_ranking.clear_view(quality, TRAIN_GATE)]
        picked += [(camera.index, int(r), int(identity_of[camera.index][r]), int(camera.t[r])) for r in rows]
    picked = np.array(picked, np.int64)
    rng = np.random.default_rng(seed)
    if len(picked) > max_crops:
        picked = picked[np.sort(rng.choice(len(picked), max_crops, replace=False))]
    with np.load(label_file(ws, "tracks3d.npz")) as tracks:
        identity, t = tracks["identity"].astype(np.int64), tracks["t"].astype(np.int64)
    if half is not None:
        keep = (t >= 3000) == bool(half)
        identity, t = identity[keep], t[keep]
    ids = np.unique(picked[:, 2])
    index_of = {int(i): k for k, i in enumerate(ids)}
    known = np.isin(identity, ids)
    identity, t = identity[known], t[known]
    presence = np.zeros((len(ids), int(t.max()) + 1 if len(t) else 1), bool)
    presence[[index_of[int(i)] for i in identity], t] = True
    coexist = (presence.astype(np.float32) @ presence.astype(np.float32).T) >= 5  # five common instants: two people
    np.fill_diagonal(coexist, False)
    return picked, ids, coexist


def load_images(ws, scene, store_name: str, picked: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """uint8 crops (n, 384, 128, 3 RGB) and the other-people masks (n, 384, 128) of the training detections."""
    context = FrameContext(scene, common.latest_round_file(ws, "tracks3d.npz"))
    sizes = common.image_sizes(scene)
    images = np.zeros((len(picked), H, W, 3), np.uint8)
    masks = np.zeros((len(picked), H, W), np.uint8)
    stores = {}
    for i, (camera, row, _, _) in enumerate(picked):
        if camera not in stores:
            stores[camera] = common.CropStore(common.SCRATCH / "crops" / store_name, scene.cameras[camera].camera)
        image, geometry = stores[camera].image(row)
        me, others = context.people(int(camera), int(row))
        found = parts.analyse(image, geometry, me, others, sizes[camera], modes=("occ3d",), work_height=H)
        x0, y0, s = found["transform"]
        a, b = max(0, int(np.floor((me.box[0] - x0) * s))), max(0, int(np.floor((me.box[1] - y0) * s)))
        c, d = int(np.ceil((me.box[2] - x0) * s)), int(np.ceil((me.box[3] - y0) * s))
        crop = found["image"][b:d, a:c]
        if crop.shape[0] < 6 or crop.shape[1] < 3:
            continue
        own = found["label"][b:d, a:c] > 0
        images[i] = cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR)[..., ::-1]
        masks[i] = cv2.resize((found["others"][b:d, a:c] & ~own).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    return images, masks


def small_net():
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, cin, cout, stride):
            super().__init__()
            self.a = nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                   nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
            self.skip = None if stride == 1 and cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

        def forward(self, x):
            return torch.relu(self.a(x) + (x if self.skip is None else self.skip(x)))

    class Small(nn.Module):
        """Input (B, 3, 384, 128) RGB 0..255 as for fast-reid; works at half resolution."""

        def __init__(self):
            super().__init__()
            self.register_buffer("pixel_mean", torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1), False)
            self.register_buffer("pixel_std", torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1), False)
            self.body = nn.Sequential(nn.Conv2d(3, 32, 5, 2, 2, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                                      Block(32, 48, 2), Block(48, 96, 2), Block(96, 160, 2), Block(160, 256, 1))
            self.head = nn.Linear(256, 256)

        def forward(self, x):
            x = torch.nn.functional.avg_pool2d((x - self.pixel_mean) / self.pixel_std, 2)
            return self.head(self.body(x).mean(dim=(2, 3)))

    return Small()


def main() -> None:
    import torch

    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    options = {sys.argv[i][2:]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
    workspace = arguments[0]
    store_name = options.get("name", workspace)
    out = options["out"]
    half = int(options["half"]) if "half" in options else None
    arch, steps, batch = options.get("arch", "fastreid"), int(options.get("steps", 1500)), int(options.get("batch", 64))
    lr, seed = float(options.get("lr", 1e-4 if arch == "fastreid" else 1e-3)), int(options.get("seed", 0))
    device = options.get("device", "cuda")
    per_identity = 4
    exclude = dict(np.load(options["exclude"])) if "exclude" in options else None
    global LABEL_ROUND
    LABEL_ROUND = options.get("round")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ws, scene = common.open_workspace(workspace)
    started = time.time()
    picked, ids, coexist = training_rows(ws, scene, workspace, store_name, half, exclude, int(options.get("max-crops", 14000)), seed)
    images, masks = load_images(ws, scene, store_name, picked)
    index_of = {int(i): k for k, i in enumerate(ids)}
    label = np.array([index_of[int(i)] for i in picked[:, 2]])
    by_label = [np.flatnonzero(label == k) for k in range(len(ids))]
    span = np.array([[picked[m, 3].min(), picked[m, 3].max()] for m in by_label])
    usable = np.array([len(m) >= 2 for m in by_label])
    print(f"{len(picked)} crops of {len(ids)} identities ({int(usable.sum())} with 2+ crops); identity pairs known different "
          f"{int(coexist.sum() // 2)} of {len(ids) * (len(ids) - 1) // 2}; loaded in {time.time() - started:.0f} s", flush=True)

    if arch == "fastreid":
        model = reid_variants.Model(ws, device).net
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name.startswith(("backbone.layer3", "backbone.layer4", "backbone.NL_3", "backbone.NL_4", "heads"))
        model.eval()  # batch-norm statistics stay those of the pretrained model
    else:
        model = small_net().to(device)
        model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=5e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    mean = torch.tensor([123.675, 116.28, 103.53], device=device).view(1, 3, 1, 1)
    coexist_t = torch.from_numpy(coexist).to(device)
    curve = []
    t0 = time.time()
    for step in range(steps):
        # identities alive within a minute of a random anchor identity: these are the ones that coexist
        anchor = int(rng.choice(np.flatnonzero(usable)))
        near = np.flatnonzero(usable & (span[:, 0] <= span[anchor, 1] + 600) & (span[:, 1] >= span[anchor, 0] - 600))
        chosen = rng.choice(near, min(len(near), batch // per_identity), replace=False)
        if anchor not in chosen:
            chosen[0] = anchor
        index = np.concatenate([rng.choice(by_label[k], per_identity, replace=len(by_label[k]) < per_identity) for k in chosen])
        x = torch.from_numpy(images[index]).to(device).permute(0, 3, 1, 2).float()
        m = torch.from_numpy(masks[index]).to(device)[:, None].float()
        blank = (torch.rand(len(index), 1, 1, 1, device=device) < 0.5).float() * m
        x = x * (1 - blank) + mean * blank
        flip = torch.rand(len(index), device=device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        for i in range(len(index)):  # random erasing: a rectangle of 5-30% of the crop
            if rng.random() < 0.5:
                eh, ew = int(H * rng.uniform(0.15, 0.5)), int(W * rng.uniform(0.3, 0.8))
                ey, ex = int(rng.integers(0, H - eh)), int(rng.integers(0, W - ew))
                x[i, :, ey:ey + eh, ex:ex + ew] = mean[0]
        y = torch.from_numpy(label[index]).to(device)
        with torch.autocast(device, enabled=device == "cuda"):
            z = model(x).float()
        z = torch.nn.functional.normalize(z, dim=1)
        sim = z @ z.T / 0.1
        positive = (y[:, None] == y[None, :]) & ~torch.eye(len(y), dtype=torch.bool, device=device)
        negative = coexist_t[y][:, y]
        # each positive pair against the anchor's known negatives
        neg_term = torch.logsumexp(torch.where(negative, sim, torch.full_like(sim, -1e9)), dim=1, keepdim=True)
        loss_matrix = torch.logaddexp(sim, neg_term) - sim
        loss = (loss_matrix * positive).sum() / positive.sum().clamp(min=1)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        curve.append(float(loss.detach()))
        if step % 100 == 0 or step == steps - 1:
            print(f"step {step}: loss {np.mean(curve[-100:]):.3f} ({time.time() - t0:.0f} s)", flush=True)
    target = common.SCRATCH / "models"
    target.mkdir(parents=True, exist_ok=True)
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save(state, target / f"{out}.pt")
    (target / f"{out}.json").write_text(json.dumps({
        "workspace": workspace, "half": half, "label_round": LABEL_ROUND or "latest", "arch": arch, "steps": steps, "batch": batch, "lr": lr, "seed": seed,
        "crops": int(len(picked)), "identities": int(len(ids)), "pairs_known_different": int(coexist.sum() // 2),
        "train_seconds": round(time.time() - t0), "load_seconds": round(t0 - started),
        "loss_first_100": float(np.mean(curve[:100])), "loss_last_100": float(np.mean(curve[-100:]))}, indent=1), encoding="utf-8")
    print("saved", target / f"{out}.pt")


if __name__ == "__main__":
    main()

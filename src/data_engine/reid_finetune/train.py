"""Fine-tuning the engine's fast-reid model on one recording (GPU, a few minutes).

The early layers (stem, layer1, layer2) stay as they are and the batch-norm statistics are kept; layer3, layer4
and the neck are trained with a contrastive loss over batches of ``identities x crops_per_identity`` crops:
every pair of crops of one linked track is pulled together against that crop's KNOWN negatives only (crops of
linked tracks known to be other people, ``sample.py``). Linked tracks are drawn among those alive within a minute of
a random one, because those are the ones the engine has to tell apart. Half of the crops are shown with the other
people blanked, half as they are; random erasing imitates occlusion.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .regions import INPUT_HW

TRAINED = ("backbone.layer3", "backbone.layer4", "backbone.NL_3", "backbone.NL_4", "heads")
NAME = "fastreid_sbs_R50_NL_msmt17+recording"


def base_model(workspace, device: str = "cuda"):
    from .. import appearance

    site = workspace.site
    return appearance.build_model(Path(site.repo("fast_reid")), Path(site.model("reid_fastreid")), device=device)


def finetune(model, images: np.ndarray, others: np.ndarray, label: np.ndarray, t: np.ndarray, different: np.ndarray,
             recipe: dict, *, seed: int = 0, device: str = "cuda", log: Callable[[str], None] = print) -> dict:
    """Trains ``model`` in place. ``images`` uint8 (n, 384, 128, 3) BGR, ``others`` uint8 (n, 384, 128),
    ``label`` class per crop, ``t`` sync index per crop, ``different`` (classes, classes) bool.
    Returns what happened (loss at the start and the end, seconds)."""
    import torch

    steps, batch, per_linked_track = int(recipe["steps"]), int(recipe["batch"]), int(recipe["crops_per_identity"])
    lr, temperature, near = float(recipe["lr"]), float(recipe["temperature"]), int(recipe["near_frames"])
    blank_share = float(recipe["blank_share"])
    height, width = INPUT_HW
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    classes = int(different.shape[0])
    by_label = [np.flatnonzero(label == k) for k in range(classes)]
    usable = np.array([len(m) >= 2 for m in by_label])
    if usable.sum() < 2:
        raise ValueError("fewer than two identities with two clear detections: nothing to learn from")
    span = np.array([[t[m].min(), t[m].max()] if len(m) else [0, -1] for m in by_label])
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith(TRAINED)
    model.eval()  # the batch-norm statistics stay those of the pretrained model
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=5e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    mean = torch.tensor([123.675, 116.28, 103.53], device=device).view(1, 3, 1, 1)
    different_t = torch.from_numpy(different).to(device)
    curve, started = [], time.time()
    for step in range(steps):
        anchor = int(rng.choice(np.flatnonzero(usable)))
        alive = np.flatnonzero(usable & (span[:, 0] <= span[anchor, 1] + near) & (span[:, 1] >= span[anchor, 0] - near))
        chosen = rng.choice(alive, min(len(alive), batch // per_linked_track), replace=False)
        if anchor not in chosen:
            chosen[0] = anchor
        index = np.concatenate([rng.choice(by_label[k], per_linked_track, replace=len(by_label[k]) < per_linked_track) for k in chosen])
        index.sort()
        x = torch.from_numpy(images[index]).to(device).flip(3).permute(0, 3, 1, 2).float()  # BGR -> RGB, NCHW
        m = torch.from_numpy(others[index]).to(device)[:, None].float() / 255.0
        blank = (torch.rand(len(index), 1, 1, 1, device=device) < blank_share).float() * m
        x = x * (1 - blank) + mean * blank
        mirrored = torch.rand(len(index), device=device) < 0.5
        x = torch.where(mirrored[:, None, None, None], x.flip(3), x)
        for i in range(len(index)):  # random erasing: a rectangle of 5-40% of the crop
            if rng.random() < 0.5:
                eh, ew = int(height * rng.uniform(0.15, 0.5)), int(width * rng.uniform(0.3, 0.8))
                ey, ex = int(rng.integers(0, height - eh)), int(rng.integers(0, width - ew))
                x[i, :, ey:ey + eh, ex:ex + ew] = mean[0]
        y = torch.from_numpy(label[index]).to(device)
        with torch.autocast(device, enabled=device == "cuda"):
            z = model(x).float()
        z = torch.nn.functional.normalize(z, dim=1)
        sim = z @ z.T / temperature
        positive = (y[:, None] == y[None, :]) & ~torch.eye(len(y), dtype=torch.bool, device=device)
        negative = different_t[y][:, y]
        against = torch.logsumexp(torch.where(negative, sim, torch.full_like(sim, -1e9)), dim=1, keepdim=True)
        loss = ((torch.logaddexp(sim, against) - sim) * positive).sum() / positive.sum().clamp(min=1)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        curve.append(float(loss.detach()))
        if step % 250 == 0 or step == steps - 1:
            log(f"reid fine-tune: step {step + 1} of {steps}, loss {np.mean(curve[-100:]):.3f} ({time.time() - started:.0f} s)")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return {"steps": steps, "seed": seed, "train_seconds": round(time.time() - started, 1),
            "loss_first_100": float(np.mean(curve[:100])), "loss_last_100": float(np.mean(curve[-100:])),
            "identities_trained": int(usable.sum())}


def save(directory: Path, model, manifest: dict) -> Path:
    """``<directory>/model.pt`` (the trained state) and ``model.json`` (what it was trained on)."""
    import torch

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / "model.tmp.pt"
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, temporary)
    sha = hashlib.sha256(temporary.read_bytes()).hexdigest()
    temporary.replace(directory / "model.pt")
    (directory / "model.json").write_text(json.dumps({"name": NAME, "weights_sha256": sha, **manifest}, indent=1),
                                          encoding="utf-8")
    return directory / "model.pt"

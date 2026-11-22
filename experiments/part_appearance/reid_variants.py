"""fast-reid adapted to the skeleton: masked crops and part-pooled features, for every crop of a crop store.

    python experiments/part_appearance/reid_variants.py golden [--name STORE] [--device cuda|cpu] [--weights PATH]
                                                        [--out NAME] [--limit N] [--arch fastreid|small]
                                                        [--only plain,noother]

The model is the engine's (SBS R50-NL, MSMT17, ``data_engine.appearance.build_model``); ``--weights`` loads a
fine-tuned state from ``finetune_reid.py`` instead (``--arch small``: its small CNN, which gives ``plain`` and
``noother`` only). Per crop, three forward passes give:

    plain         the box crop as the engine embeds it (reproduces the engine's embedding from the crop store)
    own           the crop with everything outside the person's own body region replaced by the mean colour
                  (own = part regions of ``parts.py`` grown by 0.12 torso lengths, minus people in front)
    noother       the crop with the body regions of the OTHER people in it replaced by the mean colour
                  (except where the person's own region lies), background kept
    pool_own      the plain crop's feature map (24 x 8), generalised-mean pooled over the own region only
    pool_noother  ... pooled over everything but the other people's regions
    pool_upper / pool_lower   ... pooled over the own head+torso+arms / thighs+shins+feet
    area_upper / area_lower   feature-map cells (of 192) the two regions cover (0 = not visible)

Writes <scratch>/emb/<OUT or STORE>/<camera>.npz (float16 vectors after the model's BN neck, not normalised).
GPU by default (about 2.5 GB); ``--device cpu`` works at about 5 crops per second and pass.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
import parts  # noqa: E402
from context import FrameContext  # noqa: E402

H, W = 384, 128
FH, FW = 24, 8
MEAN_BGR = np.array([103.53, 116.28, 123.675], np.float32)
UPPER, LOWER = (0, 1, 2, 3), (4, 5, 6)
VECTORS = ("plain", "own", "noother", "pool_own", "pool_noother", "pool_upper", "pool_lower")


def prepare(image: np.ndarray, geometry, me, others, size) -> dict | None:
    """The three inputs (3, 384, 128 RGB float32, 0..255) and the pooling weights (24, 8) of one crop."""
    found = parts.analyse(image, geometry, me, others, size, modes=("occ3d",), work_height=H)
    x0, y0, s = found["transform"]
    a, b = max(0, int(np.floor((me.box[0] - x0) * s))), max(0, int(np.floor((me.box[1] - y0) * s)))
    c, d = min(found["image"].shape[1], int(np.ceil((me.box[2] - x0) * s))), min(found["image"].shape[0], int(np.ceil((me.box[3] - y0) * s)))
    if c - a < 3 or d - b < 6:
        return None
    crop = found["image"][b:d, a:c]
    label = found["label"][b:d, a:c]
    own_parts = label * found["keep"]["occ3d"][b:d, a:c]
    grow = max(1, int(round(0.12 * found["scale"])))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    own = cv2.dilate((own_parts > 0).astype(np.uint8), kernel) > 0
    own &= ~(found["front"][b:d, a:c] & ~(own_parts > 0))
    others_mask = found["others"][b:d, a:c] & ~own

    def big(x, interpolation=cv2.INTER_LINEAR):
        return cv2.resize(x, (W, H), interpolation=interpolation)

    plain = big(crop).astype(np.float32)
    own_big = big(own.astype(np.float32))[..., None]
    other_big = big(others_mask.astype(np.float32))[..., None]
    masked_own = plain * own_big + MEAN_BGR * (1 - own_big)
    masked_other = plain * (1 - other_big) + MEAN_BGR * other_big

    def chw(x):
        return np.ascontiguousarray(x[..., ::-1].transpose(2, 0, 1))

    def small(x):
        return cv2.resize(x.astype(np.float32), (FW, FH), interpolation=cv2.INTER_AREA)

    upper = small(np.isin(own_parts, [p + 1 for p in UPPER]))
    lower = small(np.isin(own_parts, [p + 1 for p in LOWER]))
    return {"plain": chw(plain), "own": chw(masked_own), "noother": chw(masked_other),
            "w_own": small(own), "w_noother": 1.0 - small(others_mask), "w_upper": upper, "w_lower": lower}


class Model:
    def __init__(self, ws, device: str, weights: str | None = None, arch: str = "fastreid"):
        import torch
        from data_engine import appearance

        self.torch, self.device, self.arch = torch, device, arch
        if arch == "small":  # the small CNN of finetune_reid.py: one vector per input, no feature-map pooling
            from finetune_reid import small_net
            self.net = small_net()
            self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            self.net.to(device).eval()
            return
        self.net = appearance.build_model(Path(ws.site.repo("fast_reid")), Path(ws.site.model("reid_fastreid")), device=device)
        if weights:
            state = torch.load(weights, map_location="cpu", weights_only=True)
            self.net.load_state_dict(state, strict=False)
            self.net.to(device).eval()
        self.p = float(self.net.heads.pool_layer.p.detach().cpu())

    def whole(self, x: np.ndarray) -> np.ndarray:
        torch = self.torch
        with torch.inference_mode():
            return self.net(torch.from_numpy(x).to(self.device)).float().cpu().numpy()

    def maps(self, x: np.ndarray):
        torch = self.torch
        with torch.inference_mode():  # float32, as the engine runs it
            x = torch.from_numpy(x).to(self.device)
            return self.net.backbone((x - self.net.pixel_mean) / self.net.pixel_std).float()

    def pooled(self, fmap, weights: np.ndarray | None = None) -> np.ndarray:
        """Generalised-mean pooling (the model's own, p = 2.76) with optional weights per cell, then the BN neck."""
        torch = self.torch
        with torch.inference_mode():
            x = fmap.clamp(min=1e-6).pow(self.p)
            if weights is None:
                v = x.mean(dim=(2, 3))
            else:
                w = torch.from_numpy(weights).to(self.device).float()[:, None]
                v = (x * w).sum(dim=(2, 3)) / w.sum(dim=(2, 3)).clamp(min=1e-6)
            v = self.net.heads.bnneck(v.pow(1.0 / self.p)[..., None, None])[..., 0, 0]
            return v.cpu().numpy()


def main() -> None:
    import torch

    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    options = {sys.argv[i][2:]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
    workspace = arguments[0]
    store_name = options.get("name", workspace)
    device = options.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        torch.set_num_threads(8)
    limit = int(options.get("limit", 0))
    ws, scene = common.open_workspace(workspace)
    context = FrameContext(scene, common.latest_round_file(ws, "tracks3d.npz"))
    sizes = common.image_sizes(scene)
    arch = options.get("arch", "fastreid")
    model = Model(ws, device, options.get("weights"), arch)
    names = VECTORS if arch == "fastreid" else ("plain", "noother")
    if "only" in options:  # e.g. --only plain,noother: two forward passes, no pooled variants
        names = tuple(name for name in names if name in options["only"].split(","))
    target = common.SCRATCH / "emb" / options.get("out", store_name)
    target.mkdir(parents=True, exist_ok=True)
    batch = 128 if device == "cuda" else 16
    for camera in scene.cameras:
        if not (common.SCRATCH / "crops" / store_name / f"{camera.camera}.npz").is_file():
            continue
        store = common.CropStore(common.SCRATCH / "crops" / store_name, camera.camera)
        rows = store.rows[:limit] if limit else store.rows
        out = {name: np.zeros((len(rows), 2048 if arch == "fastreid" else 256), np.float16) for name in names}
        area = {name: np.zeros(len(rows), np.float32) for name in ("upper", "lower", "own")}
        valid = np.zeros(len(rows), bool)
        started, prep_s, model_s = time.time(), 0.0, 0.0
        for start in range(0, len(rows), batch):
            t0 = time.time()
            items, index = [], []
            for i in range(start, min(start + batch, len(rows))):
                image, geometry = store.image(rows[i])
                me, others = context.people(camera.index, int(rows[i]))
                item = prepare(image, geometry, me, others, sizes[camera.index])
                if item is not None:
                    items.append(item), index.append(i)
            prep_s += time.time() - t0
            if not items:
                continue
            t0 = time.time()
            index = np.array(index)
            if arch != "fastreid":
                for name in names:
                    out[name][index] = model.whole(np.stack([item[name] for item in items]))
                valid[index] = True
                model_s += time.time() - t0
                continue
            fmap = model.maps(np.stack([item["plain"] for item in items]))
            out["plain"][index] = model.pooled(fmap)
            for name in ("own", "noother", "upper", "lower"):
                weights = np.stack([item[f"w_{name}"] for item in items])
                if f"pool_{name}" in names:
                    out[f"pool_{name}"][index] = model.pooled(fmap, weights)
                if name in area:
                    area[name][index] = weights.sum(axis=(1, 2))
            area["own"][index] = np.stack([item["w_own"] for item in items]).sum(axis=(1, 2))
            for name in ("own", "noother"):
                if name in names:
                    out[name][index] = model.pooled(model.maps(np.stack([item[name] for item in items])))
            valid[index] = True
            model_s += time.time() - t0
        np.savez(target / f"{camera.camera}.tmp.npz", rows=rows[valid], area_upper=area["upper"][valid], area_lower=area["lower"][valid],
                 area_own=area["own"][valid], **{name: value[valid] for name, value in out.items()})
        (target / f"{camera.camera}.tmp.npz").replace(target / f"{camera.camera}.npz")
        print(f"{camera.camera}: {int(valid.sum())} crops in {time.time() - started:.0f} s (prepare {prep_s:.0f} s, model {model_s:.0f} s, "
              f"{device})", flush=True)


if __name__ == "__main__":
    main()

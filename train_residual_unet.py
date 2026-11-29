"""
Residual U-Net for single-image reflection removal (OpenRR-1k / NTIRE 2025 SIRR).

The network predicts a *correction* R(x). The clean image is  y_hat = clamp(x + R(x), 0, 1).
The final conv layer starts at zero, so at step 0 the model outputs the input unchanged
(identity), and training only has to learn what needs to be removed.

    --mode residual  (default)  y_hat = x + unet(x)
    --mode direct               y_hat = sigmoid(unet(x))   # for comparison with your direct model

Expected data layout (folders are found automatically inside --data_root):
    <data_root>/train_800/.../<input folder>/*.png|jpg
    <data_root>/train_800/.../<gt folder>/*.png|jpg     (same filenames / stems)
    <data_root>/val_100/...
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
INPUT_NAMES = ("input", "blended", "blend", "mixture", "mix", "reflection", "m", "i")
GT_NAMES = ("gt", "target", "transmission", "transmission_layer", "clean", "label", "t")


# ----------------------------------------------------------------------------- data
def find_pairs(split_dir: Path):
    """Find (input, gt) image pairs under split_dir by matching folder names and file stems."""
    dirs = [d for d in split_dir.rglob("*") if d.is_dir()] + [split_dir]
    inp_dirs = [d for d in dirs if d.name.lower() in INPUT_NAMES]
    gt_dirs = [d for d in dirs if d.name.lower() in GT_NAMES]
    pairs = []
    for idir in inp_dirs:
        # prefer a GT folder that is a sibling of the input folder
        siblings = [g for g in gt_dirs if g.parent == idir.parent] or gt_dirs
        gt_files = {}
        for g in siblings:
            for f in g.iterdir():
                if f.suffix.lower() in IMG_EXT:
                    gt_files[f.stem] = f
        for f in sorted(idir.iterdir()):
            if f.suffix.lower() in IMG_EXT and f.stem in gt_files:
                pairs.append((f, gt_files[f.stem]))
    if not pairs:
        tree = sorted({str(d.relative_to(split_dir)) for d in dirs})[:30]
        raise RuntimeError(f"No input/GT pairs found in {split_dir}. Folders seen: {tree}")
    return pairs


def load_rgb(path, max_side):
    im = Image.open(path).convert("RGB")
    if max_side and max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


class PairDataset(torch.utils.data.Dataset):
    """Pre-loads (optionally downscaled) uint8 images into RAM; returns random aligned crops."""

    def __init__(self, pairs, max_side, crop=None, augment=False, repeat=1):
        self.crop, self.augment, self.repeat = crop, augment, repeat
        self.data = []
        for ip, gp in pairs:
            x, y = load_rgb(ip, max_side), load_rgb(gp, max_side)
            if x.shape != y.shape:  # rare size mismatch: resize GT to input size
                y = np.asarray(Image.fromarray(y).resize((x.shape[1], x.shape[0]), Image.BICUBIC))
            if crop and min(x.shape[:2]) < crop:  # very wide/tall image: upscale so a full crop fits
                s = crop / min(x.shape[:2])
                size = (math.ceil(x.shape[1] * s), math.ceil(x.shape[0] * s))
                x, y = (np.asarray(Image.fromarray(a).resize(size, Image.BICUBIC)) for a in (x, y))
            self.data.append((x, y))

    def __len__(self):
        return len(self.data) * self.repeat

    def __getitem__(self, i):
        x, y = self.data[i % len(self.data)]
        if self.crop:
            h, w = x.shape[:2]
            c = min(self.crop, h, w)
            t, l = random.randint(0, h - c), random.randint(0, w - c)
            x, y = x[t:t + c, l:l + c], y[t:t + c, l:l + c]
        if self.augment:
            if random.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            if random.random() < 0.5:
                x, y = x[::-1], y[::-1]
        to_t = lambda a: torch.from_numpy(np.array(a)).permute(2, 0, 1).float() / 255.0
        return to_t(x), to_t(y)


# ----------------------------------------------------------------------------- model
def make_norm(kind, c):
    # "bn" = BatchNorm (v1). "gn" = GroupNorm: same behaviour in training and on full test images.
    return nn.BatchNorm2d(c) if kind == "bn" else nn.GroupNorm(8, c)


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout, norm="bn"):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1), make_norm(norm, cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), make_norm(norm, cout), nn.ReLU(inplace=True),
        )


class GlobalContext(nn.Module):
    """Adds an image-wide summary (mean-pooled features -> MLP) to every bottleneck position."""

    def __init__(self, c):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(c, c), nn.ReLU(inplace=True), nn.Linear(c, c))

    def forward(self, z):
        return z + self.mlp(z.mean((2, 3)))[:, :, None, None]


class UNet(nn.Module):
    """Plain U-Net with skip connections (concat). v1: depth 4, BatchNorm, no global context."""

    def __init__(self, base=32, depth=4, mode="residual", norm="bn", global_ctx=False, max_ch=10**9):
        super().__init__()
        self.mode = mode
        ch = [min(base * 2 ** i, max_ch) for i in range(depth + 1)]
        self.inc = DoubleConv(3, ch[0], norm)
        self.downs = nn.ModuleList([DoubleConv(ch[i], ch[i + 1], norm) for i in range(depth)])
        self.gctx = GlobalContext(ch[-1]) if global_ctx else nn.Identity()
        self.ups = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([DoubleConv(ch[i] * 2, ch[i], norm) for i in reversed(range(depth))])
        self.out = nn.Conv2d(ch[0], 3, 1)
        if mode == "residual":  # start as identity: correction = 0
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        self.factor = 2 ** depth

    def forward(self, x):
        h, w = x.shape[-2:]
        ph, pw = (-h) % self.factor, (-w) % self.factor
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        feats = [self.inc(xp)]
        for d in self.downs:
            feats.append(d(F.max_pool2d(feats[-1], 2)))
        z = self.gctx(feats.pop())
        for up, dec in zip(self.ups, self.dec):
            z = dec(torch.cat([up(z), feats.pop()], dim=1))
        z = self.out(z)[..., :h, :w]
        if self.mode == "residual":
            return (x + z).clamp(0, 1), z  # final image, predicted correction
        out = torch.sigmoid(z)
        return out, out - x


# ----------------------------------------------------------------------------- metrics
def psnr(a, b):
    mse = F.mse_loss(a, b, reduction="none").flatten(1).mean(1)
    return (10 * torch.log10(1.0 / mse.clamp_min(1e-10))).mean().item()


def ssim_map(a, b, win=11):
    g = torch.exp(-((torch.arange(win, device=a.device) - win // 2) ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum())
    k = (g[:, None] * g[None, :]).expand(3, 1, win, win)
    f = lambda t: F.conv2d(t, k, groups=3)
    mu_a, mu_b = f(a), f(b)
    sa, sb, sab = f(a * a) - mu_a ** 2, f(b * b) - mu_b ** 2, f(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (sa + sb + c2))


def ssim(a, b):
    return ssim_map(a, b).mean().item()


def build_model(a):
    """Rebuild a model from saved args (v1 checkpoints lack the v2 keys -> v1 defaults)."""
    return UNet(a["base"], depth=a.get("depth", 4), mode=a["mode"], norm=a.get("norm", "bn"),
                global_ctx=a.get("global_ctx", False), max_ch=a.get("max_ch") or 10**9)


def predict(model, x, infer_max_side=0):
    """Run the model. With infer_max_side, the model runs on a downscaled copy (the scale it was trained at);
    in residual mode the correction is upsampled and added to the full-size input."""
    h, w = x.shape[-2:]
    if not infer_max_side or max(h, w) <= infer_max_side:
        return model(x)
    s = infer_max_side / max(h, w)
    xs = F.interpolate(x, size=(round(h * s), round(w * s)), mode="bilinear", align_corners=False, antialias=True)
    _, corr = model(xs)
    corr = F.interpolate(corr.float(), size=(h, w), mode="bilinear", align_corners=False)
    return (x + corr).clamp(0, 1), corr


def loss_fn(pred, x, y, a):
    """v1: plain L1. v2 adds: weighting of reflection pixels, an edge (gradient) term, and an SSIM term."""
    w = 1.0
    if a.refl_weight > 0:  # pixels where input != GT (the reflection) count up to (1 + refl_weight) times
        w = 1 + a.refl_weight * ((x - y).abs().mean(1, keepdim=True) / 0.1).clamp(0, 1)
    loss = (w * (pred - y).abs()).mean()
    if a.w_grad > 0:
        dx = lambda t: t[..., :, 1:] - t[..., :, :-1]
        dy = lambda t: t[..., 1:, :] - t[..., :-1, :]
        loss = loss + a.w_grad * (F.l1_loss(dx(pred), dx(y)) + F.l1_loss(dy(pred), dy(y)))
    if a.w_ssim > 0:
        loss = loss + a.w_ssim * (1 - ssim_map(pred, y).mean())
    return loss


@torch.no_grad()
def evaluate(model, ds, device, save_dir=None, n_save=6, infer_max_side=0):
    model.eval()
    tot = {"psnr": 0.0, "ssim": 0.0, "psnr_input": 0.0, "ssim_input": 0.0}
    for i in range(len(ds.data)):
        x, y = ds[i]
        x, y = x[None].to(device), y[None].to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            pred, corr = predict(model, x, infer_max_side)
        pred, corr = pred.float(), corr.float()
        tot["psnr"] += psnr(pred, y); tot["ssim"] += ssim(pred, y)
        tot["psnr_input"] += psnr(x, y); tot["ssim_input"] += ssim(x, y)
        if save_dir is not None and i < n_save:
            vis_corr = (corr * 2 + 0.5).clamp(0, 1)  # correction visualised around mid-grey
            row = torch.cat([x, vis_corr, pred, y], dim=3)[0]
            Image.fromarray((row.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(
                save_dir / f"val_{i:03d}.png")
    model.train()
    return {k: v / len(ds.data) for k, v in tot.items()}


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="data")
    p.add_argument("--train_split", default="train_800")
    p.add_argument("--val_split", default="val_100")
    p.add_argument("--mode", choices=["residual", "direct"], default="residual")
    p.add_argument("--out", default="runs/residual_unet")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--base", type=int, default=32)
    p.add_argument("--train_max_side", type=int, default=1024, help="downscale train images (RAM/speed)")
    p.add_argument("--eval_max_side", type=int, default=768)
    p.add_argument("--repeat", type=int, default=4, help="random crops per image per epoch")
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    # v2 options (defaults reproduce v1)
    p.add_argument("--depth", type=int, default=4, help="U-Net levels; 5 doubles the receptive field")
    p.add_argument("--norm", choices=["bn", "gn"], default="bn")
    p.add_argument("--max_ch", type=int, default=0, help="cap channels per level (0 = no cap)")
    p.add_argument("--global_ctx", action="store_true", help="image-wide context at the bottleneck")
    p.add_argument("--refl_weight", type=float, default=0.0, help="extra loss weight on reflection pixels")
    p.add_argument("--w_grad", type=float, default=0.0, help="edge (gradient) loss weight")
    p.add_argument("--w_ssim", type=float, default=0.0, help="SSIM loss weight")
    p.add_argument("--infer_max_side", type=int, default=0,
                   help="at eval, run the model at this scale and upsample the correction (0 = eval scale)")
    args = p.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out); (out / "samples").mkdir(parents=True, exist_ok=True)
    root = Path(args.data_root)

    tr_pairs, va_pairs = find_pairs(root / args.train_split), find_pairs(root / args.val_split)
    print(f"device={device}  train pairs={len(tr_pairs)}  val pairs={len(va_pairs)}")
    t0 = time.time()
    train_ds = PairDataset(tr_pairs, args.train_max_side, crop=args.crop, augment=True, repeat=args.repeat)
    val_ds = PairDataset(va_pairs, args.eval_max_side)
    print(f"loaded images in {time.time() - t0:.0f}s")
    loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=True,
                                         num_workers=args.workers, pin_memory=device.type == "cuda")

    model = build_model(vars(args)).to(device)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  mode={args.mode}")
    ev = dict(device=device, infer_max_side=args.infer_max_side)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total = args.epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=total, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    m = evaluate(model, val_ds, **ev)
    print(f"[epoch 0] val PSNR {m['psnr']:.2f} SSIM {m['ssim']:.4f} | input-as-output PSNR "
          f"{m['psnr_input']:.2f} SSIM {m['ssim_input']:.4f}")
    history, best = [dict(epoch=0, **m)], -math.inf
    for ep in range(1, args.epochs + 1):
        t0, run = time.time(), 0.0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                pred, _ = model(x)
            loss = loss_fn(pred.float(), x, y, args)  # full precision: SSIM is unstable in fp16
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item()
        msg = f"[epoch {ep}] loss {run / len(loader):.4f}  ({time.time() - t0:.0f}s)"
        if ep % args.eval_every == 0 or ep == args.epochs:
            m = evaluate(model, val_ds, save_dir=out / "samples", **ev)
            history.append(dict(epoch=ep, loss=run / len(loader), **m))
            msg += f"  val PSNR {m['psnr']:.2f} SSIM {m['ssim']:.4f}"
            if m["psnr"] > best:
                best = m["psnr"]
                torch.save({"model": model.state_dict(), "args": vars(args), "epoch": ep, "val": m}, out / "best.pt")
                msg += "  *saved*"
            (out / "history.json").write_text(json.dumps(history, indent=1))
        print(msg, flush=True)
    torch.save({"model": model.state_dict(), "args": vars(args), "epoch": args.epochs}, out / "last.pt")
    print(f"done. best val PSNR {best:.2f}. samples (input | correction | output | GT) in {out / 'samples'}")


if __name__ == "__main__":
    main()

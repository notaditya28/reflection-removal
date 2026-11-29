"""How well does the model remove reflections? Per-image analysis on a held-out split.

For each image:
  - PSNR of input vs GT, and of output vs GT
  - "reflection pixels" = where |input - GT| is large (the visible reflection)
  - share of the reflection error removed there:  1 - err(output) / err(input)
  - error added in clean areas (where input was already ~= GT)
Saves strips (input | output | GT | error-before | error-after) for the best and worst cases.

Usage: python analyze_removal.py runs/residual_unet/best.pt --out runs/analysis_residual
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from train_residual_unet import PairDataset, build_model, find_pairs, predict, psnr, ssim


def to_img(t):
    return (t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--data_root", default="data")
    p.add_argument("--split", default="test_100")
    p.add_argument("--eval_max_side", type=int, default=768)
    p.add_argument("--thresh", type=float, default=0.08, help="|input-GT| (0-1, mean over RGB) marking reflection")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = find_pairs(Path(args.data_root) / args.split)
    ds = PairDataset(pairs, args.eval_max_side)
    st = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_model(st["args"]).to(device).eval()
    model.load_state_dict(st["model"])
    infer = st["args"].get("infer_max_side", 0)
    run_analysis(lambda x: predict(model, x, infer)[0], pairs, ds, Path(args.out), args.thresh, device)


@torch.no_grad()
def run_analysis(pred_fn, pairs, ds, out, thresh=0.08, device="cuda"):
    """pred_fn: (1,3,H,W) input in [0,1] -> (1,3,H,W) clean estimate in [0,1]. Works for any model."""
    out.mkdir(parents=True, exist_ok=True)
    rows, keep = [], {}
    for i in range(len(ds.data)):
        x, y = (t[None].to(device) for t in ds[i])
        pred = pred_fn(x).float().clamp(0, 1)
        e_in = (x - y).abs().mean(1)[0]        # HxW
        e_out = (pred - y).abs().mean(1)[0]
        refl = e_in > thresh
        clean = e_in < 0.02
        r = dict(name=pairs[i][0].name,
                 psnr_in=psnr(x, y), psnr_out=psnr(pred, y), ssim_in=ssim(x, y), ssim_out=ssim(pred, y),
                 refl_frac=refl.float().mean().item(),
                 refl_removed=(1 - e_out[refl].mean() / e_in[refl].mean()).item() if refl.any() else float("nan"),
                 clean_err_added=(e_out[clean].mean() - e_in[clean].mean()).item() * 255 if clean.any() else 0.0)
        r["gain"] = r["psnr_out"] - r["psnr_in"]
        rows.append(r)
        keep[i] = tuple(t.cpu() for t in (x[0], pred[0], y[0], e_in, e_out))

    gains = np.array([r["gain"] for r in rows])
    rem = np.array([r["refl_removed"] for r in rows if not np.isnan(r["refl_removed"])])
    summary = dict(
        n=len(rows), psnr=float(np.mean([r["psnr_out"] for r in rows])), ssim=float(np.mean([r["ssim_out"] for r in rows])),
        psnr_input=float(np.mean([r["psnr_in"] for r in rows])), ssim_input=float(np.mean([r["ssim_in"] for r in rows])),
        mean_gain_db=float(gains.mean()), median_gain_db=float(np.median(gains)),
        improved=int((gains > 0.1).sum()), unchanged=int((np.abs(gains) <= 0.1).sum()), worse=int((gains < -0.1).sum()),
        mean_reflection_error_removed=float(rem.mean()), median_reflection_error_removed=float(np.median(rem)),
        mean_reflection_area=float(np.mean([r["refl_frac"] for r in rows])),
        mean_clean_err_added_8bit=float(np.mean([r["clean_err_added"] for r in rows])))
    print(json.dumps(summary, indent=1))

    order = np.argsort(gains)
    picks = {"worst": order[:4], "best": order[-4:][::-1], "median": order[len(order) // 2 - 2: len(order) // 2 + 2]}
    for tag, idx in picks.items():
        for k, i in enumerate(idx):
            x, pred, y, e_in, e_out = keep[int(i)]
            heat = lambda e: (e.clamp(0, 0.3) / 0.3)[None].expand(3, -1, -1)
            strip = torch.cat([x, pred, y, heat(e_in), heat(e_out)], dim=2)
            Image.fromarray(to_img(strip)).save(out / f"{tag}_{k}_{rows[int(i)]['name']}.png")
    rows.sort(key=lambda r: r["gain"])
    (out / "per_image.json").write_text(json.dumps(dict(summary=summary, images=rows), indent=1))
    print("worst 5:", [(r["name"], round(r["gain"], 2), round(r["refl_removed"], 2)) for r in rows[:5]])
    print("best 5:", [(r["name"], round(r["gain"], 2), round(r["refl_removed"], 2)) for r in rows[-5:]])
    return summary


if __name__ == "__main__":
    main()

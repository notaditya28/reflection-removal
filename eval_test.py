"""Score trained checkpoints on a held-out split (default: data/test_100).

Usage:  python eval_test.py runs/residual_unet/best.pt runs/direct_unet/best.pt
"""
import argparse
import json
from pathlib import Path

import torch

from train_residual_unet import PairDataset, build_model, evaluate, find_pairs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--data_root", default="data")
    p.add_argument("--split", default="test_100")
    p.add_argument("--eval_max_side", type=int, default=768, help="same as training-time validation")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = PairDataset(find_pairs(Path(args.data_root) / args.split), args.eval_max_side)
    print(f"{args.split}: {len(ds.data)} pairs, device={device}")

    results = {}
    for ck in args.checkpoints:
        state = torch.load(ck, map_location=device, weights_only=False)
        a = state["args"]
        model = build_model(a).to(device)
        model.load_state_dict(state["model"])
        save_dir = Path(ck).parent / f"{args.split}_samples"
        save_dir.mkdir(exist_ok=True)
        m = evaluate(model, ds, device, save_dir=save_dir, infer_max_side=a.get("infer_max_side", 0))
        results[ck] = dict(mode=a["mode"], epoch=state["epoch"], **m)
        print(f"{a['mode']:>8} (epoch {state['epoch']}): PSNR {m['psnr']:.2f}  SSIM {m['ssim']:.4f}   "
              f"[input unchanged: PSNR {m['psnr_input']:.2f}  SSIM {m['ssim_input']:.4f}]")
    Path("runs", f"{args.split}_results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

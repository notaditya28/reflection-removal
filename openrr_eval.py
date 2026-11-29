"""
Evaluate the OpenRR-1k authors' RDNet+RRNet (reflection Detection net -> reflection Removal net)
on our test split, with the same images, scale and metrics as the U-Nets (analyze_removal.run_analysis).

Code:    ./OpenRR-1k/RDNetRRNetModels   (https://github.com/caijie0620/OpenRR-1k, unmodified)
Weights: ./RDNet/pretrained/            (Hugging Face qiuzhangTiTi/OpenRR-1k, checkpoints/RDNetRRNetModels/weights)
  S1 = RR.pth + RD.pth                         (pretrained elsewhere, not trained on OpenRR-1k)
  S2 = RR_ft195-clean.pth + RD_ft195-clean.pth (fine-tuned on OpenRR-1k)

Usage:
  python openrr_eval.py --strategy S2 --out runs/rdrr_S2
"""
import argparse
import sys
import types
from pathlib import Path

import torch

from analyze_removal import run_analysis
from train_residual_unet import PairDataset, find_pairs, psnr

ROOT = Path(__file__).resolve().parent
WEIGHTS = {"S1": ("RR.pth", "RD.pth"), "S2": ("RR_ft195-clean.pth", "RD_ft195-clean.pth")}


def build(strategy, weights_dir, device):
    sys.path.insert(0, str(ROOT / "OpenRR-1k"))
    for name in ("cv2", "matplotlib", "matplotlib.pyplot"):  # only used by debug-plot helpers in network_RefDet.py
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)
    if "matplotlib" in sys.modules and not hasattr(sys.modules["matplotlib"], "pyplot"):
        sys.modules["matplotlib"].pyplot = sys.modules["matplotlib.pyplot"]
    from RDNetRRNetModels.NAFNet_arch import NAFNet_wDetHead
    from RDNetRRNetModels.network_RefDet import RefDet

    # same constructor arguments as OpenRR-1k/new_eval.py; use_pretrained=False avoids downloading ImageNet
    # EfficientNet weights - the checkpoint contains the trained backbone and is loaded strictly below
    net = NAFNet_wDetHead(img_channel=3, width=32, middle_blk_num=1, enc_blk_nums=[1, 1, 1, 28],
                          dec_blk_nums=[1, 1, 1, 1], concat=True)
    det = RefDet(backbone="efficientnet-b3", proj_planes=16, pred_planes=32, use_pretrained=False)
    rr, rd = WEIGHTS[strategy]
    for label, model, f in (("RRNet (removal)", net, rr), ("RDNet (detection)", det, rd)):
        sd = torch.load(Path(weights_dir) / f, map_location="cpu", weights_only=True)  # tensors only, no code run
        model.load_state_dict(sd, strict=True)
        print(f"{label}: {f} loaded strictly, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")
    return net.to(device).eval(), det.to(device).eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--strategy", choices=["S1", "S2"], required=True)
    p.add_argument("--weights_dir", default="RDNet/pretrained")
    p.add_argument("--out", required=True)
    p.add_argument("--data_root", default="data")
    p.add_argument("--split", default="test_100")
    p.add_argument("--eval_max_side", type=int, default=768, help="same as the U-Net evaluation")
    args = p.parse_args()

    device = torch.device("cuda")
    net, det = build(args.strategy, args.weights_dir, device)

    @torch.no_grad()
    def predict(x):
        # new_eval.py resizes images to a multiple of 16; we reflect-pad instead and crop back,
        # so the output stays pixel-aligned with the ground truth
        h, w = x.shape[-2:]
        xp = torch.nn.functional.pad(x, (0, (-w) % 16, 0, (-h) % 16), mode="reflect")
        out = net(xp, det(xp))      # as new_eval.py: outputs, *_ = net(inputs, net_Det(inputs))
        out = out[0] if isinstance(out, (tuple, list)) else out
        return out[..., :h, :w].clamp(0, 1)

    pairs = find_pairs(Path(args.data_root) / args.split)
    ds = PairDataset(pairs, args.eval_max_side)
    x, y = (t[None].to(device) for t in ds[0])
    print(f"check {pairs[0][0].name}: input {psnr(x, y):.2f} dB -> output {psnr(predict(x), y):.2f} dB")
    run_analysis(predict, pairs, ds, Path(args.out), device=device)
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    main()

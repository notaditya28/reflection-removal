# reflection-removal

Single-image reflection removal on the [OpenRR-1k / NTIRE 2025 SIRR](https://huggingface.co/datasets/qiuzhangTiTi/OpenRR-1k) dataset
(800 train / 100 val / 100 test real photo pairs). It compares:

- a **U-Net that predicts the clean image directly**,
- a **residual U-Net that predicts a correction** that is added to the input (`output = input + correction`), in two versions,
- the dataset authors' pretrained **RDNet+RRNet** (reflection detection → reflection removal) as a reference.

**Trained U-Net weights:** [blackhog28/reflection-removal-unet](https://huggingface.co/blackhog28/reflection-removal-unet)
on Hugging Face (v1, v2 and direct), with an `inference.py` that cleans a single photo. Non-commercial use only
(CC BY-NC-SA 4.0, same as the dataset).

## Results (test set, 100 unseen images, scored at max 768 px)

| Model | Params | PSNR (dB) | SSIM | Reflection error removed (mean / median) | Images improved / worse |
|---|---|---|---|---|---|
| Input returned unchanged | — | 26.29 | 0.9404 | — | — |
| U-Net, direct prediction | 7.8M | 26.39 | 0.9330 | 10% / 9% | 55 / 32 |
| **Residual U-Net v1** | 7.8M | **27.49** | **0.9506** | 18% / 12% | 82 / 16 |
| Residual U-Net v2 | 8.5M | 27.29 | 0.9483 | 23% / 16% | 74 / 21 |
| RDNet+RRNet, original weights (S1) | 28M | 25.88 | 0.9362 | 36% / 35% | 63 / 35 |
| RDNet+RRNet, fine-tuned on OpenRR-1k (S2) | 28M | 30.45 | 0.9632 | 54% / 56% | 92 / 8 |

"Reflection error removed" is measured only on reflection pixels (where |input − ground truth| > 0.08), as
`1 − error(output) / error(input)`. It shows how much of the visible reflection is actually removed, which whole-image
PSNR hides (~87% of pixels are already correct in the input).

Takeaways:

- **Predicting a correction beats predicting the image** with the same network and training (+1.1 dB). The direct
  model has to rebuild the whole scene and loses detail; it ends up worse than the input on SSIM.
- **The U-Nets trained from scratch on 800 images mostly fix global haze and tone** and remove only ~20% of the
  reflection structure. v2 removes more reflection but fails badly on two images, which lowers its average.
- **The pretrained, fine-tuned RDNet+RRNet removes ~3× more reflection.** All models share one failure mode: on an
  almost reflection-free photo they still "correct" it and can add artifacts to flat sky.
- RDNet+RRNet S2 scores +5.2 dB on 100 training images, +3.2 dB on validation and +4.2 dB on test; test behaves like
  validation, so there is no sign the fine-tuned weights saw the test images.

Per-image numbers are in `runs/*/per_image.json`, training curves in `runs/*/history.json` and `runs/*.log`.

## Models

Both residual U-Nets output `clamp(input + correction, 0, 1)`. The last 1×1 conv is zero-initialised, so the untrained
model returns its input unchanged.

```
input ─────────────────────────────────────────────────────────┐
  [DoubleConv] ───────── skip (concat) ─────────► [DoubleConv] → 1×1 conv → correction ─(+)→ output
  │ maxpool                                          ↑ upconv
  ...            4 levels (v1) / 5 levels (v2)       ...
  [DoubleConv] ── bottleneck (v2: + global context) ─┘
DoubleConv = (3×3 conv → norm → ReLU) × 2
```

| | v1 | v2 |
|---|---|---|
| Levels / channels | 4 / 32-64-128-256-512 | 5 / 32-64-128-256-256-256 |
| Normalisation | BatchNorm | GroupNorm (8 groups) |
| Global context | — | mean-pooled bottleneck features → 2-layer MLP → added back |
| Training scale | images ≤1024 px, 256 px crops | images ≤512 px, 384 px crops |
| Loss | L1 | L1 with reflection pixels weighted up to 5× + gradient L1 + 0.2·(1 − SSIM) |
| Inference | at 768 px | at 512 px, correction upsampled and added to the 768 px input |
| Training | 100 epochs, AdamW, one-cycle LR 2e-4, batch 8 | 90 epochs, same optimiser |

The direct model is v1 with `--mode direct` (`output = sigmoid(U-Net(input))`).

## Reproduce

1. Install PyTorch with CUDA, then `pip install -r requirements.txt`.
2. Accept the dataset terms on Hugging Face, download `train_800.zip`, `val_100.zip` and `test_100.zip`, and extract
   them so you have `data/train_800`, `data/val_100`, `data/test_100`, each with `blended/` and `transmission_layer/`.
3. Train and score:

```bash
# v1 residual U-Net
python train_residual_unet.py --out runs/residual_unet
# direct-prediction U-Net
python train_residual_unet.py --mode direct --out runs/direct_unet
# v2 residual U-Net
python train_residual_unet.py --out runs/residual_unet_v2 --epochs 90 --repeat 2 --depth 5 --max_ch 256 \
    --norm gn --global_ctx --refl_weight 4 --w_grad 1 --w_ssim 0.2 \
    --train_max_side 512 --crop 384 --infer_max_side 512

python eval_test.py runs/residual_unet/best.pt runs/residual_unet_v2/best.pt runs/direct_unet/best.pt
python analyze_removal.py runs/residual_unet/best.pt --out runs/analysis_residual
```

### RDNet+RRNet baseline

Clone the dataset authors' code next to this repo's scripts and download their weights from the Hugging Face repo
(`checkpoints/RDNetRRNetModels/weights/`: `RD.pth`, `RR.pth`, `RD_ft195-clean.pth`, `RR_ft195-clean.pth`):

```bash
git clone https://github.com/caijie0620/OpenRR-1k.git OpenRR-1k
python openrr_eval.py --strategy S2 --weights_dir <folder with the .pth files> --out runs/rdrr_S2
python make_gallery.py   # runs/gallery/index.html: before/after slider, input | U-Net v1 | RDNet+RRNet | ground truth
```

`openrr_eval.py` builds the networks exactly as the authors' `new_eval.py`, but reflect-pads to a multiple of 16
instead of resizing, so outputs stay pixel-aligned with the ground truth.

## Files

| File | Purpose |
|---|---|
| `train_residual_unet.py` | U-Net models (v1, v2, direct), data loading, losses, training loop |
| `eval_test.py` | PSNR/SSIM of checkpoints on the test split |
| `analyze_removal.py` | Per-image analysis: reflection error removed, best/worst cases, error maps |
| `openrr_eval.py` | Scores the OpenRR-1k RDNet+RRNet weights with the same metrics |
| `make_gallery.py` | Self-contained before/after HTML gallery |

## Credits and licences

- Dataset and RDNet+RRNet weights: OpenRR-1k (Yang et al., ICIP 2025; NTIRE 2025 SIRR challenge, CVPR Workshops 2025),
  [CC BY-NC-SA 4.0](https://huggingface.co/datasets/qiuzhangTiTi/OpenRR-1k). The dataset, the weights and any images
  derived from it are not included here.
- RDNet+RRNet code: [caijie0620/OpenRR-1k](https://github.com/caijie0620/OpenRR-1k).

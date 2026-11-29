"""
Build a local before/after gallery: input | U-Net v1 | RDNet+RRNet (S2) | ground truth, for a spread of
test images (best to worst for RDNet+RRNet), with a drag slider for input vs RDNet+RRNet.

Usage: python make_gallery.py           -> runs/gallery/index.html
"""
import base64
import html
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from openrr_eval import build
from train_residual_unet import PairDataset, build_model, find_pairs, predict, psnr

OUT = Path("runs/gallery")
PERCENTILES = [99, 96, 85, 70, 50, 35, 20, 5, 0]  # positions in RDNet+RRNet's ranking (99 = its best image)


def save(t, path):
    Image.fromarray((t[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(
        path, quality=90)


@torch.no_grad()
def main():
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    ranked = json.loads(Path("runs/rdrr_S2/per_image.json").read_text())["images"]  # sorted worst -> best
    names = [ranked[round(p / 100 * (len(ranked) - 1))]["name"] for p in PERCENTILES]

    pairs = [pp for pp in find_pairs(Path("data/test_100")) if pp[0].name in names]
    pairs.sort(key=lambda pp: names.index(pp[0].name))
    ds = PairDataset(pairs, 768)

    st = torch.load("runs/residual_unet/best.pt", map_location=device, weights_only=False)
    unet = build_model(st["args"]).to(device).eval()
    unet.load_state_dict(st["model"])
    rr, det = build("S2", "RDNet/pretrained", device)

    def rdrr(x):
        h, w = x.shape[-2:]
        xp = torch.nn.functional.pad(x, (0, (-w) % 16, 0, (-h) % 16), mode="reflect")
        out = rr(xp, det(xp))
        out = out[0] if isinstance(out, (tuple, list)) else out
        return out[..., :h, :w].clamp(0, 1)

    cards = []
    for i, (ip, _) in enumerate(pairs):
        x, y = (t[None].to(device) for t in ds[i])
        u = predict(unet, x)[0].float().clamp(0, 1)
        r = rdrr(x).float()
        stem = ip.stem
        for tag, t in (("input", x), ("unet", u), ("rdnet", r), ("gt", y)):
            save(t, OUT / f"{stem}_{tag}.jpg")
        cards.append(dict(stem=stem, w=x.shape[-1], h=x.shape[-2],
                          p_in=psnr(x, y), p_u=psnr(u, y), p_r=psnr(r, y)))
        print(f"{stem}: input {cards[-1]['p_in']:.2f}  U-Net {cards[-1]['p_u']:.2f}  RDNet+RRNet {cards[-1]['p_r']:.2f}")

    doc = page(cards)
    # embed every image as a data URI so index.html is a single self-contained file (opens anywhere, easy to share)
    for f in sorted(OUT.glob("*.jpg")):
        doc = doc.replace(f'src="{f.name}"', f'src="data:image/jpeg;base64,{base64.b64encode(f.read_bytes()).decode()}"')
    (OUT / "index.html").write_text(doc, encoding="utf-8")
    print(f"wrote {OUT / 'index.html'}")


def page(cards):
    def delta(v, base):
        d = v - base
        cls = "up" if d > 0.1 else "down" if d < -0.1 else "flat"
        return f'<span class="{cls}">{d:+.2f} dB</span>'

    items = []
    for c in cards:
        s = html.escape(c["stem"])
        items.append(f"""
<section class="card">
  <h2>{s}</h2>
  <p class="scores">PSNR vs ground truth: input {c['p_in']:.2f} dB · U-Net v1 {c['p_u']:.2f} ({delta(c['p_u'], c['p_in'])})
     · RDNet+RRNet {c['p_r']:.2f} ({delta(c['p_r'], c['p_in'])})</p>
  <div class="compare" style="aspect-ratio:{c['w']}/{c['h']}">
    <img src="{s}_rdnet.jpg" alt="RDNet+RRNet output">
    <div class="before"><img src="{s}_input.jpg" alt="input with reflection"></div>
    <input type="range" min="0" max="100" value="50" aria-label="Drag to compare input and RDNet+RRNet output">
    <span class="lab l">Input</span><span class="lab r">RDNet+RRNet</span>
  </div>
  <div class="grid">
    <figure><img src="{s}_input.jpg" alt=""><figcaption>Input (with reflection)</figcaption></figure>
    <figure><img src="{s}_unet.jpg" alt=""><figcaption>U-Net v1 (yours)</figcaption></figure>
    <figure><img src="{s}_rdnet.jpg" alt=""><figcaption>RDNet+RRNet (fine-tuned)</figcaption></figure>
    <figure><img src="{s}_gt.jpg" alt=""><figcaption>Ground truth</figcaption></figure>
  </div>
</section>""")

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reflection removal: before and after</title>
<style>
  :root {{ color-scheme: light dark; --bg:#f7f7f5; --fg:#1d1d1b; --muted:#6b6b66; --card:#fff; --line:#e3e2de;
          --up:#1a7f37; --down:#c0362c; }}
  @media (prefers-color-scheme: dark) {{ :root {{ --bg:#161615; --fg:#ecebe7; --muted:#a3a29c; --card:#1f1f1d;
          --line:#33322f; --up:#4ac26b; --down:#ff7b72; }} }}
  * {{ box-sizing:border-box }}
  body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif }}
  main {{ max-width:1100px; margin:0 auto; padding:32px 20px 64px }}
  h1 {{ font-size:24px; margin:0 0 6px }}
  .lead {{ color:var(--muted); margin:0 0 28px; max-width:75ch }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:18px; margin:0 0 28px }}
  h2 {{ font-size:16px; margin:0 0 2px }}
  .scores {{ color:var(--muted); margin:0 0 12px; font-size:13.5px; font-variant-numeric:tabular-nums }}
  .up {{ color:var(--up); font-weight:600 }} .down {{ color:var(--down); font-weight:600 }} .flat {{ color:var(--muted) }}
  .compare {{ position:relative; width:100%; max-height:70vh; margin:0 auto 14px; overflow:hidden; border-radius:6px;
              background:#000; user-select:none }}
  .compare img {{ position:absolute; inset:0; width:100%; height:100%; object-fit:contain; display:block }}
  .before {{ position:absolute; inset:0; clip-path:inset(0 50% 0 0) }}
  .compare input {{ position:absolute; inset:0; width:100%; height:100%; margin:0; opacity:0; cursor:ew-resize }}
  .compare::after {{ content:""; position:absolute; top:0; bottom:0; left:var(--pos,50%); width:2px; margin-left:-1px;
                     background:#fff; box-shadow:0 0 4px rgba(0,0,0,.6); pointer-events:none }}
  .lab {{ position:absolute; top:8px; padding:2px 8px; border-radius:4px; font-size:12px; color:#fff;
          background:rgba(0,0,0,.55); pointer-events:none }}
  .lab.l {{ left:8px }} .lab.r {{ right:8px }}
  .grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:8px }}
  @media (max-width:760px) {{ .grid {{ grid-template-columns:repeat(2,1fr) }} }}
  figure {{ margin:0 }} figure img {{ width:100%; display:block; border-radius:4px; cursor:zoom-in }}
  figcaption {{ font-size:12.5px; color:var(--muted); margin-top:3px }}
  dialog {{ border:0; padding:0; background:transparent; max-width:96vw; max-height:96vh }}
  dialog img {{ max-width:96vw; max-height:96vh; display:block }}
  dialog::backdrop {{ background:rgba(0,0,0,.85) }}
</style></head>
<body><main>
<h1>Reflection removal: before and after</h1>
<p class="lead">Test images the models never trained on, at 768&nbsp;px, ordered from RDNet+RRNet's best result to its worst.
Drag across each large image to compare the input with RDNet+RRNet's output. Click any small image to enlarge it.
Scores are PSNR against the ground truth; the change is relative to the untouched input.</p>
{''.join(items)}
</main>
<dialog id="zoom"><img alt=""></dialog>
<script>
  document.querySelectorAll('.compare').forEach(box => {{
    const r = box.querySelector('input'), before = box.querySelector('.before');
    const set = () => {{ before.style.clipPath = `inset(0 ${{100 - r.value}}% 0 0)`; box.style.setProperty('--pos', r.value + '%'); }};
    r.addEventListener('input', set); set();
  }});
  const dlg = document.getElementById('zoom');
  document.querySelectorAll('figure img').forEach(im => im.addEventListener('click', () => {{
    dlg.querySelector('img').src = im.src; dlg.showModal(); }}));
  dlg.addEventListener('click', () => dlg.close());
</script>
</body></html>"""


if __name__ == "__main__":
    main()

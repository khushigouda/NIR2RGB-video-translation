"""
inspect_seq17.py — generate NIR / prediction / ground-truth triplets for seq_17
so you can visually inspect why it underperforms (PSNR=15.74, worst in val set).

Usage:
    python inspect_seq17.py

Outputs to inspect_seq17/<frame_idx>_{nir,pred,gt}.png
"""

import torch
from PIL import Image
import numpy as np
from pathlib import Path

from model import TempNIR2RGBLite
from dataset import _load_image, _to_gray

device = torch.device("cuda")
manifest_root = Path("/home/bs_thesis/FLAIC/FLAIC/iddaw/IDDAW")

# Load best checkpoint (same one used in your final val evaluation)
ckpt = torch.load("runs/full_run/full/best.pt", map_location=device, weights_only=True)
config = ckpt["config"]
model = TempNIR2RGBLite(config).to(device)
model.load_state_dict(ckpt["model"])
model.eval()
model.reset_memory()  # important: new sequence -> fresh memory, matches evaluate() in train.py

# All 6 frames of seq_17, in order, so temporal memory builds up correctly
frame_paths = [
    ("00000000", "train/RAIN/nir/17/00000000_nir.png", "train/RAIN/rgb/17/00000000_rgb.png"),
    ("00000001", "train/RAIN/nir/17/00000001_nir.png", "train/RAIN/rgb/17/00000001_rgb.png"),
    ("00000002", "train/RAIN/nir/17/00000002_nir.png", "train/RAIN/rgb/17/00000002_rgb.png"),
    ("00000003", "train/RAIN/nir/17/00000003_nir.png", "train/RAIN/rgb/17/00000003_rgb.png"),
    ("00000004", "train/RAIN/nir/17/00000004_nir.png", "train/RAIN/rgb/17/00000004_rgb.png"),
    ("00000005", "train/RAIN/nir/17/00000005_nir.png", "train/RAIN/rgb/17/00000005_rgb.png"),
]

out_dir = Path("inspect_seq17")
out_dir.mkdir(exist_ok=True)

with torch.no_grad():
    for idx, nir_rel, rgb_rel in frame_paths:
        nir = _load_image(manifest_root / nir_rel)          # (3,256,256) RGB-loaded
        nir_gray = _to_gray(nir).unsqueeze(0).to(device)     # (1,1,256,256)
        rgb_gt = _load_image(manifest_root / rgb_rel)        # (3,256,256)

        out = model(nir_gray)
        pred = out["y_hat"].clamp(0, 1).squeeze(0).cpu().numpy()  # (3,256,256)
        pred_img = (pred.transpose(1, 2, 0) * 255).astype(np.uint8)

        rgb_gt_img = (rgb_gt.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        nir_img = (nir.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)  # grayscale-as-rgb for viewing

        Image.fromarray(nir_img).save(out_dir / f"{idx}_nir.png")
        Image.fromarray(pred_img).save(out_dir / f"{idx}_pred.png")
        Image.fromarray(rgb_gt_img).save(out_dir / f"{idx}_gt.png")

        # Per-frame PSNR for quick reference while inspecting
        mse = np.mean((pred - rgb_gt.numpy()) ** 2)
        psnr = 10 * np.log10(1.0 / mse) if mse > 0 else float("inf")
        print(f"frame {idx} | PSNR={psnr:.2f}")

print(f"\nAll frames saved to {out_dir}/")
print("Open with: xdg-open inspect_seq17/00000000_pred.png")

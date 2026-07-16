"""
color_cast_analysis.py — measure per-channel (R,G,B) mean and hue difference
between prediction and ground truth, since the saturation_analysis.py result
showed prediction saturation is NOT lower than ground truth (contrary to the
qualitative "washed out" impression). This script checks whether the visual
effect is instead a brightness/value shift or a hue cast.

Usage:
    python color_cast_analysis.py
"""

import numpy as np
from PIL import Image
from pathlib import Path
import colorsys

in_dir = Path("inspect_seq17")
frame_ids = ["00000000", "00000001", "00000002",
             "00000003", "00000004", "00000005"]


def channel_means(img_path: Path):
    img = Image.open(img_path).convert("RGB")
    arr = np.array(img).astype(np.float32) / 255.0
    return arr[..., 0].mean(), arr[..., 1].mean(), arr[..., 2].mean()


def mean_hue_deg(img_path: Path) -> float:
    """Mean hue in degrees [0,360), circular-averaged via vector sum to avoid
    the wraparound issue of naively averaging hue angles."""
    img = Image.open(img_path).convert("RGB")
    arr = np.array(img).astype(np.float32) / 255.0
    h, w, _ = arr.shape

    hues = []
    # Subsample for speed -- every 4th pixel is plenty for a mean estimate
    for y in range(0, h, 4):
        for x in range(0, w, 4):
            r, g, b = arr[y, x]
            hh, _, _ = colorsys.rgb_to_hsv(r, g, b)
            hues.append(hh * 360.0)

    hues = np.array(hues)
    # Circular mean
    sin_sum = np.sin(np.radians(hues)).mean()
    cos_sum = np.cos(np.radians(hues)).mean()
    mean_h = np.degrees(np.arctan2(sin_sum, cos_sum))
    return mean_h % 360.0


print(f"{'frame':<12}{'pred_R':>8}{'pred_G':>8}{'pred_B':>8}{'gt_R':>8}{'gt_G':>8}{'gt_B':>8}")
print("-" * 60)

pred_r_all, pred_g_all, pred_b_all = [], [], []
gt_r_all, gt_g_all, gt_b_all = [], [], []

for fid in frame_ids:
    pred_path = in_dir / f"{fid}_pred.png"
    gt_path = in_dir / f"{fid}_gt.png"
    if not pred_path.exists() or not gt_path.exists():
        continue

    pr, pg, pb = channel_means(pred_path)
    gr, gg, gb = channel_means(gt_path)

    pred_r_all.append(pr); pred_g_all.append(pg); pred_b_all.append(pb)
    gt_r_all.append(gr); gt_g_all.append(gg); gt_b_all.append(gb)

    print(f"{fid:<12}{pr:>8.4f}{pg:>8.4f}{pb:>8.4f}{gr:>8.4f}{gg:>8.4f}{gb:>8.4f}")

print("-" * 60)
print(f"\nMean channel values across all frames:")
print(f"  Prediction:  R={np.mean(pred_r_all):.4f}  G={np.mean(pred_g_all):.4f}  B={np.mean(pred_b_all):.4f}")
print(f"  Ground truth: R={np.mean(gt_r_all):.4f}  G={np.mean(gt_g_all):.4f}  B={np.mean(gt_b_all):.4f}")
print(f"\nDelta (pred - gt):")
print(f"  ΔR={np.mean(pred_r_all)-np.mean(gt_r_all):+.4f}")
print(f"  ΔG={np.mean(pred_g_all)-np.mean(gt_g_all):+.4f}")
print(f"  ΔB={np.mean(pred_b_all)-np.mean(gt_b_all):+.4f}")

def circular_diff_deg(a: float, b: float) -> float:
    """Shortest signed angular difference a-b, wrapped to [-180, 180]."""
    d = (a - b + 180) % 360 - 180
    return d


print(f"\n--- Mean hue (degrees, 0=red, 120=green, 240=blue) ---")
for fid in frame_ids:
    pred_path = in_dir / f"{fid}_pred.png"
    gt_path = in_dir / f"{fid}_gt.png"
    if not pred_path.exists() or not gt_path.exists():
        continue
    ph = mean_hue_deg(pred_path)
    gh = mean_hue_deg(gt_path)
    diff = circular_diff_deg(ph, gh)
    print(f"{fid}: pred_hue={ph:6.1f}°   gt_hue={gh:6.1f}°   diff={diff:+.1f}°  (wrapped)")

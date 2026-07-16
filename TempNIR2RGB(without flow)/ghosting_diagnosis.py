"""
ghosting_diagnosis.py — diagnose ghosting threshold and identify real ghosting frames
with before/after visual context.

Run AFTER test.py has completed. Uses the full model checkpoint.

Usage:
    python ghosting_diagnosis.py
"""

import csv
import math
import torch
import numpy as np
from pathlib import Path
from PIL import Image

from model import TempNIR2RGBLite
from dataset import _load_image, _to_gray
from metrics import FPSTimer

# ── Config ────────────────────────────────────────────────────────────────────
CHECKPOINT     = "runs/full_run/full/best.pt"
MANIFEST       = "/home/bs_thesis/FLAIC/TempNIR2RGB/manifest.csv"
MANIFEST_ROOT  = Path("/home/bs_thesis/FLAIC/FLAIC/iddaw/IDDAW")
OUT_DIR        = Path("ghosting_analysis")
SPLIT          = "test"

# Thresholds to test — we'll print distribution across all of these
PIXEL_CHANGE_THRESHOLD = 0.05   # min GT change to consider a pixel "should have updated"
FRAME_THRESHOLDS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Load model ────────────────────────────────────────────────────────────────
ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
config = ckpt["config"]
model = TempNIR2RGBLite(config).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

# ── Parse manifest ────────────────────────────────────────────────────────────
sequences = {}
with open(MANIFEST, newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row["split"].strip() != SPLIT:
            continue
        sid = row["sequence_id"].strip()
        if sid not in sequences:
            sequences[sid] = {"weather": row["weather"].strip(), "frames": []}
        sequences[sid]["frames"].append({
            "frame_idx": int(row["frame_idx"].strip()),
            "nir_path":  row["nir_path"].strip(),
            "rgb_path":  row["rgb_path"].strip(),
        })

# ── Run inference and collect per-frame ghosting scores ──────────────────────
def compute_ghosting_score(y_hat_t, y_hat_prev, y_t, y_prev, threshold=0.05):
    with torch.no_grad():
        gt_change   = (y_t - y_prev).abs().mean(dim=1, keepdim=True)
        pred_change = (y_hat_t - y_hat_prev).abs().mean(dim=1, keepdim=True)
        mask = (gt_change > threshold).float()
        n = mask.sum()
        if n.item() < 1:
            return float("nan")
        under = torch.clamp(gt_change - pred_change, min=0.0)
        return (under * mask).sum().div(n).item()

all_frame_scores = []   # (seq_id, weather, frame_idx, ghost_score)

print("Running inference on all test sequences...")
with torch.no_grad():
    for sid, info in sequences.items():
        model.reset_memory()
        frames = sorted(info["frames"], key=lambda r: r["frame_idx"])

        prev_y_hat = None
        prev_y     = None

        for frame in frames:
            nir = _load_image(MANIFEST_ROOT / frame["nir_path"])
            rgb = _load_image(MANIFEST_ROOT / frame["rgb_path"])
            nir_t = _to_gray(nir).unsqueeze(0).to(device)
            y_t   = rgb.unsqueeze(0).to(device)

            out    = model(nir_t)
            y_hat  = out["y_hat"].clamp(0, 1)

            if prev_y_hat is not None:
                score = compute_ghosting_score(
                    y_hat, prev_y_hat, y_t, prev_y,
                    threshold=PIXEL_CHANGE_THRESHOLD,
                )
            else:
                score = float("nan")   # first frame has no previous

            all_frame_scores.append({
                "seq_id":    sid,
                "weather":   info["weather"],
                "frame_idx": frame["frame_idx"],
                "nir_path":  frame["nir_path"],
                "rgb_path":  frame["rgb_path"],
                "ghost_score": score,
                "y_hat":     y_hat.cpu(),
                "y_t":       y_t.cpu(),
                "nir_t":     nir_t.cpu(),
            })

            prev_y_hat = y_hat
            prev_y     = y_t

        print(f"  {sid} ({info['weather']}): {len(frames)} frames done")

# ── Print ghosting score distribution ─────────────────────────────────────────
finite_scores = [f["ghost_score"] for f in all_frame_scores if math.isfinite(f["ghost_score"])]
print(f"\n=== Ghosting score distribution (pixel_change_threshold={PIXEL_CHANGE_THRESHOLD}) ===")
print(f"Total frames with score: {len(finite_scores)}")
print(f"Min:    {min(finite_scores):.5f}")
print(f"Max:    {max(finite_scores):.5f}")
print(f"Mean:   {np.mean(finite_scores):.5f}")
print(f"Median: {np.median(finite_scores):.5f}")
print(f"P25:    {np.percentile(finite_scores, 25):.5f}")
print(f"P75:    {np.percentile(finite_scores, 75):.5f}")
print(f"P90:    {np.percentile(finite_scores, 90):.5f}")
print(f"P95:    {np.percentile(finite_scores, 95):.5f}")

print(f"\n=== Ghosting cases at different frame_threshold values ===")
for thresh in FRAME_THRESHOLDS:
    cases = sum(1 for s in finite_scores if s > thresh)
    pct   = cases / len(finite_scores) * 100
    print(f"  frame_threshold={thresh:.3f}: {cases:3d} cases ({pct:.1f}% of frames)")

# ── Find worst ghosting frames ────────────────────────────────────────────────
# Use P90 as the "real ghosting" threshold — top 10% of scores
p90_thresh = np.percentile(finite_scores, 90)
print(f"\n=== Top ghosting frames (score > P90 = {p90_thresh:.5f}) ===")
worst = [f for f in all_frame_scores if math.isfinite(f["ghost_score"]) and f["ghost_score"] > p90_thresh]
worst = sorted(worst, key=lambda f: f["ghost_score"], reverse=True)[:15]

for f in worst:
    print(f"  {f['seq_id']:10s} frame {f['frame_idx']:3d} | weather={f['weather']:10s} | score={f['ghost_score']:.5f}")

# ── Save before/during/after panels for worst ghosting frames ─────────────────
print(f"\nSaving before/during/after panels for top {min(10, len(worst))} ghosting frames...")
OUT_DIR.mkdir(exist_ok=True)

# Build a lookup: (seq_id, frame_idx) -> frame data
frame_lookup = {(f["seq_id"], f["frame_idx"]): f for f in all_frame_scores}

def to_img(tensor):
    """(1,C,H,W) or (1,1,H,W) tensor -> PIL Image"""
    t = tensor.squeeze(0).clamp(0, 1).numpy()
    if t.shape[0] == 1:
        t = np.stack([t[0]] * 3, axis=0)
    return Image.fromarray((t.transpose(1, 2, 0) * 255).astype(np.uint8))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

for rank, frame in enumerate(worst[:10]):
    sid      = frame["seq_id"]
    fidx     = frame["frame_idx"]
    weather  = frame["weather"]
    score    = frame["ghost_score"]

    # Get prev, current, next frames from lookup
    prev_f = frame_lookup.get((sid, fidx - 1))
    curr_f = frame
    next_f = frame_lookup.get((sid, fidx + 1))

    frames_to_show = []
    if prev_f:
        frames_to_show.append(("prev (t-1)", prev_f))
    frames_to_show.append(("ghosted (t)", curr_f))
    if next_f:
        frames_to_show.append(("next (t+1)", next_f))

    n_cols = len(frames_to_show)
    fig, axes = plt.subplots(3, n_cols, figsize=(4 * n_cols, 10))
    if n_cols == 1:
        axes = axes.reshape(3, 1)

    row_labels = ["NIR input", "Predicted RGB", "Ground Truth RGB"]

    for col_idx, (label, fdata) in enumerate(frames_to_show):
        nir_img  = to_img(fdata["nir_t"])
        pred_img = to_img(fdata["y_hat"])
        gt_img   = to_img(fdata["y_t"])

        for row_idx, (img, row_label) in enumerate(zip([nir_img, pred_img, gt_img], row_labels)):
            ax = axes[row_idx][col_idx]
            ax.imshow(np.array(img) if row_idx > 0 else np.array(img.convert("L")), 
                      cmap="gray" if row_idx == 0 else None)
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(f"{label}\nframe {fdata['frame_idx']}", fontsize=9)
            if col_idx == 0:
                ax.set_ylabel(row_label, fontsize=8)

    fig.suptitle(
        f"Rank {rank+1} ghosting | {sid} | weather={weather} | score={score:.5f}",
        fontsize=10, fontweight="bold"
    )
    fig.tight_layout()
    out_path = OUT_DIR / f"rank{rank+1:02d}_{sid}_frame{fidx:03d}.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  Saved: {out_path}")

# ── Save CSV of all frame scores ──────────────────────────────────────────────
csv_path = OUT_DIR / "per_frame_ghosting_scores.csv"
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["seq_id", "weather", "frame_idx", "ghost_score"])
    writer.writeheader()
    for frame in all_frame_scores:
        writer.writerow({
            "seq_id":      frame["seq_id"],
            "weather":     frame["weather"],
            "frame_idx":   frame["frame_idx"],
            "ghost_score": frame["ghost_score"],
        })
print(f"\nPer-frame scores saved to {csv_path}")
print(f"\nDone. All panels saved to {OUT_DIR}/")

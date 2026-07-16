"""
test.py — TempNIR2RGB-Lite: final evaluation / deployment benchmarking pipeline.

This is the counterpart to train.py:

    train.py  → train + validate + save runs/<variant>/best.pt
    test.py   → load best.pt, rebuild the model from its saved config, and run
                the full evaluation + deployment benchmark used in the thesis.

What it does, per checkpoint:
    1. Loads the checkpoint and rebuilds TempNIR2RGBLite from ckpt["config"]
       (so it works for any variant — full / no_gate / no_change / no_align /
       no_wavelet / no_memory — without hardcoding architecture flags here).
    2. Evaluates on the TEST split of the given manifest (not val), sequence
       by sequence, reusing metrics.MetricAccumulator for PSNR / SSIM / LPIPS /
       tLPIPS / ColorDrift / Flicker / WarpingError / FPS. A small subclass
       (ExtendedMetricAccumulator) adds a Ghosting metric on top without
       modifying metrics.py.
    3. Benchmarks deployment cost: steady-state per-frame latency + FPS,
       parameter count, model size on disk, FLOPs (via PTFLOPS, optional),
       peak GPU memory during evaluation, and peak process RAM.
    4. Saves qualitative NIR / Predicted-RGB / GT-RGB panels for a handful of
       test sequences.
    5. Saves PSNR / SSIM / LPIPS histograms (one bar per test sequence).
    6. Writes a per-sequence CSV per variant, and one combined CSV across all
       variants matching the thesis results table (Variant, PSNR, SSIM,
       LPIPS, Flicker Index, TWE, tLPIPS, Color Drift, Ghosting, FPS,
       Latency ms, Model MB, Params M, FLOPs G, GPU Mem, RAM).

Cross-dataset evaluation:
    The script doesn't care what the images come from — it just needs a
    manifest CSV in the same schema dataset.py expects (sequence_id, split,
    weather, scene, nir_path, rgb_path, ... extra columns are ignored). To
    evaluate on RANUS, Pixel-Aligned RGB-NIR Stereo, etc., prepare a manifest
    for that dataset in the same schema and re-run with a different
    --manifest / --manifest-root / --dataset-name. --dataset-name is purely a
    label used for output paths and the CSV's 'dataset' column, so results
    from different datasets don't overwrite each other and can be compared
    side by side.

Usage:
    # Evaluate every variant found under runs/<variant>/best.pt on IDD-AW test
    python test.py --manifest /path/to/manifest.csv --manifest-root /path/to/IDDAW \
        --runs-dir runs --out-dir test_results --dataset-name IDD_AW --device cuda

    # Only a couple of variants
    python test.py --manifest ... --manifest-root ... --runs-dir runs \
        --variants full no_memory --device cuda

    # Cross-dataset: same "full" checkpoint, evaluated on a RANUS manifest
    python test.py --manifest /path/to/ranus_manifest.csv --manifest-root /path/to/RANUS \
        --checkpoint runs/full/best.pt --variant-name full --dataset-name RANUS --device cuda

    # One-off checkpoint outside the runs/<variant>/best.pt convention
    python test.py --manifest ... --manifest-root ... \
        --checkpoint /path/to/some_checkpoint.pt --variant-name my_run
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import platform
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ptflops import get_model_complexity_info
from model import TempNIR2RGBLite
from losses import SSIMLoss, PercLoss
from metrics import MetricAccumulator, FPSTimer, compute_psnr
from dataset import IDDAWSequenceDataset, sequence_collate

ALL_VARIANTS = ["full", "no_gate", "no_change", "no_align", "no_wavelet", "no_memory"]


# ─────────────────────────────────────────────────────────────────────────────
# Device
# ─────────────────────────────────────────────────────────────────────────────

def get_device(name: str) -> torch.device:
    if name == "mps":
        if not torch.backends.mps.is_available():
            print("[warn] MPS requested but not available on this machine, falling back to CPU.")
            return torch.device("cpu")
        return torch.device("mps")
    if name == "cuda":
        if not torch.cuda.is_available():
            print("[warn] CUDA requested but not available on this machine, falling back to CPU.")
            return torch.device("cpu")
        return torch.device("cuda")
    return torch.device("cpu")


def _sync(device: torch.device):
    """Block until pending device work is done, so timing reflects real compute."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        try:
            torch.mps.synchronize()
        except AttributeError:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint loading — rebuild the model purely from what's saved in the ckpt
# ─────────────────────────────────────────────────────────────────────────────

def load_model_from_checkpoint(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device)
    if "config" not in ckpt or "model" not in ckpt:
        raise ValueError(
            f"Checkpoint {ckpt_path} is missing 'config' and/or 'model' keys; "
            "expected the dict format train.py saves via "
            "torch.save({'model': ..., 'config': ..., ...})."
        )
    config = ckpt["config"]
    model = TempNIR2RGBLite(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, config


# ─────────────────────────────────────────────────────────────────────────────
# Ghosting metric
# ─────────────────────────────────────────────────────────────────────────────
#
# Not part of metrics.py because no canonical formula was specified in the
# task doc — this is a documented proxy, not a standard/published metric.
#
# Intuition: "ghosting" is when a pixel's content should have updated (the
# ground-truth RGB changed noticeably from the previous frame) but the
# prediction still resembles the *previous* prediction — i.e. old content is
# still visible ("ghosted") in a region the scene has moved on from.
#
# For pixels where the GT changed by more than `threshold` (mean abs channel
# diff, [0,1] scale), we measure how much *less* the prediction changed than
# the GT did, clamp negative values (over-response isn't ghosting) to zero,
# and average over just those "should have changed" pixels.
#
#   mask       = 1[ mean_c |y_t - y_prev| > threshold ]
#   gt_change  = mean_c |y_t - y_prev|
#   pred_change= mean_c |y_hat_t - y_hat_prev|
#   Ghosting   = mean_{mask=1}( max(0, gt_change - pred_change) )
#
# Lower is better: 0 means the model always updated at least as much as the
# ground truth in regions that actually changed.

def compute_ghosting(
    y_hat_t: torch.Tensor,
    y_hat_prev: torch.Tensor,
    y_t: torch.Tensor,
    y_prev: torch.Tensor,
    threshold: float = 0.05,
) -> float:
    with torch.no_grad():
        gt_change = (y_t - y_prev).abs().mean(dim=1, keepdim=True)      # (B,1,H,W)
        pred_change = (y_hat_t - y_hat_prev).abs().mean(dim=1, keepdim=True)
        mask = (gt_change > threshold).float()
        n = mask.sum()
        if n.item() < 1:
            return float("nan")
        under_response = torch.clamp(gt_change - pred_change, min=0.0)
        return (under_response * mask).sum().div(n).item()

def count_ghosting_cases(
    y_hat_t,
    y_hat_prev,
    y_t,
    y_prev,
    pixel_change_threshold=0.05,
    frame_threshold=0.02,
):
    """
    Count whether the current frame contains noticeable ghosting.

    Parameters
    ----------
    pixel_change_threshold
        Threshold used inside compute_ghosting() to determine which pixels
        are considered to have changed.

    frame_threshold
        Threshold on the final ghosting score above which the entire frame
        is counted as a ghosting case.
    """

    ghost_score = compute_ghosting(
        y_hat_t,
        y_hat_prev,
        y_t,
        y_prev,
        threshold=pixel_change_threshold,
    )

    if math.isnan(ghost_score):
        return 0

    return int(ghost_score > frame_threshold)

class ExtendedMetricAccumulator(MetricAccumulator):
    """
    MetricAccumulator + a Ghosting column, without touching metrics.py.

    Overrides are intentionally thin: update()/finish_sequence()/summary()
    all call the base-class implementation first and just add the Ghosting
    bookkeeping on top, so PSNR/SSIM/LPIPS/tLPIPS/ColorDrift/Flicker/
    WarpingError/FPS accounting is 100% the original MetricAccumulator logic.
    """

    def __init__(self, *args, pixel_change_threshold=0.05, frame_threshold=0.02, **kwargs):
        super().__init__(*args, **kwargs)
        self.pixel_change_threshold = pixel_change_threshold
        self.frame_threshold = frame_threshold
        self._prev_y: torch.Tensor | None = None
        self._ghosting_cases = 0

    def start_sequence(self, sequence_id: str, weather: str = "", scene: str = ""):
        super().start_sequence(sequence_id, weather, scene)
        self._ghosting_cases_sequence = 0
        self._prev_y = None

    def update(self, y_hat: torch.Tensor, y: torch.Tensor, infer_time_sec: float = 0.0):
        prev_y_hat = self._prev_y_hat   # snapshot before the base class overwrites it
        prev_y = self._prev_y
        super().update(y_hat, y, infer_time_sec=infer_time_sec)
        if prev_y_hat is not None and prev_y is not None:
            ghost_case = count_ghosting_cases(y_hat, prev_y_hat, y, prev_y, pixel_change_threshold=self.pixel_change_threshold,frame_threshold=self.frame_threshold)
            self._ghosting_cases += ghost_case
            self._ghosting_cases_sequence += ghost_case

        self._prev_y = y.detach()

    def finish_sequence(self):
        if self._cur_seq_id is None:
            return
        
        super().finish_sequence()
        if self.per_sequence_records:
            self.per_sequence_records[-1]["GhostingCases"] = (self._ghosting_cases_sequence)
    def summary(self) -> dict:
        s = super().summary()
        s["GhostingCases"] = self._ghosting_cases
        return s


# ─────────────────────────────────────────────────────────────────────────────
# Deployment metrics: params, model size, FLOPs, latency/FPS, GPU mem, RAM
# ─────────────────────────────────────────────────────────────────────────────

def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model: torch.nn.Module) -> float:
    """Size of the state_dict as it would be saved to disk, in MB (1e6 bytes)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(buf.getvalue()) / 1e6

def checkpoint_size_mb(checkpoint_path: Path) -> float:
    return checkpoint_path.stat().st_size / (1024 ** 2)





def measure_flops_g(model: torch.nn.Module) -> float:
    """
    Compute FLOPs using ptflops.

    Returns
    -------
    GFLOPs
    """

    model.eval()
    if hasattr(model, "reset_memory"):
      model.reset_memory()

    try:

        macs, params = get_model_complexity_info(
            model,
            (1, 256, 256),
            as_strings=False,
            print_per_layer_stat=False,
            verbose=False,
        )

        return (2.0 * macs) / 1e9

    except Exception as e:

        print(f"[warn] ptflops failed ({e})")

        return float("nan")
    
def measure_ram_mb() -> float:
    """
    Peak resident set size (RSS) of this process so far, in MB.

    Note: this is a process-wide high-water mark (via resource.getrusage), not
    isolated per variant. If you evaluate several variants in one `python
    test.py` invocation, later rows' RAMMB reflects the peak across *all*
    variants evaluated so far in that process, not just that one. For a
    number isolated to a single variant, run it in its own process (use
    --checkpoint / --variant-name for one variant at a time).
    """
    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return ru_maxrss / (1024 * 1024)   # bytes on macOS
    return ru_maxrss / 1024                # KB on Linux


def benchmark_latency(model, x_sample: torch.Tensor, device: torch.device,
                       warmup: int = 10, iters: int = 100):
    """
    Steady-state per-frame latency (ms) and derived FPS.

    Memory is reset once, then the same frame is fed repeatedly so the
    recurrent state reaches a steady size — representative of continuous
    streaming inference on-device rather than a one-off cold start.
    """
    model.eval()
    with torch.no_grad():
        model.reset_memory()
        for _ in range(warmup):
            model(x_sample)
        _sync(device)

        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            model(x_sample)
            _sync(device)
            times.append(time.perf_counter() - t0)

    mean_s = float(np.mean(times)) if times else float("nan")
    fps = (1.0 / mean_s) if mean_s and mean_s > 0 else float("nan")
    return mean_s * 1000.0, fps


# ─────────────────────────────────────────────────────────────────────────────
# Qualitative panels + histograms
# ─────────────────────────────────────────────────────────────────────────────

def pick_qualitative_frames(T: int, n: int) -> list[int]:
    if T <= n:
        return list(range(T))
    idx = np.linspace(0, T - 1, n).round().astype(int)
    return sorted(set(idx.tolist()))


def save_qualitative_panel(x_t, y_hat, y_t, ssim_module, out_dir: Path,
                            seq_id: str, frame_idx: int, weather: str = ""):
    with torch.no_grad():
        psnr = compute_psnr(y_hat, y_t)
        ssim_val = (1.0 - ssim_module(y_hat, y_t).item()) if ssim_module is not None else float("nan")

    nir_np = x_t[0, 0].detach().cpu().numpy()
    pred_np = y_hat[0].detach().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)
    gt_np = y_t[0].detach().cpu().clamp(0, 1).numpy().transpose(1, 2, 0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    axes[0].imshow(nir_np, cmap="gray")
    axes[0].set_title("NIR input")
    axes[0].axis("off")

    axes[1].imshow(pred_np)
    axes[1].set_title(f"Predicted RGB\nPSNR={psnr:.2f} dB  SSIM={ssim_val:.4f}")
    axes[1].axis("off")

    axes[2].imshow(gt_np)
    axes[2].set_title("Ground truth RGB")
    axes[2].axis("off")

    fig.suptitle(f"{seq_id} | frame {frame_idx} | {weather}")
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{seq_id}_frame{frame_idx:05d}.png", dpi=130)
    plt.close(fig)


def save_histograms(per_sequence_records: list[dict], out_dir: Path, variant: str):
    if not per_sequence_records:
        return
    metrics_to_plot = ["PSNR", "SSIM", "LPIPS"]
    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(5 * len(metrics_to_plot), 4))
    if len(metrics_to_plot) == 1:
        axes = [axes]

    for ax, m in zip(axes, metrics_to_plot):
        vals = [r[m] for r in per_sequence_records
                if m in r and isinstance(r[m], (int, float)) and math.isfinite(r[m])]
        if not vals:
            ax.set_title(f"{m} (no data)")
            ax.axis("off")
            continue
        ax.hist(vals, bins=min(20, max(5, len(vals))), color="#4C72B0", edgecolor="black")
        ax.set_title(f"{variant}: {m} per sequence")
        ax.set_xlabel(m)
        ax.set_ylabel("count")

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{variant}_histograms.png", dpi=130)
    plt.close(fig)

def save_ghosting_panel(ghost_frame_data: list[dict], out_dir: Path, variant: str):
    """Save before/during/after panels for frames flagged as ghosting cases."""
    if not ghost_frame_data:
        return
    ghost_dir = out_dir / "ghosting_frames"
    ghost_dir.mkdir(parents=True, exist_ok=True)
    for entry in ghost_frame_data:
        seq_id   = entry["seq_id"]
        frame_t  = entry["frame_t"]
        weather  = entry["weather"]
        score    = entry["score"]
        frames   = entry["frames"]   # list of dicts with keys: label, nir, pred, gt

        n_cols = len(frames)
        fig, axes = plt.subplots(3, n_cols, figsize=(4 * n_cols, 10))
        if n_cols == 1:
            axes = axes.reshape(3, 1)

        row_labels = ["NIR input", "Predicted RGB", "Ground Truth RGB"]
        for col_idx, fdata in enumerate(frames):
            nir_np  = fdata["nir"][0, 0].cpu().numpy()
            pred_np = fdata["pred"][0].cpu().clamp(0,1).numpy().transpose(1,2,0)
            gt_np   = fdata["gt"][0].cpu().clamp(0,1).numpy().transpose(1,2,0)
            for row_idx, (img, cmap) in enumerate([(nir_np,"gray"),(pred_np,None),(gt_np,None)]):
                ax = axes[row_idx][col_idx]
                ax.imshow(img, cmap=cmap)
                ax.axis("off")
                if row_idx == 0:
                    ax.set_title(fdata["label"], fontsize=9)
                if col_idx == 0:
                    ax.set_ylabel(row_labels[row_idx], fontsize=8)

        fig.suptitle(
            f"Ghosting | {seq_id} | frame {frame_t} | {weather} | score={score:.4f}",
            fontsize=10, fontweight="bold"
        )
        fig.tight_layout()
        out_path = ghost_dir / f"{seq_id}_frame{frame_t:03d}_ghosting.png"
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        print(f"  Ghosting panel saved: {out_path}")

def save_temporal_strip(seq_id: str, weather: str, all_frames: list[dict],
                         out_dir: Path, max_frames: int = 10):
    """
    Save a temporal strip showing NIR / Predicted / GT for every frame
    in a sequence (or first max_frames if sequence is long).
    Each column is one timestep. Much more useful than individual panels
    for showing temporal consistency.
    """
    strip_dir = out_dir / "temporal_strips"
    strip_dir.mkdir(parents=True, exist_ok=True)

    frames = all_frames[:max_frames]
    n = len(frames)
    if n == 0:
        return

    fig, axes = plt.subplots(3, n, figsize=(3 * n, 9))
    if n == 1:
        axes = axes.reshape(3, 1)

    row_labels = ["NIR", "Predicted", "GT"]
    for col_idx, fdata in enumerate(frames):
        nir_np  = fdata["nir"][0, 0].cpu().numpy()
        pred_np = fdata["pred"][0].cpu().clamp(0,1).numpy().transpose(1,2,0)
        gt_np   = fdata["gt"][0].cpu().clamp(0,1).numpy().transpose(1,2,0)
        for row_idx, (img, cmap) in enumerate([(nir_np,"gray"),(pred_np,None),(gt_np,None)]):
            ax = axes[row_idx][col_idx]
            ax.imshow(img, cmap=cmap)
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(f"t={fdata['frame_idx']}", fontsize=7)
            if col_idx == 0:
                ax.set_ylabel(row_labels[row_idx], fontsize=8)

    fig.suptitle(f"{seq_id} | {weather} | first {n} frames", fontsize=10)
    fig.tight_layout()
    out_path = strip_dir / f"{seq_id}_temporal_strip.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  Temporal strip: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Per-variant evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_variant(args, variant: str, ckpt_path: Path, device: torch.device):
    print(f"\n{'=' * 70}\n[{args.dataset_name}] Variant: {variant}   (checkpoint: {ckpt_path})\n{'=' * 70}")
 
    model, config = load_model_from_checkpoint(ckpt_path, device)
    n_params = count_params(model)
    print(f"Parameters: {n_params:,}")
 
    test_ds = IDDAWSequenceDataset(
        args.manifest, split=args.split, manifest_root=args.manifest_root,
        clip_len=args.eval_clip_len, deterministic_clip=True,
        weather_filter=args.weather_filter,
    )
    if len(test_ds) == 0:
        print(f"[warn] no sequences found for split='{args.split}' in {args.manifest}; skipping variant '{variant}'.")
        return None
 
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=sequence_collate)
    print(f"Test sequences: {len(test_ds)}")
 
    ssim_module = SSIMLoss().to(device)
    lpips_module = None
    if not args.skip_lpips:
        try:
            lpips_module = PercLoss().to(device)
        except Exception as e:
            print(f"[warn] could not build LPIPS module ({e}); LPIPS/tLPIPS will be reported as nan.")
 
    acc = ExtendedMetricAccumulator(
        ssim_module=ssim_module,
        lpips_module=lpips_module,
        pixel_change_threshold=args.pixel_change_threshold,
        frame_threshold=args.frame_threshold,
    )
 
    out_dir = Path(args.out_dir) / args.dataset_name / variant
    qual_dir = out_dir / "qualitative"
    out_dir.mkdir(parents=True, exist_ok=True)
 
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
 
    ghost_frame_data = []
 
    for seq_idx, batch in enumerate(test_loader):
        nir     = batch["nir"].to(device)
        rgb     = batch["rgb"].to(device)
        T       = nir.shape[0]
        seq_id  = batch["sequence_id"]
        weather = batch["weather"]
 
        model.reset_memory()
        acc.start_sequence(seq_id, weather, batch["scene"])
 
        seq_frames = []
        prev_y_hat = None
 
        for t in range(T):
            x_t = nir[t: t + 1]
            y_t = rgb[t: t + 1]
            with torch.no_grad(), FPSTimer(device) as timer:
                out = model(x_t)
            y_hat = out["y_hat"].clamp(0, 1)
            acc.update(y_hat, y_t, infer_time_sec=timer.elapsed)
 
            seq_frames.append({
                "frame_idx": t,
                "nir":       x_t.cpu(),
                "pred":      y_hat.cpu(),
                "gt":        y_t.cpu(),
            })
 
            if prev_y_hat is not None:
                ghost_score = compute_ghosting(
                    y_hat, prev_y_hat, y_t,
                    seq_frames[-2]["gt"].to(device),
                    threshold=args.pixel_change_threshold,
                )
                if math.isfinite(ghost_score) and ghost_score > args.frame_threshold:
                    context_frames = []
                    if t >= 1:
                        context_frames.append({
                            **seq_frames[t - 1],
                            "label": f"prev (t-1)\nframe {t - 1}",
                        })
                    context_frames.append({
                        **seq_frames[t],
                        "label": f"ghosted (t)\nframe {t}",
                    })
                    if t + 1 < T:
                        ghost_frame_data.append({
                            "seq_id":            seq_id,
                            "weather":           weather,
                            "frame_t":           t,
                            "score":             ghost_score,
                            "frames":            context_frames,
                            "_next_idx":         t + 1,
                            "_seq_frames_ref":   seq_frames,
                        })
                    else:
                        ghost_frame_data.append({
                            "seq_id":  seq_id,
                            "weather": weather,
                            "frame_t": t,
                            "score":   ghost_score,
                            "frames":  context_frames,
                        })
 
            prev_y_hat = y_hat
 
        # Fill in next-frame context now that full sequence is processed
        for entry in ghost_frame_data:
            if "_next_idx" in entry:
                ni  = entry.pop("_next_idx")
                ref = entry.pop("_seq_frames_ref")
                if ni < len(ref):
                    entry["frames"].append({
                        **ref[ni],
                        "label": f"next (t+1)\nframe {ni}",
                    })
 
        acc.finish_sequence()
 
        # Temporal strip — all frames (capped at 12) for every sequence
        if not args.skip_qualitative:
            save_temporal_strip(seq_id, weather, seq_frames, out_dir, max_frames=12)
 
        # Individual panels for first N sequences (existing behaviour)
        if not args.skip_qualitative and seq_idx < args.qualitative_sequences:
            save_frames_set = set(pick_qualitative_frames(T, args.qualitative_frames_per_seq))
            for fdata in seq_frames:
                if fdata["frame_idx"] in save_frames_set:
                    save_qualitative_panel(
                        fdata["nir"].to(device),
                        fdata["pred"].to(device),
                        fdata["gt"].to(device),
                        ssim_module,
                        qual_dir,
                        seq_id,
                        fdata["frame_idx"],
                        weather,
                    )
 
    # Ghosting panels
    if ghost_frame_data:
        print(f"\n  Found {len(ghost_frame_data)} ghosting frame(s) — saving panels...")
        save_ghosting_panel(ghost_frame_data, out_dir, variant)
    else:
        print(f"\n  No ghosting frames detected (threshold={args.frame_threshold})")
 
    summary = acc.summary()
    gpu_mem_mb = (torch.cuda.max_memory_allocated(device) / 1e6) if device.type == "cuda" else float("nan")
 
    # Per-sequence CSV
    per_seq_csv = out_dir / "per_sequence_results.csv"
    with open(per_seq_csv, "w", newline="") as f:
        if acc.per_sequence_records:
            writer = csv.DictWriter(f, fieldnames=list(acc.per_sequence_records[0].keys()))
            writer.writeheader()
            writer.writerows(acc.per_sequence_records)
    print(f"Per-sequence results: {per_seq_csv}")
 
    # Histograms
    if not args.skip_histograms:
        save_histograms(acc.per_sequence_records, out_dir, variant)
        print(f"Histograms: {out_dir / (variant + '_histograms.png')}")
 
    # Deployment benchmark
    sample_batch = next(iter(test_loader))
    sample_x = sample_batch["nir"][0:1].to(device)
 
    latency_ms, fps_bench = benchmark_latency(
        model, sample_x, device, warmup=args.latency_warmup, iters=args.latency_iters
    )
    model_mb  = model_size_mb(model)
    flops_g   = float("nan") if args.skip_flops else measure_flops_g(model)
    ram_mb    = measure_ram_mb()
 
    row = {
        "variant":         variant,
        "dataset":         args.dataset_name,
        "PSNR":            summary["PSNR"],
        "SSIM":            summary["SSIM"],
        "LPIPS":           summary["LPIPS"],
        "FlickerIndex":    summary["Flicker"],
        "TWE":             summary["WarpingError"],
        "tLPIPS":          summary["tLPIPS"],
        "ColorDrift":      summary["ColorDrift"],
        "GhostingCases":   summary["GhostingCases"],
        "EvalFPS":         summary["FPS"],
        "BenchmarkFPS":    fps_bench,
        "LatencyMs":       latency_ms,
        "ModelWeightsMB":  model_mb,
        "CheckpointMB":    checkpoint_size_mb(ckpt_path),
        "ParamsM":         n_params / 1e6,
        "FLOPsG":          flops_g,
        "GPUMemMB":        gpu_mem_mb,
        "RAMMB":           ram_mb,
        "n_sequences":     summary["n_sequences"],
        "n_params":        n_params,
        "config_json":     json.dumps(config),
    }
    print("Summary:", {k: (round(v, 4) if isinstance(v, float) else v)
                       for k, v in row.items() if k != "config_json"})
    return row
# ─────────────────────────────────────────────────────────────────────────────
# Output writers
# ─────────────────────────────────────────────────────────────────────────────

FINAL_FIELDNAMES = [
    "variant", "dataset", "PSNR", "SSIM", "LPIPS", "FlickerIndex", "TWE", "tLPIPS",
    "ColorDrift", "GhostingCases", "EvalFPS", "BenchmarkFPS", "LatencyMs", "ModelWeightsMB", "CheckpointMB", "ParamsM", "FLOPsG",
    "GPUMemMB", "RAMMB", "n_sequences", "n_params", "config_json",
]


def write_final_csv(rows: list[dict], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FINAL_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in FINAL_FIELDNAMES})


def print_summary_table(rows: list[dict]):
    if not rows:
        return
    cols = ["variant", "PSNR", "SSIM", "LPIPS", "FlickerIndex", "TWE", "tLPIPS",
            "ColorDrift", "GhostingCases", "EvalFPS", "BenchmarkFPS", "LatencyMs", "ModelWeightsMB", "CheckpointMB", "ParamsM",
            "FLOPsG", "GPUMemMB", "RAMMB"]
    widths = {c: max(len(c), 9) for c in cols}
    header = " | ".join(c.ljust(widths[c]) for c in cols)
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        line = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                v = f"{v:.3f}" if math.isfinite(v) else "nan"
            line.append(str(v).ljust(widths[c]))
        print(" | ".join(line))


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # Dataset / manifest
    ap.add_argument("--manifest", required=True, help="Path to manifest.csv for the dataset being evaluated")
    ap.add_argument("--manifest-root", required=True, help="Root dir that nir_path/rgb_path are relative to")
    ap.add_argument("--dataset-name", default="IDD_AW",
                     help="Label for this dataset — used in output paths and the CSV 'dataset' column "
                          "(e.g. IDD_AW, PixelAligned, RANUS), so the same script can be re-run against "
                          "different manifests for cross-dataset generalisation testing.")
    ap.add_argument("--split", default="test", help="Manifest split to evaluate (default: test)")
    ap.add_argument("--weather-filter", nargs="*", default=None,
                     help="Restrict to these weather conditions (e.g. fog rain)")
    ap.add_argument("--eval-clip-len", type=int, default=None,
                     help="Clip length for eval sequences (default: full sequence)")

    # Checkpoints
    ap.add_argument("--runs-dir", default="runs",
                     help="Directory containing <variant>/best.pt checkpoints written by train.py")
    ap.add_argument("--variants", nargs="*", default=None,
                     help="Which variants to test (default: all of "
                          "full/no_gate/no_change/no_align/no_wavelet/no_memory found under --runs-dir)")
    ap.add_argument("--checkpoint", default=None,
                     help="Explicit path to a single checkpoint, bypassing --runs-dir "
                          "(use together with --variant-name; needed for cross-dataset runs "
                          "or checkpoints outside the runs/<variant>/best.pt convention)")
    ap.add_argument("--variant-name", default=None, help="Label for --checkpoint in the output CSV")

    ap.add_argument("--out-dir", default="test_results")
    ap.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    ap.add_argument("--seed", type=int, default=42)

    # Metric toggles
    ap.add_argument("--skip-lpips", action="store_true",
                     help="Skip LPIPS/tLPIPS (faster; avoids the lpips/torchvision-VGG dependency)")
    ap.add_argument("--skip-flops", action="store_true",
                     help="Skip FLOPs profiling (needs the 'ptflops' package)")
    ap.add_argument("--skip-qualitative", action="store_true",
                     help="Skip saving qualitative NIR/Predicted/GT panels")
    ap.add_argument("--skip-histograms", action="store_true",
                     help="Skip PSNR/SSIM/LPIPS per-sequence histograms")
    ap.add_argument("--pixel-change-threshold", type=float, default=0.05, help="Minimum GT pixel change used to identify moving regions.")

    ap.add_argument("--frame-threshold", type=float, default=0.18, help="Ghosting score above which an entire frame is counted as a ghosting case.")
    # Deployment benchmark
    ap.add_argument("--latency-warmup", type=int, default=10)
    ap.add_argument("--latency-iters", type=int, default=100)

    # Qualitative output volume
    ap.add_argument("--qualitative-sequences", type=int, default=5,
                     help="Number of test sequences to save qualitative panels for")
    ap.add_argument("--qualitative-frames-per-seq", type=int, default=3)

    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = get_device(args.device)
    print(f"Using device: {device}")
    print(
        "[note] RAMMB is peak process RSS (resource.getrusage). If you evaluate several "
        "variants in one run it accumulates across them rather than being isolated per "
        "variant — for an isolated number, evaluate one variant per process "
        "(--checkpoint / --variant-name)."
    )

    if args.checkpoint:
        checkpoints = [(args.variant_name or Path(args.checkpoint).stem, Path(args.checkpoint))]
    else:
        variants = args.variants or ALL_VARIANTS
        checkpoints = []
        for v in variants:
            p = Path(args.runs_dir) / v / "best.pt"
            if p.exists():
                checkpoints.append((v, p))
            else:
                print(f"[warn] no checkpoint found for variant '{v}' at {p}; skipping.")

    if not checkpoints:
        raise SystemExit("No checkpoints found to evaluate. Check --runs-dir / --variants / --checkpoint.")

    rows = []
    for variant, ckpt_path in checkpoints:
        row = evaluate_variant(args, variant, ckpt_path, device)
        if row is not None:
            rows.append(row)

    final_csv = Path(args.out_dir) / args.dataset_name / "test_results.csv"
    write_final_csv(rows, final_csv)
    print(f"\nFinal CSV written to {final_csv}")

    print_summary_table(rows)


if __name__ == "__main__":
    main()
"""
inference.py — produces one full ablation-table row per run.

Fills in everything train.py's evaluate() doesn't already give you:

  Table column        <- source
  PSNR, SSIM, LPIPS    <- MetricAccumulator, unchanged
  Flicker Index        <- MetricAccumulator "Flicker"       (renamed)
  TWE                   <- MetricAccumulator "WarpingError"  (renamed:
                            Temporal Warping Error)
  Color Consistency     <- MetricAccumulator "ColorDrift"    (renamed)
  Ghosting              <- NEW, see ghosting.py for the exact definition
                            and the assumption it encodes -- there's no
                            standard "ghosting" metric to borrow, so this
                            is a documented author-defined metric, not a
                            citation from the literature.
  FPS / Latency (ms)    <- measured twice: once inline during the eval loop
                            (FPS, same as train.py) and once in a dedicated
                            warmed-up timing loop (Latency_ms), which is the
                            more stable number for the table. They should be
                            close (Latency_ms ≈ 1000/FPS); if they diverge a
                            lot, dataloader overhead is probably leaking into
                            one of them.
  Model Size (MB)       <- serialized state_dict size
  Params (M)             <- parameter count
  FLOPs (G)              <- thop, single steady-state frame forward
  GPU Mem (MB)            <- peak CUDA allocation; best-effort current
                            allocation on MPS (no peak API there -- see
                            profiling.py)
  RAM (MB)                <- resident set size of the python process

Usage (run once per checkpoint/variant you need a row for):

  python inference.py \\
      --checkpoint runs/full/best.pt --variant full \\
      --manifest manifest.csv --manifest-root /path/to/IDDAW \\
      --device mps --label "TempNIR2RGB-Lite Final" \\
      --out-csv final_table_results.csv

Requires the same environment as train.py, plus:
  pip install thop psutil matplotlib --break-system-packages
"""
from __future__ import annotations

import argparse
import csv
import math
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model import TempNIR2RGBLite
from dataset import IDDAWSequenceDataset, sequence_collate
from flow import RAFTFlow
from losses import SSIMLoss, PercLoss
from metrics import MetricAccumulator, FPSTimer
from ghosting import compute_ghosting
from profiling import (
    count_params_millions,
    model_size_mb,
    count_flops_g,
    measure_latency_ms,
    measure_gpu_mem_mb,
    measure_ram_mb,
)


def get_device(name: str) -> torch.device:
    if name == "mps":
        if not torch.backends.mps.is_available():
            print("[warn] MPS requested but unavailable, falling back to CPU.")
            return torch.device("cpu")
        return torch.device("mps")
    return torch.device(name)


@torch.no_grad()
def compute_frame_metrics(pred, gt, ssim_module, lpips_module) -> tuple[float, float, float]:
    """Per-frame PSNR/SSIM/LPIPS for on-image overlay only.

    Computed independently of MetricAccumulator (which only exposes
    sequence-level aggregates), so this duplicates a bit of math rather
    than reusing acc's internals.

    ASSUMPTION (unverified against losses.py): SSIMLoss.forward returns
    (1 - SSIM), i.e. a loss, so it's inverted back to a similarity score
    here. If SSIMLoss already returns raw SSIM, drop the `1.0 -`.
    """
    mse = torch.mean((pred - gt) ** 2).item()
    psnr = 10.0 * math.log10(1.0 / mse) if mse > 0 else float("inf")
    ssim_val = 1.0 - ssim_module(pred, gt).item()
    lpips_val = lpips_module(pred, gt).item()
    return psnr, ssim_val, lpips_val


RENDER_DPI = 120  # pixel size for imwrite/VideoWriter consistency


def render_comparison_frame(nir_img, pred_img, gt_img, sequence, frame_idx, weather, metrics) -> np.ndarray:
    """NIR / Predicted / Ground-truth triptych, matplotlib-rendered.

    Figure size is derived from the actual frame's (H, W) rather than a
    fixed size, so panels sit flush side by side with no letterboxing;
    the top margin is sized to exactly fit the 3-line title block over
    the middle panel (no clipping, no wasted space). Inputs are float
    RGB arrays in [0, 1]; (H, W) grayscale for nir_img. Returns a BGR
    uint8 array, ready for cv2.imwrite / cv2.VideoWriter.
    """
    h, w = nir_img.shape[:2]
    title_lines = [
        f"{sequence} | frame {frame_idx} | {weather}",
        "Predicted RGB",
        f"PSNR={metrics['psnr']:.2f} dB   SSIM={metrics['ssim']:.4f}   "
        f"LPIPS={metrics['lpips']:.3f}   Ghost={metrics['ghost']}",
    ]
    line_h_in = 9 * 1.4 / 72.0  # fontsize 9pt w/ line spacing, in inches
    top_margin_in = len(title_lines) * line_h_in + 0.12
    w_in, h_in = w / RENDER_DPI, h / RENDER_DPI
    fig_w, fig_h = 3 * w_in, h_in + top_margin_in
    top_frac = h_in / fig_h

    fig, axes = plt.subplots(1, 3, figsize=(fig_w, fig_h), dpi=RENDER_DPI)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=top_frac, wspace=0.01)

    axes[0].imshow(nir_img, cmap="gray")
    axes[0].set_title("NIR input", fontsize=10, pad=4)

    axes[1].imshow(pred_img)
    axes[1].set_title("\n".join(title_lines), fontsize=9, pad=6, linespacing=1.3)

    axes[2].imshow(gt_img)
    axes[2].set_title("Ground truth RGB", fontsize=10, pad=4)

    for ax in axes:
        ax.axis("off")

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    frame_bgr = cv2.cvtColor(buf, cv2.COLOR_RGB2BGR)
    plt.close(fig)
    return frame_bgr


@torch.no_grad()
def evaluate_extended(model, loader, device, ssim_module, lpips_module, flow_model, save_results=False, image_root=None, video_root=None, video_fps=15,) -> dict:
    """Same accuracy metrics as train.py's evaluate(), plus Ghosting."""
    model.eval()
    acc = MetricAccumulator(ssim_module=ssim_module, lpips_module=lpips_module, flow_fn=flow_model)
    ghost_sum, ghost_n = 0.0, 0
    video_writers = {}

    for batch in loader:
        nir = batch["nir"].to(device)
        rgb = batch["rgb"].to(device)
        T = nir.shape[0]

        if hasattr(model, "reset_memory"):
            model.reset_memory()
        acc.start_sequence(batch["sequence_id"], batch["weather"], batch["scene"])
        weather = batch["weather"]
        sequence = batch["sequence_id"]

        if isinstance(weather, (list, tuple)):
            weather = weather[0]

        if isinstance(sequence, (list, tuple)):
            sequence = sequence[0]

        if save_results:

            seq_dir = image_root / weather / sequence
            seq_dir.mkdir(parents=True, exist_ok=True)
        
        prev_y_hat = None
        for t in range(T):
            x_t = nir[t: t + 1]
            y_t = rgb[t: t + 1]
            with FPSTimer(device) as timer:
                out = model(x_t)
            acc.update(out["y_hat"], y_t, infer_time_sec=timer.elapsed)

            frame_ghost = float("nan")
            if prev_y_hat is not None:
                flow = flow_model(prev_y_hat, out["y_hat"])
                g = compute_ghosting(out["y_hat"], prev_y_hat, flow, c_t=out["c_t"])
                if g == g:  # skip nan
                    ghost_sum += g
                    ghost_n += 1
                    frame_ghost = g

            if save_results:
                frame_psnr, frame_ssim, frame_lpips = compute_frame_metrics(
                    out["y_hat"], y_t, ssim_module, lpips_module
                )
                ghost_str = f"{frame_ghost:.3f}" if frame_ghost == frame_ghost else "n/a"

                nir_img = x_t[0, 0].cpu().numpy()
                pred_img = out["y_hat"][0].permute(1, 2, 0).cpu().numpy().clip(0, 1)
                gt_img = y_t[0].permute(1, 2, 0).cpu().numpy().clip(0, 1)

                comparison = render_comparison_frame(
                    nir_img, pred_img, gt_img,
                    sequence=sequence, frame_idx=t, weather=weather,
                    metrics={
                        "psnr": frame_psnr, "ssim": frame_ssim,
                        "lpips": frame_lpips, "ghost": ghost_str,
                    },
                )

                cv2.imwrite(
                    str(seq_dir / f"{t:06d}.png"),
                    comparison,
                )
                if weather not in video_writers:

                    h, w = comparison.shape[:2]

                    video_writers[weather] = cv2.VideoWriter(
                        str(video_root / f"{weather}.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        video_fps,
                        (w, h),
                    )

                video_writers[weather].write(comparison)

            prev_y_hat = out["y_hat"].detach()

        acc.finish_sequence()

    summary = acc.summary()
    summary["Ghosting"] = ghost_sum / ghost_n if ghost_n > 0 else float("nan")
    for writer in video_writers.values():
        writer.release()
    return summary


def profile_costs(model, device, sample_x) -> dict:
    model.eval()
    model.reset_memory()
    with torch.no_grad():
        model(sample_x)  # prime memory/prev-frame so profiling reflects steady state

    n_params_m = count_params_millions(model)
    size_mb = model_size_mb(model)
    flops_g = count_flops_g(model, sample_x)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    latency_ms = measure_latency_ms(model, sample_x, device)
    gpu_mem_mb = measure_gpu_mem_mb(device)
    ram_mb = measure_ram_mb()

    return {
        "Params_M": n_params_m,
        "ModelSize_MB": size_mb,
        "FLOPs_G": flops_g,
        "Latency_ms": latency_ms,
        "GPUMem_MB": gpu_mem_mb,
        "RAM_MB": ram_mb,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="Path to a best.pt / checkpoint_final.pt")
    ap.add_argument("--variant", required=True,
                     choices=["full", "no_gate", "no_change", "no_align", "no_wavelet", "no_memory"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--manifest-root", required=True)
    ap.add_argument("--device", default="mps", choices=["mps", "cuda", "cpu"])
    ap.add_argument("--eval-clip-len", type=int, default=None)
    ap.add_argument("--weather-filter", nargs="*", default=None)
    ap.add_argument("--contrast-stretch", action="store_true",
                     help="Apply CLAHE to NIR input. MUST match the setting used to train --checkpoint, "
                          "or evaluate deliberately without it to test robustness to missing preprocessing.")
    ap.add_argument("--clahe-clip-limit", type=float, default=2.0)
    ap.add_argument("--clahe-tile-grid", type=int, default=8,
                     help="CLAHE tile grid size NxN, e.g. 8 -> (8,8)")
    ap.add_argument("--label", required=True, help="Row name for the table, e.g. 'TempNIR2RGB-Lite Final'")
    ap.add_argument("--out-csv", default="final_table_results.csv")
    ap.add_argument("--save-results", action="store_true", help="Save comparison images and weather videos.")
    ap.add_argument("--results-dir", default="qualitative_results", help="Directory for saved images/videos.")
    ap.add_argument("--video-fps", type=int, default=15,)
    args = ap.parse_args()
    results_root = Path(args.results_dir)

    image_root = results_root / "images"
    video_root = results_root / "videos"

    if args.save_results:
        image_root.mkdir(parents=True, exist_ok=True)
        video_root.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    print(f"Using device: {device}")

    ckpt = torch.load(args.checkpoint, map_location=device)
    config = dict(ckpt.get("config") or {})
    config["variant"] = args.variant  # trust the CLI flag over a possibly-stale saved config

    model = TempNIR2RGBLite(config).to(device)
    model.load_state_dict(ckpt["model"])

    test_ds = IDDAWSequenceDataset(
        args.manifest, split="test", manifest_root=args.manifest_root,
        clip_len=args.eval_clip_len, deterministic_clip=True,
        weather_filter=args.weather_filter,
        contrast_stretch=args.contrast_stretch,
        clahe_clip_limit=args.clahe_clip_limit,
        clahe_tile_grid_size=(args.clahe_tile_grid, args.clahe_tile_grid),
    )
    
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=sequence_collate)
    print(f"Test sequences: {len(test_ds)}")

    ssim_module = SSIMLoss().to(device)
    lpips_module = PercLoss().to(device)
    flow_model = RAFTFlow(device)

    print(f"Evaluating '{args.label}' (variant={args.variant})...")
    quality = evaluate_extended(model, test_loader, device, ssim_module, lpips_module, flow_model, save_results=args.save_results, image_root=image_root, video_root=video_root, video_fps=args.video_fps,)

    sample_batch = next(iter(test_loader))
    sample_x = sample_batch["nir"][0:1].to(device)
    print("Profiling cost metrics...")
    costs = profile_costs(model, device, sample_x)

    row = {
        "Variant": args.label,
        "PSNR": quality["PSNR"],
        "SSIM": quality["SSIM"],
        "LPIPS": quality["LPIPS"],
        "FlickerIndex": quality["Flicker"],
        "TWE": quality["WarpingError"],
        "ColorConsistency": quality["ColorDrift"],
        "Ghosting": quality["Ghosting"],
        "FPS": quality["FPS"],
        **costs,
    }

    out_path = Path(args.out_csv)
    write_header = not out_path.exists()
    with open(out_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(f"\nAppended row for '{args.label}' to {out_path}\n")
    for k, v in row.items():
        print(f"  {k:18s}: {v}")


if __name__ == "__main__":
    main()
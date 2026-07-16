"""
TempNIR2RGB-Lite: training + ablation script.

Trains one variant per run (full / no_gate / no_align / no_wavelet / no_memory),
evaluates on val, and writes results to a shared ablation CSV so all variants
(plus the FLAIC baseline, separately) land in one comparison table -- matching
the pattern from prior ablation work.

Usage:
  # Train one variant
  python train.py --manifest /path/to/manifest.csv --manifest-root /path/to/IDDAW \
      --variant full --epochs 10 --device mps --out-dir runs/full

  # Run all 5 ablation variants sequentially
  python train.py --manifest ... --manifest-root ... --variant all --epochs 10 --device mps

  # Evaluate FLAIC baseline only (no training) -- once flaic_baseline.py is wired up
  python train.py --manifest ... --manifest-root ... --eval-flaic-only \
      --flaic-checkpoint /path/to/flaic.pth --device mps

Config / loss weights, clip length, etc. are CLI flags -- see --help.
Every loss term can be disabled via --lambda-<name> 0 for fast MPS iteration.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import random
import numpy as np

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model import TempNIR2RGBLite
from losses import CombinedLoss
from flow import RAFTFlow
from metrics import MetricAccumulator, FPSTimer
from dataset import IDDAWSequenceDataset, sequence_collate

ALL_VARIANTS = ["full", "no_gate", "no_change", "no_align", "no_wavelet", "no_memory"]
ABLATION_VARIANTS = ["no_gate","no_change","no_align","no_wavelet","no_memory"]
VARIANT_CHOICES = ALL_VARIANTS + ["all", "ablations"]

def get_device(name: str) -> torch.device:
    if name == "mps":
        if not torch.backends.mps.is_available():
            print("[warn] MPS requested but not available on this machine, falling back to CPU.")
            return torch.device("cpu")
        return torch.device("mps")
    return torch.device(name)


def build_config(args, variant: str) -> dict:
    return {
        "variant": variant,
        "feat_ch": args.feat_ch,
        "base_ch": args.base_ch,
        "wave_feat_ch": args.wave_feat_ch,
        "output_act": args.output_act,
        "lambda_rec": args.lambda_rec,
        "lambda_ssim": args.lambda_ssim,
        "lambda_perc": args.lambda_perc,
        "lambda_warp": args.lambda_warp,
        "lambda_flicker": args.lambda_flicker,
        "lambda_color": args.lambda_color,
        "lambda_gate": args.lambda_gate,
        "gamma_gate": args.gamma_gate,
    }


def train_one_epoch(model, flow_model, loader, loss_fn, optimizer, device, bptt_chunk: int | None):
    model.train()
    epoch_losses = []

    for batch in loader:
        nir = batch["nir"].to(device)  # (T, 1, H, W)
        rgb = batch["rgb"].to(device)  # (T, 3, H, W)
        T = nir.shape[0]

        model.reset_memory()  # new sequence -> M_0 = 0, per 3.4

        prev_out, prev_y = None, None
        chunk_losses = []
        chunk_start = 0

        for t in range(T):
            x_t = nir[t: t + 1]
            y_t = rgb[t: t + 1]
            out = model(x_t)

            kwargs = dict(y_hat_t=out["y_hat"], y_t=y_t, c_t=out["c_t"], g_t=out["g_t"])
            if prev_out is not None:
                kwargs["y_hat_prev"] = prev_out["y_hat"]
                kwargs["y_prev"] = prev_y
            
            flow = None
            if prev_y is not None:
                with torch.no_grad():
                    flow = flow_model(prev_y, y_t)
            losses = loss_fn(**kwargs, flow=flow,)
            chunk_losses.append(losses["total"])

            prev_out, prev_y = out, y_t

            # Truncated BPTT: backprop every bptt_chunk frames so the autograd
            # graph doesn't grow across the whole sequence on long clips.
            is_last_frame = (t == T - 1)
            chunk_full = bptt_chunk is not None and (t - chunk_start + 1) >= bptt_chunk
            if chunk_full or is_last_frame:
                step_loss = sum(chunk_losses) / len(chunk_losses)
                optimizer.zero_grad()
                step_loss.backward()
                optimizer.step()
                epoch_losses.append(step_loss.item())

                # Detach memory/prev-frame state so the next chunk's backward
                # doesn't try to walk into a freed graph from this chunk.
                model._memory = model._memory.detach() if model._memory is not None else None
                prev_out = {"y_hat": prev_out["y_hat"].detach()} if prev_out is not None else None
                prev_y = prev_y.detach() if prev_y is not None else None

                chunk_losses = []
                chunk_start = t + 1

    return sum(epoch_losses) / len(epoch_losses) if epoch_losses else float("nan")


@torch.no_grad()
def evaluate(model, loader, device, ssim_module=None, lpips_module=None, flow_fn=None):
    model.eval()
    acc = MetricAccumulator(ssim_module=ssim_module, lpips_module=lpips_module, flow_fn=flow_fn,)

    for batch in loader:
        nir = batch["nir"].to(device)
        rgb = batch["rgb"].to(device)
        T = nir.shape[0]

        if hasattr(model, "reset_memory"):
            model.reset_memory()

        acc.start_sequence(batch["sequence_id"], batch["weather"], batch["scene"])

        for t in range(T):
            x_t = nir[t: t + 1]
            y_t = rgb[t: t + 1]
            with FPSTimer(device) as timer:
                out = model(x_t)
            acc.update(out["y_hat"], y_t, infer_time_sec=timer.elapsed)

        acc.finish_sequence()

    return acc


def append_ablation_row(csv_path: Path, variant: str, summary: dict, config: dict, n_params: int):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["variant", "n_params", "PSNR", "SSIM", "LPIPS", "tLPIPS",
                  "ColorDrift", "Flicker", "WarpingError", "FPS", "n_sequences", "config_json"]
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        row = {**summary, "variant": variant, "n_params": n_params, "config_json": json.dumps(config)}
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def run_variant(args, variant: str, device: torch.device):
    print(f"\n{'=' * 70}\nVariant: {variant}\n{'=' * 70}")

    config = build_config(args, variant)
    model = TempNIR2RGBLite(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    train_ds = IDDAWSequenceDataset(
        args.manifest, split="train", manifest_root=args.manifest_root,
        clip_len=args.clip_len, deterministic_clip=False,
        weather_filter=args.weather_filter,
        contrast_stretch=args.contrast_stretch,
        clahe_clip_limit=args.clahe_clip_limit,
        clahe_tile_grid_size=(args.clahe_tile_grid, args.clahe_tile_grid),
    )
    val_ds = IDDAWSequenceDataset(
        args.manifest, split="val", manifest_root=args.manifest_root,
        clip_len=args.eval_clip_len, deterministic_clip=True,
        weather_filter=args.weather_filter,
        contrast_stretch=args.contrast_stretch,       # MUST match train_ds
        clahe_clip_limit=args.clahe_clip_limit,
        clahe_tile_grid_size=(args.clahe_tile_grid, args.clahe_tile_grid),
    )
    
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, collate_fn=sequence_collate)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=sequence_collate)
    print(f"Train sequences: {len(train_ds)} | Val sequences: {len(val_ds)}")

    loss_fn = CombinedLoss(config).to(device)
    flow_model = RAFTFlow(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    out_dir = Path(args.out_dir) / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    best_psnr = float("-inf")

    for epoch in range(args.epochs):
        t0 = time.time()
        train_loss = train_one_epoch(model, flow_model, train_loader, loss_fn, optimizer, device, args.bptt_chunk)
        elapsed = time.time() - t0
        print(f"epoch {epoch + 1}/{args.epochs} | train_loss={train_loss:.4f} | {elapsed:.1f}s")
        #Validation
        acc = evaluate(model, val_loader, device, ssim_module=loss_fn.ssim_loss, lpips_module=loss_fn.perc_loss, flow_fn=flow_model)
        summary = acc.summary()
        current_psnr = summary["PSNR"]

        if current_psnr > best_psnr:

            best_psnr = current_psnr

            torch.save({"model": model.state_dict(),"optimizer": optimizer.state_dict(),"config": config,"epoch": epoch + 1, "best_psnr": best_psnr,},out_dir / "best.pt")

            print(f"  Saved new best model (PSNR = {best_psnr:.3f})")
        if args.checkpoint_every and (epoch + 1) % args.checkpoint_every == 0:
            ckpt_path = out_dir / f"checkpoint_epoch{epoch + 1}.pt"
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": config, "epoch": epoch + 1}, ckpt_path)
            print(f"  saved checkpoint: {ckpt_path}")
    
    final_ckpt = out_dir / "checkpoint_final.pt"
    torch.save({"model": model.state_dict(),"optimizer": optimizer.state_dict(), "config": config, "epoch": args.epochs}, final_ckpt)
    ckpt = torch.load(out_dir / "best.pt", map_location=device)

    model.load_state_dict(ckpt["model"])

    acc = evaluate(model, val_loader, device, ssim_module=loss_fn.ssim_loss, lpips_module=loss_fn.perc_loss, flow_fn=flow_model)
    summary = acc.summary()
    print(f"\nEvaluating {variant} on val set...")
    print("Val summary:", {k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()})

    ablation_csv = Path(args.out_dir) / "ablation_results.csv"
    append_ablation_row(ablation_csv, variant, summary, config, n_params)
    print(f"Appended results to {ablation_csv}")

    per_seq_csv = out_dir / "per_sequence_results.csv"
    with open(per_seq_csv, "w", newline="") as f:
        if acc.per_sequence_records:
            writer = csv.DictWriter(f, fieldnames=list(acc.per_sequence_records[0].keys()))
            writer.writeheader()
            writer.writerows(acc.per_sequence_records)
    print(f"Per-sequence results: {per_seq_csv}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="Path to manifest.csv")
    ap.add_argument("--manifest-root", required=True, help="Root dir that nir_path/rgb_path in the manifest are relative to")
    ap.add_argument("--variant", choices=VARIANT_CHOICES, default="full")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--device", default="cuda", choices=["mps", "cuda", "cpu"])
    
    ap.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip-len", type=int, default=16, help="Train clip length for truncated-BPTT-style training")
    ap.add_argument("--eval-clip-len", type=int, default=None, help="Eval clip length (default: full sequence)")
    ap.add_argument("--bptt-chunk", type=int, default=8, help="Backprop every N frames within a clip")
    ap.add_argument("--checkpoint-every", type=int, default=5, help="Save checkpoint every N epochs (0 to disable)")
    ap.add_argument("--weather-filter", nargs="*", default=None, help="Restrict to these weather conditions (e.g. fog rain)")

    ap.add_argument("--feat-ch", type=int, default=128)
    ap.add_argument("--base-ch", type=int, default=32)
    ap.add_argument("--wave-feat-ch", type=int, default=32)
    ap.add_argument("--output-act", choices=["sigmoid", "tanh"], default="sigmoid")

    ap.add_argument("--lambda-rec", type=float, default=1.0)
    ap.add_argument("--lambda-ssim", type=float, default=0.2)
    ap.add_argument("--lambda-perc", type=float, default=0.1, help="LPIPS weight; 0 skips LPIPS entirely (faster on MPS, no lpips dependency needed)")
    ap.add_argument("--lambda-warp", type=float, default=0.1, help="Warp loss weight; 0 skips needing a flow model")
    ap.add_argument("--lambda-flicker", type=float, default=0.1)
    ap.add_argument("--lambda-color", type=float, default=0.05)
    ap.add_argument("--lambda-gate", type=float, default=0.01)
    ap.add_argument("--gamma-gate", type=float, default=5)

    ap.add_argument("--eval-flaic-only", action="store_true", help="Skip training; just evaluate the FLAIC baseline checkpoint")
    ap.add_argument("--flaic-checkpoint", default=None)

    ap.add_argument("--contrast-stretch", action="store_true",
                     help="Apply CLAHE to NIR input, consistently across train/val/test.")
    ap.add_argument("--clahe-clip-limit", type=float, default=2.0,
                     help="CLAHE clip limit (higher = more contrast, more noise risk).")
    ap.add_argument("--clahe-tile-grid", type=int, default=8,
                     help="CLAHE tile grid size NxN, e.g. 8 -> (8,8).")
    
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = get_device(args.device)
    print(f"Using device: {device}")

    if args.eval_flaic_only:
        from flaic_baseline import load_flaic_checkpoint
        from losses import SSIMLoss
        if not args.flaic_checkpoint:
            ap.error("--flaic-checkpoint is required with --eval-flaic-only")
        flaic_model = load_flaic_checkpoint(args.flaic_checkpoint, device)  # will raise until wired up

        val_ds = IDDAWSequenceDataset(
            args.manifest, split="val", manifest_root=args.manifest_root,
            clip_len=args.eval_clip_len, deterministic_clip=True,
            weather_filter=args.weather_filter,
        )
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=sequence_collate)
        ssim_module = SSIMLoss().to(device)  # so FLAIC's row is directly comparable to other variants' SSIM
        acc = evaluate(flaic_model, val_loader, device, ssim_module=ssim_module)
        summary = acc.summary()
        print("FLAIC baseline val summary:", summary)
        ablation_csv = Path(args.out_dir) / "ablation_results.csv"
        append_ablation_row(ablation_csv, "flaic_baseline", summary, {}, sum(p.numel() for p in flaic_model.parameters()))
        return

    variants = ALL_VARIANTS 
    if args.variant == "all":
       variants = ALL_VARIANTS
    elif args.variant == "ablations":
       variants = ABLATION_VARIANTS
    else:
       variants = [args.variant]

    for variant in variants:
        run_variant(args, variant, device)


if __name__ == "__main__":
    main()

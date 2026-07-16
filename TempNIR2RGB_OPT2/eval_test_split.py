"""
eval_test_split.py — computes per-sequence metrics on the TEST split for
each variant's best.pt checkpoint, WITHOUT modifying train.py or
inference.py. Reuses train.py's existing evaluate() function (which already
returns a MetricAccumulator with per_sequence_records) -- just pointed at
split="test" instead of split="val".

Why this exists: train.py's per_sequence_results.csv is computed on the
5-sequence VAL split, so "worst 5" is just "all of them" -- not a real
ranking. inference.py evaluates on the 7-sequence TEST split but doesn't
write a per-sequence CSV. This script fills that gap without touching
either file.

Usage:
  python eval_test_split.py --runs-dir runs/full_ranus \
      --manifest /home/bs_thesis/FLAIC/TempNIR2RGB_OPT2/manifest_ranus2.csv \
      --manifest-root /home/bs_thesis/FLAIC/RANUS \
      --device cuda

Writes: <runs-dir>/<variant>/per_sequence_results_test.csv  for each variant
        found under <runs-dir>/<variant>/best.pt
"""
from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# Reuse existing, unmodified code from train.py
from train import evaluate, get_device
from model import TempNIR2RGBLite
from losses import CombinedLoss
from flow import RAFTFlow
from dataset import IDDAWSequenceDataset, sequence_collate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", required=True, help="e.g. runs/full_ranus")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--manifest-root", required=True)
    ap.add_argument("--device", default="cuda", choices=["mps", "cuda", "cpu"])
    ap.add_argument("--eval-clip-len", type=int, default=None)
    ap.add_argument("--weather-filter", nargs="*", default=None)
    ap.add_argument("--variants", nargs="*", default=None,
                     help="Restrict to specific variant names (default: auto-discover all under --runs-dir)")
    args = ap.parse_args()

    device = get_device(args.device)
    print(f"Using device: {device}")

    if args.variants:
        variant_names = args.variants
    else:
        ckpt_paths = sorted(glob.glob(f"{args.runs_dir}/*/best.pt"))
        variant_names = [Path(p).parent.name for p in ckpt_paths]

    if not variant_names:
        print(f"[error] No best.pt checkpoints found under {args.runs_dir}/*/best.pt")
        return

    print(f"Found {len(variant_names)} variants: {variant_names}")

    # Build the test dataset/loader once (same for every variant)
    test_ds = IDDAWSequenceDataset(
        args.manifest, split="test", manifest_root=args.manifest_root,
        clip_len=args.eval_clip_len, deterministic_clip=True,
        weather_filter=args.weather_filter,
    )
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=sequence_collate)
    print(f"Test sequences: {len(test_ds)}")

    for variant in variant_names:
        ckpt_path = Path(args.runs_dir) / variant / "best.pt"
        if not ckpt_path.exists():
            print(f"[warn] {ckpt_path} not found, skipping {variant}")
            continue

        print(f"\n{'=' * 70}\nEvaluating '{variant}' on TEST split\n{'=' * 70}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        config = dict(ckpt.get("config") or {})
        config["variant"] = variant

        model = TempNIR2RGBLite(config).to(device)
        model.load_state_dict(ckpt["model"])

        loss_fn = CombinedLoss(config).to(device)
        flow_model = RAFTFlow(device)

        acc = evaluate(
            model, test_loader, device,
            ssim_module=loss_fn.ssim_loss, lpips_module=loss_fn.perc_loss, flow_fn=flow_model,
        )
        summary = acc.summary()
        print("Test summary:", {k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()})

        out_csv = Path(args.runs_dir) / variant / "per_sequence_results_test.csv"
        with open(out_csv, "w", newline="") as f:
            if acc.per_sequence_records:
                writer = csv.DictWriter(f, fieldnames=list(acc.per_sequence_records[0].keys()))
                writer.writeheader()
                writer.writerows(acc.per_sequence_records)
        print(f"Wrote per-sequence test results: {out_csv}")


if __name__ == "__main__":
    main()

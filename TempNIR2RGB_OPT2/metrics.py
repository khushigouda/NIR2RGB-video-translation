"""
metrics.py — Evaluation metric accumulation for TempNIR2RGB-Lite.

MetricAccumulator is stateful: call start_sequence() / update() / finish_sequence()
in the eval loop, then summary() to get the aggregated numbers.

Metrics computed:
    PSNR          — peak signal-to-noise ratio (dB), higher is better
    SSIM          — structural similarity ∈ [0,1], higher is better
    LPIPS         — learned perceptual similarity, lower is better
    tLPIPS        — temporal LPIPS: LPIPS between consecutive predicted frames
                    (measures flicker without needing optical flow)
    ColorDrift    — mean L1 distance of per-frame mean RGB vs GT mean RGB
    Flicker       — mean L1 of consecutive predicted frame differences
    WarpingError  — placeholder (nan) unless flow_fn supplied; flow_fn is
                    optional since warp eval needs an external flow model
    FPS           — frames per second (wall-clock, averaged over all frames)
    n_sequences   — number of evaluated sequences (sanity check)

All per-frame stats are accumulated as simple running sums, then divided at
summary() time.  Per-sequence records (for per-sequence CSV) are stored in
self.per_sequence_records.

FPSTimer is a context manager that measures wall-clock inference time for a
single frame forward pass, with MPS synchronisation support.
"""

from __future__ import annotations

import math
import time
from typing import Optional

import torch
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# PSNR
# ─────────────────────────────────────────────────────────────────────────────

def compute_psnr(y_hat: torch.Tensor, y: torch.Tensor, max_val: float = 1.0) -> float:
    """MSE-based PSNR in dB.  Returns inf if MSE == 0."""
    with torch.no_grad():
        mse = F.mse_loss(y_hat.clamp(0, 1), y.clamp(0, 1)).item()
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10(max_val ** 2 / mse)


# ─────────────────────────────────────────────────────────────────────────────
# FPS timer
# ─────────────────────────────────────────────────────────────────────────────

class FPSTimer:
    """
    Context manager for wall-clock timing of a single forward pass.

    Usage:
        with FPSTimer(device) as timer:
            out = model(x)
        elapsed_seconds = timer.elapsed

    For MPS: torch.mps.synchronize() is called before stopping so the timer
    measures actual GPU work, not just kernel submission.
    For CUDA: torch.cuda.synchronize() is used similarly.
    For CPU: no synchronisation needed.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.elapsed: float = 0.0

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *args):
        # Synchronise so elapsed measures real computation, not just enqueue time
        if self.device.type == "mps":
            try:
                torch.mps.synchronize()
            except AttributeError:
                pass
        elif self.device.type == "cuda":
            torch.cuda.synchronize()
        self.elapsed = time.perf_counter() - self._t0


# ─────────────────────────────────────────────────────────────────────────────
# Metric accumulator
# ─────────────────────────────────────────────────────────────────────────────

class MetricAccumulator:
    """
    Accumulates per-frame metrics across sequences for the evaluation loop.

    Args:
        ssim_module  : SSIMLoss instance (from losses.py) or None.
                       If None, SSIM is reported as nan.
        lpips_module : PercLoss instance or None.
                       If None, LPIPS/tLPIPS reported as nan.
        flow_fn      : callable (img_t, img_prev) -> flow for warping error.
                       If None, WarpingError reported as nan.
    """

    def __init__(self, ssim_module=None, lpips_module=None, flow_fn=None):
        self.ssim_module  = ssim_module
        self.lpips_module = lpips_module
        self.flow_fn      = flow_fn

        # Running totals
        self._reset_running()

        # Per-sequence bookkeeping
        self._cur_seq_id: str | None = None
        self._cur_weather: str = ""
        self._cur_scene: str   = ""
        self._cur_counts: dict = {}
        self._cur_sums: dict   = {}
        self._prev_y_hat: Optional[torch.Tensor] = None

        self.per_sequence_records: list[dict] = []

    def _reset_running(self):
        self._total_frames = 0
        self._sums = {
            "PSNR": 0.0, "SSIM": 0.0, "LPIPS": 0.0, "tLPIPS": 0.0,
            "ColorDrift": 0.0, "Flicker": 0.0, "WarpingError": 0.0,
            "InferTime": 0.0,
        }
        self._counts = {k: 0 for k in self._sums}
        self._n_sequences = 0

    def start_sequence(self, sequence_id: str, weather: str = "", scene: str = ""):
        self._cur_seq_id  = sequence_id
        self._cur_weather = weather
        self._cur_scene   = scene
        self._cur_sums    = {k: 0.0 for k in self._sums}
        self._cur_counts  = {k: 0   for k in self._sums}
        self._prev_y_hat  = None

    def update(
        self,
        y_hat: torch.Tensor,
        y: torch.Tensor,
        infer_time_sec: float = 0.0,
    ):
        """
        y_hat, y : (1, 3, H, W) float32 in [0,1].
        """
        with torch.no_grad():
            # PSNR
            psnr = compute_psnr(y_hat, y)
            self._accum("PSNR", psnr)

            # SSIM
            if self.ssim_module is not None:
                ssim_val = 1.0 - self.ssim_module(y_hat, y).item()
                self._accum("SSIM", ssim_val)

            # LPIPS
            if self.lpips_module is not None:
                lpips_val = self.lpips_module(y_hat, y).item()
                self._accum("LPIPS", lpips_val)

            # tLPIPS (temporal: LPIPS between consecutive predicted frames)
            if self.lpips_module is not None and self._prev_y_hat is not None:
                tlpips = self.lpips_module(y_hat, self._prev_y_hat).item()
                self._accum("tLPIPS", tlpips)

            # Color drift
            drift = F.l1_loss(y_hat.mean(dim=[2, 3]), y.mean(dim=[2, 3])).item()
            self._accum("ColorDrift", drift)

            # Flicker (temporal L1 of consecutive predictions)
            if self._prev_y_hat is not None:
                flicker = F.l1_loss(y_hat, self._prev_y_hat).item()
                self._accum("Flicker", flicker)

            # Warping error
            if self.flow_fn is not None and self._prev_y_hat is not None:
                flow  = self.flow_fn(self._prev_y_hat, y_hat)
                B, _, H, W = self._prev_y_hat.shape
                gy, gx = torch.meshgrid(
                    torch.linspace(-1, 1, H, device=flow.device),
                    torch.linspace(-1, 1, W, device=flow.device),
                    indexing="ij",
                )
                base  = torch.stack([gx, gy], -1).unsqueeze(0).expand(B, -1, -1, -1)
                flow = flow.clone()
                flow[:, 0] /= (W - 1) / 2.0
                flow[:, 1] /= (H - 1) / 2.0
                grid  = (base + flow.permute(0, 2, 3, 1)).clamp(-1, 1)
                warped = F.grid_sample(self._prev_y_hat, grid, mode="bilinear",
                                       padding_mode="border", align_corners=True)
                warp_err = F.l1_loss(y_hat, warped).item()
                self._accum("WarpingError", warp_err)

            # Inference time
            self._accum("InferTime", infer_time_sec)

        self._prev_y_hat = y_hat.detach()

    def _accum(self, key: str, val: float):
        if math.isfinite(val):
            self._sums[key]   += val
            self._counts[key] += 1
            self._cur_sums[key]   += val
            self._cur_counts[key] += 1
        self._total_frames += 0   # incremented at the outer level below

    def finish_sequence(self):
        if self._cur_seq_id is None:
            return

        def _seq_mean(k):
            c = self._cur_counts[k]
            return self._cur_sums[k] / c if c > 0 else float("nan")

        fps = 1.0 / (_seq_mean("InferTime") + 1e-12)

        rec = {
            "sequence_id": self._cur_seq_id,
            "weather":     self._cur_weather,
            "scene":       self._cur_scene,
            "PSNR":        _seq_mean("PSNR"),
            "SSIM":        _seq_mean("SSIM"),
            "LPIPS":       _seq_mean("LPIPS"),
            "tLPIPS":      _seq_mean("tLPIPS"),
            "ColorDrift":  _seq_mean("ColorDrift"),
            "Flicker":     _seq_mean("Flicker"),
            "WarpingError": _seq_mean("WarpingError"),
            "FPS":         fps,
            "n_frames":    self._cur_counts.get("PSNR", 0),
        }
        self.per_sequence_records.append(rec)
        self._n_sequences += 1
        # Merge per-sequence into running totals
        # (done inside _accum per frame; n_sequences tracked separately)
        self._cur_seq_id = None

    def summary(self) -> dict:
        """Return the aggregate summary dict (keys match ablation CSV fieldnames)."""

        def _mean(k):
            c = self._counts[k]
            return self._sums[k] / c if c > 0 else float("nan")

        fps = 1.0 / (_mean("InferTime") + 1e-12) if self._counts["InferTime"] > 0 else float("nan")

        return {
            "PSNR":         _mean("PSNR"),
            "SSIM":         _mean("SSIM"),
            "LPIPS":        _mean("LPIPS"),
            "tLPIPS":       _mean("tLPIPS"),
            "ColorDrift":   _mean("ColorDrift"),
            "Flicker":      _mean("Flicker"),
            "WarpingError": _mean("WarpingError"),
            "FPS":          fps,
            "n_sequences":  self._n_sequences,
        }

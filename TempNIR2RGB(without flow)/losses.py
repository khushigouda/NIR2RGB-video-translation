"""
losses.py — Loss functions for TempNIR2RGB-Lite.

CombinedLoss aggregates all terms under a single config-driven interface.
Each term is skipped entirely (no module created, no compute) when its
lambda weight is 0, so --lambda-perc 0 doesn't require lpips to be installed.

Loss terms:
    rec       (L1)           λ_rec   * L1(y_hat, y)
    ssim      (1-SSIM)       λ_ssim  * (1 - SSIM(y_hat, y))
    perc      (LPIPS/VGG)    λ_perc  * LPIPS(y_hat, y)
    warp      (flow warp)    λ_warp  * ||y_hat_t - warp(y_hat_{t-1}, flow)||
    flicker   (temporal L1)  λ_flicker * ||y_hat_t - y_hat_{t-1}||
                                       - ||y_t - y_{t-1}||   (clamp ≥ 0)
    color     (mean LAB Δ)   λ_color * |mean(y_hat) - mean(y)|  (Lab-like)
    gate      (sparsity)     λ_gate  * gate_loss(g_t)

train.py calls:
    losses = loss_fn(y_hat_t, y_t, c_t, g_t,
                     y_hat_prev=..., y_prev=...)
    losses["total"].backward()

SSIMLoss is also exported so train.py can instantiate it standalone for the
--eval-flaic-only path (where CombinedLoss is not built).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import kornia.color as K         #for computing LAB color loss(pip install kornia before running)


# ─────────────────────────────────────────────────────────────────────────────
# SSIM
# ─────────────────────────────────────────────────────────────────────────────

class SSIMLoss(nn.Module):
    """
    Differentiable SSIM via a Gaussian window.  Returns (1 - SSIM), so
    minimising it maximises structural similarity.

    Works on (B,C,H,W) in [0,1]; computes per-channel then averages.
    """

    def __init__(self, window_size: int = 11, sigma: float = 1.5):
        super().__init__()
        self.window_size = window_size
        kernel = self._gaussian_kernel(window_size, sigma)
        # Register as buffer so it moves with .to(device)
        self.register_buffer("kernel", kernel)

    @staticmethod
    def _gaussian_kernel(size: int, sigma: float) -> torch.Tensor:
        coords = torch.arange(size, dtype=torch.float32) - size // 2
        g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
        g = g / g.sum()
        kernel = g.unsqueeze(0) * g.unsqueeze(1)   # (size, size)
        return kernel.unsqueeze(0).unsqueeze(0)     # (1, 1, size, size)

    def _ssim(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        B, C, H, W = x.shape
        pad = self.window_size // 2
        # Expand kernel to C channels
        k = self.kernel.expand(C, 1, -1, -1)

        mu_x  = F.conv2d(x, k, padding=pad, groups=C)
        mu_y  = F.conv2d(y, k, padding=pad, groups=C)
        mu_xx = mu_x ** 2
        mu_yy = mu_y ** 2
        mu_xy = mu_x * mu_y

        sig_xx = F.conv2d(x * x, k, padding=pad, groups=C) - mu_xx
        sig_yy = F.conv2d(y * y, k, padding=pad, groups=C) - mu_yy
        sig_xy = F.conv2d(x * y, k, padding=pad, groups=C) - mu_xy

        num  = (2 * mu_xy + C1) * (2 * sig_xy + C2)
        den  = (mu_xx + mu_yy + C1) * (sig_xx + sig_yy + C2)
        return (num / den.clamp(min=1e-8)).mean()

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return 1.0 - self._ssim(y_hat.clamp(0, 1), y.clamp(0, 1))


# ─────────────────────────────────────────────────────────────────────────────
# Perceptual loss (LPIPS with VGG fallback)
# ─────────────────────────────────────────────────────────────────────────────

class PercLoss(nn.Module):
    """
    LPIPS perceptual loss.  Requires the lpips package; if unavailable, falls
    back to a simple VGG-style feature-match loss using torchvision.

    Inputs expected in [0,1]; rescaled to [-1,1] internally for lpips.
    """

    def __init__(self):
        super().__init__()
        try:
            import lpips
            self._lpips = lpips.LPIPS(net="vgg", verbose=False)
            self._mode = "lpips"
        except ImportError:
            from torchvision import models
            vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
            self._vgg = nn.Sequential(*list(vgg.features.children())[:16]).eval()
            for p in self._vgg.parameters():
                p.requires_grad_(False)
            self._mode = "vgg"

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self._mode == "lpips":
            # lpips expects [-1,1]
            return self._lpips(y_hat * 2 - 1, y * 2 - 1).mean()
        else:
            # VGG feature-match
            mean = torch.tensor([0.485, 0.456, 0.406],
                                 device=y_hat.device).view(1, 3, 1, 1)
            std  = torch.tensor([0.229, 0.224, 0.225],
                                 device=y_hat.device).view(1, 3, 1, 1)
            fx = self._vgg.to(y_hat.device)((y_hat - mean) / std)
            fy = self._vgg.to(y.device)((y - mean) / std)
            return F.l1_loss(fx, fy.detach())


# ─────────────────────────────────────────────────────────────────────────────
# Gate sparsity loss
# ─────────────────────────────────────────────────────────────────────────────

def gate_sparsity_loss(
    g_t: Optional[torch.Tensor],
    c_t: Optional[torch.Tensor],
    gamma: float = 5.0,
) -> torch.Tensor:
    """
    Gate regularization (formulation)

        L_gate = || G_t - exp(-gamma * (1 - C_t)) ||_1

    where
        G_t : learned gate
        C_t : change map
        gamma : controls the sharpness of the target gate

    During the "No Gate" or "No Change Map" ablations,
    this loss is automatically disabled.
    """

    # -----------------------------
    # Ablation support
    # -----------------------------
    if g_t is None or c_t is None:

        if g_t is not None:
            return g_t.new_tensor(0.0)

        if c_t is not None:
            return c_t.new_tensor(0.0)

        return torch.tensor(0.0)

    # -----------------------------
    # Target gate
    # -----------------------------
    target_gate = torch.exp(
        -gamma * (1.0 - c_t)
    )

    # -----------------------------
    # L1 gate supervision
    # -----------------------------
    return F.l1_loss(
        g_t,
        target_gate,
    )

# ─────────────────────────────────────────────────────────────────────────────
# Colour consistency loss (simple, no LAB dependency)
# ─────────────────────────────────────────────────────────────────────────────

def color_drift_loss(
    y_hat: torch.Tensor,
    y: torch.Tensor,
    output_act: str = "sigmoid",
) -> torch.Tensor:
    """
    LAB colour consistency loss.

    Implements

        L_color = || Lab(Y_hat) - Lab(Y) ||_1

    Supports both sigmoid ([0,1]) and tanh ([-1,1]) decoder outputs.
    """

    if output_act.lower() == "tanh":
        y_hat = (y_hat + 1.0) / 2.0
        y = (y + 1.0) / 2.0

    y_hat = y_hat.clamp(0.0, 1.0)
    y = y.clamp(0.0, 1.0)

    lab_hat = K.rgb_to_lab(y_hat)
    lab_gt = K.rgb_to_lab(y)

    return F.l1_loss(lab_hat, lab_gt)


# ─────────────────────────────────────────────────────────────────────────────
# Flicker loss
# ─────────────────────────────────────────────────────────────────────────────

def flicker_loss(
    y_hat_t: torch.Tensor,
    y_hat_prev: torch.Tensor,
    y_t: torch.Tensor,
    y_prev: torch.Tensor,
    c_t: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    L = || (1-Ct) * [(Yhat_t-Yhat_prev)-(Yt-Y_prev)] ||_1

    If c_t is None (ablation), the whole image contributes equally.
    """

    pred_delta = y_hat_t - y_hat_prev
    gt_delta = y_t - y_prev

    if c_t is None:
        stable_mask = 1.0
    else:
        stable_mask = F.interpolate(1.0 - c_t, size=y_hat_t.shape[2:], mode="bilinear", align_corners=False)

    return F.l1_loss(
        stable_mask * pred_delta,
        stable_mask * gt_delta
    )

# ─────────────────────────────────────────────────────────────────────────────
# Warp consistency loss
# ─────────────────────────────────────────────────────────────────────────────

def warp_consistency_loss(
    y_hat_t: torch.Tensor,
    y_hat_prev: torch.Tensor,
    flow_fn,
) -> torch.Tensor:
    """
    Warp y_hat_{t-1} to t using an optical flow estimate and penalise
    deviation from y_hat_t.  Only active when lambda_warp > 0 and flow_fn
    is provided (flow_fn is a callable: (img_t, img_prev) -> flow).
    """
    with torch.no_grad():
        flow = flow_fn(y_hat_t, y_hat_prev)   # (B,2,H,W) normalised coords

    B, _, H, W = y_hat_prev.shape
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(-1, 1, H, device=flow.device),
        torch.linspace(-1, 1, W, device=flow.device),
        indexing="ij",
    )
    base = torch.stack([grid_x, grid_y], -1).unsqueeze(0).expand(B, -1, -1, -1)
    sample_grid = (base + flow.permute(0, 2, 3, 1)).clamp(-1, 1)
    warped_prev = F.grid_sample(y_hat_prev, sample_grid,
                                mode="bilinear", padding_mode="border",
                                align_corners=True)
    return F.l1_loss(y_hat_t, warped_prev)


# ─────────────────────────────────────────────────────────────────────────────
# Combined loss
# ─────────────────────────────────────────────────────────────────────────────

class CombinedLoss(nn.Module):
    """
    Aggregated loss for one frame step.

    Attributes exposed for reuse in train.py:
        self.ssim_loss  : SSIMLoss instance or None
        self.perc_loss  : PercLoss instance or None
    """

    def __init__(self, config: dict):
        super().__init__()
        self.lam_rec      = config.get("lambda_rec",     1.0)
        self.lam_ssim     = config.get("lambda_ssim",    0.2)
        self.lam_perc     = config.get("lambda_perc",    0.0)
        self.lam_warp     = config.get("lambda_warp",    0.0)
        self.lam_flicker  = config.get("lambda_flicker", 0.1)
        self.lam_color    = config.get("lambda_color",   0.05)
        self.lam_gate     = config.get("lambda_gate",    0.01)
        self.gamma_gate = config.get("gamma_gate", 5.0)
        self.output_act = config.get("output_act", "sigmoid")
        self.ssim_loss = SSIMLoss() if self.lam_ssim > 0 else None
        self.perc_loss = PercLoss() if self.lam_perc > 0 else None

    def forward(
        self,
        y_hat_t: torch.Tensor,
        y_t: torch.Tensor,
        c_t: Optional[torch.Tensor] = None,
        g_t: Optional[torch.Tensor] = None,
        y_hat_prev: Optional[torch.Tensor] = None,
        y_prev: Optional[torch.Tensor] = None,
        flow_fn=None,
    ) -> dict[str, torch.Tensor]:

        losses: dict[str, torch.Tensor] = {}

        # ── Per-frame losses ──────────────────────────────────────────────────
        if self.lam_rec > 0:
            losses["rec"] = self.lam_rec * F.l1_loss(y_hat_t, y_t)

        if self.lam_ssim > 0 and self.ssim_loss is not None:
            losses["ssim"] = self.lam_ssim * self.ssim_loss(y_hat_t, y_t)

        if self.lam_perc > 0 and self.perc_loss is not None:
            losses["perc"] = self.lam_perc * self.perc_loss(y_hat_t, y_t)

        if self.lam_color > 0:
            losses["color"] = self.lam_color * color_drift_loss(y_hat_t, y_t, self.output_act)

        if self.lam_gate > 0 and g_t is not None:
            losses["gate"] = self.lam_gate * gate_sparsity_loss( g_t, c_t, self.gamma_gate)

        # ── Temporal losses (only available from frame t≥1) ───────────────────
        if y_hat_prev is not None and y_prev is not None:
            if self.lam_flicker > 0:
                losses["flicker"] = self.lam_flicker * flicker_loss(
                    y_hat_t, y_hat_prev, y_t, y_prev, c_t
                )
            if self.lam_warp > 0 and flow_fn is not None:
                losses["warp"] = self.lam_warp * warp_consistency_loss(
                    y_hat_t, y_hat_prev, flow_fn
                )

        losses["total"] = sum(losses.values())
        return losses

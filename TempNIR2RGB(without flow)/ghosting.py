"""
ghosting.py — "Ghosting" metric for TempNIR2RGB-Lite.

There's no single standard, universally-agreed definition of "ghosting" for
video colorization the way there is for PSNR/SSIM/LPIPS, so this is a
deliberate design choice, documented here rather than presented as something
borrowed from a paper. Flag this to reviewers as an author-defined metric.

Ghosting artifacts look like a trailing double-edge: in a region where the
scene actually changed, the prediction still carries visible structure from
the (flow-warped) previous frame's prediction. This metric isolates exactly
that:

  1. Warp the previous prediction into the current frame using optical flow
     (same warp convention as losses.warp_consistency_loss / metrics.py's
     WarpingError, so it's directly comparable to TWE).
  2. Take the Sobel gradient magnitude of both the current prediction and
     the warped previous prediction (edges, not raw pixels -- ghosting is
     specifically a structural/edge artifact, which is why this is a
     separate metric from TWE rather than a duplicate of it).
  3. Restrict to a "this region changed" mask: the model's own change map
     c_t if the variant produces one (use_change=True), otherwise a
     normalized optical-flow-magnitude mask as a variant-agnostic fallback,
     so no_change is still scoreable and comparable to the other rows.
  4. Ghosting = (edge overlap between current & warped-previous, inside the
     changed region) / (current edge energy, inside the changed region).

0 = wherever the model thinks something changed, its edges don't resemble
the stale previous-frame edges (no visible ghost).
1 = the "changed" region still looks like a re-drawing of the old frame.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

_SOBEL_X = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
_SOBEL_Y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]])


def _sobel_mag(img: torch.Tensor) -> torch.Tensor:
    """img: (B,3,H,W) in [0,1] -> (B,1,H,W) Sobel gradient magnitude of luminance."""
    gray = 0.2126 * img[:, 0:1] + 0.7152 * img[:, 1:2] + 0.0722 * img[:, 2:3]
    kx = _SOBEL_X.to(img.device, img.dtype).view(1, 1, 3, 3)
    ky = _SOBEL_Y.to(img.device, img.dtype).view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-12)


def _warp(prev: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Identical warp convention to losses.warp_consistency_loss / metrics.py."""
    B, _, H, W = prev.shape
    gy, gx = torch.meshgrid(
        torch.linspace(-1, 1, H, device=flow.device),
        torch.linspace(-1, 1, W, device=flow.device),
        indexing="ij",
    )
    base = torch.stack([gx, gy], -1).unsqueeze(0).expand(B, -1, -1, -1)
    flow = flow.clone()
    flow[:, 0] /= (W - 1) / 2.0
    flow[:, 1] /= (H - 1) / 2.0
    grid = (base + flow.permute(0, 2, 3, 1)).clamp(-1, 1)
    return F.grid_sample(prev, grid, mode="bilinear", padding_mode="border", align_corners=True)


@torch.no_grad()
def compute_ghosting(
    y_hat_t: torch.Tensor,
    y_hat_prev: torch.Tensor,
    flow: torch.Tensor,
    c_t: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> float:
    """
    y_hat_t, y_hat_prev : (1,3,H,W) predictions in [0,1]
    flow                : (1,2,H,W) prev->curr optical flow (e.g. from RAFTFlow)
    c_t                 : (1,1,h,w) model change map, any spatial scale, or None
    """
    warped_prev = _warp(y_hat_prev, flow)
    edge_cur = _sobel_mag(y_hat_t)
    edge_warp = _sobel_mag(warped_prev)

    if c_t is not None:
        mask = F.interpolate(c_t, size=y_hat_t.shape[2:], mode="bilinear", align_corners=False)
    else:
        flow_mag = torch.sqrt((flow ** 2).sum(dim=1, keepdim=True) + 1e-12)
        flow_mag = flow_mag / (flow_mag.amax(dim=(2, 3), keepdim=True) + eps)
        mask = flow_mag

    denom = (mask * edge_cur).mean() + eps
    numer = (mask * torch.minimum(edge_cur, edge_warp)).mean()
    return (numer / denom).clamp(0, 1).item()

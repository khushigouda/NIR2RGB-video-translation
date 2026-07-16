"""
model.py — TempNIR2RGB-Lite

A lightweight recurrent NIR-to-RGB model designed to produce temporally
consistent video output.  Key components, all individually ablatable via the
variant field in config:

  Wavelet encoder  (no_wavelet ablation disables)
    NIR input split into LL/LH/HL/HH subbands via a 2-level Haar DWT, giving
    the model explicit frequency-domain texture cues without any learned
    parameters in the decomposition itself.

  Alignment module (no_align ablation disables)
    Instead of estimating optical flow or deformable offsets, the module
    learns a residual correction to the previous feature memory using the
    current encoder feature and the predicted change map.
    • Designed for lightweight real-time inference on embedded hardware.

  Gating module    (no_gate ablation disables)
    Soft gate g_t in [0,1] per spatial location that weights how much of the
    memory M_{t-1} is mixed in.  Gate is also returned for the gate sparsity
    loss in losses.py.

  Memory           (no_memory ablation disables)
    Recurrent hidden state M_t carried frame-to-frame; reset_memory() zeros
    it at the start of each sequence.

Forward signature:
    out = model(x_t)   # x_t: (1, 1, H, W) float32 in [0,1]
    out["y_hat"]       # (1, 3, H, W) float32 in [0,1] (or [-1,1] if output_act='tanh')
    out["c_t"]         # (1, feat_ch, H, W) — color feature for perceptual aux losses
    out["g_t"]         # (1, 1, H, W) gate map, or None if no_gate

train.py also accesses model._memory directly (to detach between BPTT chunks).

Config keys consumed here:
    variant       : one of full / no_gate / no_align / no_wavelet / no_memory
    feat_ch       : main feature channels (default 128)
    base_ch       : encoder stem channels (default 32)
    wave_feat_ch  : wavelet branch feature channels (default 32)
    output_act    : "sigmoid" (default, [0,1]) or "tanh" ([-1,1])
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _conv(ic, oc, k=3, s=1, p=1, bias=False):
    return nn.Conv2d(ic, oc, k, stride=s, padding=p, bias=bias)


def _norm_act(ch):
    return nn.Sequential(nn.GroupNorm(min(8, ch), ch), nn.SiLU())


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            _conv(ch, ch), nn.GroupNorm(min(8, ch), ch), nn.SiLU(),
            _conv(ch, ch), nn.GroupNorm(min(8, ch), ch),
        )

    def forward(self, x):
        return F.silu(x + self.net(x))


# ─────────────────────────────────────────────────────────────────────────────
# Haar DWT (no learned parameters)
# ─────────────────────────────────────────────────────────────────────────────

class HaarDWT2d(nn.Module):
    """
    Single-level 2-D Haar DWT.  Returns (LL, LH, HL, HH) each at H/2 x W/2.
    Works on (B,C,H,W); padding is added when H/W are odd so the output is
    always (B,C,ceil(H/2), ceil(W/2)).
    """

    def forward(self, x: torch.Tensor):
        if x.shape[2] % 2 != 0:
            x = F.pad(x, (0, 0, 0, 1))   # pad H
        if x.shape[3] % 2 != 0:
            x = F.pad(x, (0, 1, 0, 0))   # pad W

        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]

        ll = (x00 + x01 + x10 + x11) * 0.5
        lh = (x00 - x01 + x10 - x11) * 0.5
        hl = (x00 + x01 - x10 - x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5
        return ll, lh, hl, hh


# ─────────────────────────────────────────────────────────────────────────────
# Wavelet encoder branch
# ─────────────────────────────────────────────────────────────────────────────

class WaveletEncoder(nn.Module):
    """
    Two-level Haar DWT → project each subband set → concatenate → fuse.
    Returns a (B, wave_feat_ch, H, W) feature map at the original resolution.
    """

    def __init__(self, in_ch: int = 1, wave_feat_ch: int = 32):
        super().__init__()
        self.dwt = HaarDWT2d()
        # Level-1: 3 high-frequency subbands
        l1_ch = in_ch * 3
        self.l1_proj = nn.Sequential(
            _conv(l1_ch, wave_feat_ch), _norm_act(wave_feat_ch)
        )
        # Level-2 applied to the LL from level-1
        # ONLY KEEP LH, HL AND HH
        l2_ch = in_ch * 3
        self.l2_proj = nn.Sequential(
            _conv(l2_ch, wave_feat_ch), _norm_act(wave_feat_ch)
        )
        # Fuse upsampled l2 + l1
        self.fuse = nn.Sequential(
            _conv(wave_feat_ch * 2, wave_feat_ch), _norm_act(wave_feat_ch),
            ResBlock(wave_feat_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[2], x.shape[3]

        ll1, lh1, hl1, hh1 = self.dwt(x)
        l1 = self.l1_proj(torch.cat([lh1, hl1, hh1], dim=1))  # (B,wf,H/2,W/2)

        ll2, lh2, hl2, hh2 = self.dwt(ll1)
        l2 = self.l2_proj(torch.cat([lh2, hl2, hh2], dim=1))  # (B,wf,H/4,W/4)

        l2_up = F.interpolate(l2, size=l1.shape[2:], mode="bilinear", align_corners=False)
        fused = self.fuse(torch.cat([l1, l2_up], dim=1))            # (B,wf,H/2,W/2)
        return F.interpolate(fused, size=(H, W), mode="bilinear", align_corners=False)


# ─────────────────────────────────────────────────────────────────────────────
# Alignment module (deformable-style offset prediction)
# ─────────────────────────────────────────────────────────────────────────────

class AlignModule(nn.Module):

    def __init__(self, ch: int):
        super().__init__()
        self.align = nn.Sequential(
            #depthwise
            nn.Conv2d(ch * 2 + 1, ch * 2 + 1, kernel_size=3, padding=1, groups=ch * 2 + 1, bias=False),
            #pointwise
            nn.Conv2d(ch * 2 + 1, ch, kernel_size=1, bias=False),
            nn.GroupNorm(min(8,ch), ch),
            nn.SiLU(),
            #residual correction
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, groups=ch, bias=False),
            nn.Conv2d(ch, ch, kernel_size=1, bias=True)
            )
        nn.init.zeros_(self.align[-1].weight)
        nn.init.zeros_(self.align[-1].bias)
        
    def forward(self, cur_feat: torch.Tensor, memory: torch.Tensor, c_t: torch.Tensor) -> torch.Tensor:

        x = torch.cat([memory, cur_feat, c_t,],dim=1)

        delta_m = self.align(x)

        aligned_memory = memory + delta_m

        return aligned_memory
# ─────────────────────────────────────────────────────────────────────────────
# Change Map module
# ─────────────────────────────────────────────────────────────────────────────

class NCCDissimilarity(nn.Module):
    """
    Local Normalized Cross-Correlation dissimilarity map.

    Replaces raw |x_t - x_prev| with a contrast/illumination-invariant
    measure of local frame-to-frame change:

        NCC(x,y) = local_cov(x_t, x_prev) / (local_std(x_t) * local_std(x_prev) + eps)

    NCC ∈ [-1, 1]; 1 = perfectly correlated (no real change), -1 = perfectly
    anti-correlated. Mapped to a dissimilarity score in [0, 1] via
    (1 - NCC) / 2 so it's a drop-in replacement for the old abs-diff delta
    (same shape, same [0,1]-ish range, same downstream consumer).

    Unlike raw pixel difference, this is invariant to local brightness/
    contrast shifts, so low-contrast (hazy/polluted) regions don't produce
    spuriously large "change" purely from sensor/atmospheric noise.
    """

    def __init__(self, window_size: int = 5, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        pad = window_size // 2
        # count_include_pad=False so border pixels average only real (non-padded) values
        self.local_mean = nn.AvgPool2d(kernel_size=window_size, stride=1, padding=pad, count_include_pad=False)

    def forward(self, x_t: torch.Tensor, x_prev: torch.Tensor) -> torch.Tensor:
        mu_t    = self.local_mean(x_t)
        mu_prev = self.local_mean(x_prev)

        var_t    = (self.local_mean(x_t * x_t)       - mu_t ** 2).clamp(min=0)
        var_prev = (self.local_mean(x_prev * x_prev) - mu_prev ** 2).clamp(min=0)
        cov      =  self.local_mean(x_t * x_prev)     - mu_t * mu_prev

        ncc = cov / (torch.sqrt(var_t * var_prev) + self.eps)
        ncc = ncc.clamp(-1.0, 1.0)

        # Flat/textureless regions (var≈0 both frames) → cov≈0 → ncc≈0 → dissimilarity≈0.5
        # (neutral/ambiguous, rather than falsely reading as "no change" or "large change")
        dissimilarity = (1.0 - ncc) * 0.5
        return dissimilarity


class ChangeMapModule(nn.Module):
    """
    Ct = σ(CNN(Dt))   where Dt is now an NCC-based dissimilarity map instead
    of raw |Xt - Xt-1|, to be robust to low-contrast/noisy scenes (see
    NCCDissimilarity docstring).
    """

    def __init__(self, ncc_window_size: int = 5):
        super().__init__()
        self.dissimilarity = NCCDissimilarity(window_size=ncc_window_size)

        self.change_net = nn.Sequential(

            nn.Conv2d(1,1,kernel_size=3,stride=2,padding=1,groups=1,bias=False),
            nn.GroupNorm(1, 1),
            nn.SiLU(),


            nn.Conv2d(1, 1, kernel_size=3, padding=1, groups=1, bias=False),

    # -----------------------------
    # Pointwise
    # -----------------------------
            nn.Conv2d( 1, 16, kernel_size=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(),

    # -----------------------------
    # Depthwise
    # -----------------------------
            nn.Conv2d(16,16,kernel_size=3,padding=1,groups=16,bias=False),

    # -----------------------------
    # Pointwise
    # -----------------------------
            nn.Conv2d(16,16,kernel_size=1,bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 1, kernel_size=1, bias=True),

            nn.Sigmoid(),
        )

    def forward(
        self,
        x_t,
        x_prev,
    ):
        delta = self.dissimilarity(x_t, x_prev)   # was: torch.abs(x_t - x_prev)

        return self.change_net(delta)
# ─────────────────────────────────────────────────────────────────────────────
# Gating module
# ─────────────────────────────────────────────────────────────────────────────

class GateModule(nn.Module):
    """Produces a per-pixel gate g_t ∈ [0,1] from current features + memory."""

    def __init__(self, ch: int):
        super().__init__()
        self.gate = nn.Sequential(
            _conv(ch * 2+1, ch // 2), nn.SiLU(),
            _conv(ch // 2, 1, k=1, p=0, bias=True), nn.Sigmoid(),
        )

    def forward(self, cur_feat: torch.Tensor, memory: torch.Tensor, c_t: torch.Tensor) -> torch.Tensor:
        return self.gate(torch.cat([cur_feat, memory, c_t], dim=1))


# ─────────────────────────────────────────────────────────────────────────────
# Main model
# ─────────────────────────────────────────────────────────────────────────────

class TempNIR2RGBLite(nn.Module):
    """
    Variants controlled by config["variant"]:
      full        — all modules active
      no_gate     — gate replaced by fixed 0.5 blend; g_t returned as None
      no_align    — memory not warped before fusion
      no_wavelet  — wavelet branch replaced by a zero tensor (same shape)
      no_memory   — memory always zero (frame-wise, no recurrence)
    """

    def __init__(self, config: dict):
        super().__init__()
        variant     = config.get("variant", "full")
        feat_ch     = config.get("feat_ch", 128)
        base_ch     = config.get("base_ch", 32)
        wave_feat_ch = config.get("wave_feat_ch", 32)
        output_act  = config.get("output_act", "sigmoid")

        self.variant = variant
        self.feat_ch = feat_ch
        self._memory: torch.Tensor | None = None
        self._prev_frame: torch.Tensor | None = None

        # ── Spatial encoder: NIR (1ch) -> base_ch feature map ────────────────
        self.encoder = nn.Sequential(
            _conv(1, base_ch, k=7, p=3), _norm_act(base_ch),
            ResBlock(base_ch),
            _conv(base_ch, base_ch * 2, s=2), _norm_act(base_ch * 2),
            ResBlock(base_ch * 2),
        )
        enc_out_ch = base_ch * 2   # at H/2, W/2

        # ── Wavelet branch ────────────────────────────────────────────────────
        self.use_wavelet = (variant != "no_wavelet")
        if self.use_wavelet:
            self.wave_enc = WaveletEncoder(in_ch=1, wave_feat_ch=wave_feat_ch)
            # Project wavelet features (full res) down to match encoder spatial scale
            self.wave_down = nn.Sequential(
                _conv(wave_feat_ch, wave_feat_ch, s=2), _norm_act(wave_feat_ch)
            )
            fuse_in_ch = enc_out_ch + wave_feat_ch
        else:
            fuse_in_ch = enc_out_ch

        # Fuse spatial + wavelet -> feat_ch
        self.fuse_spatial = nn.Sequential(
            _conv(fuse_in_ch, feat_ch), _norm_act(feat_ch),
            ResBlock(feat_ch),
        )

        # ── Temporal modules ─────────────────────────────────────────────────
        self.use_align  = (variant != "no_align")
        self.use_gate   = (variant != "no_gate")
        self.use_change = (variant != "no_change")
        self.use_memory = (variant != "no_memory")

        if self.use_align:
            self.align = AlignModule(feat_ch)
        if self.use_change:
            self.change_map = ChangeMapModule()
        if self.use_gate:
            self.gate_mod = GateModule(feat_ch)
        # Memory fusion: [cur_feat ‖ gated_memory] -> feat_ch
        self.mem_fuse = nn.Sequential(
            _conv(feat_ch * 2, feat_ch), _norm_act(feat_ch),
            ResBlock(feat_ch),
        )

        # ── Decoder / colour head ─────────────────────────────────────────────
        # Upsample back to full resolution then predict RGB
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            _conv(feat_ch, feat_ch // 2), _norm_act(feat_ch // 2),
            ResBlock(feat_ch // 2),
            _conv(feat_ch // 2, feat_ch // 4), _norm_act(feat_ch // 4),
        )
        color_in_ch = feat_ch // 4
        self.color_head = nn.Sequential(
            _conv(color_in_ch, color_in_ch), _norm_act(color_in_ch),
            _conv(color_in_ch, 3, k=1, p=0, bias=True),
            nn.Sigmoid() if output_act == "sigmoid" else nn.Tanh(),
        )

    # ── Memory management ─────────────────────────────────────────────────────

    def reset_memory(self):
        """Zero the recurrent memory.  Call at the start of each new sequence."""
        self._memory = None
        self._prev_frame = None

    def _get_memory(self, cur_feat: torch.Tensor) -> torch.Tensor:
        """Return zero memory of the right shape/device if not yet initialised."""
        if self._memory is None or not self.use_memory:
            return torch.zeros_like(cur_feat)
        return self._memory
    
    def _get_prev_frame(self, x_t: torch.Tensor,) -> torch.Tensor:
        """
          Returns the previous NIR frame.

          For the first frame of a sequence,
          use the current frame so that

          |Xt - Xt| = 0

          giving a zero change map.
         """

        if self._prev_frame is None:
              return x_t

        return self._prev_frame

    def _update_memory(self, new_mem: torch.Tensor):
        if self.use_memory:
            self._memory = new_mem.detach()
    def _update_prev_frame(self, x_t: torch.Tensor):
        self._prev_frame = x_t.detach()

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x_t: torch.Tensor) -> dict:
        """
        x_t : (B, 1, H, W) float32 in [0,1]
        Returns dict with:
            y_hat : (B, 3, H, W) float32 in [0,1] (or [-1,1] if tanh)
            c_t   : (B, feat_ch//4, H, W) color feature (for aux perceptual loss)
            g_t   : (B, 1, H, W) gate map or None
        """
        # Spatial encoding
        enc = self.encoder(x_t)                             # (B, base_ch*2, H/2, W/2)

        if self.use_wavelet:
            wave = self.wave_enc(x_t)                       # (B, wave_feat_ch, H, W)
            wave_d = self.wave_down(wave)                   # (B, wave_feat_ch, H/2, W/2)
            cur_feat = self.fuse_spatial(torch.cat([enc, wave_d], dim=1))
        else:
            cur_feat = self.fuse_spatial(enc)               # (B, feat_ch, H/2, W/2)

        # Temporal fusion
        memory = self._get_memory(cur_feat)
        prev_frame = self._get_prev_frame(x_t)

        if self.use_change:

            c_t_down = self.change_map(x_t, prev_frame)

        else:

            c_t_down = torch.zeros(cur_feat.size(0),1,cur_feat.size(2),cur_feat.size(3),device=cur_feat.device,dtype=cur_feat.dtype)
        
        if self.use_align:
            memory = self.align(cur_feat, memory, c_t_down)

        if self.use_gate:

               g_t_down = self.gate_mod(cur_feat, memory, c_t_down)


               gated_mem = g_t_down * memory

        else:

           g_t_down = None
           gated_mem = 0.5 * memory

        fused = self.mem_fuse(torch.cat([cur_feat, gated_mem], dim=1))

        # Update memory with the fused representation
        self._update_memory(fused)

        # Decode
        color_feat = self.decoder(fused)                          # (B, feat_ch//4, H, W)
        y_hat = self.color_head(color_feat)

    
        self._update_prev_frame(x_t)    
        return {"y_hat": y_hat, "color_feat": color_feat, "c_t": None if not self.use_change else c_t_down, "g_t": g_t_down}

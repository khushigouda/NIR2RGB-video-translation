"""
FLAIC-Enhanced: HAQAGen + TCVC + Bottleneck Feature Caching
============================================================
This script upgrades the original FLAIC NIR-to-RGB colorization pipeline with
three layers of improvement drawn from the papers you studied:

  1. HAQAGen-inspired improvements
       • Differentiable soft-histogram CDF loss  → correct global color statistics
       • SPADE-modulated decoder          → spatially-varying local color priors
       • Dual-branch HSV predictor (GB)   → explicit hue/saturation supervision
       • Frozen texture autoencoder       → stable high-frequency texture basis
       • VGG perceptual loss              → mid-level semantic supervision

  2. TCVC-inspired temporal consistency (Approach 4 — bottleneck feature caching)
       • Bottleneck features are cached from the previous frame
       • Residual injection: z̃_t = z_t + β·sg(z_{t-1})
       • Adaptive β: lower during fast motion / scene cuts, higher for static regions
       • No optical flow required — works at low spatial resolution (64×64)

  3. Original FLAIC components kept and improved
       • 8-channel enriched input (raw NIR + LIME/CLAHE + DWT subbands)
       • MS-SSIM loss + LPIPS loss
       • EMA (Exponential Moving Average) model
       • Cosine LR schedule with warmup
       • Ablation study framework (now covers all new components)

USAGE (single-image colorization, no temporal cache):
    python flaic_enhanced.py --data_root /path/to/RANUS_Processed

USAGE (video / sequential inference with temporal cache):
    python flaic_enhanced.py --data_root /path/to/data --video_mode

All new components are individually toggle-able via command-line flags so the
ablation study can isolate each contribution.
"""

import os, csv, math, copy, warnings, random, argparse

import numpy as np
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    import lpips as lpips_lib
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False
    print("[WARN] lpips not installed. Falling back to VGG proxy.")

# ─────────────────────────────────────────────────────────────────────────────
# ENV & SEEDING
# ─────────────────────────────────────────────────────────────────────────────
os.environ["OMP_NUM_THREADS"]      = "4"
os.environ["MKL_NUM_THREADS"]      = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"]  = "4"
warnings.filterwarnings("ignore")
torch.set_num_threads(8)
torch.set_num_interop_threads(4)


def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ─────────────────────────────────────────────────────────────────────────────
# ARGS
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="FLAIC-Enhanced: HAQAGen+TCVC+Approach4")
    # ── paths ──────────────────────────────────────────────────────────────
    p.add_argument('--data_root',    default='/home/bs_thesis/FLAIC/flaic_enhanced/data/pixel_split')
    p.add_argument('--results_dir',  default='./results_flaic_enhanced')
    # ── training ───────────────────────────────────────────────────────────
    p.add_argument('--epochs',       type=int,   default=100)
    p.add_argument('--batch_size',   type=int,   default=1)
    p.add_argument('--lr',           type=float, default=2e-4)
    p.add_argument('--img_size',     type=int,   default=256)
    p.add_argument('--num_workers',  type=int,   default=8)
    p.add_argument('--device',       default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--ema_decay',    type=float, default=0.993)
    p.add_argument('--seed',         type=int,   default=42)
    # ── HAQAGen loss weights ────────────────────────────────────────────────
    p.add_argument('--lam_ms_ssim',  type=float, default=6.0)
    p.add_argument('--lam_lpips',    type=float, default=1.0)
    p.add_argument('--lam_hist',     type=float, default=1.5,  help='CDF histogram loss weight (β in HAQAGen)')
    p.add_argument('--lam_texture',  type=float, default=1.0,  help='Frozen autoencoder texture loss weight (α)')
    p.add_argument('--lam_vgg',      type=float, default=0.2,  help='VGG perceptual loss weight (δ)')
    p.add_argument('--lam_hsv',      type=float, default=0.5,  help='HSV branch supervision weight')
    p.add_argument('--hist_bins',    type=int,   default=64,   help='Number of histogram bins B')
    p.add_argument('--hist_tau',     type=float, default=0.02, help='Histogram temperature τ')
    # ── Approach 4 (bottleneck caching) ────────────────────────────────────
    p.add_argument('--beta_max',     type=float, default=0.25, help='Max bottleneck injection coefficient β')
    p.add_argument('--motion_delta', type=float, default=0.05, help='Motion threshold δ for adaptive β')
    p.add_argument('--video_mode',   action='store_true',      help='Enable temporal feature caching at inference')
    # ── component toggles for ablation ─────────────────────────────────────
    p.add_argument('--no_spade',     action='store_true', help='Disable SPADE HSV conditioning')
    p.add_argument('--no_hist',      action='store_true', help='Disable CDF histogram loss')
    p.add_argument('--no_texture',   action='store_true', help='Disable frozen AE texture loss')
    p.add_argument('--no_vgg',       action='store_true', help='Disable VGG perceptual loss')
    p.add_argument('--no_hsv',       action='store_true', help='Disable dual HSV branch')
    p.add_argument('--no_bottleneck',action='store_true', help='Disable bottleneck feature caching')
    p.add_argument('--ablation_epochs', type=int, default=10, help='Epochs used for each ablation variant')
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# DATASET & AUGMENTATION
# ─────────────────────────────────────────────────────────────────────────────
class NIRAugment:
    """
    Augmentation applied identically to both NIR and RGB images to keep them paired.
    Includes: random horizontal flip, small rotation, random crop-and-resize,
    plus HSV saturation jitter on the RGB only (as in HAQAGen paper §4.1).
    """
    def __init__(self, sz=256):
        self.sz = sz

    def __call__(self, nir_u8, rgb_u8):
        # Horizontal flip
        if np.random.rand() > 0.5:
            nir_u8 = np.fliplr(nir_u8).copy()
            rgb_u8 = np.fliplr(rgb_u8).copy()
        # Small rotation (−5° to +5°) — reflective border avoids black padding
        if np.random.rand() > 0.5:
            angle = np.random.uniform(-5, 5)
            M = cv2.getRotationMatrix2D((self.sz // 2, self.sz // 2), angle, 1.0)
            nir_u8 = cv2.warpAffine(nir_u8, M, (self.sz, self.sz),
                                    flags=cv2.INTER_LANCZOS4,
                                    borderMode=cv2.BORDER_REFLECT_101)
            rgb_u8 = cv2.warpAffine(rgb_u8, M, (self.sz, self.sz),
                                    flags=cv2.INTER_LANCZOS4,
                                    borderMode=cv2.BORDER_REFLECT_101)
        # Random crop-and-resize (scale 0.85–1.0) — encourages scale robustness
        if np.random.rand() > 0.4:
            sc = np.random.uniform(0.85, 1.0)
            cr = int(self.sz * sc)
            x0 = np.random.randint(0, self.sz - cr + 1)
            y0 = np.random.randint(0, self.sz - cr + 1)
            nir_u8 = cv2.resize(nir_u8[y0:y0+cr, x0:x0+cr], (self.sz, self.sz),
                                 interpolation=cv2.INTER_LANCZOS4)
            rgb_u8 = cv2.resize(rgb_u8[y0:y0+cr, x0:x0+cr], (self.sz, self.sz),
                                 interpolation=cv2.INTER_LANCZOS4)
        # HSV saturation jitter on RGB only (±10%) — from HAQAGen §4.1
        # This teaches the model that a range of saturations are acceptable,
        # preventing over-fitting to exact color values.
        if np.random.rand() > 0.5:
            hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
            jitter = np.random.uniform(0.90, 1.10)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * jitter, 0, 255)
            rgb_u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        return nir_u8, rgb_u8


EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}


def _norm(stem):
    s = stem.lower()
    for suf in ('_rgb', '_nir', 'rgb', 'nir'):
        if s.endswith(suf):
            s = s[:-len(suf)]
            break
    return s.rstrip('_')


def load_split_pairs(root):
    def _load(split):
        nir_dir = Path(root) / f'{split}A'
        rgb_dir = Path(root) / f'{split}B'
        if not nir_dir.exists() or not rgb_dir.exists():
            print(f"[WARN] Missing {nir_dir} or {rgb_dir}")
            return []
        nir_files  = sorted([f for f in nir_dir.iterdir() if f.suffix.lower() in EXTS])
        rgb_lookup = {_norm(f.stem): f for f in rgb_dir.iterdir() if f.suffix.lower() in EXTS}
        pairs = []
        for nf in nir_files:
            n = _norm(nf.stem)
            if n in rgb_lookup:
                pairs.append((nf, rgb_lookup[n]))
        return pairs

    train_pairs = _load('train')
    val_pairs = _load('val')
    test_pairs  = _load('test')
    print(f"[Data] Train pairs: {len(train_pairs)} | Val: {len(val_pairs)} | Test pairs: {len(test_pairs)}")
    return train_pairs, val_pairs, test_pairs


class NIRRGBDataset(Dataset):
    """
    Returns a dict with:
      nir  : [1, H, W]  float32 in [-1, 1]  (grayscale NIR)
      rgb  : [3, H, W]  float32 in [-1, 1]  (target RGB)
      hsv  : [3, H, W]  float32 in [-1, 1]  (target HSV — for HSV branch supervision)
      name : str
    """
    def __init__(self, pairs, sz=256, augment=True):
        self.pairs  = list(pairs)
        self.sz     = sz
        self.aug_fn = NIRAugment(sz) if augment else None
        print(f"[Dataset] {len(self.pairs)} pairs | Aug:{augment}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        nf, rf = self.pairs[idx]
        nir = cv2.imread(str(nf), cv2.IMREAD_GRAYSCALE)
        rgb = cv2.cvtColor(cv2.imread(str(rf), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if nir is None or rgb is None:
            return None
        # Skip genuinely corrupted (completely black) pairs only
        if rgb.mean() < 2.0:
            return None
        
        nir = cv2.resize(nir, (self.sz, self.sz), interpolation=cv2.INTER_LANCZOS4)
        rgb = cv2.resize(rgb, (self.sz, self.sz), interpolation=cv2.INTER_LANCZOS4)
        if self.aug_fn:
            nir, rgb = self.aug_fn(nir, rgb)

        nir_enh_np = lime_enhance(nir.astype(np.float32) / 255.0)   # LIME iterations now 10 (see lime_enhance)
        nir_enh_np = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(
                     (nir_enh_np * 255).astype(np.uint8))

        # Compute HSV from RGB for dual-branch supervision (HAQAGen §3.1)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv_norm = hsv.copy()
        hsv_norm[..., 0] = hsv_norm[..., 0] / 90.0  - 1.0   # H: 0-180 → [-1,1]
        hsv_norm[..., 1] = hsv_norm[..., 1] / 127.5 - 1.0   # S: 0-255 → [-1,1]
        hsv_norm[..., 2] = hsv_norm[..., 2] / 127.5 - 1.0   # V: 0-255 → [-1,1]
        
        filename = nf.stem
        sequence = filename.split("__")[0] 
        return {
            'nir':  torch.from_numpy(nir).float().unsqueeze(0) / 127.5 - 1.0,
            'nir_enh': torch.from_numpy(nir_enh_np).float().unsqueeze(0) / 127.5 - 1.0,
            'rgb':  torch.from_numpy(rgb).float().permute(2, 0, 1) / 127.5 - 1.0,
            'hsv':  torch.from_numpy(hsv_norm).permute(2, 0, 1),
            "name": filename,
            "sequence": sequence,
        }

def safe_collate(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return torch.utils.data.dataloader.default_collate(batch)

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING  (LIME + CLAHE — unchanged from original FLAIC)
# ─────────────────────────────────────────────────────────────────────────────
def lime_enhance(img_f, alpha=0.6, gamma=2.2, iters=10):
    """
    LIME (Low-light Image Enhancement) iteratively estimates an illumination
    map T and corrects the brightness.  Gamma correction finalises the lift.
    """
    T = img_f.copy()
    for _ in range(iters):
        T = np.clip(img_f / (T + 1e-8), 0, 1)
        T = (T + img_f) * alpha
    return np.clip(np.clip(img_f / (T + 1e-8), 0, 1) ** (1.0 / gamma), 0, 1).astype(np.float32)


def preprocess_nir(nir_t):
    """
    Apply LIME enhancement + CLAHE on a batch of NIR tensors.
    LIME corrects global illumination; CLAHE boosts local contrast.
    Both reduce the illumination bias that makes NIR colorization harder.
    """
    out = []
    for i in range(nir_t.shape[0]):
        img = ((nir_t[i, 0].cpu().numpy() + 1.0) * 127.5).astype(np.uint8)
        e   = lime_enhance(img.astype(np.float32) / 255.0)
        e   = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(
                  (e * 255).astype(np.uint8))
        out.append(torch.from_numpy(e.astype(np.float32) / 127.5 - 1.0).unsqueeze(0))
    return torch.stack(out).to(nir_t.device)


# ─────────────────────────────────────────────────────────────────────────────
# DWT SUBBANDS  (unchanged from original FLAIC)
# ─────────────────────────────────────────────────────────────────────────────
def extract_subbands(nir_1ch):
    """
    Haar-like 2D DWT: produces LH (horizontal edges), HL (vertical edges),
    HH (diagonal detail) subbands.  Each is upsampled back to original size
    and normalised to [-1,1] so they can be concatenated as extra channels.
    These give the model explicit access to edge and texture frequency bands.
    """
    C   = nir_1ch.shape[1]
    dev = nir_1ch.device
    kx  = torch.tensor([[-1,-1],[1,1]], dtype=nir_1ch.dtype, device=dev).view(1,1,2,2).expand(C,1,2,2) / 4.0
    ky  = torch.tensor([[-1,1],[-1,1]], dtype=nir_1ch.dtype, device=dev).view(1,1,2,2).expand(C,1,2,2) / 4.0
    kd  = torch.tensor([[1,-1],[-1,1]], dtype=nir_1ch.dtype, device=dev).view(1,1,2,2).expand(C,1,2,2) / 4.0
    lh  = F.conv2d(nir_1ch, kx, stride=2, groups=C)
    hl  = F.conv2d(nir_1ch, ky, stride=2, groups=C)
    hh  = F.conv2d(nir_1ch, kd, stride=2, groups=C)
    H, W = nir_1ch.shape[2], nir_1ch.shape[3]

    def _up(b):
        bu = F.interpolate(b, (H, W), mode='bilinear', align_corners=False)
        mn = bu.flatten(1).min(1).values.view(-1,1,1,1)
        mx = bu.flatten(1).max(1).values.view(-1,1,1,1)
        return 2.0 * (bu - mn) / ((mx - mn).clamp(1e-8)) - 1.0

    return _up(lh), _up(hl), _up(hh)


def build_8ch_input(nir_t, nir_enh):
    """
    8-channel input = [raw_NIR, LIME/CLAHE_NIR, LH, HL, HH (raw), LH, HL, HH (enh)]
    This gives the model comprehensive access to brightness, local contrast,
    and edge information at multiple frequency scales.
    """
    return torch.cat(
        [nir_t, nir_enh] + list(extract_subbands(nir_t)) + list(extract_subbands(nir_enh)),
        dim=1)


def build_2ch_input(nir_t, nir_enh):
    return torch.cat([nir_t, nir_enh], dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# SPADE MODULE  (HAQAGen §3.1 — Spatially Adaptive Denormalization)
# ─────────────────────────────────────────────────────────────────────────────
class SPADEBlock(nn.Module):
    """
    SPADE (Spatially Adaptive Denormalization) injects spatially-varying
    color priors from the HSV prediction into the decoder feature maps.

    At each decoder layer, for a feature map F of shape [B, C, h, w]:
        F̃ = γ(hsv_prior) ⊙ F + β(hsv_prior)
    where γ and β are lightweight 1×1 convolutions applied to the HSV prior
    (resized to match the current spatial resolution).

    This tells the decoder "in this region, the color should lean toward
    this hue/saturation" — stabilising the chromatic reconstruction.
    """
    def __init__(self, ch, hsv_ch=3):
        super().__init__()
        self.norm  = nn.InstanceNorm2d(ch, affine=False)
        # γ and β: lightweight conv blocks (HAQAGen Eq. 1)
        self.gamma = nn.Conv2d(hsv_ch, ch, 1, bias=True)
        self.beta  = nn.Conv2d(hsv_ch, ch, 1, bias=True)
        # Initialise so the default is a no-op (γ≈1, β≈0)
        nn.init.zeros_(self.gamma.weight); nn.init.ones_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight);  nn.init.zeros_(self.beta.bias)

    def forward(self, x, hsv_prior):
        # Resize HSV prior to match current feature map resolution
        if hsv_prior.shape[2:] != x.shape[2:]:
            hsv_prior = F.interpolate(hsv_prior, x.shape[2:],
                                      mode='bilinear', align_corners=False)
        gamma = self.gamma(hsv_prior)
        beta  = self.beta(hsv_prior)
        return self.norm(x) * gamma + beta


# ─────────────────────────────────────────────────────────────────────────────
# HSV PREDICTOR BRANCH  (HAQAGen — branch GB)
# ─────────────────────────────────────────────────────────────────────────────
class HSVPredictor(nn.Module):
    """
    Compact depthwise-separable CNN that regresses a dense HSV field from
    the encoder features.  ~4M parameters, deliberately lightweight.

    The predicted HSV map is used two ways:
      1. As a SPADE conditioning signal injected into the RGB decoder
      2. As a supervised output trained against the ground-truth HSV
         (converted from the target RGB via OpenCV)

    Depthwise-separable convolutions: each channel filtered separately
    (depthwise), then channels mixed (pointwise). Same effect as a regular
    conv but ~8× fewer operations.
    """
    def __init__(self, in_ch=256, mid_ch=64, out_ch=3):
        super().__init__()
        def _dsep(ic, oc, k=3, s=1):
            p = k // 2
            return nn.Sequential(
                nn.Conv2d(ic, ic, k, s, p, groups=ic, bias=False),  # depthwise
                nn.Conv2d(ic, oc, 1, bias=False),                   # pointwise
                nn.InstanceNorm2d(oc, affine=True),
                nn.ReLU(inplace=True))
        self.net = nn.Sequential(
            _dsep(in_ch, mid_ch),
            _dsep(mid_ch, mid_ch),
            _dsep(mid_ch, mid_ch),
            nn.Conv2d(mid_ch, out_ch, 1),
            nn.Tanh())

    def forward(self, bottleneck_feat):
        # bottleneck_feat: [B, 256, 64, 64]
        # output: [B, 3, 64, 64] — then upsampled by caller
        return self.net(bottleneck_feat)


# ─────────────────────────────────────────────────────────────────────────────
# FROZEN TEXTURE AUTOENCODER  (HAQAGen §3.2 — feature basis f(·))
# ─────────────────────────────────────────────────────────────────────────────
class TextureAutoencoder(nn.Module):
    """
    Lightweight 4-layer autoencoder (no skip connections) trained once on the
    training set, then frozen.  Its internal feature vectors serve as a stable
    texture basis for the reconstruction loss.

    'No skips' is intentional: skip connections would let the AE bypass the
    texture-encoding layers and learn reconstruction shortcuts.  Without them,
    the bottleneck must encode real texture information to reconstruct well.

    After training, weights are frozen — this gives a consistent, dataset-
    independent measuring stick for texture similarity throughout all training.
    """
    def __init__(self, ch=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, ch,    3, padding=1), nn.ReLU(True),
            nn.Conv2d(ch, ch*2, 3, padding=1, stride=2), nn.ReLU(True),
            nn.Conv2d(ch*2, ch*2, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(ch*2, ch*4, 3, padding=1, stride=2), nn.ReLU(True))
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(ch*4, ch*2, 4, stride=2, padding=1), nn.ReLU(True),
            nn.ConvTranspose2d(ch*2, ch,   4, stride=2, padding=1), nn.ReLU(True),
            nn.Conv2d(ch, 3, 3, padding=1), nn.Tanh())

    def encode(self, x):
        """Returns the bottleneck features — used as texture descriptor."""
        return self.enc(x)

    def forward(self, x):
        return self.dec(self.enc(x))


def pretrain_texture_ae(ae, train_dl, device, epochs=10):
    """
    Trains the texture AE on the training set using pixel-level MSE loss.
    Trains for 40 epochs (increased from 10) to ensure meaningful texture
    features are learned before freezing.
    
    Input and target are both in [-1,1] space (Tanh output matches rgb target).
    After this function returns, all AE parameters are frozen.
    """
    print("\n[TextureAE] Pretraining texture autoencoder...")
    ae.train().to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    best_loss = float('inf')
    patience  = 5
    no_improve = 0

    for ep in range(1, epochs + 1):
        total = 0.0; n = 0
        for b in train_dl:
            if b is None: continue
            rgb  = b['rgb'].to(device)   # [-1, 1]
            recon = ae(rgb)              # AE input and output both in [-1,1]
            loss  = F.mse_loss(recon, rgb)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item(); n += 1

        avg_loss = total / max(n, 1)
        if ep % 5 == 0 or ep == epochs:
            print(f"  AE epoch {ep}/{epochs}  loss={avg_loss:.4f}")

        # Early stopping for AE
        if avg_loss < best_loss - 1e-5:
            best_loss  = avg_loss
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  AE converged at epoch {ep} (loss={avg_loss:.4f})")
                break

    for param in ae.parameters():
        param.requires_grad_(False)
    ae.eval()
    print(f"[TextureAE] Frozen. Final loss={best_loss:.4f}\n")
    return ae

# ─────────────────────────────────────────────────────────────────────────────
# GENERATOR  (SkipResNetGenerator + SPADE conditioning)
# ─────────────────────────────────────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3, bias=False),
            nn.InstanceNorm2d(ch, affine=True), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3, bias=False),
            nn.InstanceNorm2d(ch, affine=True))

    def forward(self, x):
        return x + self.net(x)


class PixelShuffleUp(nn.Module):
    def __init__(self, ic, oc):
        super().__init__()
        self.conv = nn.Conv2d(ic, oc * 4, 3, padding=1, bias=False)
        self.ps   = nn.PixelShuffle(2)
        self.norm = nn.InstanceNorm2d(oc, affine=True)

    def forward(self, x):
        return F.relu(self.norm(self.ps(self.conv(x))), inplace=True)


class SPADEResBlock(nn.Module):
    """
    ResBlock whose normalisation is replaced by SPADE conditioning.
    Used in the decoder to inject HSV color priors at each resolution level.
    """
    def __init__(self, ch, hsv_ch=3):
        super().__init__()
        self.spade1 = SPADEBlock(ch, hsv_ch)
        self.spade2 = SPADEBlock(ch, hsv_ch)
        self.conv1  = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3, bias=False))
        self.conv2  = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3, bias=False))
        self.act    = nn.ReLU(inplace=True)

    def forward(self, x, hsv_prior):
        h = self.act(self.spade1(x, hsv_prior))
        h = self.conv1(h)
        h = self.act(self.spade2(h, hsv_prior))
        h = self.conv2(h)
        return x + h


class EnhancedGenerator(nn.Module):
    """
    The main generator for FLAIC-Enhanced.

    Architecture:
      Encoder:      stem → down1 → down2          (feature sizes: b → 2b → 4b)
      Bottleneck:   12 × ResBlocks                 (256 channels at 64×64)
      HSV branch:   lightweight CNN on bottleneck  (outputs dense HSV prior)
      Decoder:      up1 (SPADE) → up2 (SPADE) → head  (SPADE injects HSV hints)
      Skip conns:   down1→up1,  down2→up2          (preserve fine structure)

    The split between encoder and decoder is exposed so that Approach 4
    (bottleneck feature caching) can be applied at inference time.

    Parameters
    ----------
    in_ch   : number of input channels (8 for enriched input, 2 for ablation)
    use_spade : if False, SPADE blocks are replaced with plain InstanceNorm
    use_hsv  : if False, HSV branch is skipped and SPADE receives zeros
    """
    def __init__(self, in_ch=8, out_ch=3, base=64, n_blocks=8,    #reduced n_blocks from 12 to 8
                 use_spade=True, use_hsv=True):
        super().__init__()
        b = base
        self.use_spade = use_spade
        self.use_hsv   = use_hsv

        # ── Encoder ────────────────────────────────────────────────────────
        self.stem  = nn.Sequential(
            nn.ReflectionPad2d(3), nn.Conv2d(in_ch, b, 7, bias=False),
            nn.InstanceNorm2d(b, affine=True), nn.ReLU(True))

        self.down1 = nn.Sequential(
            nn.Conv2d(b, b*2, 3, padding=1, bias=False), nn.AvgPool2d(2),
            nn.InstanceNorm2d(b*2, affine=True), nn.ReLU(True))

        self.down2 = nn.Sequential(
            nn.Conv2d(b*2, b*4, 3, padding=1, bias=False), nn.AvgPool2d(2),
            nn.InstanceNorm2d(b*4, affine=True), nn.ReLU(True))

        # ── Bottleneck ─────────────────────────────────────────────────────
        self.bottleneck = nn.Sequential(*[ResBlock(b*4) for _ in range(n_blocks)])
        # b*4 = 256 channels at 64×64 (for img_size=256 with 2 downsamples)

        # ── HSV predictor branch (GB) ───────────────────────────────────────
        self.hsv_branch = HSVPredictor(in_ch=b*4, mid_ch=64, out_ch=3) \
            if use_hsv else None

        # ── Decoder (SPADE-conditioned) ────────────────────────────────────
        self.up1 = PixelShuffleUp(b*4, b*2)
        self.up2 = PixelShuffleUp(b*2, b)

        self.skip1_proj = nn.Conv2d(b*2, b*2, 1, bias=False)
        self.skip0_proj = nn.Conv2d(b,   b,   1, bias=False)

        if use_spade:
            self.spade_up1 = SPADEResBlock(b*2, hsv_ch=3)
            self.spade_up2 = SPADEResBlock(b,   hsv_ch=3)

        self.head = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(b, b, 3, bias=False),
            nn.InstanceNorm2d(b, affine=True), nn.ReLU(True),
            nn.ReflectionPad2d(3), nn.Conv2d(b, out_ch, 7), nn.Tanh())

    # ── Split-forward methods for Approach 4 ────────────────────────────────
    def encode(self, x):
        """
        Run only the encoder + bottleneck.
        Returns (bottleneck_features, s0_skip, s1_skip).
        Called separately at inference so the bottleneck can be cached.
        """
        s0 = self.stem(x)
        s1 = self.down1(s0)
        z  = self.bottleneck(self.down2(s1))
        return z, s0, s1

    def decode(self, z, s0, s1):
        """
        Run the decoder given (possibly modified) bottleneck features z.
        Returns (rgb_pred, hsv_pred_or_None).
        """
        # HSV prior from bottleneck
        if self.use_hsv and self.hsv_branch is not None:
            hsv_small = self.hsv_branch(z)   # [B, 3, 64, 64]
            # Upsample to full resolution so SPADE can use it at both decoder scales
            hsv_prior = F.interpolate(hsv_small, scale_factor=4,
                                      mode='bilinear', align_corners=False)
        else:
            hsv_small  = None
            hsv_prior  = torch.zeros(z.shape[0], 3, z.shape[2]*4, z.shape[3]*4,
                                     device=z.device)

        # Upsample + skip connections + SPADE conditioning
        x = self.up1(z) + self.skip1_proj(s1)
        if self.use_spade:
            x = self.spade_up1(x, hsv_prior)

        x = self.up2(x) + self.skip0_proj(s0)
        if self.use_spade:
            x = self.spade_up2(x, hsv_prior)

        rgb_pred = self.head(x)
        # Upsample HSV prediction to full image size for supervision
        hsv_pred = F.interpolate(hsv_small, rgb_pred.shape[2:],
                                  mode='bilinear', align_corners=False) \
                   if hsv_small is not None else None
        return rgb_pred, hsv_pred

    def forward(self, x):
        """Standard forward pass (encoder + decode in one call)."""
        z, s0, s1 = self.encode(x)
        return self.decode(z, s0, s1)


# ─────────────────────────────────────────────────────────────────────────────
# EMA
# ─────────────────────────────────────────────────────────────────────────────
class EMA:
    """
    Exponential Moving Average of model weights.
    Keeps a shadow copy: shadow = decay * shadow + (1-decay) * current.
    At evaluation time, the shadow model (which is smoother and more stable
    than the instantaneous weights) is used.  This typically improves both
    metric scores and visual quality.
    """
    def __init__(self, model, decay=0.993):
        self.shadow = copy.deepcopy(model).eval()
        self.decay  = decay
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s, m in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(m.data * (1. - self.decay))

    def eval_model(self):
        return self.shadow
    
# ─────────────────────────────────────────────────────────────────────────────
# EARLY STOPPING
# ─────────────────────────────────────────────────────────────────────────────
class EarlyStopping:
    """
    Monitors validation PSNR and stops training if no improvement
    is seen for `patience` consecutive evaluations.
    Saves three checkpoints:
      - best_psnr.pth  : best validation PSNR
      - best_ssim.pth  : best validation SSIM
      - last.pth       : most recent epoch (always overwritten)
    """
    def __init__(self, patience=10, min_delta=0.05, ckpt_dir='checkpoints'):
        self.patience    = patience
        self.min_delta   = min_delta
        self.ckpt_dir    = ckpt_dir
        self.best_psnr   = -float('inf')
        self.best_ssim   = -float('inf')
        self.counter     = 0
        self.best_epoch  = 0

    def _save(self, fname, epoch, G, ema):
        path = os.path.join(self.ckpt_dir, fname)
        torch.save({'epoch': epoch,
                    'G':     G.state_dict(),
                    'ema':   ema.shadow.state_dict()}, path)
        print(f"  ✓ Saved {fname} (epoch={epoch})")

    def step(self, val_psnr, val_ssim, epoch, G, ema):
        """
        Call after every validation.
        Returns True if training should stop.
        """
        improved = False

        # Always save last checkpoint
        self._save('last.pth', epoch, G, ema)

        # Save best PSNR
        if val_psnr > self.best_psnr + self.min_delta:
            self.best_psnr  = val_psnr
            self.best_epoch = epoch
            self.counter    = 0
            improved        = True
            self._save('best_psnr.pth', epoch, G, ema)

        # Save best SSIM (independent — may differ from best PSNR epoch)
        if val_ssim > self.best_ssim:
            self.best_ssim = val_ssim
            self._save('best_ssim.pth', epoch, G, ema)

        if not improved:
            self.counter += 1
            print(f"  EarlyStopping: no PSNR improvement for "
                  f"{self.counter}/{self.patience} epochs "
                  f"(best={self.best_psnr:.4f} @ epoch {self.best_epoch})")

        return self.counter >= self.patience

# ─────────────────────────────────────────────────────────────────────────────
# APPROACH 4: BOTTLENECK FEATURE CACHE  (temporal consistency at inference)
# ─────────────────────────────────────────────────────────────────────────────
class BottleneckCache:
    """
    Implements Approach 4: Bottleneck Feature Caching with Additive Residual Injection.

    At inference time, when processing frames sequentially:

      z̃_t = z_t + β_t · sg(z_{t-1})           (Eq. 14 from the document)

    where sg(·) = stop-gradient (cached features are not differentiated through),
    and β_t is adaptive:

      Δ̂_t  = (1 / (C·H·W)) · ‖z_t − z_{t-1}‖₁     (motion estimate, Eq. 16)
      β_t   = β_max · max(0, 1 − Δ̂_t / δ)            (Eq. 17)

    This means:
      • Static regions (small Δ̂_t) → β_t ≈ β_max   → strong temporal anchor
      • Fast motion / scene cuts (large Δ̂_t) → β_t ≈ 0   → no injection

    The cache lives at 64×64 spatial resolution, so pixel-level misalignments
    of a few pixels are negligible — no optical flow is needed.
    """
    def __init__(self, beta_max=0.25, delta=0.05):
        self.beta_max   = beta_max
        self.delta      = delta
        self.z_prev     = None   # cached bottleneck from previous frame

    def reset(self):
        """Call this at the start of each new video sequence."""
        self.z_prev = None

    def inject(self, z_t):
        """
        Given current bottleneck z_t, return z̃_t with temporal residual injected.
        Also updates the cache.

        Parameters
        ----------
        z_t : Tensor [1, C, H, W]  — current frame bottleneck features

        Returns
        -------
        z_tilde : Tensor [1, C, H, W]  — temporally conditioned features
        beta    : float                 — the β value used this step (for logging)
        """
        if self.z_prev is None:
            # First frame: no previous features, pass through unchanged
            self.z_prev = z_t.detach().clone()
            return z_t, 0.0

        # Compute motion estimate at bottleneck scale (Eq. 16)
        delta_hat = (z_t - self.z_prev).abs().mean().item()   # L1 normalised

        # Adaptive β (Eq. 17)
        beta_t = self.beta_max * max(0.0, 1.0 - delta_hat / self.delta)

        # Residual injection (Eq. 14): stop-gradient on cached features
        z_tilde = z_t + beta_t * self.z_prev.detach()

        # Update cache with the injected features (so future frames benefit
        # from the smoothed representation, not the raw current frame)
        self.z_prev = z_tilde.detach().clone()

        return z_tilde, beta_t


# ─────────────────────────────────────────────────────────────────────────────
# LOSSES
# ─────────────────────────────────────────────────────────────────────────────

# ── 1. Multi-Scale SSIM (unchanged) ──────────────────────────────────────────
class MultiScaleSSIMLoss(nn.Module):
    def __init__(self, ws=11, sigma=1.5, sw=(0.25, 0.5, 1.0)):
        super().__init__()
        self.ws, self.sigma, self.sw = ws, sigma, sw

    def _kernel(self, dev):
        c = torch.arange(self.ws, dtype=torch.float32, device=dev) - self.ws // 2
        g = torch.exp(-(c**2) / (2 * self.sigma**2))
        g /= g.sum()
        return g.outer(g).view(1, 1, self.ws, self.ws)

    def _ssim(self, x, y, k):
        C1, C2, pad = 0.01**2, 0.03**2, self.ws // 2
        mx  = F.conv2d(x, k, padding=pad)
        my  = F.conv2d(y, k, padding=pad)
        sx  = F.conv2d(x*x, k, padding=pad) - mx**2
        sy  = F.conv2d(y*y, k, padding=pad) - my**2
        sxy = F.conv2d(x*y, k, padding=pad) - mx * my
        return ((2*mx*my + C1)*(2*sxy + C2) /
                ((mx**2 + my**2 + C1)*(sx + sy + C2))).mean()

    def forward(self, pred, target):
        k = self._kernel(pred.device)
        loss = 0.; p, t = pred, target
        for w in self.sw:
            if p.shape[2] < self.ws:
                break
            loss += w * (1. - sum(self._ssim(p[:,c:c+1], t[:,c:c+1], k)
                                  for c in range(3)) / 3.)
            p, t = F.avg_pool2d(p, 2, 2), F.avg_pool2d(t, 2, 2)
        return loss / sum(self.sw)


# ── 2. LPIPS (unchanged) ─────────────────────────────────────────────────────
class LPIPSLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        if LPIPS_AVAILABLE:
            self.fn    = lpips_lib.LPIPS(net='vgg').to(device)
            self._real = True
        else:
            v  = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features
            self.sl = nn.ModuleList([nn.Sequential(*list(v)[:i])
                                     for i in [4, 9, 18, 27]])
            for param in self.parameters():
                param.requires_grad_(False)
            self.mean = nn.Parameter(
                torch.tensor([0.485,0.456,0.406]).view(1,3,1,1), requires_grad=False)
            self.std  = nn.Parameter(
                torch.tensor([0.229,0.224,0.225]).view(1,3,1,1), requires_grad=False)
            self._real = False

    def forward(self, p, t):
        if self._real:
            return self.fn(p, t).mean()
        p, t = (p+1)/2, (t+1)/2
        p, t = (p-self.mean)/self.std, (t-self.mean)/self.std
        return sum(F.l1_loss(sl(p), sl(t)) for sl in self.sl)


# ── 3. Differentiable CDF Histogram Loss  (HAQAGen §3.2, Eq. 3) ──────────────
class CDFHistogramLoss(nn.Module):
    """
    Computes a soft histogram for each sRGB channel using a triangular kernel,
    then computes the CDF (cumulative sum of the histogram), and penalises
    the L1 distance between predicted and target CDFs channel-wise.

    This aligns global colour statistics without distorting local structure.
    The differentiable soft histogram avoids the hard bin boundaries of a
    regular histogram that would break gradient flow.

    Parameters
    ----------
    B   : number of bins (default 64, as in HAQAGen)
    tau : temperature — controls softness of the triangular kernel
          (lower = sharper bins, closer to a regular histogram)
    """
    def __init__(self, B=64, tau=0.02):
        super().__init__()
        self.B   = B
        self.tau = tau
        # Bin centres uniformly spaced in [-1, 1]
        self.register_buffer('centres', torch.linspace(-1, 1, B))

    def _soft_hist(self, x):
        """
        x : [B_batch, C, H, W] in [-1, 1]
        Returns soft histogram [B_batch, C, B_bins]
        """
        B_batch, C, H, W = x.shape
        x_flat = x.reshape(B_batch, C, -1, 1)          # [B, C, N, 1]
        cb     = self.centres.view(1, 1, 1, self.B)     # [1, 1, 1, B_bins]
        # Triangular kernel: max(0, 1 - |x - c| / tau)
        weights = torch.clamp(1.0 - (x_flat - cb).abs() / self.tau, min=0.0)
        # Average over spatial positions
        h = weights.mean(dim=2)                          # [B, C, B_bins]
        # Normalise so the histogram sums to 1 (like a probability distribution)
        h = h / (h.sum(dim=-1, keepdim=True) + 1e-8)
        return h

    def forward(self, pred, target):
        """
        pred, target : [B, 3, H, W] in [-1, 1]
        Returns scalar CDF L1 loss averaged over channels and batch.
        """
        h_pred   = self._soft_hist(pred)                # [B, 3, B_bins]
        h_target = self._soft_hist(target)

        # CDF = cumulative sum along the bin axis
        cdf_pred   = torch.cumsum(h_pred,   dim=-1)
        cdf_target = torch.cumsum(h_target, dim=-1)

        # L1 distance between CDFs, averaged over bins and channels
        return (cdf_pred - cdf_target).abs().mean()


# ── 4. Texture Feature Loss using frozen AE  (HAQAGen §3.2 — Eq. 3 terms α,γ) ─
class TextureFeatureLoss(nn.Module):
    """
    Compares deep features extracted by the frozen texture autoencoder.
    Two complementary terms (from HAQAGen Eq. 3):
      α * ‖f(ŷ) − f(y)‖²₂           (L2 feature distance — penalises large gaps)
      γ * (1 − cos(f(ŷ), f(y)))     (cosine similarity — penalises style mismatch)

    Features are instance-normalised before comparison so the loss focuses
    on texture pattern rather than overall brightness (HAQAGen §3.3).
    """
    def __init__(self, ae: TextureAutoencoder, alpha=1.0, gamma=1.0):
        super().__init__()
        self.ae    = ae     # frozen — no gradients flow through it
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        # AE works in [-1,1] space directly
        p_clamped = pred.clamp(-1, 1)
        t_clamped = target.clamp(-1, 1)

        with torch.no_grad():
            fp = self.ae.encode(p_clamped)
            ft = self.ae.encode(t_clamped)

        # Instance normalisation: remove per-sample mean and std
        def _in(f):
            mu  = f.mean(dim=(2,3), keepdim=True)
            std = f.std(dim=(2,3), keepdim=True).clamp(1e-8)
            return (f - mu) / std

        fp_n = _in(fp); ft_n = _in(ft)

        # L2 distance
        l2 = F.mse_loss(fp_n, ft_n)

        # Cosine dissimilarity
        fp_flat = fp_n.flatten(1)
        ft_flat = ft_n.flatten(1)
        cos_sim = F.cosine_similarity(fp_flat, ft_flat, dim=1).mean()

        return self.alpha * l2 + self.gamma * (1.0 - cos_sim)


# ── 5. VGG Perceptual Loss  (HAQAGen §3.2 — Eq. 3 term δ) ────────────────────
class VGGPerceptualLoss(nn.Module):
    """
    Extracts relu4_2 activations from frozen VGG-19 and compares them.
    Captures mid-level semantic structure: faces look like faces, trees like
    trees, even if exact pixel values differ slightly.
    Weight δ=0.2 keeps this as a supporting signal, not the primary driver.
    """
    def __init__(self, device):
        super().__init__()
        vgg    = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features
        # relu4_2 = up to layer 27 (0-indexed)
        self.g = nn.Sequential(*list(vgg)[:27]).to(device).eval()
        for p in self.g.parameters():
            p.requires_grad_(False)
        self.mean = torch.tensor([0.485,0.456,0.406], device=device).view(1,3,1,1)
        self.std  = torch.tensor([0.229,0.224,0.225], device=device).view(1,3,1,1)

    def forward(self, pred, target):
        p = ((pred   + 1) / 2 - self.mean) / self.std
        t = ((target + 1) / 2 - self.mean) / self.std
        return F.mse_loss(self.g(p), self.g(t))


# ─────────────────────────────────────────────────────────────────────────────
# COMPOSITE RECONSTRUCTION LOSS  (HAQAGen §3.2 — full Lrec)
# ─────────────────────────────────────────────────────────────────────────────
class HAQAGenReconLoss(nn.Module):
    """
    The full HAQAGen reconstruction loss:
        Lrec = α·L_texture  +  β·L_CDF  +  γ·L_cosine  +  δ·L_VGG
               ↑ from TextureFeatureLoss  ↑ histogram   (included in TextureFeatureLoss)

    Plus:
        L_HSV = MSE(ŷ_hsv, y_hsv)   — HSV branch auxiliary supervision

    Weights follow the HAQAGen paper defaults: α=1.0, β=1.5, γ=1.0, δ=0.2
    """
    def __init__(self, ae, device,
                 lam_hist=1.5, lam_texture=1.0, lam_vgg=0.2, lam_hsv=0.5,
                 hist_bins=64, hist_tau=0.02,
                 use_hist=True, use_texture=True, use_vgg=True, use_hsv=True):
        super().__init__()
        self.lam_hist    = lam_hist    if use_hist    else 0.0
        self.lam_texture = lam_texture if use_texture else 0.0
        self.lam_vgg     = lam_vgg    if use_vgg     else 0.0
        self.lam_hsv     = lam_hsv    if use_hsv     else 0.0

        self.hist_loss    = CDFHistogramLoss(hist_bins, hist_tau)  if use_hist    else None
        self.texture_loss = TextureFeatureLoss(ae)                 if use_texture else None
        self.vgg_loss     = VGGPerceptualLoss(device)              if use_vgg     else None

    def forward(self, pred_rgb, target_rgb, pred_hsv=None, target_hsv=None):
        """
        pred_rgb, target_rgb  : [B, 3, H, W]  in [-1,1]
        pred_hsv, target_hsv  : [B, 3, H, W]  in [-1,1]  (optional)
        Returns scalar total loss.
        """
        total = torch.zeros(1, device=pred_rgb.device, dtype=pred_rgb.dtype).squeeze()

        if self.hist_loss is not None:
            total = total + self.lam_hist * self.hist_loss(pred_rgb, target_rgb)

        if self.texture_loss is not None:
            total = total + self.lam_texture * self.texture_loss(pred_rgb, target_rgb)

        if self.vgg_loss is not None:
            total = total + self.lam_vgg * self.vgg_loss(pred_rgb, target_rgb)

        if (self.lam_hsv > 0 and pred_hsv is not None and target_hsv is not None):
            # Resize target HSV to match predicted HSV resolution if needed
            if pred_hsv.shape != target_hsv.shape:
                target_hsv = F.interpolate(target_hsv, pred_hsv.shape[2:],
                                           mode='bilinear', align_corners=False)
            total = total + self.lam_hsv * F.mse_loss(pred_hsv, target_hsv)

        return total


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def make_scheduler(opt, epochs, warmup=10):
    def lr_lambda(ep):
        if ep < warmup:
            return (ep + 1) / warmup
        progress = (ep - warmup) / max(epochs - warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)


@torch.no_grad()
def psnr_fn(p, t):
    return (10 * torch.log10(4. / F.mse_loss(p, t).clamp(1e-10))).item()


# Module-level instance — reused across all ssim_val calls
_msssim_fn = MultiScaleSSIMLoss()

def ssim_val(p, t):
    return (1. - _msssim_fn(p.cpu(), t.cpu())).item()


def t2img(t):
    return ((t[0].detach().cpu().clamp(-1,1)+1)*127.5).byte().permute(1,2,0).numpy()


def t2gray(t):
    return ((t[0,0].detach().cpu().clamp(-1,1)+1)*127.5).byte().numpy()


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE  (with optional bottleneck caching for video)
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def infer_frame(G, inp, cache: BottleneckCache = None, use_bottleneck=True):
    """
    Run inference on a single frame (or batch of independent frames).

    If cache is provided and use_bottleneck=True, the bottleneck features
    are retrieved, modified with the temporal residual from the cache,
    and the cache is updated.  This implements Approach 4 at inference time.

    Parameters
    ----------
    G             : EnhancedGenerator (eval mode)
    inp           : [B, 8, H, W] pre-built 8-channel input
    cache         : BottleneckCache instance (None = no temporal caching)
    use_bottleneck: bool — whether to apply the residual injection

    Returns
    -------
    pred_rgb : [B, 3, H, W]
    pred_hsv : [B, 3, H, W] or None
    beta     : float — β used this step (0.0 if no cache)
    """
    if cache is None or not use_bottleneck:
        pred_rgb, pred_hsv = G(inp)
        return pred_rgb, pred_hsv, 0.0

    # Split forward pass for bottleneck injection
    z, s0, s1 = G.encode(inp)
    z_tilde, beta = cache.inject(z)
    pred_rgb, pred_hsv = G.decode(z_tilde, s0, s1)
    return pred_rgb, pred_hsv, beta


@torch.no_grad()
def evaluate(G, loader, device, c_lpips, use_bottleneck=False):
    G.eval()
    ps = ss = lp = n = 0.
    cache = BottleneckCache() if use_bottleneck else None
    previous_sequence = None
    for b in loader:
        if b is None:
            continue
        if cache:
            current_sequence = b["sequence"][0]

            if current_sequence != previous_sequence:
                cache.reset()
                previous_sequence = current_sequence
        nir, rgb = b['nir'].to(device), b['rgb'].to(device)
        nir_enh = b['nir_enh'].to(device)
        inp      = build_8ch_input(nir, nir_enh)
        pred, _, _ = infer_frame(G, inp, cache, use_bottleneck)
        ps += psnr_fn(pred, rgb)
        ss += ssim_val(pred, rgb)
        lp += c_lpips(pred, rgb).item()
        n  += 1
    return {'psnr': ps / max(n,1), 'ssim': ss / max(n,1), 'lpips': lp / max(n,1)}


# ─────────────────────────────────────────────────────────────────────────────
# FULL TEST SET INFERENCE
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def run_inference(G, test_dl, device, c_lpips, out_dir,
                  use_bottleneck=False, beta_max=0.25, motion_delta=0.05):
    G.eval()
    vis_dir = os.path.join(out_dir, 'test_visuals')
    os.makedirs(vis_dir, exist_ok=True)

    cache = BottleneckCache(beta_max=beta_max, delta=motion_delta) \
            if use_bottleneck else None
    previous_sequence = None

    rows = []
    ps_all, ss_all, lp_all = [], [], []

    for b in test_dl:
        if b is None:
            continue
        if cache:
            current_sequence = b["sequence"][0]

            if current_sequence != previous_sequence:
                cache.reset()
                previous_sequence = current_sequence
        nir   = b['nir'].to(device)
        rgb   = b['rgb'].to(device)
        names = b['name']
        nir_enh = b['nir_enh'].to(device)
        inp      = build_8ch_input(nir, nir_enh)
        pred, pred_hsv, beta = infer_frame(G, inp, cache, use_bottleneck)

        for i in range(nir.shape[0]):
            p_i  = pred[i:i+1]
            t_i  = rgb[i:i+1]
            name = names[i]
            ps   = psnr_fn(p_i, t_i)
            ss   = ssim_val(p_i, t_i)
            lp   = c_lpips(p_i, t_i).item()
            ps_all.append(ps); ss_all.append(ss); lp_all.append(lp)
            rows.append({'name': name, 'psnr': ps, 'ssim': ss, 'lpips': lp})

            fig, ax = plt.subplots(1, 3, figsize=(12, 4))
            fig.suptitle(f'{name}  PSNR={ps:.2f}  SSIM={ss:.4f}  LPIPS={lp:.4f}  β={beta:.3f}',
                         fontsize=9)
            ax[0].imshow(t2gray(nir[i:i+1]),  cmap='gray')
            ax[0].set_title('NIR'); ax[0].axis('off')
            ax[1].imshow(t2img(pred[i:i+1]))
            ax[1].set_title('Pred'); ax[1].axis('off')
            ax[2].imshow(t2img(rgb[i:i+1]))
            ax[2].set_title('GT'); ax[2].axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(vis_dir, f'{name}.png'), dpi=100, bbox_inches='tight')
            plt.close()

    # Per-image CSV
    csv_path = os.path.join(out_dir, 'test_scores_per_image.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['name','psnr','ssim','lpips'])
        w.writeheader(); w.writerows(rows)

    # Summary CSV
    summary_path = os.path.join(out_dir, 'test_scores_summary.csv')
    with open(summary_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Metric','Mean','Std','Min','Max'])
        for m, vals in [('PSNR',ps_all),('SSIM',ss_all),('LPIPS',lp_all)]:
            w.writerow([m, f'{np.mean(vals):.4f}', f'{np.std(vals):.4f}',
                           f'{np.min(vals):.4f}',  f'{np.max(vals):.4f}'])

    print(f"\n{'='*55}")
    print(f"  TEST SET RESULTS  ({len(rows)} images)")
    print(f"{'='*55}")
    print(f"  PSNR  : {np.mean(ps_all):.4f} ± {np.std(ps_all):.4f}")
    print(f"  SSIM  : {np.mean(ss_all):.4f} ± {np.std(ss_all):.4f}")
    print(f"  LPIPS : {np.mean(lp_all):.4f} ± {np.std(lp_all):.4f}")
    print(f"{'='*55}")
    print(f"  Per-image CSV  → {csv_path}")
    print(f"  Summary  CSV   → {summary_path}")
    print(f"  Visuals        → {vis_dir}/")
    return {'psnr': np.mean(ps_all), 'ssim': np.mean(ss_all), 'lpips': np.mean(lp_all)}


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING CURVES PLOT
# ─────────────────────────────────────────────────────────────────────────────
def plot_train_val_curves(train_log, val_log, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    tr_ep   = [x['epoch']       for x in train_log]
    val_ep   = [x['epoch'] for x in val_log]
    tr_loss = [x['train_loss']  for x in train_log]
    tr_ps   = [x['train_psnr']  for x in train_log]
    tr_ss   = [x['train_ssim']  for x in train_log]
    tr_lp   = [x['train_lpips'] for x in train_log]
    val_ps   = [x['psnr']  for x in val_log]
    val_ss   = [x['ssim']  for x in val_log]
    val_lp   = [x['lpips'] for x in val_log]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('FLAIC-Enhanced — Train & Test Metrics vs Epoch',
                 fontsize=13, fontweight='bold')

    ax = axes[0,0]
    ax.plot(tr_ep, tr_loss, color='steelblue', linewidth=1.5, label='Train Loss')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.set_title('Training Loss'); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[0,1]
    ax.plot(tr_ep, tr_ps, color='steelblue',  linewidth=1.5, label='Train PSNR')
    ax.plot(val_ep, val_ps, color='darkorange', linewidth=1.5, label='Val PSNR', linestyle='--')
    ax.set_xlabel('Epoch'); ax.set_ylabel('PSNR (dB)')
    ax.set_title('PSNR ↑'); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1,0]
    ax.plot(tr_ep, tr_ss, color='steelblue',  linewidth=1.5, label='Train SSIM')
    ax.plot(val_ep, val_ss, color='darkorange', linewidth=1.5, label='Val SSIM', linestyle='--')
    ax.set_xlabel('Epoch'); ax.set_ylabel('SSIM')
    ax.set_title('SSIM ↑'); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1,1]
    ax.plot(tr_ep, tr_lp, color='steelblue',  linewidth=1.5, label='Train LPIPS')
    ax.plot(val_ep, val_lp, color='darkorange', linewidth=1.5, label='Val LPIPS', linestyle='--')
    ax.set_xlabel('Epoch'); ax.set_ylabel('LPIPS')
    ax.set_title('LPIPS ↓'); ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(out_dir, 'train_val_curves.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Metric curves → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# ABLATION STUDY
# ─────────────────────────────────────────────────────────────────────────────
def run_ablation_variant(variant_name, args, train_dl, test_dl, device,
                         ae=None,             # frozen texture AE (shared across variants)
                         use_ms_ssim=True, use_lpips=True,
                         use_ema=True,   use_lime_clahe=True, use_8ch=True,
                         use_spade=True, use_hsv=True,
                         use_hist=True,  use_texture=True, use_vgg=True,
                         use_bottleneck=False):
    """
    Train and evaluate a single ablation variant.
    All HAQAGen + Approach 4 components can be individually toggled.
    """
    if use_texture and ae is None:
      raise ValueError("Texture loss enabled but ae=None")
    print(f"\n{'─'*55}")
    print(f"  ABLATION: {variant_name}")
    print(f"{'─'*55}")
    set_seed(args.seed)

    in_ch = 8 if use_8ch else 2
    G = EnhancedGenerator(in_ch=in_ch, use_spade=use_spade, use_hsv=use_hsv).to(device)
    ema = EMA(G, args.ema_decay)
    opt = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    epochs_to_run = args.ablation_epochs
    sch = make_scheduler(opt, epochs_to_run)

    loss_ms   = MultiScaleSSIMLoss().to(device)  if use_ms_ssim else None
    loss_lp   = LPIPSLoss(device)                if use_lpips   else None
    loss_haqa = HAQAGenReconLoss(
        ae, device,
        lam_hist=args.lam_hist,    lam_texture=args.lam_texture,
        lam_vgg=args.lam_vgg,      lam_hsv=args.lam_hsv,
        hist_bins=args.hist_bins,  hist_tau=args.hist_tau,
        use_hist=use_hist, use_texture=use_texture,
        use_vgg=use_vgg,  use_hsv=use_hsv).to(device)

    def _build(nir, nir_enh):
        return build_8ch_input(nir, nir_enh) if use_8ch else build_2ch_input(nir, nir_enh)


    for ep in range(1, epochs_to_run + 1):
        G.train()
        for b in train_dl:
            if b is None:
                continue
            nir, rgb, hsv = b['nir'].to(device), b['rgb'].to(device), b['hsv'].to(device)
            nir_enh = b['nir_enh'].to(device) if use_lime_clahe else b['nir'].to(device)
            inp     = _build(nir, nir_enh)
            pred_rgb, pred_hsv = G(inp)

            lg = torch.zeros(1, device=device).squeeze()
            if loss_ms  is not None: lg = lg + loss_ms(pred_rgb, rgb)
            if loss_lp  is not None: lg = lg + loss_lp(pred_rgb, rgb)
            lg = lg + loss_haqa(pred_rgb, rgb, pred_hsv, hsv)
            if loss_ms is None and loss_lp is None and \
               not any([use_hist, use_texture, use_vgg, use_hsv]):
                lg = F.l1_loss(pred_rgb, rgb)    # fallback

            opt.zero_grad(); lg.backward(); opt.step()
            if use_ema:
                ema.update(G)
        sch.step()
        if ep % 10 == 0 or ep == epochs_to_run:
            print(f"  [{variant_name}] Ep {ep}/{epochs_to_run}")

    eval_G  = ema.eval_model() if use_ema else (G.eval() or G)
    c_lpips = LPIPSLoss(device)
    ps_all, ss_all, lp_all = [], [], []

    cache = BottleneckCache(args.beta_max, args.motion_delta) if use_bottleneck else None
    

    eval_G.eval()
    with torch.no_grad():
        for b in test_dl:
            if b is None:
                continue
            if cache:
                cache.reset()
            nir, rgb = b['nir'].to(device), b['rgb'].to(device)
            nir_enh = b['nir_enh'].to(device) if use_lime_clahe else b['nir'].to(device)
            inp  = _build(nir, nir_enh)
            pred, _, _ = infer_frame(eval_G, inp, cache, use_bottleneck)
            for i in range(nir.shape[0]):
                ps_all.append(psnr_fn(pred[i:i+1], rgb[i:i+1]))
                ss_all.append(ssim_val(pred[i:i+1], rgb[i:i+1]))
                lp_all.append(c_lpips(pred[i:i+1], rgb[i:i+1]).item())

    return {
        'psnr':  float(np.mean(ps_all)),
        'ssim':  float(np.mean(ss_all)),
        'lpips': float(np.mean(lp_all)),
    }


def save_ablation_table(results, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    full = results[0]
    ref_psnr, ref_ssim, ref_lpips = full['psnr'], full['ssim'], full['lpips']

    csv_path   = os.path.join(out_dir, 'ablation_table.csv')
    fieldnames = ['Variant','PSNR (dB)↑','ΔPSNR','SSIM↑','ΔSSIM','LPIPS↓','ΔLPIPS']
    rows_out   = []

    for r in results:
        rows_out.append({
            'Variant':    r['variant'],
            'PSNR (dB)↑': f"{r['psnr']:.4f}",
            'ΔPSNR':       f"{r['psnr']  - ref_psnr:+.4f}",
            'SSIM↑':       f"{r['ssim']:.4f}",
            'ΔSSIM':       f"{r['ssim']  - ref_ssim:+.4f}",
            'LPIPS↓':      f"{r['lpips']:.4f}",
            'ΔLPIPS':      f"{r['lpips'] - ref_lpips:+.4f}",
        })

    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader(); w.writerows(rows_out)

    col_w  = [30, 12, 10, 10, 10, 10, 10]
    header = (f"{'Variant':<{col_w[0]}} {'PSNR (dB)↑':>{col_w[1]}} {'ΔPSNR':>{col_w[2]}}"
              f" {'SSIM↑':>{col_w[3]}} {'ΔSSIM':>{col_w[4]}}"
              f" {'LPIPS↓':>{col_w[5]}} {'ΔLPIPS':>{col_w[6]}}")
    sep = '─' * sum(col_w + [len(col_w)])

    print(f"\n{'='*75}")
    print("  ABLATION STUDY RESULTS")
    print(f"{'='*75}")
    print(header); print(sep)
    for r in rows_out:
        print(f"{r['Variant']:<{col_w[0]}} {r['PSNR (dB)↑']:>{col_w[1]}} {r['ΔPSNR']:>{col_w[2]}}"
              f" {r['SSIM↑']:>{col_w[3]}} {r['ΔSSIM']:>{col_w[4]}}"
              f" {r['LPIPS↓']:>{col_w[5]}} {r['ΔLPIPS']:>{col_w[6]}}")
    print(f"{'='*75}")
    print(f"  Ablation table → {csv_path}\n")

    # Bar chart
    variants = [(r['Variant']) for r in results]
    psnrs    = [float(r['PSNR (dB)↑']) for r in results]
    ssims    = [float(r['SSIM↑']) for r in results]
    lpipss   = [float(r['LPIPS↓']) for r in results]
    x        = np.arange(len(variants))
    cmap     = plt.cm.tab10.colors

    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    fig.suptitle('Ablation Study — Test Set Metrics', fontsize=13, fontweight='bold')
    metric_map = {'PSNR (dB)': 'psnr','SSIM': 'ssim','LPIPS': 'lpips'}

    for ax, vals, ylabel, title, best_fn in zip(
            axes,
            [psnrs, ssims, lpipss],
            ['PSNR (dB)', 'SSIM', 'LPIPS'],
            ['PSNR ↑', 'SSIM ↑', 'LPIPS ↓'],
            [max, max, min]):
        bars = ax.bar(x, vals, color=cmap[:len(variants)], edgecolor='black', linewidth=0.7)
        best_val = best_fn(vals)
        metric_key = metric_map[ylabel]
        for bar, v in zip(bars, vals):
            if v == best_val:
                bar.set_facecolor('gold')
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + (max(vals)-min(vals))*0.01,
                    f'{v:.4f}', ha='center', va='bottom', fontsize=7, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(variants, rotation=30, ha='right', fontsize=7)
        ax.set_ylabel(ylabel); ax.set_title(title)
        ax.set_ylim(min(vals)*0.97, max(vals)*1.05)
        ax.grid(axis='y', alpha=0.3)
        ax.axhline(y=full[metric_key],color='red',linestyle='--',linewidth=1.0,alpha=0.7,label='Full Model')
        ax.legend(fontsize=7)

    plt.tight_layout()
    fig_path = os.path.join(out_dir, 'ablation_barchart.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Ablation bar chart → {fig_path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────
def train(args, train_dl, val_dl, test_dl, device, out_dir, c_lpips_eval, ae):
    """
    Full-model training.

    Loss = MS-SSIM  +  LPIPS  +  HAQAGen Lrec (histogram + texture AE + VGG + HSV)

    The HAQAGen Lrec components are:
      • CDF histogram loss    (lam_hist   = 1.5)   — global colour statistics
      • Texture AE loss       (lam_texture= 1.0)   — high-frequency texture
      • VGG perceptual loss   (lam_vgg    = 0.2)   — semantic mid-level structure
      • HSV branch MSE        (lam_hsv    = 0.5)   — explicit hue/saturation target
    """
    _ = test_dl
    set_seed(args.seed)
    os.makedirs(f"{out_dir}/checkpoints", exist_ok=True)
    os.makedirs(f"{out_dir}/samples",     exist_ok=True)

    use_spade = not args.no_spade
    use_hsv   = not args.no_hsv

    G   = EnhancedGenerator(in_ch=8, use_spade=use_spade, use_hsv=use_hsv).to(device)
    #G   = torch.compile(G, mode='reduce-overhead') 
    ema = EMA(G, args.ema_decay)
    opt = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    sch = make_scheduler(opt, args.epochs)
    scaler = torch.amp.GradScaler("cuda")

    losses = {
        'ms':   MultiScaleSSIMLoss().to(device),
        'lp':   LPIPSLoss(device),
        'haqa': HAQAGenReconLoss(
            ae, device,
            lam_hist=args.lam_hist,    lam_texture=args.lam_texture,
            lam_vgg=args.lam_vgg,      lam_hsv=args.lam_hsv,
            hist_bins=args.hist_bins,  hist_tau=args.hist_tau,
            use_hist=not args.no_hist,
            use_texture=not args.no_texture,
            use_vgg=not args.no_vgg,
            use_hsv=use_hsv).to(device),
    }

    # Grab a fixed sample batch for visualisation
    sample_batch = None
    for _b in train_dl:
        if _b is not None:
            sample_batch = _b
            break

    train_log = []
    val_log   = []

    # ── Early stopping + val eval every epoch ────────────────────────────────
    early_stop = EarlyStopping(
        patience=10,
        min_delta=0.01,
        ckpt_dir=f"{out_dir}/checkpoints"
    )
    
    use_bottleneck = not args.no_bottleneck and args.video_mode

    print(f"\n[Training] {args.epochs} epochs | device={device} | seed={args.seed}")
    print(f"  SPADE={use_spade}  HSV-branch={use_hsv}  BottleneckCache={use_bottleneck}")
    print(f"  Loss: MS-SSIM + LPIPS + CDF-hist({not args.no_hist}) + "
          f"TextureAE({not args.no_texture}) + VGG({not args.no_vgg}) + "
          f"HSV({use_hsv})")

    for ep in range(1, args.epochs + 1):
        G.train()
        ep_loss = ep_ps = ep_ss = ep_lp = ep_n = 0.0

        for b in train_dl:
            if b is None:
                continue
            nir, rgb, hsv = (b['nir'].to(device),
                             b['rgb'].to(device),
                             b['hsv'].to(device))
            nir_enh = b['nir_enh'].to(device)
            inp      = build_8ch_input(nir, nir_enh)
            # FIXED CODE — forward pass in fp16, losses in fp32
            with torch.amp.autocast("cuda", dtype=torch.float16):
               pred_rgb, pred_hsv = G(inp)   # only the generator runs in fp16

            # Cast back to fp32 BEFORE computing any loss
            pred_rgb_32 = pred_rgb.float()
            pred_hsv_32 = pred_hsv.float() if pred_hsv is not None else None
            rgb_32       = rgb.float()
            hsv_32       = hsv.float()
            # ── Composite loss (all in fp32 now) ──────────────────────────
            lg  = losses['ms'](pred_rgb_32, rgb_32) * args.lam_ms_ssim
            lg  = lg + losses['lp'](pred_rgb_32, rgb_32) * args.lam_lpips
            lg  = lg + losses['haqa'](pred_rgb_32, rgb_32, pred_hsv_32, hsv_32)

            opt.zero_grad(set_to_none=True)

            scaler.scale(lg).backward()
            scaler.step(opt)
            scaler.update()
            
            ema.update(G)

            ep_loss += lg.item()
            with torch.no_grad():
                ep_ps += psnr_fn(pred_rgb, rgb)
                ep_lp += c_lpips_eval(pred_rgb, rgb).item()
            ep_n += 1

        sch.step()
        n_bat = max(ep_n, 1)
        avg_loss = ep_loss / n_bat
        train_log.append({
            'epoch':       ep,
            'train_loss':  avg_loss,
            'train_psnr':  ep_ps / n_bat,
            'train_ssim':  None,  
            'train_lpips': ep_lp / n_bat,
        })

        # ── Test evaluation ───────────────────────────────────────────────
        # ── Validation after EVERY epoch ─────────────────────────────────────
        val = evaluate(ema.eval_model(), val_dl, device, c_lpips_eval,
                       use_bottleneck=use_bottleneck)
        val['epoch'] = ep
        val_log.append(val)
        print(f"  Ep {ep:3d}/{args.epochs} | Loss={avg_loss:.4f} "
              f"| ValPSNR={val['psnr']:.4f} "
              f"| ValSSIM={val['ssim']:.4f} "
              f"| ValLPIPS={val['lpips']:.4f}")

        # Early stopping check
        # Early stopping check
        should_stop = early_stop.step(val['psnr'], val['ssim'], ep, G, ema)
        if should_stop and ep > 10:
            print(f"\n  Early stopping triggered at epoch {ep}.")
            print(f"  Best epoch: {early_stop.best_epoch} | Best ValPSNR: {early_stop.best_psnr:.4f}")
            _save_sample_grid = True
        else:
            _save_sample_grid = (ep % 10 == 0 or ep == args.epochs)

        # ── Sample grid ───────────────────────────────────────────────────
        if _save_sample_grid and sample_batch is not None:
            G.eval()
            with torch.no_grad():
                s_nir = sample_batch['nir'][:2].to(device)
                s_rgb = sample_batch['rgb'][:2].to(device)
                s_enh = sample_batch['nir_enh'][:2].to(device)
                s_inp = build_8ch_input(s_nir, s_enh)
                s_pred, _ = ema.eval_model()(s_inp)

            n_show = s_nir.shape[0]
            fig, axes = plt.subplots(n_show, 3, figsize=(12, 4*n_show))
            fig.suptitle(f'Epoch {ep} — EMA samples', fontsize=11)
            if n_show == 1:
                axes = axes[None, :]
            for row in range(n_show):
                name = sample_batch['name'][row]
                axes[row,0].imshow(t2gray(s_nir[row:row+1]), cmap='gray')
                axes[row,0].set_title(f'NIR [{row+1}] {name}'); axes[row,0].axis('off')
                axes[row,1].imshow(t2img(s_pred[row:row+1]))
                axes[row,1].set_title(f'Predicted [{row+1}]'); axes[row,1].axis('off')
                axes[row,2].imshow(t2img(s_rgb[row:row+1]))
                axes[row,2].set_title(f'GT [{row+1}]'); axes[row,2].axis('off')
            plt.tight_layout()
            save_path = f"{out_dir}/samples/epoch_{ep:04d}.png"
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            plt.close()
            G.train()

        # ── Checkpoint ────────────────────────────────────────────────────
        if ep % 50 == 0 or ep == args.epochs:
            torch.save({'epoch': ep,
                        'G':   G.state_dict(),
                        'ema': ema.shadow.state_dict()},
                       f"{out_dir}/checkpoints/epoch_{ep:04d}.pth")
        if should_stop and ep > 10:
            break

    torch.save({'epoch': args.epochs,
                'G':   G.state_dict(),
                'ema': ema.shadow.state_dict()},
               f"{out_dir}/checkpoints/final.pth")

    # ── Load best model for final test inference ──────────────────────────────
    best_ckpt = torch.load(f"{out_dir}/checkpoints/best_psnr.pth", map_location=device)
    ema.shadow.load_state_dict(best_ckpt['ema'])
    print(f"\n  Loaded best model from epoch {best_ckpt['epoch']} for final inference.")

    plot_train_val_curves(train_log, val_log, out_dir)

    log_csv = os.path.join(out_dir, 'train_log.csv')
    with open(log_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['epoch','train_loss','train_psnr','train_ssim','train_lpips'])
        w.writeheader(); w.writerows(train_log)

    val_csv = os.path.join(out_dir, 'val_log.csv')
    with open(val_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['epoch','psnr','ssim','lpips'])
        w.writeheader(); w.writerows(val_log)

    print(f"\n  Checkpoints   → {out_dir}/checkpoints/")
    print(f"  Train log CSV → {log_csv}")
    print(f"  Val log CSV   → {val_csv}")
    return ema.eval_model(), train_log, val_log
 
# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    args   = parse_args()
    device = torch.device(args.device)
    os.makedirs(args.results_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  FLAIC-Enhanced: HAQAGen + TCVC-Approach4")
    print(f"{'='*60}")
    print(f"  Device  : {device}")
    print(f"  Seed    : {args.seed}")
    print(f"  Data    : {args.data_root}")
    print(f"  Results : {args.results_dir}")

    # ── Data ─────────────────────────────────────────────────────────────────
    train_pairs, val_pairs, test_pairs = load_split_pairs(args.data_root)
    assert len(train_pairs) > 0, "No training pairs found!"
    assert len(val_pairs)   > 0, "No val pairs found!"
    assert len(test_pairs)  > 0, "No test pairs found!"

    tr_ds  = NIRRGBDataset(train_pairs, args.img_size, augment=True)
    val_ds = NIRRGBDataset(val_pairs,   args.img_size, augment=False)
    te_ds  = NIRRGBDataset(test_pairs,  args.img_size, augment=False)

    tr_dl  = DataLoader(tr_ds,  batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True, persistent_workers=(args.num_workers > 0),
                        drop_last=True, collate_fn=safe_collate)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True, persistent_workers=(args.num_workers > 0),
                        collate_fn=safe_collate)
    te_dl  = DataLoader(te_ds,  batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True, persistent_workers=(args.num_workers > 0),
                        collate_fn=safe_collate)

    # ── Texture AE: pretrain once, then freeze ────────────────────────────────
    ae = TextureAutoencoder().to(device)
    ae = pretrain_texture_ae(ae, tr_dl, device)

    # ── Shared LPIPS evaluator ────────────────────────────────────────────────
    c_lpips = LPIPSLoss(device)

    # ── Train full model ──────────────────────────────────────────────────────
    ema_model, train_log, val_log = train(
        args, tr_dl,val_dl, te_dl, device, args.results_dir, c_lpips, ae)

    # ── Inference on test set ─────────────────────────────────────────────────
    use_bottleneck = not args.no_bottleneck and args.video_mode
    print(f"\n[Inference] Test set | bottleneck_cache={use_bottleneck}")
    full_test = run_inference(
        ema_model, te_dl, device, c_lpips, args.results_dir,
        use_bottleneck=use_bottleneck,
        beta_max=args.beta_max, motion_delta=args.motion_delta)

    # ── Ablation study ────────────────────────────────────────────────────────
    print("\n" + "="*65)
    print("  STARTING ABLATION STUDY  (each variant retrains from scratch)")
    print("="*65)

    ablation_results = [
        {'variant': 'Full Model',
         'psnr': full_test['psnr'], 'ssim': full_test['ssim'], 'lpips': full_test['lpips']},
    ]

    shared = dict(args=args, train_dl=tr_dl, test_dl=te_dl,
                  device=device, ae=ae)

    # Variant 1: w/o SPADE (no local HSV conditioning in decoder)
    m = run_ablation_variant('w/o SPADE', use_spade=False, use_hsv=True, **shared)
    ablation_results.append({'variant': 'w/o SPADE', **m})

    # Variant 2: w/o HSV branch (no dual-branch, no SPADE signal)
    m = run_ablation_variant('w/o HSV branch', use_spade=False, use_hsv=False, **shared)
    ablation_results.append({'variant': 'w/o HSV branch', **m})

    # Variant 3: w/o CDF histogram loss
    m = run_ablation_variant('w/o CDF hist loss', use_hist=False, **shared)
    ablation_results.append({'variant': 'w/o CDF hist loss', **m})

    # Variant 4: w/o frozen texture AE loss
    m = run_ablation_variant('w/o Texture AE', use_texture=False, **shared)
    ablation_results.append({'variant': 'w/o Texture AE', **m})

    # Variant 5: w/o VGG perceptual loss
    m = run_ablation_variant('w/o VGG perceptual', use_vgg=False, **shared)
    ablation_results.append({'variant': 'w/o VGG perceptual', **m})

    # Variant 6: w/o MS-SSIM
    m = run_ablation_variant('w/o MS-SSIM', use_ms_ssim=False, **shared)
    ablation_results.append({'variant': 'w/o MS-SSIM', **m})

    # Variant 7: w/o LPIPS loss
    m = run_ablation_variant('w/o LPIPS loss', use_lpips=False, **shared)
    ablation_results.append({'variant': 'w/o LPIPS loss', **m})

    # Variant 8: w/o EMA
    m = run_ablation_variant('w/o EMA', use_ema=False, **shared)
    ablation_results.append({'variant': 'w/o EMA', **m})

    # Variant 9: w/o LIME/CLAHE preprocessing
    m = run_ablation_variant('w/o LIME/CLAHE', use_lime_clahe=False, **shared)
    ablation_results.append({'variant': 'w/o LIME/CLAHE', **m})

    # Variant 10: w/o 8-channel enrichment (2-ch input)
    m = run_ablation_variant('w/o 8-ch input', use_8ch=False, **shared)
    ablation_results.append({'variant': 'w/o 8-ch input', **m})

    # Variant 11: w/ bottleneck cache (temporal consistency — Approach 4)
    # Variant 11: w/ bottleneck cache — evaluate already-trained full model
    # No retraining needed — bottleneck cache is inference-only
    print("\n── Bottleneck cache: evaluating full model with cache enabled ──")
    c_lpips_abl = LPIPSLoss(device)
    cache = BottleneckCache(args.beta_max, args.motion_delta)
    previous_sequence = None
    ps_all, ss_all, lp_all = [], [], []
    ema_model.eval()
    with torch.no_grad():
        for b in te_dl:
            if b is None:
                continue
            current_sequence = b["sequence"][0]

            if current_sequence != previous_sequence:
                cache.reset()
                previous_sequence = current_sequence
            nir, rgb = b['nir'].to(device), b['rgb'].to(device)
            nir_enh = b['nir_enh'].to(device)
            inp      = build_8ch_input(nir, nir_enh)
            pred, _, _ = infer_frame(ema_model, inp, cache, use_bottleneck=True)
            for i in range(nir.shape[0]):
                ps_all.append(psnr_fn(pred[i:i+1], rgb[i:i+1]))
                ss_all.append(ssim_val(pred[i:i+1], rgb[i:i+1]))
                lp_all.append(c_lpips_abl(pred[i:i+1], rgb[i:i+1]).item())
    m = {'psnr': float(np.mean(ps_all)),
         'ssim': float(np.mean(ss_all)),
         'lpips': float(np.mean(lp_all))}
    ablation_results.append({'variant': '+ Bottleneck cache', **m})

    save_ablation_table(ablation_results, args.results_dir)

    print("\n[DONE] All outputs saved to:", args.results_dir)


if __name__ == '__main__':
    main()
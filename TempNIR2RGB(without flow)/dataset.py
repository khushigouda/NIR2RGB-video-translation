"""
dataset.py — IDD-AW sequence dataset for TempNIR2RGB-Lite.

Manifest CSV format (one row per frame, sorted by sequence then frame index):
    sequence_id, split, weather, scene, nir_path, rgb_path

  sequence_id  : string identifier for the sequence (e.g. "seq_001")
  split        : "train" or "val"
  weather      : e.g. "clear", "fog", "rain", "night"
  scene        : e.g. "urban", "highway"
  nir_path     : path to NIR frame, relative to manifest_root
  rgb_path     : path to RGB frame, relative to manifest_root

Images are loaded as-is (any resolution); NIR -> (1,H,W) float32 in [0,1],
RGB -> (3,H,W) float32 in [0,1].  No resizing -- the FLAIC wrapper handles
its own resolution issues; TempNIR2RGBLite is resolution-agnostic by design.

sequence_collate stacks the T frames of one sequence into (T,C,H,W) tensors,
returning a batch dict that train.py and evaluate() consume directly.

clip_len controls how many consecutive frames are returned per __getitem__:
  - None  → full sequence (use for val, or for short sequences)
  - N     → deterministic_clip=True  → always take frames [0:N]
             deterministic_clip=False → take a random N-frame window (train)
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset


def _load_image(path: Path) -> torch.Tensor:
    """Load image and resize to 256x256."""

    from PIL import Image
    import numpy as np

    img = Image.open(path)

    # Convert to RGB if needed
    if img.mode != "RGB":
        img = img.convert("RGB")

    # Resize BEFORE converting to tensor
    img = img.resize((256, 256), Image.BILINEAR)

    arr = np.array(img).astype(np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)  # (C,H,W)

    return torch.from_numpy(arr)

def _to_gray(t: torch.Tensor) -> torch.Tensor:
    """Convert a (C,H,W) tensor to (1,H,W) grayscale if needed."""
    if t.shape[0] == 1:
        return t
    # Standard luminance weights
    weights = torch.tensor([0.2126, 0.7152, 0.0722], dtype=t.dtype).view(3, 1, 1)
    return (t * weights).sum(0, keepdim=True)


def _to_rgb(t: torch.Tensor) -> torch.Tensor:
    """Expand (1,H,W) to (3,H,W) by repeating if needed; RGB stays as-is."""
    if t.shape[0] == 3:
        return t
    if t.shape[0] == 1:
        return t.expand(3, -1, -1)
    raise ValueError(f"Unexpected channel count {t.shape[0]}, expected 1 or 3")


class IDDAWSequenceDataset(Dataset):
    """
    Returns one clip per __getitem__, where a clip is a contiguous window of
    frames from a single sequence.

    Args:
        manifest_path : path to the manifest CSV
        split         : "train" or "val"
        manifest_root : root directory that nir_path/rgb_path are relative to
        clip_len      : frames per clip; None means the full sequence
        deterministic_clip : if True, always take the first clip_len frames;
                             if False, take a random window (used during training)
        weather_filter: if given, only include sequences whose weather field
                        is in this list (e.g. ["fog", "rain"])
    """

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        manifest_root: str | Path,
        clip_len: Optional[int] = None,
        deterministic_clip: bool = True,
        weather_filter: Optional[list[str]] = None,
    ):
        self.manifest_root = Path(manifest_root)
        self.clip_len = clip_len
        self.deterministic_clip = deterministic_clip

        # ── Parse manifest into per-sequence lists ────────────────────────────
        sequences: dict[str, list[dict]] = {}
        with open(manifest_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["split"].strip() != split:
                    continue
                if weather_filter and row["weather"].strip() not in weather_filter:
                    continue
                sid = row["sequence_id"].strip()
                if sid not in sequences:
                    sequences[sid] = []
                sequences[sid].append(row)

        # Sort each sequence by its natural row order (manifest assumed sorted)
        # and build the index of (sequence_id, metadata, frame_rows).
        self.clips: list[dict] = []
        for sid, rows in sequences.items():
            meta = {
                "sequence_id": sid,
                "weather": rows[0]["weather"].strip(),
                "scene": rows[0]["scene"].strip(),
            }
            if clip_len is None or len(rows) <= clip_len:
                # Whole sequence as one clip
                self.clips.append({"meta": meta, "rows": rows})
            elif deterministic_clip:
                # Always the first clip_len frames
                self.clips.append({"meta": meta, "rows": rows[:clip_len]})
            else:
                # During training, store the full rows list; __getitem__ picks a window
                self.clips.append({"meta": meta, "rows": rows, "_all_rows": rows})

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> dict:
        clip = self.clips[idx]
        rows = clip["rows"]

        # Random window for training (only when clip_len set and not deterministic)
        if (
            self.clip_len is not None
            and not self.deterministic_clip
            and "_all_rows" in clip
        ):
            all_rows = clip["_all_rows"]
            max_start = len(all_rows) - self.clip_len
            start = random.randint(0, max(0, max_start))
            rows = all_rows[start: start + self.clip_len]

        nir_frames, rgb_frames = [], []
        for row in rows:
            nir_path = self.manifest_root / row["nir_path"].strip()
            rgb_path = self.manifest_root / row["rgb_path"].strip()

            nir = _load_image(nir_path)
            rgb = _load_image(rgb_path)

            nir_frames.append(_to_gray(nir))   # (1,H,W)
            rgb_frames.append(_to_rgb(rgb))    # (3,H,W)

        # Stack to (T,C,H,W) — sequence_collate squeezes the outer batch dim
        return {
            "nir": torch.stack(nir_frames),       # (T,1,H,W) float32 [0,1]
            "rgb": torch.stack(rgb_frames),       # (T,3,H,W) float32 [0,1]
            "sequence_id": clip["meta"]["sequence_id"],
            "weather": clip["meta"]["weather"],
            "scene": clip["meta"]["scene"],
        }


def sequence_collate(batch: list[dict]) -> dict:
    """
    Collate for batch_size=1 sequence DataLoader.

    train.py always uses batch_size=1 (sequences have variable length / H/W
    so true batching isn't practical without padding). This collate simply
    removes the outer batch dimension added by DataLoader, returning the raw
    per-sequence dict so train_one_epoch/evaluate can iterate over frames
    directly as nir[t], rgb[t].

    For the string fields (sequence_id, weather, scene) it unwraps the
    single-element list that default_collate would produce.
    """
    assert len(batch) == 1, (
        "sequence_collate expects batch_size=1; "
        f"got {len(batch)} items. Use DataLoader(batch_size=1, ...)."
    )
    item = batch[0]
    return {
        "nir": item["nir"],             # (T,1,H,W)
        "rgb": item["rgb"],             # (T,3,H,W)
        "sequence_id": item["sequence_id"],
        "weather": item["weather"],
        "scene": item["scene"],
    }

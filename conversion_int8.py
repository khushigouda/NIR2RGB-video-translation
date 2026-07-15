# convert_int8_onnx.py
#
# RGB Conditioning Model
# FP32 ONNX -> INT8 ONNX
#
#PATH VERIFICATION
#ls ~/FLAIC/FLAIC/flaic_fp32.onnx
#ls ~/FLAIC/FLAIC/rgb_conditioning.py
#ls ~/FLAIC/FLAIC/colab_upload/calib_images | head
#
#BEFORE RUNNING THE SCRIPT INSTALL DEPENDENCIES
#pip install -U nvidia-modelopt
#pip install -U onnx onnxruntime onnx-graphsurgeon onnxslim polygraphy
#pip install -U lief
#python -c "import modelopt.onnx.quantization as moq; print('OK')"
# Output:
#   flaic_int8.onnx
#
#
# ============================================================
# STEP 1 : Imports
# ============================================================

import sys
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
import onnx

sys.path.append("/home/bs_thesis/FLAIC/FLAIC")

from rgb_conditioning import (load_11ch_model, preprocess_nir, build_11ch_input)

import modelopt.onnx.quantization as moq


# ============================================================
# STEP 2 : Configuration
# ============================================================
from pathlib import Path

#Root project directory

PROJECT_DIR = Path("/home/bs_thesis/FLAIC/FLAIC")

#Input FP32 ONNX

FP32_ONNX = PROJECT_DIR / "flaic_fp32.onnx"

#Output INT8 ONNX

INT8_ONNX = PROJECT_DIR / "flaic_int8.onnx"

#Checkpoint for sequential calibration

CHECKPOINT = PROJECT_DIR / "approach2_finetuned.pth"

#NIR sequences for calibration (replaces calib_images folder)

NIR_ROOT = PROJECT_DIR / "iddaw/IDDAW/val"

SEQ_MAP = {
    "FOG"      : "56",
    "RAIN"     : "41",
    "SNOW"     : "192",
    "LOWLIGHT" : "131",
}

#Final output location

OUTPUT_DIR = PROJECT_DIR

IMG_SIZE = 256

# ============================================================
# STEP 3 : Verify inputs
# ============================================================

print("=" * 60)
print("VERIFYING INPUT FILES")
print("=" * 60)

if not FP32_ONNX.exists():
    raise FileNotFoundError(
        f"Missing: {FP32_ONNX}"
    )

if not CHECKPOINT.exists():
    raise FileNotFoundError(
        f"Missing: {CHECKPOINT}"
    )

print("FP32 ONNX found")
print("Checkpoint found")
print()

# ============================================================
# STEP 4 : Load PyTorch model for sequential calibration
# ============================================================

# FIX: We load the PyTorch model so we can run frames
# sequentially and get REAL prev_rgb values for each frame.
# The original script used prev_rgb=zeros for every frame,
# which caused the top-left corner artifact in INT8 output.

print("=" * 60)
print("LOADING PYTORCH MODEL FOR CALIBRATION")
print("=" * 60)

device = torch.device("cpu")
G = load_11ch_model(str(CHECKPOINT), device)
G.eval()
print()

# ============================================================
# STEP 5 : Build calibration tensors with real prev_rgb
# ============================================================

# FIX: prev_rgb is now threaded frame-by-frame per sequence
# (reset to zeros at each sequence boundary, exactly like
# inference).  This gives the INT8 quantizer the true
# activation range for channels 8-10 (the prev_rgb channels)
# and eliminates the corner artifact.

print("=" * 60)
print("BUILDING 11-CHANNEL CALIBRATION TENSORS")
print("(with real sequential prev_rgb — not zeros)")
print("=" * 60)

samples = []

for condition, seq in SEQ_MAP.items():

    nir_dir  = NIR_ROOT / condition / "nir" / seq
    nir_pngs = sorted(nir_dir.glob("*_nir.png"))

    if not nir_pngs:
        print(f"  [SKIP] No NIR frames: {nir_dir}")
        continue

    print(f"\n  {condition}/seq {seq}  ({len(nir_pngs)} frames)")

    # Reset temporal state at sequence start
    prev_rgb = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)

    with torch.no_grad():

        for idx, img_path in enumerate(nir_pngs):

            nir = cv2.imread(
                str(img_path),
                cv2.IMREAD_GRAYSCALE
            )

            if nir is None:
                prev_rgb = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)
                continue

            nir = cv2.resize(nir, (IMG_SIZE, IMG_SIZE))

            nir_t = (
                torch.from_numpy(nir)
                .float()
                .unsqueeze(0)
                .unsqueeze(0)
                / 127.5
                - 1.0
            )

            nir_enh = preprocess_nir(nir_t)

            # Build input with REAL prev_rgb (not zeros)
            inp = build_11ch_input(nir_t, nir_enh, prev_rgb)

            samples.append(inp.squeeze(0).numpy())

            # Run model to get real prev_rgb for next frame
            pred     = G(inp)
            prev_rgb = pred.detach()

            if (idx + 1) % 20 == 0 or (idx + 1) == len(nir_pngs):
                print(
                    f"    [{idx+1:>3}/{len(nir_pngs)}]  "
                    f"prev_rgb mean={prev_rgb.mean():.3f}"
                )

print()

print(
    f"Valid calibration samples: "
    f"{len(samples)}"
)

# ============================================================
# STEP 6 : Create calibration array
# ============================================================

print("=" * 60)
print("CREATING CALIBRATION ARRAY")
print("=" * 60)

calib_data = np.stack(
    samples
).astype(np.float32)

print(
    "Calibration Shape:",
    calib_data.shape
)

print(
    "Calibration Dtype:",
    calib_data.dtype
)

print()

# Expected:
# (475,11,256,256)
# float32

# ============================================================
# STEP 7 : Quantize FP32 ONNX -> INT8 ONNX
# ============================================================

print("=" * 60)
print("RUNNING INT8 QUANTIZATION")
print("=" * 60)

moq.quantize(

    onnx_path=str(
        FP32_ONNX
    ),

    quantize_mode="int8",

    calibration_data=
        calib_data,

    calibration_method=
        "entropy",

    op_types_to_quantize=[
        "Conv"
    ],

    high_precision_dtype=
        "fp16",

    output_path=str(
        INT8_ONNX
    ),

    log_level="INFO"
)

print()
print("INT8 quantization complete")
print()

# ============================================================
# STEP 8 : Validate INT8 ONNX
# ============================================================

print("=" * 60)
print("VALIDATING INT8 MODEL")
print("=" * 60)

onnx_model = onnx.load(
    str(INT8_ONNX)
)

onnx.checker.check_model(
    onnx_model
)

print(
    "ONNX validation passed"
)

print()

# ============================================================
# STEP 9 : File size comparison
# ============================================================

print("=" * 60)
print("MODEL SIZE REPORT")
print("=" * 60)

fp32_size = (
    FP32_ONNX.stat().st_size
    / (1024 * 1024)
)

int8_size = (
    INT8_ONNX.stat().st_size
    / (1024 * 1024)
)

reduction = (
    1.0 -
    int8_size / fp32_size
) * 100

print(
    f"FP32 Model : "
    f"{fp32_size:.2f} MB"
)

print(
    f"INT8 Model : "
    f"{int8_size:.2f} MB"
)

print(
    f"Reduction  : "
    f"{reduction:.1f}%"
)

print()

# ============================================================
# STEP 10 : Saving INT8 file
# ============================================================
print("=" * 60)
print("SAVING INT8 MODEL")
print("=" * 60)

try:

   OUTPUT_DIR.mkdir(
       parents=True,
       exist_ok=True
    )

   shutil.copy(
       str(INT8_ONNX),
       str(
        OUTPUT_DIR /
        "flaic_int8.onnx"
       )
    )

   print("Saved:")

   print(OUTPUT_DIR /"flaic_int8.onnx")

except Exception as e:

    print("Save failed")

    print(e)

print()

# ============================================================
# STEP 11 : Final summary
# ============================================================

print("=" * 60)
print("INT8 CONVERSION COMPLETE")
print("=" * 60)

print(
    f"Calibration Images : "
    f"{len(samples)}"
)

print(
    f"Calibration Shape  : "
    f"{calib_data.shape}"
)

print(
    f"FP32 Size          : "
    f"{fp32_size:.2f} MB"
)

print(
    f"INT8 Size          : "
    f"{int8_size:.2f} MB"
)

print(
    f"Size Reduction     : "
    f"{reduction:.1f}%"
)
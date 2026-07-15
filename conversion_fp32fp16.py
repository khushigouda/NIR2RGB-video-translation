# convert_fp16_onnx_linux.py
#
# FLAIC Approach-2 -> FP32 + FP16 ONNX Export
#
# Directory:
# ~/FLAIC/FLAIC/
#
# Required:
#   rgb_conditioning.py
#   approach2_finetuned.pth
#
# INSTALL DEPENDENCIES
# pip install torch onnx onnxruntime onnxscript onnxconverter-common
#
# Verify : python -c "import sys; sys.path.append('$HOME/FLAIC/FLAIC'); import rgb_conditioning; print('Import OK')"
#
# Outputs:
#   flaic_fp32.onnx
#   flaic_fp16.onnx
# Verify: ls -lh ~/FLAIC/FLAIC/*.onnx

import sys
from pathlib import Path

import torch
import onnx
from onnxconverter_common import float16

# ============================================================
# STEP 1: Project Paths
# ============================================================

PROJECT_DIR = Path.home() / "FLAIC" / "FLAIC"

sys.path.append(str(PROJECT_DIR))

from rgb_conditioning import SkipResNetGenerator

PTH_PATH = PROJECT_DIR / "approach2_finetuned.pth"

OUT_FP32 = PROJECT_DIR / "flaic_fp32.onnx"
OUT_FP16 = PROJECT_DIR / "flaic_fp16.onnx"

IMG_SIZE = 256

# ============================================================
# STEP 2: Environment Info
# ============================================================

print("=" * 60)
print("ENVIRONMENT INFORMATION")
print("=" * 60)

print("PyTorch :", torch.__version__)
print("ONNX    :", onnx.__version__)
print("CUDA    :", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU     :", torch.cuda.get_device_name(0))

print()

# ============================================================
# STEP 3: Verify Files
# ============================================================

print("=" * 60)
print("VERIFYING INPUT FILES")
print("=" * 60)

if not PTH_PATH.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {PTH_PATH}"
    )

print("Found:", PTH_PATH)

print()

# ============================================================
# STEP 4: Load Checkpoint
# ============================================================

print("=" * 60)
print("LOADING CHECKPOINT")
print("=" * 60)

device = torch.device("cpu")

# FIX 1: Added weights_only=True to suppress FutureWarning
ckpt = torch.load(
    str(PTH_PATH),
    map_location=device,
    weights_only=True
)

print("Checkpoint keys:")
print(list(ckpt.keys()))
print()

if "approach2_G" not in ckpt:
    raise KeyError(
        "approach2_G not found in checkpoint"
    )

model = SkipResNetGenerator(
    in_ch=11
)

model.load_state_dict(
    ckpt["approach2_G"]
)

model.eval()

total_params = sum(
    p.numel()
    for p in model.parameters()
)

print(f"Total Parameters: {total_params:,}")

expected_fp32 = (
    total_params * 4
) / (1024 * 1024)

expected_fp16 = (
    total_params * 2
) / (1024 * 1024)

print(
    f"Expected FP32 Size: {expected_fp32:.2f} MB"
)

print(
    f"Expected FP16 Size: {expected_fp16:.2f} MB"
)

print()

# ============================================================
# STEP 5: Export FP32 ONNX
# ============================================================

print("=" * 60)
print("EXPORTING FP32 ONNX")
print("=" * 60)

model_fp32 = model.float()

dummy_fp32 = torch.randn(
    1,
    11,
    IMG_SIZE,
    IMG_SIZE,
    dtype=torch.float32
)

with torch.no_grad():

    torch.onnx.export(
        model_fp32,
        dummy_fp32,
        str(OUT_FP32),
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        # FIX 2: Removed invalid dynamo=False argument
        dynamic_axes={
            "input": {
                0: "batch"
            },
            "output": {
                0: "batch"
            }
        }
    )

print("FP32 export complete")

onnx.checker.check_model(
    onnx.load(str(OUT_FP32))
)

fp32_size = (
    OUT_FP32.stat().st_size
    / (1024 * 1024)
)

print(
    f"FP32 ONNX Size: {fp32_size:.2f} MB"
)

print()

# ============================================================
# STEP 6: Export FP16 ONNX
# ============================================================

print("=" * 60)
print("EXPORTING FP16 ONNX")
print("=" * 60)

# FIX 3: Convert FP32 ONNX to FP16 at graph level
#         instead of model.half() which fails on CPU
fp32_model = onnx.load(str(OUT_FP32))
model_fp16 = float16.convert_float_to_float16(fp32_model)
onnx.save(model_fp16, str(OUT_FP16))

print("FP16 export complete")

onnx.checker.check_model(
    onnx.load(str(OUT_FP16))
)

fp16_size = (
    OUT_FP16.stat().st_size
    / (1024 * 1024)
)

print(
    f"FP16 ONNX Size: {fp16_size:.2f} MB"
)

print()

# ============================================================
# STEP 7: Summary
# ============================================================

print("=" * 60)
print("CONVERSION COMPLETE")
print("=" * 60)

print(
    f"{'Model':<10}"
    f"{'File':<20}"
    f"{'Size (MB)':<12}"
)

print("-" * 50)

print(
    f"{'FP32':<10}"
    f"{'flaic_fp32.onnx':<20}"
    f"{fp32_size:<12.2f}"
)

print(
    f"{'FP16':<10}"
    f"{'flaic_fp16.onnx':<20}"
    f"{fp16_size:<12.2f}"
)

print("-" * 50)

reduction = (
    1 - fp16_size / fp32_size
) * 100

print(
    f"Size Reduction: {reduction:.1f}%"
)

print()

print("Generated Files:")
print(OUT_FP32)
print(OUT_FP16)
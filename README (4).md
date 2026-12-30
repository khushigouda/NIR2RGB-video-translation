# NIR-to-RGB Video Colorization

Turns near-infrared (NIR) frames into colour (RGB) frames. Includes TempNIR2RGB-Lite, a lightweight recurrent model designed for temporally consistent video, the FLAIC-Enhanced image colorization pipeline, and ONNX export with FP16 and INT8 compression.

## Table of Contents

* [Overview](#overview)
* [Applications](#applications)
* [Dataset](#dataset)
* [Tools & Technologies](#tools--technologies)
* [Project Structure](#project-structure)
* [Data Preparation](#data-preparation)
* [Project Description](#project-description)
* [Results](#results)
* [Evaluation Metrics](#evaluation-metrics)
* [How to Run](#how-to-run)
* [Conclusions](#conclusions)
* [Known Limitations](#known-limitations)
* [Contact](#contact)

## Overview

NIR cameras capture useful detail in poor light and difficult weather, but their images have no colour. Colorizing each video frame separately tends to flicker. TempNIR2RGB-Lite keeps a feature memory between frames to reduce this, while staying small (about 1.5 million parameters).

## Applications

* Night-time and bad-weather driver assistance
* Surveillance and security cameras
* Robotics and embedded vision
* Making NIR footage easier for people to interpret

## Dataset

The included manifest (`manifest_ranus2.csv`) describes paired NIR and RGB frames from RANUS.

| Split | Sequences | Frame pairs |
|---|---|---|
| Train | 38 | 3,016 |
| Validation | 5 | 400 |
| Test | 7 | 584 |
| **Total** | **50** | **4,000** |

* Source frames are 1024 × 1024 and are resized to 256 × 256.
* Scenes include rural, city, suburb, university campus, park and lake drive.
* Weather is labelled `unknown` for 2,392 frames. The rest are evening, polluted, sunny, underexposed, hazy, cloudy or backlight.

Frame pairs by weather label and split:

| Weather | Train | Validation | Test |
|---|---|---|---|
| Unknown | 2,232 | 80 | 80 |
| Evening | 240 | 80 | 80 |
| Polluted | 160 | 80 | 80 |
| Hazy | 104 | 0 | 104 |
| Sunny | 80 | 80 | 80 |
| Underexposed | 80 | 80 | 80 |
| Cloudy | 80 | 0 | 80 |
| Backlight | 40 | 0 | 0 |

No sequence appears in more than one split. Frame numbers within a sequence are not evenly spaced (gaps such as 1, 4, 17 and 25 occur), so neighbouring rows are not always neighbouring video frames.

Manifest columns used by the loader: `sequence_id`, `split`, `weather`, `scene`, `nir_path`, `rgb_path`.

The INT8 script calibrates on IDD-AW (fog, rain, snow and low light). The datasets are not included in this repository.

## Tools & Technologies

* Python, PyTorch, Torchvision
* RAFT (optical flow), LPIPS, Kornia
* OpenCV, Pillow, NumPy, Matplotlib
* ONNX, ONNX Runtime, NVIDIA Model Optimizer

## Project Structure

| File | Purpose |
|---|---|
| `model.py` | TempNIR2RGB-Lite architecture |
| `dataset.py` | Sequence dataset and collate function |
| `losses.py` | Training losses |
| `metrics.py` | Quality and temporal metrics |
| `ghosting.py` | Ghosting metric |
| `flow.py` | Frozen RAFT optical flow |
| `profiling.py` | Size, speed and memory measurements |
| `train.py` | Training and ablations |
| `inference.py` | One results-table row per checkpoint |
| `test.py` | Test-set evaluation, plots and qualitative panels |
| `eval_test_split.py` | Per-sequence metrics on the test split |
| `find_failure_cases.py` | Worst sequences for each variant |
| `HAQAGen_flaic_hybrid.py` | FLAIC-Enhanced training, inference and ablations |
| `conversion_fp32fp16.py` | FLAIC checkpoint to FP32 and FP16 ONNX |
| `conversion_int8.py` | FP32 ONNX to INT8 ONNX |

## Data Preparation

* Frames are grouped by sequence, so temporal order is kept.
* Images are resized to 256 × 256 and scaled to [0, 1].
* NIR is converted to one channel and RGB to three.
* Training uses random 16-frame clips.

FLAIC-Enhanced uses its own folder layout (`trainA`/`trainB`, `valA`/`valB`, `testA`/`testB`, where A is NIR and B is RGB), with paired flips, rotations and crops.

## Project Description

### 1. TempNIR2RGB-Lite

| Module | What it does | Ablation |
|---|---|---|
| Wavelet encoder | Adds 2-level Haar texture and edge detail | `no_wavelet` |
| Change map | Estimates where the NIR frame changed | `no_change` |
| Alignment | Applies a learned correction to the memory, without optical flow | `no_align` |
| Gate | Decides per pixel how much memory to use | `no_gate` |
| Memory | Carries features from one frame to the next | `no_memory` |

#### How a frame is processed

1. A convolutional encoder and the wavelet branch extract features from the NIR frame at half resolution (128 channels after fusion).
2. The change map compares the current and previous NIR frames using local normalized cross-correlation (NCC) over a 5 × 5 window. NCC is much less sensitive to local brightness and contrast shifts than a raw pixel difference. A small CNN turns `(1 - NCC) / 2` into a map between 0 and 1.
3. The alignment module adds a learned residual correction to the memory.
4. The gate scales the memory per pixel. Without the gate, a fixed weight of 0.5 is used.
5. The gated memory is fused with the current features, saved for the next frame, and decoded to RGB.

**Training losses:** L1, SSIM, LPIPS, colour (Lab), gate, flicker and flow-warp consistency. Defaults: Adam, learning rate 1e-4, 10 epochs, seed 42.

| Loss | Weight |
|---|---|
| L1 | 1.0 |
| SSIM | 0.2 |
| LPIPS | 0.1 |
| Flow-warp consistency | 0.1 |
| Flicker | 0.1 |
| Colour (Lab) | 0.05 |
| Gate | 0.01 |

Training processes one sequence clip at a time, updates the weights every 8 frames, and keeps the checkpoint with the best validation PSNR as `best.pt`.

RAFT is used for training losses and evaluation only. It is not needed to run the model.

### 2. FLAIC-Enhanced

A single-image colorization pipeline that combines ideas from HAQAGen and TCVC:

* 8-channel input: raw NIR, LIME/CLAHE-enhanced NIR and wavelet subbands of both
* ResNet generator with an HSV prediction branch and SPADE colour conditioning
* MS-SSIM, LPIPS, histogram, texture, VGG and HSV losses
* EMA weights, early stopping and optional bottleneck feature caching for video

### 3. Compression and export

* `conversion_fp32fp16.py` exports the 11-channel FLAIC generator to FP32 ONNX, then converts it to FP16.
* `conversion_int8.py` quantizes the convolution layers to INT8, calibrated frame by frame with real previous-frame predictions.

These scripts convert the FLAIC model, not TempNIR2RGB-Lite.

## Results

Ablation results for TempNIR2RGB-Lite. ↑ means higher is better, ↓ means lower is better.

| Variant | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Flicker ↓ | TWE ↓ | Colour drift ↓ | Ghosting ↓ | FPS ↑ | Params (M) |
|---|---|---|---|---|---|---|---|---|---|
| **Full** | 18.21 | **0.8008** | **0.2958** | 0.0913 | 0.1150 | **0.0701** | 0.493 | 63.6 | 1.54 |
| No gate | 17.94 | 0.7972 | 0.3083 | 0.0884 | 0.1111 | 0.0755 | 0.501 | 68.4 | 1.39 |
| No change map | **18.25** | 0.7999 | 0.3087 | 0.0886 | 0.1132 | 0.0717 | **0.469** | 62.8 | 1.53 |
| No alignment | 17.82 | 0.7848 | 0.3290 | **0.0875** | **0.1098** | 0.0771 | 0.504 | 67.7 | 1.48 |
| No wavelet | 17.92 | 0.7963 | 0.3040 | 0.0895 | 0.1143 | 0.0763 | 0.494 | **68.5** | 1.45 |
| No memory | 18.05 | 0.7960 | 0.2982 | 0.0982 | 0.1232 | 0.0773 | 0.480 | 63.5 | 1.54 |

The full model is 5.89 MB, needs 69.5 GFLOPs per frame and takes 15.5 ms per frame.

### Preprocessing experiments (NCC change map)

Three runs of the model with the NCC change map:

| Setup | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Flicker ↓ | TWE ↓ | Colour drift ↓ | Ghosting ↓ | Latency (ms) ↓ |
|---|---|---|---|---|---|---|---|---|
| NCC only | **18.04** | **0.7975** | 0.2978 | **0.0907** | **0.1132** | **0.0732** | 0.504 | 15.8 |
| NCC + CLAHE | 18.01 | 0.7956 | **0.2920** | 0.0938 | 0.1169 | 0.0750 | **0.489** | 15.3 |
| NCC + CLAHE + ColorBoost | 17.76 | 0.7861 | 0.3237 | 0.0950 | 0.1172 | 0.0768 | 0.499 | 15.4 |

All three have 1.54 M parameters, a 5.89 MB model size, 69.5 GFLOPs per frame and about 241 MB peak GPU memory.

* CLAHE (contrast enhancement of the NIR input) improves LPIPS and ghosting, but slightly lowers PSNR and SSIM and worsens flicker, TWE and colour drift.
* Adding ColorBoost to CLAHE made all seven quality metrics worse. The ColorBoost code is not among the project files listed below.
* The latency differences should not be read as an effect of preprocessing, since the model is the same size in all three runs.

## Evaluation Metrics

| Metric | Meaning |
|---|---|
| PSNR, SSIM | Pixel and structural agreement with the real RGB frame |
| LPIPS | Perceptual distance from the real RGB frame (VGG) |
| Flicker | Mean absolute change between consecutive predictions; real scene motion also counts |
| TWE | Difference between a prediction and the flow-warped previous prediction |
| Colour drift | Difference in mean frame colour between prediction and ground truth |
| Ghosting | Project-defined: how much edges in changed regions overlap edges from the warped previous frame |

Ghosting uses the model's own change map as its mask, or optical-flow magnitude for `no_change`. Its values are therefore not strictly comparable between variants or change-map methods.

## How to Run

### Install

```bash
pip install torch torchvision numpy pillow opencv-python matplotlib kornia lpips thop ptflops psutil
pip install onnx onnxruntime onnxscript onnxconverter-common nvidia-modelopt   # export only
```

### Train

```bash
python train.py --manifest manifest_ranus2.csv --manifest-root /path/to/RANUS \
    --variant full --epochs 10 --device cuda --out-dir runs/full_ranus
```

Use `--variant all` to train the full model and all five ablations. Checkpoints are saved in `<out-dir>/<variant>/`.

### Evaluate

```bash
python inference.py --checkpoint runs/full_ranus/full/best.pt --variant full \
    --manifest manifest_ranus2.csv --manifest-root /path/to/RANUS \
    --device cuda --label "TempNIR2RGB-Lite (full)" --out-csv final_table_results.csv

python test.py --manifest manifest_ranus2.csv --manifest-root /path/to/RANUS \
    --runs-dir runs/full_ranus --device cuda

python find_failure_cases.py --runs-dir runs/full_ranus --top-n 5
```

To train and evaluate with CLAHE, add `--contrast-stretch` to both `train.py` and `inference.py`. The setting must match. The NCC change map is built into `model.py` and needs no flag.

To save comparison images and videos (one per weather label):

```bash
python inference.py --checkpoint runs/full_ranus/full/best.pt --variant full \
    --manifest manifest_ranus2.csv --manifest-root /path/to/RANUS \
    --device cuda --label "TempNIR2RGB-Lite" --save-results --results-dir qualitative_results
```

### FLAIC-Enhanced

```bash
python HAQAGen_flaic_hybrid.py --data_root /path/to/pixel_split
```

This also runs the ablation study after training. A CUDA GPU is required.

### Export

```bash
python conversion_fp32fp16.py
python conversion_int8.py
```

Both need `rgb_conditioning.py` and `approach2_finetuned.pth`. Edit the project paths at the top of each script first.

## Conclusions

* The full model has the best SSIM, LPIPS and colour consistency of the six variants.
* Removing memory raises flicker and temporal warping error by about 7%.
* Removing alignment causes the largest drop in PSNR, SSIM and LPIPS.
* The full model does not lead on every metric: removing the change map gives slightly higher PSNR and less ghosting, and some variants flicker less.
* Differences between variants are small and come from a single seed.

## Known Limitations

* **Optical-flow direction:** the warp loss, TWE and ghosting compute flow from the previous frame to the current one, then use it for backward warping, which needs current-to-previous flow. These results should be treated as provisional until this is fixed.
* **No gradient through memory:** the memory is detached after every frame, so training does not backpropagate across frames through it.
* **Gate target:** the gate loss pushes the model to use more memory where the change map is high and less where it is low. This is the opposite of what the gate is intended to do in a typical design.
* **Frame spacing:** temporal metrics are computed between neighbouring manifest rows, which can be several frames apart.
* **Single seed:** small differences between runs may be noise.

## Contact

Khushi Gouda

📧 Email: khushiriyadh@gmail.com

🔗 [LinkedIn](https://www.linkedin.com/in/khushi-s-84b08b28b/)

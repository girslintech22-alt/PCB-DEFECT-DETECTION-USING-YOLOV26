# Overlapping Tiling and Learnable Edge-Guided Feature Fusion for Small-Defect Detection on Bare Printed Circuit Boards Using YOLO26n

**Authors:** Dr. Monica Gupta, Nishant Sharma, Rishabh, Ritesh Kr Tiwari, Ashu Jha  
*Department of Electronics and Communication Engineering, Bharati Vidyapeeth's College of Engineering, New Delhi, India (Affiliated to GGSIPU Delhi)*

---

## Overview

Automated optical inspection (AOI) of bare printed circuit boards (PCBs) requires detecting sub-millimetre defects such as pinholes, mousebites, spurs, and hairline scratches. Standard single-stage object detectors downscale high-resolution board images, causing tiny defects (mean bounding box `26.64 × 26.61 px`, median `0.0625%` of image area, minimum `3 × 3 px`) to vanish in early feature maps.

This repository implements **YOLO26_Edge**, a lightweight PCB defect detection pipeline built on **YOLO26n** that combines:
1. **Hash-Verified Leak-Free Dataset Splitting** (`SHA-256` deduplication across 9,669 source images → 9,661 unique boards).
2. **Overlapping 320×320 Tiling** (`3 × 3` grid with `160 px` stride / 50% overlap at `640 × 640` board resolution) for both training and full-board inference.
3. **Learnable Edge-Guided Feature Fusion (EGF)** inserted at Layer 5 after the high-resolution `P3` backbone stage (128 channels), using fixed Sobel gradient operators (`K_x`, `K_y`, FP32 `G_mag`), two `3×3` refinement convolutions, and a sigmoid-gated residual fusion.

---

## Repository Structure

| File | Description |
| :--- | :--- |
| [minoryoloproject.ipynb](minoryoloproject.ipynb) | Original `YOLO26_Edge_Tiling` Kaggle notebook (26 cells). |
| [minoryoloproject_improved.ipynb](minoryoloproject_improved.ipynb) | Improved, Kaggle-ready unified `YOLO26n_Edge_Tiled` notebook (24 cells) with epoch-wise validation monitoring, structured `/kaggle/working/` experiment logging, and 18-item output verification. |

---

## Dataset & Tiling Pipeline

- **Source:** Roboflow Universe `pcb-ecjga` (Version 2, Hubei University of Technology)
- **Classes (8):** `falsecopper`, `missinghole`, `mousebite`, `opencircuit`, `pinhole`, `scratch`, `shortcircuit`, `spur`
- **Deduplication & Split (70 / 15 / 15):**
  - **Train:** 6,763 boards → **60,867 tiles** (`46,723` positive / `14,144` background, `98,805` boxes)
  - **Validation:** 1,449 boards → **13,041 tiles** (`9,967` positive / `3,074` background, `21,326` boxes)
  - **Test (Untiled Full-Board):** 1,449 untiled `640×640` boards (`7,613` ground-truth boxes)

---

## Architecture & Training Configuration

- **Base Model:** `yolo26n.pt` (25 layers total, `2,917,416` parameters, `83.39%` / `2,432,922` parameters transferred)
- **EGF Module (Layer 5, post-P3):** Adds `410,496` parameters (`14.1%` overhead):
  - `1×1` Conv+BN+SiLU (`128 → 64`)
  - Fixed `3×3` Sobel `K_x` / `K_y` + FP32 `G_mag`
  - `2×` `3×3` Conv+BN+SiLU refinement (`192 → 128 → 128`)
  - `1×1` Conv+BN+Sigmoid gate (`256 → 128`, initialized with scale `0.1`, bias `-2.0`)
- **Training Hyperparameters:**
  - **Epochs:** `20` | **Image Size:** `640` | **Batch Size:** `16`
  - **Optimizer:** `MuSGD` (`lr=0.01`, `momentum=0.9`)
  - **Precision:** AMP FP16 | **Close Mosaic:** `10`
  - **Hardware & Runtime:** Kaggle Tesla T4 (`14.56 GB` VRAM), `252.67 min` (~4.2 hours)

---

## Full-Board Test Set Results

Evaluated on **1,449 untiled 640×640 test boards** (`7,613` GT boxes; AP at `conf=0.001`, operating metrics at `conf=0.25`, NMS IoU `0.45`):

### Overall Metrics
| Aggregation | AP@0.5 | AP@0.5:0.95 | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Macro** | **0.8998** | **0.4582** | 0.8369 | 0.9177 | 0.8717 |
| **Micro** | — | — | 0.8351 | 0.9167 | 0.8740 |

### Per-Class AP
| Class | AP@0.5 | AP@0.5:0.95 |
| :--- | :---: | :---: |
| `falsecopper` | 0.9752 | 0.5440 |
| `missinghole` | 0.7919 | 0.3582 |
| `mousebite` | 0.9493 | 0.5049 |
| `opencircuit` | 0.9102 | 0.4084 |
| `pinhole` | 0.8912 | 0.3710 |
| `scratch` | 0.9066 | 0.6164 |
| `shortcircuit` | 0.8691 | 0.4160 |
| `spur` | 0.9050 | 0.4466 |

### Error Breakdown & Efficiency (Tesla T4, `conf=0.25`)
- **Localization & Classification:** `6,976` correct detections, `6` wrong-class (`99.91%` class accuracy on localized boxes), `631` missed (FN), `1,375` spurious (FP, `477` in `scratch`).
- **Model Size:** `5.94 MB` checkpoint
- **Inference Speed:** `71.71 ms/board` end-to-end (`13.95 boards/s`), `67.89 ms/board` GPU-only (`14.73 boards/s`)
- **Peak VRAM:** `2,319.97 MB`

---

## Running on Kaggle

1. Upload [minoryoloproject_improved.ipynb](minoryoloproject_improved.ipynb) to a Kaggle Notebook with **GPU T4 x2** (or **T4**) accelerator enabled.
2. Add your Roboflow API key in Kaggle Secrets (or set `ROBOFLOW_API_KEY`) to download `pcb-ecjga` v2.
3. Run all cells sequentially. All outputs (`results.csv`, `results.png`, `weights/best.pt`, `weights/last.pt`, confusion matrices, per-class reports, and test evaluation CSVs) are saved under `/kaggle/working/` and verified by the final output-check cell.

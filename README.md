# Computer Vision-Based PCB Defect Detection

An object detection-based approach for identifying and localizing defects in Printed Circuit Boards (PCBs) using **YOLO26s**. This project focuses on building a reliable PCB defect detection pipeline with dataset validation, leakage-aware data splitting, high-resolution model training, and held-out test evaluation.

## Overview

Printed Circuit Boards are essential components of electronic systems, where even minor manufacturing defects can affect functionality and reliability. Manual inspection can be time-consuming and difficult to scale, creating a need for automated visual inspection systems.

This project explores deep learning-based object detection for identifying and localizing multiple categories of PCB defects from annotated images.

The implementation uses a pretrained YOLO26s model and a structured training pipeline designed to maintain dataset integrity and provide a more reliable evaluation of model performance.

## Defect Categories

The model is trained to detect the following eight PCB defect categories:

| Class ID | Defect Category |
|---|---|
| 0 | False Copper |
| 1 | Missing Hole |
| 2 | Mouse Bite |
| 3 | Open Circuit |
| 4 | Pinhole |
| 5 | Scratch |
| 6 | Short Circuit |
| 7 | Spur |

## Dataset

The project uses PCB defect annotations obtained through Roboflow.

- **Workspace:** Hubei University of Technology RMBPI
- **Project:** PCB
- **Dataset Version:** 2
- **Annotation Format:** YOLO
- **Total Images:** 9,669
- **Source Groups:** 1,384
- **Total Annotated Objects:** 51,567

### Dataset Distribution

| Split | Images | Annotated Objects | Percentage |
|---|---:|---:|---:|
| Training | 6,826 | 36,339 | 70% |
| Validation | 1,471 | 7,857 | 15% |
| Testing | 1,372 | 7,371 | 15% |
| **Total** | **9,669** | **51,567** | **100%** |

### Dataset Integrity and Leakage Prevention

A key part of the preprocessing pipeline is ensuring that the dataset is correctly structured before model training.

The following checks are implemented:

- Verification of image-label correspondence.
- Detection of missing image-label pairs and orphan annotation files.
- Validation of YOLO annotation format and class IDs.
- Verification of normalized bounding-box coordinates.
- Detection of invalid or out-of-bound bounding boxes.
- Grouping of augmented images using their original filename prefixes.

**Grouped data splitting:** Instead of randomly splitting individual images, images originating from the same source are assigned to the same dataset split. This prevents augmented versions of the same original image from appearing across training, validation, and test sets.

The split is generated using a fixed random seed of 42 to support reproducibility.

## Methodology

The project follows a structured object detection pipeline:

1. Dataset acquisition and annotation loading through Roboflow.
2. Image and label integrity validation.
3. Group-based dataset partitioning.
4. Configuration of the YOLO26s detection model.
5. High-resolution model training.
6. Evaluation on an independent held-out test set.
7. Analysis of aggregate and class-wise detection performance.

## Model and Training Configuration

The project uses a pretrained **YOLO26s** model for multi-class object detection.

| Parameter | Configuration |
|---|---|
| Model | YOLO26s |
| Task | Object Detection |
| Pretrained Weights | Yes |
| Image Size | 960 × 960 |
| Epochs | 100 |
| Batch Size | 8 |
| Optimizer | Auto |
| Early Stopping Patience | 30 |
| Random Seed | 42 |
| Deterministic Training | Enabled |
| Hardware | NVIDIA Tesla T4 GPU |

The model is trained using the Ultralytics framework with GPU acceleration through Kaggle Notebooks.

## Evaluation

Model performance is evaluated exclusively on the held-out test split.

The evaluation pipeline measures both overall detection performance and individual class performance.

### Evaluation Metrics

- **Precision:** Measures the proportion of predicted defects that are correctly identified.
- **Recall:** Measures the proportion of actual defects successfully detected.
- **F1-Score:** Provides a harmonic mean of precision and recall.
- **mAP@0.5:** Measures mean Average Precision at an IoU threshold of 0.5.
- **mAP@0.5:0.95:** Measures mean Average Precision across multiple IoU thresholds.

### Evaluation Visualizations

The notebook generates the following evaluation outputs:

- Confusion Matrix
- Normalized Confusion Matrix
- Precision-Recall Curve
- F1-Score vs. Confidence Curve
- Precision vs. Confidence Curve
- Recall vs. Confidence Curve
- Class-wise Average Precision Comparison

Numerical results are exported into CSV and JSON files for further analysis.

*Quantitative performance results will be added after final evaluation.*

## Technology Stack

| Category | Tools |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Object Detection | Ultralytics YOLO26 |
| Dataset Management | Roboflow |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib |
| Configuration | YAML |
| Development Environment | Kaggle Notebooks |
| Hardware Acceleration | CUDA / NVIDIA GPU |

## Repository Structure

```text
PCB-Defect-Detection/
│
├── pcbdetection.ipynb
│
├── README.md
│
└── results/                  # Optional: exported results
    ├── aggregate_metrics.json
    ├── per_class_metrics.csv
    ├── confusion_matrix.png
    └── evaluation_plots/
```

*The results directory is intended for exported experiment artifacts; it is not automatically created as a repository folder by the notebook.*

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/USERNAME/PCB-Defect-Detection.git

cd PCB-Defect-Detection
```

### 2. Environment Setup

Install the required dependencies:

```bash
pip install -U ultralytics roboflow pyyaml
pip install pandas numpy matplotlib
```

### 3. Dataset Access

The notebook downloads the dataset using the Roboflow Python SDK.

Configure your Roboflow API key in Kaggle Secrets using the key:

```text
ROBOFLOW_API_KEY
```

The notebook retrieves the key securely through Kaggle's `UserSecretsClient`.

### 4. Run the Notebook

1. Open `pcbdetection.ipynb` in Kaggle Notebooks.
2. Enable GPU acceleration in notebook settings.
3. Ensure the Roboflow API key is configured.
4. Execute the notebook cells sequentially.
5. Review the training outputs and held-out test evaluation.

**Note:** The current notebook uses Kaggle-specific paths and secret management. Running it outside Kaggle requires adapting the dataset paths, API key configuration, and GPU settings.

## Future Scope

Potential directions for further development include:

- Exploring architectural improvements for detecting small and visually subtle PCB defects.
- Investigating feature extraction and multi-scale detection strategies.
- Evaluating model robustness under variations in lighting, image quality, and defect appearance.
- Comparing different model configurations and input resolutions.
- Exploring model optimization for faster inference and practical industrial deployment.

## Project Status

**Current Stage:** Model training and held-out test evaluation.

This repository documents the implementation and experimental workflow for automated PCB defect detection using deep learning.

u

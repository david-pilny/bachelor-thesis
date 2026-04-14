# Atherosclerotic Plaque Segmentation — Bachelor Thesis

Multi-class semantic segmentation of atherosclerotic plaques in grayscale medical
images using a U-Net convolutional neural network. Bachelor thesis, defended 2023
(University of West Bohemia, Plzeň).

> **Status:** Archived. This repository preserves the work as submitted. Scripts
> reference datasets and model weights that are not checked in — see
> [Reproducibility](#reproducibility) below. A cleanup and publishing plan is
> tracked in [`CLEANUP_PLAN.md`](CLEANUP_PLAN.md).

## Problem

Segment atherosclerotic plaque regions in medical images into **4 semantic
classes**. The exact anatomical meaning of each class label (0–3) is documented
in the thesis defense slides (`Obhajoba.pptx`) and is not repeated here.

## Method

- **Architecture:** U-Net, symmetric encoder/decoder with skip connections.
  - Input: 544×544×1 grayscale.
  - Encoder channels: 16 → 32 → 64 → 128 → 256, dropout 0.1–0.3.
  - Decoder: mirrored with `Conv2DTranspose`, softmax over 4 classes.
- **Training:** Adam optimizer, categorical cross-entropy loss, sklearn-balanced
  class weights (severe imbalance — one class had weight ≈ 14.8).
- **Augmentation** (later runs): rotation ±180°, width/height shift 0.5,
  shear 0.5, zoom 0.7, horizontal + vertical flip, reflect fill.
- **Regularization:** `EarlyStopping` on validation loss, `ModelCheckpoint` for
  best weights.
- **Hardware:** Trained on MetaCentrum HPC (`plzen1` cluster).

## Training history

Twelve training runs were performed between 2022-10-30 and 2023-05-05. Each
lives in its own dated folder (`YYYYMMDD_*_training/`) containing the training
script or notebook, loss and accuracy plots, and sample predictions on the test
split. Later runs fine-tune the previous best checkpoint rather than training
from scratch.

The first run reached **Mean IoU ≈ 0.89** on a held-out 10% test split.
Per-run metrics are tracked in `models_info.xlsx`.

## Repository layout

```
.
├── README.md                        # this file
├── CLEANUP_PLAN.md                  # plan for restructuring & publishing
├── Obhajoba.pptx                    # thesis defense slides (Czech)
├── models_info.xlsx                 # per-run metrics table
├── 20221030_first_training/         # run 1 — initial U-Net from scratch
├── 20221031_second_training/        # run 2
├── 20221102_third_training/         # run 3
├── 20230326_fourth_training/        # run 4
├── 20230329_fifth_training/         # run 5
├── 20230330_sixth_training/         # run 6
├── 20230331_seventh_training/       # run 7
├── 20230421_eight_training/         # run 8
├── 20230422_ninth_training/         # run 9
├── 20230423_tenth_training/         # run 10
├── 20230501_eleventh_training/      # run 11
├── 20230505_twelfth_training/       # run 12 — final model
├── Testing/                         # robustness experiments
│   ├── Confusion_matrix.ipynb       # confusion matrix on test set
│   ├── only-vein.ipynb              # vein-only input tests
│   └── upside-down-testing.ipynb    # rotation robustness
├── Testing_Dataset_Scripts/         # helpers for synthetic test datasets
│   ├── TestingDataset.py            # shared dataset generator
│   ├── rotation_10_deg.ipynb
│   ├── shear_05.ipynb
│   └── zoom_range_07.ipynb
├── Comparing.ipynb                  # cross-run model comparison
├── gabor_filter.ipynb               # Gabor-filter preprocessing experiment
└── normal-plaque.png, oblique-plaque.png   # example inputs
```

## Reproducibility

The following artifacts are **not** included in this repository:

| Artifact                                  | Why missing                                          |
|-------------------------------------------|------------------------------------------------------|
| `Ateroskleroza_Data_Original_26_9_19/`    | Medical dataset under data-use agreement — not redistributable. |
| `Trained_models/` (`*.h5` checkpoints)    | Too large for git; stored on HPC / external drive.   |
| `logs/` (per-run TensorBoard event files) | Stored alongside the checkpoints, not in git.        |

As a result, the training scripts **cannot be run as-is** from a fresh clone.
They are preserved for reference.

## Defense

Defense slides are in `Obhajoba.pptx` (Czech). They include the anatomical
definition of the 4 classes, dataset statistics, and the final reported
metrics.

## Author

David Pilný — Bachelor thesis, 2023.

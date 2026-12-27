# Drone vs Bird — Aerial Object Classification

A reproducible PyTorch deep learning pipeline for binary aerial object classification (`bird` vs `drone`), built around **leakage-free perceptual-hash group splitting**, **controlled scratch-CNN ablations**, **synthetic domain-balancing data generation** (OpenCV degradation + local ComfyUI `FLUX.1-dev`), **ResNet18 transfer learning**, and an **in-memory resolution-bias stress test**.

---

## Key Highlights

- **Zero Data Leakage (`pHash + Union-Find`):** Dataset inspection revealed long consecutive drone video sequences (up to **606 consecutive frames** in a single clip) and exact cross-extension duplicates (e.g., `singleBirdinsky357.jpeg` and `.jpg`). Intra-class 64-bit `imagehash.phash` clustering (`Hamming <= 8`) with Union-Find partitions **1,980 unique groups** into **70% / 15% / 15%** (`train / val / test`) with exact class balance (`39.1% bird / 60.9% drone`) and `assert`-verified zero group overlap.
- **Controlled Scratch-CNN Ablations (`exp1` → `exp1_v4`):** Systematic progression from a 94K-parameter 3-block baseline (`CustomCNN`) to a 1.17M-parameter 4-block VGG-style `DeepCustomCNN` with `AdamW + CosineAnnealingLR`, isolating why `RandomResizedCrop` degrades small aerial target recall (`-6.33 pp`) and verifying recovery with safe augmentations + synthetic data.
- **Resolution-Bias Stress Test & Synthetic Balancing:** Dataset analysis exposed a stark resolution split (`bird`: predominantly `275×183` web photos vs `drone`: `1920×1080` / `1280×720` / `4K` video frames). Adding train-only synthetic low-res drones (350 unique groups) and high-res `FLUX.1-dev` birds (235 filtered `1280×720` frames) + video subsampling eliminated JPEG/low-res degradation sensitivity: `exp2_v2` achieved **98.70% accuracy** and **99.73% Drone Recall (374/375)** under the `275×183 JPEG q=45` stress test (outperforming standard `exp2`).

---

## Benchmark Results (Held-Out Test Set, `n = 616`, 147 Unseen Groups)

> Strict evaluation discipline: `test` is never touched during training or model selection. Every experiment selects its checkpoint solely by lowest `val_loss` and evaluates on `test` once.

| Experiment | Architecture | Params | Best Epoch | Val Acc | Test Acc | Macro Prec | Macro Rec | Macro F1 | Errors |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exp1`** | 3-Block `CustomCNN` (No Aug) | 93,954 | 8 / 12 | 91.69% | 92.53% | 92.54% | 91.72% | 92.09% | 46 |
| **`exp1_v2`** | 4-Block `DeepCustomCNN` + Cosine (No Aug) | 1,173,730 | 29 / 35 | 97.07% | 92.69% | 92.02% | 93.63% | 92.50% | 45 |
| **`exp1_v3`** | `DeepCustomCNN` + Cosine + `RandomResizedCrop` | 1,173,730 | 18 / 25 | 94.14% | 86.36% | 86.14% | 87.91% | 86.16% | 84 |
| **`exp1_v4`** | `DeepCustomCNN` + Synthetic + Safe Aug | 1,173,730 | 38 / 40 | 96.74% | 90.10% | 89.64% | 91.50% | 89.91% | 61 |
| **`exp2`** | `ResNet18` (ImageNet) + Train Aug | 11,177,538 | 9 / 13 | 100.00% | **99.51%** | **99.53%** | **99.45%** | **99.49%** | **3** |
| **`exp2_v2`** | `ResNet18` (ImageNet) + Synthetic + Train Aug | 11,177,538 | 2 / 6 | 99.84% | 98.05% | 98.03% | 97.88% | 97.95% | 12 |

### Resolution-Bias Stress Test (`275×183`, JPEG `q=45` Drones In-Memory, `n = 616`)

All `drone` test images are degraded in memory to `275×183` (`cv2.INTER_AREA`) + JPEG `quality=45` (matching the dominant `bird` resolution/compression distribution) while `bird` images remain untouched:

| Model | Orig Test Acc | Orig Macro F1 | Stress Acc | Stress Macro F1 | Stress Drone Recall | Δ Acc | Δ F1 | Errors (O→S) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exp1`** (CustomCNN 94K) | 92.53% | 92.09% | 92.69% | 92.25% | 95.73% | +0.16 | +0.17 | 46 → 45 |
| **`exp1_v2`** (DeepCNN, No Synth) | 92.69% | 92.50% | 93.18% | 92.99% | 90.13% | +0.49 | +0.49 | 45 → 42 |
| **`exp1_v4`** (DeepCNN + Synth) | 90.10% | 89.91% | 90.91% | 90.72% | 86.40% | **+0.81** | **+0.81** | 61 → 56 |
| **`exp2`** (ResNet18, No Synth) | **99.51%** | **99.49%** | 98.21% | 98.14% | 97.60% | -1.30 | -1.35 | 3 → 11 |
| **`exp2_v2`** (ResNet18 + Synth) | 98.05% | 97.95% | **98.70%** | **98.63%** | **99.73%** | **+0.65** | **+0.68** | 12 → 8 |

---

## Visual Summary

### Training Curves (`exp2`: ResNet18 + Augmentation)
![ResNet18 Training Curves](outputs/exp2_curves.png)

### Error Audit & Empirical Proof of Leakage Prevention (`exp2`: 3 / 616 Errors)
![ResNet18 Test Errors](outputs/exp2_errors.png)

Notice `singleBirdinsky357.jpeg` and `singleBirdinsky357.jpg`: both identical copies were kept together inside `test` by the pHash grouping pipeline. Under a naive random split, one copy could leak into `train`, artificially masking this failure mode.

### Synthetic High-Resolution Birds (`FLUX.1-dev` via ComfyUI API)
![Synthetic Bird Preview Grid](outputs/synthetic_preview_grid.png)

---

## Dataset & Splits

- **Source:** [Kaggle — Drone vs Bird: Aerial Object Classification Dataset](https://www.kaggle.com/datasets/muhammadsaoodsarwar/drone-vs-bird)
- **Valid Images:** `4,104` (`bird`: `1,605` [39.1%], `drone`: `2,499` [60.9%], `0` corrupt files)
- **Group Split (`splits.csv`, `SEED = 42`, `Hamming <= 8`):**
  - `train`: `2,874` images (`70.03%`, `1,688` groups)
  - `val`: `614` images (`14.96%`, `145` groups)
  - `test`: `616` images (`15.01%`, `147` groups)

Download the dataset from Kaggle and place the class folders under `dataset/bird/` and `dataset/drone/`.

---

## Setup & Reproduction

Tested on **Windows 64-bit**, **Python 3.13.7**, **NVIDIA GeForce RTX 5060 Ti (16 GB, CUDA 13.0)**, with fixed `SEED = 42`.

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Step-by-Step Pipeline

```bash
# 1. Leakage-free pHash + Union-Find group split (writes splits.csv)
python prepare_splits.py

# 2. Baseline CustomCNN (exp1) and ResNet18 Transfer Learning (exp2)
python train_and_eval.py

# 3. Scratch DeepCustomCNN ablations (exp1_v2 and exp1_v3)
python train_deep_cnn.py

# 4. Train-only synthetic low-res drones (350 unique train groups via OpenCV)
python generate_lowres_drones.py

# 5. Train-only synthetic high-res birds via local ComfyUI API (http://127.0.0.1:8188)
python generate_highres_birds_comfyui.py

# 6. Synthetic-augmented DeepCustomCNN (exp1_v4) and ResNet18 (exp2_v2)
python train_exp1_v4.py
python train_exp2_v2.py

# 7. In-memory resolution-bias stress test
python stress_test_resolution.py
```

---

## Repository Structure

```text
Drone-vs-Bird-DL/
├── prepare_splits.py                   # Intra-class pHash (<=8) + Union-Find stratified group split
├── pHash.py                            # Exploratory resolution & near-duplicate inspection
├── train_and_eval.py                   # exp1 (CustomCNN 94K) & exp2 (ResNet18)
├── train_deep_cnn.py                   # exp1_v2 & exp1_v3 (DeepCustomCNN 1.17M ablations)
├── generate_lowres_drones.py           # Train-only low-res drone generator (INTER_AREA + blur + JPEG)
├── generate_highres_birds_comfyui.py   # Resumable ComfyUI FLUX.1-dev high-res bird generator
├── train_exp1_v4.py                    # DeepCustomCNN + subsampling + synthetic data + safe aug
├── train_exp2_v2.py                    # ResNet18 + subsampling + synthetic data + stress eval
├── stress_test_resolution.py           # In-memory 275x183 JPEG q=45 drone stress test
├── splits.csv                          # Exact leakage-free train/val/test split table
├── requirements.txt                    # Pinned CUDA PyTorch & vision dependencies
├── data/synthetic/*_manifest.csv       # Generation manifests (seeds, prompts, degradation params)
└── outputs/                            # Curves, confusion matrices, error grids, JSON/CSV/MD metrics
```

---

## Author

**Ahmet Göktuğ Karakökçek** — [github.com/goktugkarakokcek](https://github.com/goktugkarakokcek)

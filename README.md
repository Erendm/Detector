# Active Learning-Based Anomaly Detection for Industrial Visual Quality Control

An active learning framework built on top of **PatchCore** (`wide_resnet50_2`) to maintain high defect detection accuracy under real-world industrial environment shifts (lighting fluctuations and camera angle variations) with minimal labeling cost.

> **B.Sc. Capstone Project** — Department of Computer Engineering, Mersin University  
> **Author:** Cemal Eren Demir | **Supervisor:** Prof. Dr. Çiğdem Acı

---

## Project Architecture & Pipeline

1. **Industrial Environment Simulation (`src/create_variations.py`):**
   Applies controlled brightness/contrast shifts (`cv2.convertScaleAbs`) and geometric camera rotations/translations (`cv2.warpAffine` with `BORDER_REFLECT_101`) to standard **MVTec AD** test sets (`bottle`, `metal_nut`, `capsule`).
2. **PatchCore Baseline & Robustness Evaluation (`src/run_patchcore_baseline.py`):**
   Extracts multi-scale patch features (`layer2`, `layer3`) using a frozen `wide_resnet50_2` backbone with 10% Coreset sub-sampling on GPU, quantifying performance degradation under simulated factory conditions.
3. **Uncertainty-Based Active Learning (`src/prepare_al_split.py` & `src/run_active_learning.py`):**
   Splits shifted data into an unlabeled pool and a hold-out test set to prevent data leakage, comparing **Uncertainty Sampling** against **Random Sampling** across fixed annotation budgets (`10%`, `25%`, `40%`).

---

## Month 1 Experimental Results (Clean vs. Varied Environment)

| Category | Clean Image AUROC (%) | Varied Image AUROC (%) | Image AUROC Drop (%) | Clean Pixel AUROC (%) | Varied Pixel AUROC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **bottle** | 100.00 | 98.97 | -1.03 | 98.56 | 97.94 |
| **metal_nut** | 99.71 | 99.61 | -0.10 | 98.68 | 97.62 |
| **capsule** | 99.12 | 74.79 | **-24.33** | 99.00 | 88.74 |

*While macro-defect categories (`bottle`, `metal_nut`) remain resilient, fine surface anomalies in `capsule` suffer a **24.33% Image AUROC drop** under lighting and angle variations—motivating targeted Active Learning adaptation in Month 2.*

---

## Setup & Usage

### 1. Install Dependencies
```bash
pip install torch torchvision anomalib opencv-python scikit-learn pandas numpy matplotlib

# 5. Etkileşimli web arayüzünü başlatma
streamlit run src/app.py
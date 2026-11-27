# AgriScan AI — Explainable Plant Disease Detection using CNN

**Team Environmentalist** (6 BT CSAIML - A, CHRIST (Deemed to be University))
Harshdeep Sharma (2460370) | Anush Jowin A (2462044) | Lijo Paul M E (2462110) | R Jerphin (2462130)

## Overview
AgriScan AI is an end-to-end explainable crop diagnostics system that moves from a leaf photo to an actionable field treatment plan:

1. **Capture:** Upload or snap a crop leaf photo via Streamlit UI.
2. **Safety Gate (OOD):** Rejects blurry (Laplacian variance), non-leaf (HSV foliage ratio), or uncertain (confidence/entropy) images before diagnosis.
3. **Classify:** Dual-track CNN architecture covering 38 PlantVillage + PlantDoc crop-disease classes.
4. **Explain:** Final convolutional layer **Grad-CAM** overlays lesion heatmaps onto the leaf.
5. **Treat:** Maps the predicted disease and lesion focus ratio to a severity tier and SQLite organic/chemical remedy protocol.

## Architecture & Modeling Tracks
- **Baseline:** Custom 4-block CNN (`32 -> 64 -> 128 -> 256`, `3x3 Conv + BN + ReLU + MaxPool + Dropout 0.25`, Global Average Pooling, 38-class head).
- **Edge Track:** `MobileNetV3-Large` (2-stage ImageNet transfer learning + INT8 quantization for offline mobile inference).
- **Cloud Track:** `EfficientNetV2-B0` (2-stage ImageNet transfer learning for richer lesion features).
- **Optimization & Regularization:** Online field augmentation, Weighted Cross-Entropy Loss, AdamW, Cosine Annealing LR, Early Stopping.

## Quickstart (Local Run)

### 1. Setup Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
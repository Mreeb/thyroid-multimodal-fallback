# Reproducibility Guide

## Environment & Hardware
- **Python:** `3.10.11`
- **PyTorch / CUDA:** `torch==2.7.1+cu118`, `torchvision==0.22.1+cu118` (CUDA 11.8)
- **Vision Backbones:** `timm==1.0.27`
- **Full Environment Freeze:** See `requirements_lock.txt` and `requirements.txt` (`environment.yml` provided for Conda).
- **Training Hardware:** NVIDIA Quadro RTX 3000 (6 GB VRAM, Turing `sm_75`).
- **Numerical Precision:** Automatic Mixed Precision **FP16** (`torch.cuda.amp.autocast`). **Never use `bfloat16`** (unsupported on Turing `sm_75`).
- **Determinism:** Random seed locked to **`42`** across Python, NumPy, and PyTorch (`src/train.py`).
- **Batching:** Micro-batch size 16 with 4-step gradient accumulation (effective batch size **64**).
- **Image Preprocessing:** Direct bilinear resampling to `224 x 224` (ImageNet normalization).

## Reproduction Workflow (Requires Local Dataset Access)
Raw datasets (`ThyroidXL`, `TN3K`, `DDTI`) are subject to provider access terms and are **not** included in this repository (`data/` is gitignored).

1. **Stage 1 Vision Backbone Bake-Off:**
   ```bash
   python src/bakeoff.py
   ```
2. **Stage 2 Multimodal Matrix (C1–C4, B1–B2):**
   ```bash
   python src/multimodal_runner.py
   ```
3. **Statistical Validation (Holm-Bonferroni DeLong ROC Tests):**
   ```bash
   python src/delong_tests.py
   ```
4. **Frozen Test-Set Evaluation, Histopathology Sensitivity, & DCA:**
   ```bash
   python src/evaluate_test.py
   python src/evaluate_histopathology.py
   python src/evaluate_dca.py
   ```
5. **Zero-Shot External Validation (TN3K & DDTI):**
   ```bash
   python src/evaluate_external.py
   ```

Canonical frozen numbers are recorded in `docs/FROZEN_NUMBERS.md`.

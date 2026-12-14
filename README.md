# Robust Multimodal Deep Learning for Thyroid Nodule Malignancy Risk Stratification With Fault-Tolerant Clinical Fallback

**Companion code for the manuscript currently under review.**

## Overview

We present a fault-tolerant multimodal deep learning architecture for thyroid nodule malignancy risk stratification that fuses multi-view B-mode ultrasound (ConvNeXtV2-Base pretrained via Fully Convolutional Masked Autoencoders) with 21 structured clinical features through gated vector fusion and modality dropout ($p = 0.25$). A gated identity pass-through yields two operational inference modes from a single set of frozen weights: a high-precision multimodal clinic mode and an autonomous ultrasound-only fallback mode when clinical metadata is absent. On the official pre-specified ThyroidXL test set ($N = 739$ patients, $2,094$ images), the proposed model (configuration C1) achieved a patient-level ROC-AUC of **0.9671** [95% CI: 0.9551, 0.9771] (PR-AUC 0.9604, ECE 0.0172), while fallback inference retained an AUC of **0.9389** [95% CI: 0.9226, 0.9535]. Decision curve analysis and clinical simulation reduced unnecessary benign biopsies by **47.24%** while preserving **97.45%** sensitivity, and zero-shot external validation on TN3K achieved an image-level AUC of **0.8082** [95% CI: 0.7713, 0.8429].

## Repository Contents

- `src/` — Model definitions, training scripts, data preprocessing, DeLong/bootstrap evaluation, DCA/biopsy simulation, and Grad-CAM audit scripts.
- `configs/` — Stage 1 backbone comparison configs and `configs/runs/` for Stage 2 (`B1`, `B2`, `C1`–`C4`, `D1`) and validation ablations (`run17_gated_nodropout`, `run18_no_tirads`, `run19_c2_seed43`).
- `docs/` — Frozen benchmark numbers (`FROZEN_NUMBERS.md`), statistical test registry (`STATISTICAL_TESTS.md`), validation ablations (`RUN17_18_ABLATIONS.md`), C2 forensic analysis (`RUN19_C2_FORENSIC.md`), external dataset inventory (`EXTERNAL_DATASETS.md`), and `REPRODUCIBILITY.md`.
- `requirements_lock.txt` — Pinned Python environment specification.

## Setup

1. **Python environment**
   ```bash
   python -m venv .venv
   # Activate .venv, then install pinned dependencies:
   pip install -r requirements_lock.txt
   ```

2. **Data acquisition & `<DATA_ROOT>` convention**
   - This repository contains **no patient data or images**.
   - **ThyroidXL**: hosted on Hugging Face (`hunglc007/ThyroidXL`, access-gated). Request access from the dataset authors and authenticate locally via the Hugging Face CLI cache or `HF_TOKEN` environment variable.
   - **TN3K & DDTI**: external evaluation cohorts documented in `docs/EXTERNAL_DATASETS.md`.
   - Set `<DATA_ROOT>` (e.g., via `export DATA_ROOT=/path/to/data` or `set DATA_ROOT=D:\path\to\data`) so dataset and manifest paths resolve relative to `<DATA_ROOT>` without hardcoded local paths.

## Model Weights Policy

Model weights are not publicly released because the ThyroidXL training dataset is third-party access-gated. Researchers who hold approved ThyroidXL access may contact the corresponding author at **iamareebkhan2002@gmail.com** to request model checkpoints.

## Reproducibility

- See `docs/REPRODUCIBILITY.md` for full environment, seed, and training protocol details.
- All bootstrap confidence intervals use deterministic seed `42` (`src/utils/metrics.py`, `src/evaluate_test.py`).
- The official ThyroidXL test set ($N = 739$ patients) was evaluated strictly once with validation-derived thresholds. All post-hoc ablations (`Runs 17–19`) were evaluated on the validation split ($N = 504$) only.

## Citation

```bibtex
@article{khan2026thyroid_multimodal,
  title   = {Robust Multimodal Deep Learning for Thyroid Nodule Malignancy Risk Stratification With Fault-Tolerant Clinical Fallback: A Large-Scale Development and External Validation Study},
  author  = {Khan, Muhammad Areeb and Malik, Mazin and Saqib, Muhammad and Ahmed, Fasih},
  year    = {2026},
  note    = {Manuscript under review}
}
```

## License

Code in this repository is released under the [MIT License](LICENSE). Dataset access and model weights remain governed by the respective dataset providers' terms and the Weights Policy above.

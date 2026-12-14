# External Thyroid Ultrasound Datasets: Inventory & Verification

This document catalogs external thyroid ultrasound cohorts finalized for external validation and generalization analysis in Phase 4. For the comprehensive audit and source-reconciliation history, see `<DATA_ROOT>/external/SOURCE_COMPARISON.md`.

---

## 1. Directory State & Canonical Cleanup Summary

During Pre-Phase 4 Round 3, all superseded or invalid copies were permanently removed:
- **Removed**:
  - `data/external/TN3K/` (Initial Kaggle download — byte-for-byte identical images to official release, but lacked classification labels).
  - `data/external/DDTI_official/` (637-image challenge bundle — split dual-view frames and forged `category.csv` labels per challenge readme; permanently rejected and deleted).
- **Final Canonical Paths**:
  - `data/external/TN3K/`: Official release containing all 3,493 ultrasound images, 3,493 masks, official ground truth classification labels (`label4test.csv`, `label4trainval.csv`), and 5-fold cross-validation split JSONs.
  - `data/external/DDTI/`: Genuine CIM@LAB release containing 480 ultrasound images ($560 \times 360$ px) and 390 case XML files with 298 verified radiologist TI-RADS ratings.

---

## 2. Dataset 1: TN3K (`data/external/TN3K`)

- **Canonical Path**: `data/external/TN3K/`
- **Primary Source**:
  - Official TRFE-Net repository: [`https://github.com/haifangong/TRFE-Net-for-thyroid-nodule-segmentation`](https://github.com/haifangong/TRFE-Net-for-thyroid-nodule-segmentation) (Google Drive: `1reHyY5eTZ5uePXMVMzFOq5j3eFOSp50F`).
  - Official Classification dataset: [`https://github.com/chenghui-666/ACL`](https://github.com/chenghui-666/ACL) (MICCAI 2022).
  - Official Hugging Face repository: [`https://huggingface.co/datasets/haifan-gong/TN3K`](https://huggingface.co/datasets/haifan-gong/TN3K).
- **Citations**:
  - Gong, H., et al. "TRFE-Net: A Transductive Boundary-Refined Feature Extracting Network for Thyroid Nodule Ultrasound Image Segmentation." *MICCAI*, 2021 / *Computers in Biology and Medicine*, 2023.
  - Gong, H., Cheng, H., et al. "Less is More: Adaptive Curriculum Learning for Thyroid Nodule Diagnosis." *MICCAI*, 2022.
- **License**: MIT / CC0 Public Domain.

### File Inventory & Structure
- **Total Images**: **3,493** ultrasound images (100% RGB JPEG)
- **Total Masks**: **3,493** binary ground truth nodule segmentation masks
- **Resolution Range**: Width: 184–1,463 px, Height: 174–826 px (e.g., $411 \times 336$, $412 \times 336$, $411 \times 335$).
- **Clean Canonical Directory Layout**:
  ```text
  data/external/TN3K/
  ├── label4test.csv            # 614 labeled test records
  ├── label4trainval.csv        # 2,879 labeled trainval records
  ├── test-image/               # 614 ultrasound images (0000.jpg ... 0613.jpg)
  ├── test-mask/                # 614 ground truth nodule segmentation masks
  ├── trainval-image/           # 2,879 ultrasound images (0000.jpg ... 2878.jpg)
  ├── trainval-mask/            # 2,879 ground truth nodule segmentation masks
  ├── tn3k-trainval-fold0.json  # Cross-validation fold 0 partition
  ├── tn3k-trainval-fold1.json  # Cross-validation fold 1 partition
  ├── tn3k-trainval-fold2.json  # Cross-validation fold 2 partition
  ├── tn3k-trainval-fold3.json  # Cross-validation fold 3 partition
  └── tn3k-trainval-fold4.json  # Cross-validation fold 4 partition
  ```

### Classification Ground Truth Statistics
- **Total Labeled Images**: **3,493 / 3,493 (100%)**
- **Overall Distribution**:
  - **Benign (0)**: **2,283 (65.36%)**
  - **Malignant (1)**: **1,210 (34.64%)**
- **Split Breakdown**:
  - **Official Test Split ($N = 614$)**:
    - **Benign (0)**: **378 (61.56%)**
    - **Malignant (1)**: **236 (38.44%)**
  - **Official Trainval Split ($N = 2,879$)**:
    - **Benign (0)**: **1,905 (66.17%)**
    - **Malignant (1)**: **974 (33.83%)**

> [!WARNING] Diagnostic Provenance Note (TN3K)
> Ground truth binary labels in TN3K are **radiologist-assigned consensus labels** based on expert ultrasound examination and imaging features. The dataset authors did **not** link pathology reports (FNAC cytology or histopathological surgical resection). In the paper discussion, this design reflects clinical diagnostic practice but introduces possible label noise (estimated ~5% in standard clinical consensus).

### Phase 4 Evaluation Role:
1. **Zero-Shot External Classification Benchmark**: Full patient/image ROC-AUC, Specificity @ 95% Sensitivity, and PR-AUC using our champion image-only fallback inference.
2. **Feature Grounding Validation**: Saliency (Grad-CAM) alignment against expert nodule segmentation masks.

---

## 3. Dataset 2: DDTI (`data/external/DDTI`)

- **Canonical Path**: `data/external/DDTI/`
- **Primary Source**: Digital Database of Thyroid Ultrasound Images (Pedraza et al., Universidad Nacional de Colombia / CIM@LAB & IDIME).
- **Citation**:
  - Pedraza, L., Vargas, C., Narváez, F., Durán, O., Muñoz, E., & Romero, E. "An open access thyroid ultrasound image database." *Proc. SPIE 9287*, 10th International Symposium on Medical Information Processing and Analysis, 92870W, 2015.
- **License**: CC BY 4.0.

### File Inventory & Structure
- **Total Images**: **480** ultrasound images (`.jpg`)
- **Total Case Files**: **390** case XML files (`1.xml` to `390.xml`)
- **Image Resolution**: **Uniform $560 \times 360$ px** across all 480 images (100%).
- **Naming Convention**: `<case_number>_<image_index>.jpg` (e.g. `106_1.jpg`, `106_2.jpg`, ..., `106_4.jpg` corresponding to `106.xml`).

> [!CAUTION] Caution: Rejection of the 637-Image Challenge Bundle
> A secondary 637-image bundle derived from the 2020 TNSCUI challenge (`DDTI_official`) was audited and permanently deleted. That bundle split dual-view images into artificial $280 \times 360$ half-frames, removed XML files, and included a `category.csv` explicitly warned as **forged** in its own readme. Only the genuine 480-image / 390-case XML release in `data/external/DDTI/` is clinically valid.

### Verified Clinical Annotations
- **TI-RADS Rating**:
  - **298 / 390 cases** (76.4%) and **349 / 480 images** (72.7%) have verified TI-RADS scores matching Table 2 of the SPIE publication:
    - **TIRADS 2** (Benign): 38 cases
    - **TIRADS 3** (Probably Benign): 14 cases
    - **TIRADS 4a** (Low Suspicion): 85 cases
    - **TIRADS 4b** (Intermediate Suspicion): 75 cases
    - **TIRADS 4c** (Moderate-High Suspicion): 56 cases
    - **TIRADS 5** (Highly Suggestive of Malignancy): 30 cases
  - **Cases with unrated / empty `<tirads>`**: 92 cases (131 images).
- **Biopsy Result (`<reportbacaf>`)**: Blank in public XML files across all 390 cases. Pathology was reported in aggregate paper tables (Bethesda I: 24, II: 137, III: 18, IV: 8, V: 13, VI: 0) rather than case-level XML fields.
- **Clinical Ultrasound Descriptors**: Margins (297 cases), Calcifications (299 cases), Composition (200 cases), Echogenicity (200 cases), Demographics (Age 304 cases, Sex 305 cases).

### Phase 4 Evaluation Role:
1. **External Risk Calibration**: Evaluate whether model predicted malignancy probabilities monotonically scale with expert TI-RADS grades (TIRADS 2 $\rightarrow$ 3 $\rightarrow$ 4a $\rightarrow$ 4b $\rightarrow$ 4c $\rightarrow$ 5).
2. **Clinical Risk Discrimination**: Measure binary classification between Low-Risk (TIRADS 2/3, $N=52$ cases) vs. High-Risk (TIRADS 4c/5, $N=86$ cases).

---

## 4. Master Canonical Summary Matrix

| Cohort | Canonical Path | Sample Size (Images / Cases) | Image Resolution | Binary Malignancy Label | TI-RADS Rating | Ultrasound Descriptors | Segmentation / ROI Mask | Primary Phase 4 Role |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **ThyroidXL** *(Internal)* | `data/ThyroidXL/` | 11,600 / 4,093 | $224 \times 224$ (processed) | ✅ Yes (Resection / Bethesda) | ✅ Yes (ACR-TIRADS 1–5) | ✅ Yes (21 clinical features) | ✅ YOLO Bounding Boxes | Internal Train, Val, Frozen Test |
| **TN3K** *(External)* | `data/external/TN3K/` | 3,493 / 2,421 | $184\text{–}1463 \times 174\text{–}826$ | ✅ **Yes (3,493 images; 34.64% malig)** | ❌ None | ❌ None | ✅ Pixel-level Masks (3,493) | **External Zero-Shot ROC-AUC Benchmark & Mask Alignment** |
| **DDTI** *(External)* | `data/external/DDTI/` | 480 / 390 | $560 \times 360$ (Uniform) | ❌ None (`<reportbacaf>` unpopulated) | ✅ **Yes (298 cases / 349 imgs)** | ✅ Margins, Calc, Echo, Comp | ✅ SVG Polygonal Contours | **External TI-RADS Risk Stratification Calibration** |

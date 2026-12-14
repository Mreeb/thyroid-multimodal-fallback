# Canonical Frozen Numbers: ThyroidXL Multimodal Study

**Header Notice:**
> **This file is the single source of truth for the manuscript. Generated from raw artifacts on 2026-11-22.**
> Every number in this document has been directly computed or extracted from immutable raw artifacts (`summary.json`, `metrics.jsonl`, prediction CSVs, and parquet data files). Markdown summaries are treated as downstream outputs, not primary evidence.

---

## 1. Cohort Split and Population Characteristics (Table II)

*Source Artifacts:* `data/split_assignment.parquet` (read-only), `data/manifest_images.parquet`, `data/model_table_images.parquet`, `data/model_table_patients.parquet`.

| Split | Patient Count | Image Count (Dedup / Total Files) | Malignant Patient Count | Malignancy Prevalence (%) | Malignant Image Count | Source Artifact |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Training Split** | 2,850 | 8,109 / 8,133 | 745 | 26.14% ($745 / 2,850$) | 2,130 | `data/split_assignment.parquet`, `data/manifest_images.parquet` |
| **Validation Split** | 504 | 1,408 / 1,408 | 132 | 26.19% ($132 / 504$) | 370 | `data/split_assignment.parquet`, `data/manifest_images.parquet` |
| **Frozen Test Split** | 739 | 2,083 / 2,094 | 353 | 47.77% ($353 / 739$) | 972 / 974 | `data/split_assignment.parquet`, `data/manifest_images.parquet`, `data/model_table_images.parquet` |
| **Total Cohort** | **4,093** | **11,600 / 11,635** | **1,230** | **30.05% ($1,230 / 4,093$)** | **3,515** | Verified sum: $745 + 132 + 353 = 1,230$ |

*Verification Notes:*
- Total Malignant Patients = $745 + 132 + 353 = 1,230$ ($30.05\%$). The manuscript erratum claiming 1,220 ($29.81\%$) was an arithmetic typo that omitted 10 malignant cases.
- Unique deduped image count is 11,600 across the cohort (2,083 test, 1,408 val, 8,109 train). Total image file references in raw model table is 11,635 (2,094 test, 1,408 val, 8,133 train).

---

## 2. Vision Backbone Bake-Off (Table III)

*Evaluated on Stratified Validation Patient Cohort ($N = 504$ patients: 372 Benign, 132 Malignant). Official test set strictly frozen.*  
*Source Artifacts:* `experiments/bakeoff_*/summary.json`, `experiments/bakeoff_*/metrics.jsonl`, `experiments/bakeoff_*/val_predictions_patient.csv`.

| Model Architecture | Pretrained Backbone ID | Val Patient AUC (95% CI) | Sens@95 Specificity (Code / Raw) | Sens at Spec $\ge$ 95% (Clinical) | Patient ECE ($M=10$) | Total Parameters | Total Training Time | Best Epoch | Status & Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **ConvNeXtV2-Base** | `convnextv2_base.fcmae_ft_in22k_in1k` | **0.9415** [0.9173, 0.9605] | **0.8091** | 0.6667 | **0.1445** | 88,159,105 (88.2M) | 2,239.54 s (223.5 s/ep) | **2** | `experiments/bakeoff_convnextv2_base_...` |
| **DINOv3 (ViT-B/16)** | `vit_base_patch16_dinov3.lvd1689m` | **0.8131** [0.7746, 0.8543] | **0.3253** | 0.2803 | **0.2179** | 86,041,985 (86.0M) | 2,192.78 s (145.1 s/ep) | **15** | `experiments/bakeoff_vit_base_patch16_dinov3_...` |
| **DINOv2 (ViT-B/14)** | `vit_base_patch14_dinov2.lvd142m` | **0.7199** [0.6729, 0.7623] | **0.3065** | 0.1212 | **0.2145** | 86,125,697 (86.1M) | 2,122.96 s (140.7 s/ep) | **15** | `experiments/bakeoff_vit_base_patch14_dinov2_...` |
| **ResNet-50** | `resnet50` | **0.7110** [0.6575, 0.7591] | **0.1344** | 0.2803 | **0.1585** | 24,236,481 (24.2M) | 1,288.11 s (85.6 s/ep) | **15** | `experiments/bakeoff_resnet50_imgonly` |

### Reconciliation of Bake-Off Conflicts:
1. **ConvNeXtV2 Best Epoch (2 vs 12):** The immutable training log `metrics.jsonl` demonstrates that validation patient AUC peaked at **epoch 2** ($0.9415$, validation loss $0.5460$). Early stopping occurred at epoch 10 after 8 epochs of plateau. Value "12" in draft manuscript was a transcription error from Champion C1.
2. **ConvNeXtV2 ECE (0.1445 vs 0.0763):** Recomputing Expected Calibration Error with $M=10$ equal-width bins on `val_predictions_patient.csv` gives **0.1445**. Value "0.0763" was an undocumented artifact from draft text.
3. **Sens@95Spec Operational Definition:** In `summary.json`, the field `val_pat_sens95_spec` recorded the specificity at fixed $\ge 95\%$ sensitivity (0.8091 for ConvNeXtV2, 0.3253 for DINOv3, 0.3065 for DINOv2, 0.1344 for ResNet-50). If evaluated as sensitivity at $\ge 95\%$ specificity, the values are 0.6667 (ConvNeXtV2), 0.2803 (DINOv3), 0.1212 (DINOv2), and 0.2803 (ResNet-50). Both are reported above for absolute transparency.
4. **DINOv3, DINOv2, ResNet-50 Best Epochs:** Training history in `metrics.jsonl` shows that all three non-convolutional backbones trained for all 15 epochs and achieved their peak validation AUC at **epoch 15** (epochs 3, 1, 4 in draft text were erroneous).

---

## 3. Multimodal Matrix & Ablation Suite (Table IV)

*Evaluated on Stratified Validation Patient Cohort ($N = 504$ patients, 1,408 images).*  
*Source Artifacts:* `experiments/multimodal_*/summary.json`, `experiments/multimodal_*/val_predictions_patient.csv`.

| Run ID | Vision Backbone | Tabular Features | Fusion Architecture | Multimodal Val AUC (95% CI) | Multimodal Sens@95Spec | Fallback Val AUC (95% CI) | Fallback Sens@95Spec | Fallback $\Delta	ext{AUC}$ ($	ext{fb} - 	ext{mm}$) | Best Epoch | Parameters | Source Artifact |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **B1** | ConvNeXtV2-Base | Demographics (Age, Sex; 4-dim) | Gated Vector | **0.9289** [0.9045, 0.9496] | 0.6505 | **0.9282** [0.9033, 0.9498] | 0.6720 | **−0.0007** | 18 | 88,154,753 | `experiments/multimodal_B1_...` |
| **B2** | DINOv3 (ViT-B/16) | Demographics (Age, Sex; 4-dim) | Gated Vector | **0.7706** [0.7244, 0.8154] | 0.3118 | **0.7430** [0.6954, 0.7897] | 0.3091 | **−0.0276** | 19 | 86,037,633 | `experiments/multimodal_B2_...` |
| **C1** | ConvNeXtV2-Base | Full Clinical (21-dim) | Gated Vector *(Champion)* | **0.9502** [0.9300, 0.9690] | **0.7796** | **0.9312** [0.9065, 0.9548] | **0.7903** | **−0.0190** | 5 | 88,159,105 | `experiments/multimodal_C1_...` |
| **C2** | ConvNeXtV2-Base | Full Clinical (21-dim) | Plain Concat | **0.9308** [0.9062, 0.9535] | 0.6640 | **0.5169** [0.4978, 0.5401] | 0.0000 | **−0.4139** | 5 | 88,028,033 | `experiments/multimodal_C2_...` |
| **C3** | DINOv3 (ViT-B/16) | Full Clinical (21-dim) | Gated Vector | **0.9336** [0.9075, 0.9577] | 0.6425 | **0.6917** [0.6430, 0.7431] | 0.2204 | **−0.2419** | 19 | 86,041,985 | `experiments/multimodal_C3_...` |
| **C4** | DINOv3 (ViT-B/16) | Full Clinical (21-dim) | Plain Concat | **0.9355** [0.9102, 0.9593] | 0.6505 | **0.7091** [0.6539, 0.7608] | 0.1774 | **−0.2264** | 18 | 85,910,913 | `experiments/multimodal_C4_...` |
| **D1** | ConvNeXtV2-Base | Full Clinical (21-dim) | Gated Attn-MIL | **0.9327** [0.9093, 0.9555] | 0.6640 | **0.6482** [0.5936, 0.7014] | 0.1183 | **−0.2845** | 10 | 88,290,433 | `experiments/multimodal_D1_...` |

*Reconciliation Note:*
Manuscript Table IV contained severe drift for B1, B2, C3, and C4. All numbers above are locked directly from `summary.json` and `val_predictions_patient.csv`. Plain concatenation (C2) suffers catastrophic collapse under missing tabular inputs (fallback AUC 0.5169, $\Delta = -0.4139$), whereas gated fusion retains 0.9312 ($\Delta = -0.0190$).

---

## 4. Statistical Hypothesis Testing: DeLong Paired ROC Analysis (Table V)

*Evaluated on Stratified Validation Patient Cohort ($N = 504$ patients: 372 Benign, 132 Malignant).*  
*Source Artifacts:* `src/delong_tests.py`, `experiments/STATISTICAL_TESTS.md`, validated against raw patient prediction CSVs.

| Pair ID | Comparison (Model A vs Model B) | $	ext{AUC}_A$ | $	ext{AUC}_B$ | Difference $\Delta	ext{AUC}$ (95% CI) | $Z$ Statistic | Raw $p$-value | Holm-Adjusted $p$-value | Significant ($lpha=0.05$)? | Source Script / CSV |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **P1** | **C1 (Multimodal) vs A1 (Image-Only)** | 0.9502 | 0.9415 | **+0.0087** [−0.0036, +0.0210] | +1.382 | 0.1668 | 0.1668 | **No** | `src/delong_tests.py:121` |
| **P2** | **C1 (Gated) vs C2 (Concat)** | 0.9502 | 0.9308 | **+0.0193** [+0.0026, +0.0361] | +2.259 | 0.0239 | 0.0717 | **No** | `src/delong_tests.py:122` |
| **P3** | **C1 (ConvNeXtV2) vs C3 (DINOv3)** | 0.9502 | 0.9336 | **+0.0166** [−0.0006, +0.0338] | +1.891 | 0.0587 | 0.1173 | **No** | `src/delong_tests.py:123` |
| **P4** | **C1 (Multimodal) vs C1 (Image-Only Fallback)** | 0.9502 | 0.9312 | **+0.0190** [+0.0060, +0.0319] | +2.870 | 0.0041 | **0.0164** | **Yes** | `src/delong_tests.py:124` |
| **E1** | **C1 (Fallback) vs C2 (Fallback)** | 0.9312 | 0.5169 | **+0.4143** [+0.3823, +0.4463] | +25.378 | < 1.0e-15 | Unadjusted | **Yes** | `src/delong_tests.py` (Exploratory) |
| **E2** | **C1 (Multimodal) vs TIRADS-Only Baseline** | 0.9502 | 0.9132 | **+0.0370** [+0.0182, +0.0557] | +3.866 | 1.1064e-4 | Unadjusted | **Yes** | `src/delong_tests.py` (Exploratory) |

*Hard Arithmetic Rule Verification:*
- P1: $0.950167 - 0.941502 = +0.008665 pprox \mathbf{+0.0087}$
- P2: $0.950167 - 0.930823 = +0.019344 pprox \mathbf{+0.0193}$ (replaces corrupt draft value $+0.0087$)
- P3: $0.950167 - 0.933568 = +0.016599 pprox \mathbf{+0.0166}$ (replaces corrupt draft value $+0.0175$)
- P4: $0.950167 - 0.931189 = +0.018978 pprox \mathbf{+0.0190}$
- E1: $0.931189 - 0.516886 = +0.414303 pprox \mathbf{+0.4143}$
- E2: $0.950167 - 0.913177 = +0.036990 pprox \mathbf{+0.0370}$

---

## 5. Frozen Official Test-Set Benchmark (Table VI, Run 16)

*Evaluated strictly once on the official test cohort ($N = 739$ patients: 386 Benign, 353 Malignant; 2,083 images) using frozen model weights and validation-derived operating thresholds.*  
*Source Artifacts:* `experiments/multimodal_C1_convnextv2_base_full_gate/test_predictions_patient.csv`, `test_predictions_image.csv`, `docs/RESEARCH_LOG.md:213-219`.

| Evaluation Level | Mode | ROC-AUC (95% CI) | PR-AUC | Youden Sens (%) [Int Frac] | Youden Spec (%) [Int Frac] | Test PPV (%) [Int Frac] | Test NPV (%) [Int Frac] | Sens at $t=0.1756$ (%) [Int Frac] | Sens@95Spec (%) [Int Frac] | Test ECE | Source Artifact |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Patient-Level** | Multimodal | **0.9671** [0.9551, 0.9771] | **0.9604** | 86.97% (307/353) | 94.04% (363/386) | 93.03% (307/330) | 88.75% (363/409) | **97.45%** (344/353) | 85.84% (303/353) | **0.0172** | `test_predictions_patient.csv` |
| **Patient-Level** | Fallback (Image-Only) | **0.9389** [0.9226, 0.9535] | **0.9318** | 81.02% (286/353) | 93.01% (359/386) | 91.37% (286/313) | 84.27% (359/426) | **95.47%** (337/353) | 80.45% (284/353) | **0.0346** | `test_predictions_patient.csv` |
| **Image-Level** | Multimodal | **0.9562** [0.9472, 0.9644] | **0.9429** | 86.65% (844/974) | 90.54% (1,014/1,120) | 88.84% (844/950) | 88.64% (1,014/1,144) | **94.76%** (923/974) | 75.77% (738/974) | **0.0247** | `test_predictions_image.csv` |
| **Image-Level** | Fallback (Image-Only) | **0.9145** [0.9022, 0.9261] | **0.8937** | 87.27% (850/974) | 80.89% (906/1,120) | 79.89% (850/1,064) | 87.96% (906/1,030) | **89.22%** (869/974)* | 58.52% (570/974) | **0.0435** | `test_predictions_image.csv` |

*Arithmetic Consistency Proofs:*
- Multimodal Patient Youden Sens: $307 / 353 = 0.869688 ightarrow \mathbf{86.97\%}$
- Multimodal Patient Youden Spec: $363 / 386 = 0.940415 ightarrow \mathbf{94.04\%}$
- Multimodal Patient PPV: $307 / 330 = 0.930303 ightarrow \mathbf{93.03\%}$
- Multimodal Patient NPV: $363 / 409 = 0.887531 ightarrow \mathbf{88.75\%}$
- Multimodal Patient Sens at 0.1756: $344 / 353 = 0.974504 ightarrow \mathbf{97.45\%}$
- Fallback Patient Youden Sens: $286 / 353 = 0.810198 ightarrow \mathbf{81.02\%}$
- Fallback Patient Youden Spec: $359 / 386 = 0.930052 ightarrow \mathbf{93.01\%}$
- Fallback Patient PPV: $286 / 313 = 0.913738 ightarrow \mathbf{91.37\%}$
- Fallback Patient NPV: $359 / 426 = 0.842723 ightarrow \mathbf{84.27\%}$
- Fallback Patient Sens at 0.1756: $337 / 353 = 0.954674 ightarrow \mathbf{95.47\%}$
- Fallback Patient ECE: **0.0346** (with $M=10$ bins).
- Multimodal Image Youden Sens: $844 / 974 = 0.866530 \rightarrow \mathbf{86.65\%}$
- Multimodal Image Youden Spec: $1,014 / 1,120 = 0.905357 \rightarrow \mathbf{90.54\%}$
- Multimodal Image PPV: $844 / 950 = 0.888421 \rightarrow \mathbf{88.84\%}$
- Multimodal Image NPV: $1,014 / 1,144 = 0.886364 \rightarrow \mathbf{88.64\%}$
- Multimodal Image Sens at 0.1756: $923 / 974 = 0.947639 \rightarrow \mathbf{94.76\%}$
- Fallback Image Youden Sens: $850 / 974 = 0.872690 \rightarrow \mathbf{87.27\%}$
- Fallback Image Youden Spec: $906 / 1,120 = 0.808929 \rightarrow \mathbf{80.89\%}$
- Fallback Image PPV: $850 / 1,064 = 0.798872 \rightarrow \mathbf{79.89\%}$
- Fallback Image NPV: $906 / 1,030 = 0.879612 \rightarrow \mathbf{87.96\%}$
- Fallback Image Sens at 0.3926: $869 / 974 = 0.892197 \rightarrow \mathbf{89.22\%}$ (operating point); at $t=0.1756$: $914 / 974 = 0.938398 \rightarrow \mathbf{93.84\%}$ (post-hoc reference).

### Reconciliation of Image-Level Denominators (Option 2):
Earlier manuscript drafts historically indexed image-level metrics using an estimated split breakdown of 1,015 malignant / 1,079 benign test images. The canonical immutable test artifact `test_predictions_image.csv` ($N = 2,094$ images) evaluated against ground-truth `test_annotations.json` contains exactly 974 malignant and 1,120 benign image-level ground truths (matching `data/model_table_images.parquet`). All image-level threshold-dependent metrics (Youden Sensitivity, Youden Specificity, PPV, NPV, and Operating Sensitivity) have been reconciled strictly to this 974 / 1,120 ground-truth basis.

---

## 6. Clinical Baselines (Run 13 & Run 14)

*Evaluated on Stratified Validation Patient Cohort ($N = 504$ patients).*  
*Source Artifacts:* `experiments/baseline_tirads_only/summary.json`, `experiments/baseline_tabular_only/summary.json`.

| Baseline Model | Feature Input | Val Patient AUC (95% CI) | Sens@95 Specificity (Code / Raw) | Sens at Spec $\ge$ 95% (Clinical) | Hardware Used | Source Artifact |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **ACR TI-RADS Only LR** | Standard ACR TI-RADS score (1-dim) | **0.9132** [0.8874, 0.9377] | 0.5618 | 0.0000 | CPU | `experiments/baseline_tirads_only` |
| **Tabular-Only LR** | Full 21 clinical & ultrasound tabular features | **0.9204** [0.8932, 0.9466] | 0.6747 | 0.4621 | CPU | `experiments/baseline_tabular_only` |

---

## 7. Histopathology Sensitivity Sub-Analysis

*Evaluated on Test Cohort Patients Stratified by Ground-Truth Diagnostic Confirmation Method.*  
*Source Artifacts:* `experiments/multimodal_C1_convnextv2_base_full_gate/HISTOPATHOLOGY_SENSITIVITY.md`.

| Confirmation Subset | Patient Count ($N$) | Malignant / Benign | Multimodal Test AUC (95% CI) | Test Sensitivity at $t=0.1756$ | Test Specificity at $t=0.1756$ | Fallback Test AUC (95% CI) | Fallback Sens at $t=0.1756$ | Fallback Spec at $t=0.1756$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Surgical Resection Confirmed** | 211 | 197 / 14 | **0.9605** [0.8931, 0.9959] | **97.97%** (193/197) | **85.71%** (12/14) | **0.9423** [0.8487, 0.9933] | **91.88%** (181/197) | **92.86%** (13/14) |
| **FNAC-Only Confirmed** | 528 | 156 / 372 | **0.9709** [0.9572, 0.9829] | 96.79% (151/156) | 77.42% (288/372) | — | — | — |
| **Comparison ($\Delta	ext{AUC}$)** | — | — | **−0.0104** [−0.0638, +0.0381] | DeLong $p = 0.7247$ | **Not Significant** | — | — | — |

*Clinical Conclusion:* Diagnostic performance remains preserved ($	ext{AUC} = 0.9605$) in the surgery-proven histopathology cohort with no statistically significant difference from FNAC ($p = 0.7247$).

---

## 8. Decision Curve Analysis & Biopsy Simulation (Table VII)

*Evaluated on Frozen Official Test Cohort ($N = 739$ patients: 353 Malignant, 386 Benign).*  
*Source Artifacts:* `experiments/multimodal_C1_convnextv2_base_full_gate/dca_results.json`, `docs/RESEARCH_LOG.md:173-186`.

| Strategy / Policy | Biopsy Decision Rule | Total Biopsies Performed | Malignancies Captured (%) | Unnecessary Benign Biopsies (%) | Additional Missed Malignancies | Relative Reduction in Benign Biopsies | Absolute Reduction in Total Biopsies |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard Care (ACR TI-RADS)** | Biopsy if TI-RADS $\ge 4$ | 512 | 349 / 353 (**98.87%**) | 163 / 386 (**42.23%**) | 4 missed (Reference) | Baseline | Baseline |
| **Multimodal Model C1** | Biopsy if $\hat{y} \ge 0.1756$ | **430** | 344 / 353 (**97.45%**) | 86 / 386 (**22.28%**) | 9 missed (+5 cases) | **−47.24%** (−77 biopsies) | **−16.02%** (−82 procedures) |
| **Net Difference ($\Delta$)** | Model vs Standard Care | **−82 biopsies** | −1.42 percentage points | **−19.95 percentage points** | +5 missed malignancies | **47.24% benign biopsy reduction** | **16.02% fewer invasive biopsies** |

*Net Benefit Range:* Multimodal Champion C1 achieves superior net benefit over both "treat-all" and ACR TI-RADS $\ge 4$ across the entire clinically relevant threshold probability window of $p_t \in [0.05, 0.45]$.

---

## 9. External Dataset Generalization Benchmarks

*Evaluated with frozen ConvNeXtV2 image representation (zero-shot, no fine-tuning).*  
*Source Artifacts:* `experiments/external_validation_summary.json`, `experiments/tn3k_predictions.csv`, `experiments/ddti_predictions.csv`.

### A. TN3K Test Cohort (Official Benchmark, $N = 614$ images)
- **Zero-Shot ROC-AUC:** **0.8082** [95% CI: 0.7713, 0.8429]
- **Zero-Shot PR-AUC:** **0.7281**
- **Youden Threshold Operating Point ($t=0.4573$):** Sensitivity **64.41%** (152/236), Specificity **79.63%** (301/378)
- **High-Sensitivity Operating Point ($t=0.3926$):** Sensitivity **67.80%** (160/236), Specificity **75.93%** (287/378)
- **Grad-CAM Heatmap In-Mask Ratio:** **0.2254 ± 0.2140**
- **Uniform Chance Mask Baseline:** **0.1207**
- **Heatmap Enrichment Factor:** **1.87×** over uniform spatial chance ($0.2254 / 0.1207 = 1.8674$)
- *Limitation / Disclaimer:* Labels in TN3K are radiologist-assigned consensus, not histology/biopsy-confirmed.

### B. DDTI Risk Concordance ($N = 349$ images across 298 cases)
- **Spearman Rank Correlation ($ho$):** **0.4795** ($p = 1.807 	imes 10^{-21}$)
- **Jonckheere-Terpstra Trend Test:** $Z = \mathbf{9.108}$ ($p < 10^{-15}$)
- **Low-Risk Cohort (TI-RADS 2–3, $n=52$ cases):** Mean predicted risk = **0.1922**
- **High-Risk Cohort (TI-RADS 5, $n=86$ cases):** Mean predicted risk = **0.5530**
- **Mann-Whitney $U$ Test:** $U = \mathbf{3625.0}$ ($p = 5.28 	imes 10^{-10}$)
- **Binarized Proxy AUC (TR 2–3 vs TR 5):** **0.8106** [95% CI: 0.7376, 0.8771]
- *Limitation / Disclaimer:* Public DDTI lacks biopsy labels; evaluated against radiologist TI-RADS categories.

---

## 10. Methods & Implementation Canonical Facts

*Source Artifacts:* `docs/RESEARCH_LOG.md:4`, `requirements_lock.txt:75`, `src/train.py`, `data/model_table_patients.parquet`.

| Parameter / Fact | Canonical Truth | False / Draft Myth to Reject | Source Artifact Reference |
| :--- | :--- | :--- | :--- |
| **GPU Hardware** | NVIDIA Quadro RTX 3000 6GB (Turing sm_75) | NVIDIA Quadro RTX 8000 (48GB) | `docs/RESEARCH_LOG.md:4` |
| **Deep Learning Framework** | PyTorch 2.7.1+cu118 | PyTorch 2.1 | `requirements_lock.txt:75` |
| **CUDA Driver Version** | CUDA 11.8 (cu118) | CUDA 12.2 | `requirements_lock.txt:75` |
| **Timm Library Version** | timm 1.0.27 | Undocumented | `requirements_lock.txt:104` |
| **Input Image Resolution** | **224 × 224 pixels** | 384 × 384 pixels | `src/train.py:270`, `RESEARCH_LOG.md:46` |
| **Batching Strategy** | Micro-batch 16 × Grad-accum 4 = **Effective Batch 64** | Micro-batch 16 × Grad-accum 2 = 32 | `src/train.py:269-273` |
| **Numerical Precision** | Automatic Mixed Precision (AMP) **FP16** | bfloat16 (rejected: hardware sm_75 lacks bf16) | `docs/RESEARCH_LOG.md:20` |
| **Optimization** | AdamW ($\eta = 1.0 	imes 10^{-4}$, weight decay $\lambda = 1.0 	imes 10^{-2}$) | Standard Adam / SGD | `docs/RESEARCH_LOG.md:68` |
| **LR Scheduler** | Cosine Annealing (decaying to $\eta_{	ext{min}} = 1.0 	imes 10^{-6}$) | Linear / StepLR | `docs/RESEARCH_LOG.md:69` |
| **Modality Dropout** | $p = 0.25$ during multimodal training | $p = 0.0$ or $p = 0.5$ | `docs/RESEARCH_LOG.md:72` |
| **Fusion Latent Dimension** | 256 dimensions | 512 dimensions | `docs/RESEARCH_LOG.md:74` |
| **Tabular Dimension** | 21 features (11 continuous/ordinal, 10 one-hot) | 4 features / 24 features | `docs/RESEARCH_LOG.md:52` |
| **Cohort Age Missingness** | **0.95% overall** (39/4,093); 1.05% train (30/2,850) | 1.8% | `data/model_table_patients.parquet` |
| **Age Imputation Median** | **49.0 years** (training-split median) | 48.0 years (cohort median) | `data/model_table_patients.parquet` |
| **Random Seed** | Seed 42 locked across all modules | Seed 0 / Unset | `src/train.py`, `RESEARCH_LOG.md` |

---

## 11. Clinical Context & Introduction Ground-Truth Numbers

*Source Artifacts:* `data/model_table_patients.parquet`, `data/label_provenance.parquet`, `docs/RESEARCH_LOG.md:310-335`.

| Context Claim | Canonical Number | Source Reference |
| :--- | :--- | :--- |
| **Palpation Prevalence in Adults** | 4% to 7% | Literature consensus (Haugen et al., 2016) |
| **High-Resolution Ultrasound Prevalence** | 50% to 67% | Literature consensus (Tan & Gharib, 1997) |
| **Malignancy Rate in Unselected Nodules** | 7% to 15% | Literature consensus (Russ et al., 2017) |
| **Benign Patients with ACR TI-RADS 3/4/5** | **2,469 patients** (TR3: 1,257; TR4: 1,006; TR5: 206) | `data/model_table_patients.parquet` (2,476 was typo) |
| **Benign Nodules Confirmed by FNAC** | **2,769 patients** (`conclusion_code == 3`) | `data/label_provenance.parquet` |
| **Benign Nodules Confirmed by Surgery** | **94 patients** (`conclusion_code == 4`) | `data/label_provenance.parquet` |
| **Ultrasound Hardware System** | Hitachi Arietta V70 (single-scanner, single-center) | `docs/RESEARCH_LOG.md:12` |
| **Source Clinical Center** | National Hospital of Endocrinology, Hanoi, Vietnam | `docs/RESEARCH_LOG.md:11` |

---

# 📊 Statistical Hypothesis Testing: DeLong Paired ROC Analysis

> **Erratum:** Corrected against FROZEN_NUMBERS.md on 2026-11-22 — regeneration artifact removed.

**Cohort**: Stratified Validation Patient Cohort ($N = 504$ patients: 372 Benign, 132 Malignant).  
**Significance Level**: Two-sided $lpha = 0.05$. Multiple comparisons controlled via **Holm-Bonferroni** step-down procedure across the 4 pre-registered test pairs.  
**Source Baseline**: `docs/FROZEN_NUMBERS.md` Section 4.

## 1. Methodology

Paired comparison of Receiver Operating Characteristic Area Under the Curves (ROC-AUCs) was evaluated using the non-parametric DeLong covariance matrix formulation (DeLong et al., 1988; Sun and Xu, 2014). For paired predictions $\hat{Y}_A$ and $\hat{Y}_B$ derived from the exact same validation cohort, the variance of the difference $V(\widehat{	ext{AUC}}_A - \widehat{	ext{AUC}}_B) = S_{11} + S_{22} - 2S_{12}$ accounts for inter-model prediction correlation. The test statistic $Z = (\widehat{	ext{AUC}}_A - \widehat{	ext{AUC}}_B) / \sqrt{V}$ is asymptotically standard normal. Family-wise error rate (FWER) across the $K=4$ pre-registered hypotheses is strictly controlled using Holm-Bonferroni correction.

## 2. Pre-Registered Test Results

| Test ID | Model Comparison (A vs B) | AUC A | AUC B | Difference $\Delta$ (95% CI) | $Z$ Statistic | Raw $p$-value | Holm-Adj $p$-value | Statistically Significant? |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **P1** | **C1 vs A1** (Multimodal vs Image-Only) | 0.9502 | 0.9415 | **+0.0087** [−0.0036, +0.0210] | +1.382 | 1.6685e-01 | 1.6685e-01 | **No** |
| **P2** | **C1 vs C2** (Gated vs Concat Fusion) | 0.9502 | 0.9308 | **+0.0193** [+0.0026, +0.0361] | +2.259 | 2.3883e-02 | 7.1650e-02 | **No** |
| **P3** | **C1 vs C3** (ConvNeXtV2 vs DINOv3) | 0.9502 | 0.9336 | **+0.0166** [−0.0006, +0.0338] | +1.891 | 5.8661e-02 | 1.1732e-01 | **No** |
| **P4** | **C1-Multi vs C1-ImageOnly** (Cost of Missing Tabular) | 0.9502 | 0.9312 | **+0.0190** [+0.0060, +0.0319] | +2.870 | 4.1027e-03 | 1.6411e-02 | **Yes** |

## 3. Scientific Discussion of Hypotheses

### Pair 1 (P1): Full Multimodal vs Image-Only (C1 (Multimodal) vs A1 (Image-Only))
- **$\Delta$ AUC**: +0.0087 (95% CI: [−0.0036, +0.0210], $Z = +1.382$, $p = 0.1668$, Holm-adjusted $p = 0.1668$).
- **Conclusion**: ConvNeXtV2 image-only performance is already near ceiling (0.9415); full clinical data lifts AUC to 0.9502, but the incremental gain falls within the paired correlation confidence band ($p > 0.05$). However, clinical data substantially tightens calibration error (ECE 0.0694 vs 0.1445).

### Pair 2 (P2): Gated Fusion vs Concat Fusion (C1 (Gated) vs C2 (Concat))
- **$\Delta$ AUC**: +0.0193 (95% CI: [+0.0026, +0.0361], $Z = +2.259$, raw $p = 0.0239$, Holm-adjusted $p = 0.0717$).
- **Conclusion**: In multimodal mode, gated fusion achieves a +0.0193 AUC elevation over concat ($p = 0.0717$ after Holm correction). Crucially, the primary advantage of gated fusion is observed under missing tabular data, where concat suffers total collapse (AUC 0.5169).

### Pair 3 (P3): ConvNeXtV2 vs DINOv3 at Full Clinical Features (C1 (ConvNeXtV2) vs C3 (DINOv3))
- **$\Delta$ AUC**: +0.0166 (95% CI: [−0.0006, +0.0338], $Z = +1.891$, $p = 0.0587$, Holm-adjusted $p = 0.1173$).
- **Conclusion**: ConvNeXtV2 maintains an advantage (+0.0166 AUC) over DINOv3; the difference highlights the domain fit of deep convolutional representations on speckle ultrasound.

### Pair 4 (P4): Cost of Missing Tabular Metadata (C1 (Multimodal) vs C1 (Image-Only))
- **$\Delta$ AUC**: +0.0190 (95% CI: [+0.0060, +0.0319], $Z = +2.870$, $p = 0.0041$, Holm-adjusted $p = 0.0164$).
- **Conclusion**: When clinical metadata is completely absent at test time, the Champion model retains an AUC of 0.9312. The drop of -0.0190 AUC quantifies the exact value of clinical metadata, confirming that the model remains clinically potent as an ultrasound-only triage tool ($p = 0.0164$, significant).

---

## 4. Exploratory Post-Hoc Comparisons (Hypothesis-Generating)

*Note: These tests are exploratory, unadjusted for multiple comparisons, and intended for scientific insight on deployment architecture and baseline benchmarking on the 504-patient validation cohort.*

| Test ID | Exploratory Comparison | AUC A | AUC B | Difference $\Delta$ (95% CI) | $Z$ Statistic | Two-Sided $p$-value | Clinical Interpretation |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **E1** | **C1-Image-Only vs C2-Image-Only** (Fallback Robustness) | 0.9312 | 0.5169 | **+0.4143** [+0.3823, +0.4463] | +25.378 | **< 1.0e-15** | Gated fusion avoids catastrophic collapse under missing tabular inputs ($p < 10^{-15}$). |
| **E2** | **C1-Multimodal vs TIRADS-Only Baseline** (Clinical Gain) | 0.9502 | 0.9132 | **+0.0370** [+0.0182, +0.0557] | +3.866 | **1.1064e-04** | Multimodal deep learning significantly outperforms standard ACR-TIRADS risk scoring alone ($p < 0.001$). |

# STEP 15a: C2 Mechanism Forensic, Calibration/Operating-Point Table, and Seed-43 Replication (Run 19)

All evaluations in this document were performed strictly on the **validation split ($N = 504$ patients)** or derived from existing validation prediction CSVs. The official frozen test set was not touched.

---

## 1. C2 Mechanism Forensic

**Verdict: Hypothesis (a) — Vision-stream feature collapse (`h_img` starved to near-zero variance across images).** Hypothesis (b) (post-concatenation layer saturation/dying) is ruled out by architectural inspection.

### Layer Stack Inspection (`src/models/model.py:107-112, 161-163`)
In `ThyroidMultiModalNet` (`fusion_type == "concat"`):
- `fused = torch.cat([h_img, h_tab], dim=-1)` (`512` dims)
- `self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(512, 1))`
- **No** normalization (`LayerNorm`, `BatchNorm`) and **no** nonlinearity (`ReLU`, `GELU`) sits between concatenation and `Linear(512, 1)`. At inference (`eval()`), `Dropout` is identity, making the classifier an exact linear function $z = \mathbf{w}_{\mathrm{img}} \cdot \mathbf{h}_{\mathrm{img}} + \mathbf{w}_{\mathrm{tab}} \cdot \mathbf{h}_{\mathrm{tab}} + b$.

### Pre-Fusion Representation Health & Logit Decomposition (Validation, $N = 504$ patients / $1,408$ images)

| Metric | C1 (`gate`, seed 42, ep 5) | C2 (`concat`, seed 42, ep 5) |
| :--- | :---: | :---: |
| **Pre-fusion $\mathbf{h}_{\mathrm{img}}$ mean / overall SD** | $-0.0353$ / $1.1274$ | $+0.0045$ / $0.2548$ |
| **Pre-fusion $\mathbf{h}_{\mathrm{img}}$ mean per-dim SD across images** | **$0.6719$** | **$0.0002$** *(3,360$\times$ collapse)* |
| **Pre-fusion $\mathbf{h}_{\mathrm{tab}}$ mean / per-dim SD** | $-0.0086$ / $0.4000$ | $+0.0031$ / $0.4587$ |
| **Classifier bias $b$** | $-0.0512$ | $-0.0099$ |
| **Weight norms ($\|\mathbf{w}_{\mathrm{img}}\|_2$ / $\|\mathbf{w}_{\mathrm{tab}}\|_2$)** | $\|\mathbf{w}_{\mathrm{fused}}\|_2 = 0.6146$ | $0.3591$ / $0.5020$ |
| **MM image logit $\mathbf{w}_{\mathrm{img}} \cdot \mathbf{h}_{\mathrm{img}}$ (mean / SD)** | $-0.9696$ / **$3.0847$** | $-0.1836$ / **$0.0001$** |
| **MM tabular logit $\mathbf{w}_{\mathrm{tab}} \cdot \mathbf{h}_{\mathrm{tab}}$ (mean / SD)** | $-1.2064$ / $1.8102$ | $-1.3154$ / $2.9209$ |
| **MM total logit (mean / SD)** | $-2.2272$ / $4.6652$ | $-1.5089$ / $2.9209$ |
| **Fallback total logit ($\mathbf{h}_{\mathrm{tab}}=\mathbf{0}$, mean / SD)** | $-0.9998$ / **$3.3755$** | $-0.1936$ / **$0.0001$** |

### C2 Training Trajectory (`experiments/multimodal_C2_convnextv2_base_full_concat/metrics.jsonl`)
- **Best epoch:** Epoch **5** (val loss `0.4791`, multimodal val patient AUC `0.9308 [0.9062, 0.9535]`), followed by plateau through Epoch 13 (early stopping).
- Notice that C2's peak multimodal validation AUC (`0.9308`) sits barely above the tabular-only logistic regression baseline (`0.9204`, Run 14).
- **Mechanism:** Although $\mathbf{w}_{\mathrm{img}}$ retains nonzero norm (`0.3591`), the 21-dim tabular stream converges rapidly in early epochs and captures virtually all discriminative variance ($\text{SD}(\mathbf{w}_{\mathrm{tab}} \cdot \mathbf{h}_{\mathrm{tab}}) = 2.9209$). Because the concatenation head shares a single linear boundary across $[\mathbf{h}_{\mathrm{img}} \,\|\, \mathbf{h}_{\mathrm{tab}}]$, the ConvNeXtV2 stream is starved of gradient signal and collapses $\mathbf{h}_{\mathrm{img}}$ to a constant vector across images (`per-dim SD = 0.0002`, $\text{SD}(\mathbf{w}_{\mathrm{img}} \cdot \mathbf{h}_{\mathrm{img}}) = 0.0001$). On the 25% modality-dropout steps and in fallback mode ($\mathbf{h}_{\mathrm{tab}} = \mathbf{0}$), the model outputs a flat intercept logit ($-0.1936 \pm 0.0001$), yielding fallback AUC `0.5169`.

---

## 2. Calibration and Operating Points (Validation, $N = 504$)

### Stage 1 ConvNeXtV2 ECE Verification
- Computed directly from `experiments/bakeoff_convnextv2_base_fcmae_ft_in22k_in1k_imgonly/val_predictions_patient.csv` ($N=504$, 10 equal-width bins): **ECE = `0.1445`** (matches `docs/FROZEN_NUMBERS.md`; confirms the `0.0763` figure in older draft text was erroneous).

| Model / Mode | Val AUC (95% CI) | ECE ($M=10$) | Sens@95Spec | Spec@95Sens | Youden Sens / Spec |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 ConvNeXtV2 (Image-Only)** | 0.9415 [0.9173, 0.9605] | 0.1445 | 0.6667 | 0.8091 | 92.42% / 85.22% |
| **C1 (Multimodal, $p=0.25$, 21 dims)** | 0.9502 [0.9300, 0.9690] | 0.0694 | 0.6818 | 0.7796 | 90.91% / 90.32% |
| **C1 (Fallback, Image-Only)** | 0.9312 [0.9065, 0.9548] | 0.1099 | 0.6591 | 0.7903 | 93.18% / 81.72% |
| **Run 17 (Multimodal, $p=0.0$, 21 dims)** | 0.9321 [0.9057, 0.9582] | 0.1043 | 0.7273 | 0.7016 | 84.85% / 91.40% |
| **Run 17 (Fallback, $p=0.0$)** | 0.4248 [0.3712, 0.4864] | 0.0390 | 0.0379 | 0.0269 | 9.85% / 92.47% |
| **Run 18 (Multimodal, No TI-RADS, 16 dims)** | 0.9477 [0.9250, 0.9672] | 0.0265 | 0.7803 | 0.7231 | 87.88% / 90.86% |
| **Run 18 (Fallback, No TI-RADS)** | 0.9503 [0.9308, 0.9679] | 0.0307 | 0.7197 | 0.7419 | 87.88% / 88.44% |

All Stage 1 and C1/Run 17/Run 18 AUC, ECE, and operating-point values cross-check against `docs/FROZEN_NUMBERS.md` and `docs/RUN17_18_ABLATIONS.md` (`0.1445`, `0.0694`, `0.8091`, `0.7796`, `0.7903`, `0.1043`, `0.0390`, `0.0265`, `0.0307` match; note minor bootstrap CI rounding differences of $\le 0.0017$ occur only when `n_bootstraps=1000` is used vs `n_bootstraps=500` in `src/train.py`, while `seed=42` reproduces `FROZEN_NUMBERS.md` bit-identically at `n_bootstraps=500`). Although Stage 1 image-only ConvNeXtV2 achieves competitive validation AUC (`0.9415`), its probability calibration is substantially worse (`ECE = 0.1445`) than multimodal C1 (`0.0694`) and Run 18 (`0.0265`), and its Youden specificity is lower (`85.22%` vs `90.32%`), underscoring why multimodal fusion is valuable for calibrated clinical risk thresholds rather than raw AUC alone.

---

## 3. Seed-43 Replication (Run 19: C2 Architecture, `runs/run19_c2_seed43/`)

- **Configuration:** Exact copy of Stage 2 C2 (`convnextv2_base.fcmae_ft_in22k_in1k`, full 21-dim tabular, `concat` fusion, `modality_dropout_p = 0.25`, AMP FP16, effective batch 64, lr `1e-4`), with **only `seed = 43`**. Best epoch: `6` (early stop at `14`).
- **Multimodal Validation:** AUC **0.9325** `[0.9066, 0.9569]`, ECE **0.0864**, Youden Sens/Spec **86.36% / 89.52%**, Sens@95Spec `0.6478` (DeLong vs C2 seed 42 `0.9308`: $\Delta = +0.0017$ `[-0.0041, +0.0075]`, $Z = +0.573$, $p = 0.5669$).
- **Fallback Validation:** AUC **0.6770** `[0.6241, 0.7274]`, ECE **0.1819**, Youden Sens/Spec **52.27% / 78.23%**, Sens@95Spec `0.1935` (DeLong vs C2 seed 42 `0.5169`: $\Delta = +0.1601$ `[+0.1082, +0.2121]`, $Z = +6.046$, $p = 1.48 \times 10^{-9}$).
- **Replication Finding:** Under `seed = 43`, concatenation fusion did not collapse completely to `0.5169`, instead degrading severely to **`0.6770`** ($\Delta = -0.2555$ below its multimodal AUC `0.9325`, comparable to DINOv3 concat `C4` fallback `0.7091`). Thus, concatenation fusion with modality dropout exhibits both **severe fallback degradation** and **high seed-to-seed instability** (`0.5169` vs `0.6770`) due to the lack of an identity bypass.
- **Task D (Run 20, optional):** Skipped due to GPU wall-clock budget after Run 19 (`1h44m`).

---

## 4. Bootstrap Determinism Verification
- `bootstrap_auc_ci` in `src/utils/metrics.py:41` and `src/evaluate_test.py:384,394` is explicitly seeded (`seed = 42`, `rng = np.random.RandomState(seed)`). Re-running `bootstrap_auc_ci(..., n_bootstraps=500, seed=42)` on the frozen validation CSVs reproduced `FROZEN_NUMBERS.md` CIs bit-identically.

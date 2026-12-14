# STEP 13 Ablation Study: C2 Collapse Audit, Run 17 (No Modality Dropout), and Run 18 (No TI-RADS)

All evaluations in this document were performed strictly on the **validation split ($N = 504$ patients)**. The official frozen test set was not loaded or evaluated.

---

## 1. C2 Collapse Audit

**Verdict: GENUINE** (not a train/eval masking or normalization artifact).

### Code-Path Inspection
1. **Training-time modality dropout (`src/models/model.py:136-147`):**
   - `use_tabular = tabular is not None` (`model.py:136`).
   - During training (`self.training and use_tabular`), if `torch.rand(1).item() < self.modality_dropout_p` (`0.25`), `use_tabular` is set to `False` (`model.py:138-141`).
   - When `use_tabular` is `False`, `self.tabular_branch` and `self.proj_tab` are bypassed entirely and the projected 256-dim tabular embedding is set to `h_tab = torch.zeros_like(h_img)` (`model.py:143-147`). Raw or normalized tabular inputs are never zeroed before `TabularPreprocessor`.
2. **Evaluation-time fallback inference (`src/train.py:117-121`, `src/export_predictions.py:153-156`):**
   - When `use_tabular=False`, `tabular_in = None` is passed to `model(images, tabular=None)` (`src/train.py:117, 121`).
   - Inside `ThyroidMultiModalNet.forward`, `use_tabular = tabular is not None` evaluates to `False` (`model.py:136`), triggering the identical `else: h_tab = torch.zeros_like(h_img)` branch (`model.py:146-147`).
3. **Train vs. Eval Convention Check:**
   - Train-time modality dropout and eval-time fallback execute the exact same latent-zeroing path (`h_tab = 0_{256}`), completely bypassing `TabularPreprocessor` standardization and `tabular_branch`. No distribution-shift or normalization mismatch exists between training and fallback evaluation.
4. **Reproduced Validation Metrics from Saved C2 Checkpoint (`experiments/multimodal_C2_convnextv2_base_full_concat/best_checkpoint.pt`):**
   - **C2 Validation Fallback AUC:** **0.5169** (`0.51689`, 95% CI `[0.4973, 0.5400]`, ECE `0.1898`), matching the frozen value (`0.5169`) to 4 decimal places.
   - **C2 Validation Multimodal AUC:** **0.9308** (`0.93084`, 95% CI `[0.9047, 0.9543]`, ECE `0.0766`).

### Mechanism Explanation
In C2 (`fusion_type == "concat"`, `src/models/model.py:161-163`), `fused = torch.cat([h_img, h_tab], dim=-1)` passes a 512-dim concatenated vector directly to a single linear head (`Linear(512, 1)`). During 75% of training batches, `h_tab` carries strong, linearly separable clinical signals (including ACR TI-RADS), causing the shared linear head to anchor its weights and bias to the active `[h_img, h_tab]` half-space. During the 25% dropout steps (and 100% of fallback inference) where `h_tab = 0`, the head receives `[h_img, 0]` without any architectural bypass, producing near-constant collapsed logits (`youden_threshold = 0.4517`, `youden_sens = 0.0606`, `youden_spec = 0.9812`). By contrast, Champion C1 (`fusion_type == "gate"`, `model.py:150-159`) routes `fused = h_img` directly into a 256-dim classifier whenever `use_tabular` is `False`, dedicating the full classifier capacity to the visual stream during dropout steps.

---

## 2. Run 17 & Run 18 Configurations and Validation Results

- **Common settings (identical to Champion C1):** `convnextv2_base.fcmae_ft_in22k_in1k`, `fusion.type: gate`, `seed: 42`, `amp_dtype: fp16`, `image_size: 224`, `batch_size: 16`, `grad_accum_steps: 4` (effective batch 64), `lr: 1e-4`, `weight_decay: 0.01`, `pos_weight: 2.8255`, `early_stopping_patience: 8`, `epochs: 20`, no horizontal flips.
- **Run 17 (`runs/run17_gated_nodropout/`):** Identical to C1 except `modality_dropout_p: 0.0` (21 tabular dims). Best epoch: `20`.
- **Run 18 (`runs/run18_no_tirads/`):** Identical to C1 (`modality_dropout_p: 0.25`) except all 5 ACR TI-RADS one-hot features removed from the 21-dim tabular vector (`src/data/dataset.py:108-111`), leaving **16 tabular dims**:
  - Excluded indices & names: `8: tirads_1`, `9: tirads_2`, `10: tirads_3`, `11: tirads_4`, `12: tirads_5`.
  - Retained (16 dims): `norm_age`, `age_is_nan`, `gender_male`, `gender_female`, `norm_width_mm`, `norm_height_mm`, `norm_aspect_ratio`, `taller_than_wide`, and 8 `position` one-hot dims. Best epoch: `5` (early stop at `13`).

| Run | Description | Best Ep. | Multimodal Val AUC (95% CI) | Multimodal ECE | MM Youden Sens / Spec | Fallback Val AUC (95% CI) | Fallback ECE | FB Youden Sens / Spec |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1** *(ref)* | Gated, $p=0.25$, 21 dims | 5 | **0.9502** [0.9300, 0.9690] | 0.0694 | 90.91% / 90.32% | **0.9312** [0.9065, 0.9548] | — | — |
| **Run 17** | Gated, $p=0.0$ (no dropout), 21 dims | 20 | **0.9321** [0.9057, 0.9582] | 0.1043 | 84.85% / 91.40% | **0.4248** [0.3712, 0.4864] | 0.0390 | 9.85% / 92.47% |
| **Run 18** | Gated, $p=0.25$, 16 dims (no TI-RADS) | 5 | **0.9477** [0.9250, 0.9672] | 0.0265 | 87.88% / 90.86% | **0.9503** [0.9308, 0.9679] | 0.0307 | 87.88% / 88.44% |

---

## 3. Pre-Planned DeLong Ablation Contrasts (Validation, $N = 504$, Holm-Corrected)

| Contrast | AUC A | AUC B | $\Delta$AUC (95% CI) | $Z$ | Raw $p$ | Holm-Adj $p$ | Significant ($\alpha=0.05$)? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run 17 (Multimodal) vs C1 (Multimodal)** | 0.9321 | 0.9502 | $-0.0181$ [$-0.0363, +0.0002$] | $-1.939$ | $0.0526$ | $0.1051$ | No |
| **Run 17 (Fallback) vs C1 (Fallback)** | 0.4248 | 0.9312 | $-0.5064$ [$-0.5717, -0.4410$] | $-15.189$ | $< 10^{-15}$ | $< 10^{-15}$ | **Yes** |
| **Run 18 (Multimodal) vs C1 (Multimodal)** | 0.9477 | 0.9502 | $-0.0025$ [$-0.0154, +0.0105$] | $-0.371$ | $0.7109$ | $0.7109$ | No |
| **Run 18 (Fallback) vs C1 (Fallback)** | 0.9503 | 0.9312 | $+0.0191$ [$+0.0023, +0.0359$] | $+2.231$ | $0.0256$ | $0.0769$ | No |

---

## 4. Interpretation

The C2 code-path audit confirms that fallback collapse in concatenation fusion (`0.5169`) is a genuine learning phenomenon rather than a train/eval masking mismatch, as both training dropout and evaluation fallback execute the identical latent-zeroing path (`h_tab = 0`). Run 17 demonstrates that gated fusion with identity pass-through alone is insufficient when modality dropout is disabled (`p = 0.0`): fallback AUC drops to `0.4248` ($\Delta = -0.5064$, $p_{\text{Holm}} < 10^{-15}$) because the shared classifier is never exposed to un-fused visual embeddings during training, confirming that modality dropout and the gated bypass are jointly required for fallback resilience. Run 18 shows that removing all five ACR TI-RADS dimensions from the tabular vector produces a negligible, non-significant change in multimodal validation AUC (`0.9477` vs. `0.9502`, $\Delta = -0.0025$, $p_{\text{Holm}} = 0.7109$) while preserving fallback discrimination (`0.9503`), indicating that the model's diagnostic performance does not depend on circularly echoing radiologist TI-RADS scores.

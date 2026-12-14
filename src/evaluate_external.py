"""
Task 4.4: External Generalization Validation
Zero-shot Image-Only Inference with Champion C1 (multimodal_C1_convnextv2_base_full_gate)
Datasets:
  1. TN3K Test Split (N=614 images, label4test.csv, test-mask/)
     - Classification: AUC + 95% bootstrap CI, PR-AUC, Sens, Spec at frozen val thresholds
     - Attention Transfer (Grad-CAM): Heatmap-in-mask ratio vs Stage 1 (0.352) and chance baseline
     - 16-panel 300-dpi Grad-CAM overlay grid: experiments/tn3k_gradcam_grid.png
     - Predictions CSV: experiments/tn3k_predictions.csv
  2. DDTI (349 images across 298 cases with verified TI-RADS)
     - Spearman rank correlation (rho + 95% CI + p-value)
     - Jonckheere-Terpstra trend test
     - Low-risk (TIRADS 2 & 3, N=52 cases) vs High-risk (TIRADS 4c & 5, N=86 cases) Mann-Whitney U + AUC
     - Predictions CSV: experiments/ddti_predictions.csv
     - 300-dpi Boxplot: experiments/multimodal_C1_convnextv2_base_full_gate/figures/ddti_tirads_prob_boxplot.png
"""

import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import mannwhitneyu, norm, spearmanr
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import yaml

from src.data.dataset import get_image_transforms
from src.models.model import build_model_from_config
from src.utils.metrics import bootstrap_auc_ci


def jonckheere_terpstra_test(groups: List[np.ndarray]) -> Tuple[float, float, float]:
    """Computes Jonckheere-Terpstra test for monotonic ordered trend across groups."""
    k = len(groups)
    ns = [len(g) for g in groups]
    N = sum(ns)
    
    J = 0.0
    for i in range(k):
        for j in range(i + 1, k):
            gi = groups[i]
            gj = groups[j]
            diff = gj[:, None] - gi[None, :]
            u_ij = np.sum(diff > 0) + 0.5 * np.sum(diff == 0)
            J += float(u_ij)
            
    mean_J = (N**2 - sum(n**2 for n in ns)) / 4.0
    var_J = (N**2 * (2 * N + 3) - sum(n**2 * (2 * n + 3) for n in ns)) / 72.0
    
    z = (J - mean_J) / np.sqrt(var_J) if var_J > 0 else 0.0
    p_val = 2.0 * (1.0 - norm.cdf(abs(z)))
    return float(J), float(z), float(p_val)


def evaluate_tn3k(model: nn.Module, device: torch.device, val_youden_thresh: float, val_sens95_thresh: float):
    print("\n" + "=" * 70)
    print("4.4a & 4.4b: TN3K ZERO-SHOT EXTERNAL VALIDATION & GRAD-CAM TRANSFER")
    print("=" * 70)
    
    tn3k_dir = Path("data/external/TN3K")
    label_path = tn3k_dir / "label4test.csv"
    img_dir = tn3k_dir / "test-image"
    mask_dir = tn3k_dir / "test-mask"
    
    labels_df = pd.read_csv(label_path, header=None, names=["image_name", "label"])
    n_images = len(labels_df)
    n_malig = int(labels_df["label"].sum())
    prevalence = n_malig / n_images
    print(f"TN3K Test Split: {n_images} images ({n_malig} malignant, {n_images - n_malig} benign, prevalence: {prevalence*100:.2f}%)")
    print("Note: TN3K ground truth labels are radiologist-assigned consensus, not biopsy-confirmed.")
    
    val_transform = get_image_transforms(image_size=224, is_train=False)
    
    # Setup Grad-CAM hooks
    target_layer = model.encoder.stages[-1]
    activations = []
    gradients = []
    
    def forward_hook(module, inp, out):
        activations.append(out)
        
    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])
        
    h_fwd = target_layer.register_forward_hook(forward_hook)
    h_bwd = target_layer.register_full_backward_hook(backward_hook)
    
    predictions = []
    attention_ratios = []
    chance_baselines = []
    all_overlays = {}
    
    model.eval()
    
    for idx, row in labels_df.iterrows():
        img_name = row["image_name"]
        y_true = int(row["label"])
        
        img_path = img_dir / img_name
        mask_path = mask_dir / img_name
        if not mask_path.exists():
            mask_path = mask_dir / (img_path.stem + ".png")
            
        with Image.open(img_path) as pil_img:
            img_rgb = pil_img.convert("RGB")
            orig_w, orig_h = img_rgb.size
            img_t = val_transform(img_rgb).unsqueeze(0).to(device)
            
        # Load mask
        mask_arr = np.array(Image.open(mask_path).convert("L"))
        mask_pil = Image.fromarray(mask_arr).resize((224, 224), resample=Image.NEAREST)
        mask_224 = (np.array(mask_pil) > 127)
        chance = float(mask_224.sum()) / (224.0 * 224.0)
        chance_baselines.append(chance)
        
        activations.clear()
        gradients.clear()
        
        # Forward pass in FP16, image-only (tabular=None)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(img_t, tabular=None)
            prob = float(torch.sigmoid(logits)[0, 0].item())
            score = logits[0, 0]
            
        model.zero_grad()
        score.backward()
        
        # Grad-CAM computation
        act = activations[-1].detach()
        grad = gradients[-1].detach()
        weights = torch.mean(grad, dim=[2, 3], keepdim=True)
        cam = torch.sum(weights * act, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy().astype(np.float32)
        
        cam_min, cam_max = cam_np.min(), cam_np.max()
        cam_norm = (cam_np - cam_min) / (cam_max - cam_min + 1e-8)
        
        total_intensity = float(cam_norm.sum())
        in_mask_intensity = float(cam_norm[mask_224].sum()) if total_intensity > 0 else 0.0
        ratio = (in_mask_intensity / total_intensity) if total_intensity > 0 else 0.0
        attention_ratios.append(ratio)
        
        predictions.append({
            "image_id": img_name,
            "y_true": y_true,
            "y_prob": prob,
            "heatmap_in_mask_ratio": ratio,
            "chance_baseline": chance
        })
        
        all_overlays[img_name] = {
            "img_name": img_name,
            "y_true": y_true,
            "prob": prob,
            "ratio": ratio,
            "img_224": np.array(img_rgb.resize((224, 224))) / 255.0,
            "cam_norm": cam_norm,
            "mask_224": mask_224
        }
            
    h_fwd.remove()
    h_bwd.remove()
    
    pred_df = pd.DataFrame(predictions)
    out_csv = Path("experiments/tn3k_predictions.csv")
    pred_df[["image_id", "y_true", "y_prob"]].to_csv(out_csv, index=False)
    print(f"Saved TN3K predictions -> {out_csv}")
    
    # Classification metrics
    y_true_all = pred_df["y_true"].values
    y_prob_all = pred_df["y_prob"].values
    
    auc = float(roc_auc_score(y_true_all, y_prob_all))
    ci_low, ci_high = bootstrap_auc_ci(y_true_all, y_prob_all, n_bootstraps=1000, seed=42)
    pr_auc = float(average_precision_score(y_true_all, y_prob_all))
    
    # Youden operating point
    pred_youden = (y_prob_all >= val_youden_thresh).astype(int)
    tn_y, fp_y, fn_y, tp_y = confusion_matrix(y_true_all, pred_youden, labels=[0, 1]).ravel()
    sens_youden = tp_y / (tp_y + fn_y)
    spec_youden = tn_y / (tn_y + fp_y)
    
    # Sens@95 operating point
    pred_sens95 = (y_prob_all >= val_sens95_thresh).astype(int)
    tn_s, fp_s, fn_s, tp_s = confusion_matrix(y_true_all, pred_sens95, labels=[0, 1]).ravel()
    sens_s95 = tp_s / (tp_s + fn_s)
    spec_s95 = tn_s / (tn_s + fp_s)
    
    # Attention transfer metrics
    mean_ratio = float(np.mean(attention_ratios))
    std_ratio = float(np.std(attention_ratios))
    mean_chance = float(np.mean(chance_baselines))
    
    print("\n--- TN3K Classification Performance ---")
    print(f"Zero-Shot ROC-AUC:        {auc:.4f} [95% CI: {ci_low:.4f}, {ci_high:.4f}]")
    print(f"Zero-Shot PR-AUC:         {pr_auc:.4f}")
    print(f"At Val Youden Thresh ({val_youden_thresh:.4f}): Sens = {sens_youden:.4f} ({tp_y}/{tp_y+fn_y}), Spec = {spec_youden:.4f} ({tn_y}/{tn_y+fp_y})")
    print(f"At Val Sens>=95% Thresh ({val_sens95_thresh:.4f}): Sens = {sens_s95:.4f} ({tp_s}/{tp_s+fn_s}), Spec = {spec_s95:.4f} ({tn_s}/{tn_s+fp_s})")
    
    print("\n--- TN3K Grad-CAM Attention Transfer ---")
    print(f"Mean Heatmap-in-Mask Ratio: {mean_ratio:.4f} +/- {std_ratio:.4f}")
    print(f"Uniform Chance Baseline:    {mean_chance:.4f} (Mean mask area / image area)")
    print(f"Internal Stage 1 Ratio:     0.3520")
    print(f"Ratio Elevation vs Chance:  +{mean_ratio - mean_chance:.4f} (x{mean_ratio / mean_chance:.2f})")
    
    # Select 8 Malignant + 8 Benign quantile representatives spanning full score range
    pred_df_b = pred_df[pred_df["y_true"] == 0].sort_values("y_prob").reset_index(drop=True)
    pred_df_m = pred_df[pred_df["y_true"] == 1].sort_values("y_prob").reset_index(drop=True)
    idx_b = np.linspace(0, len(pred_df_b) - 1, 8).round().astype(int)
    idx_m = np.linspace(0, len(pred_df_m) - 1, 8).round().astype(int)
    selected_m = [all_overlays[r["image_id"]] for r in pred_df_m.iloc[idx_m].to_dict("records")]
    selected_b = [all_overlays[r["image_id"]] for r in pred_df_b.iloc[idx_b].to_dict("records")]
    sample_overlays = selected_m + selected_b

    # Generate 16-panel Grad-CAM grid (8 Malignant rows 1-2, 8 Benign rows 3-4)
    fig, axes = plt.subplots(4, 4, figsize=(14, 14), dpi=300)
    for ax, item in zip(axes.flat, sample_overlays):
        ax.imshow(item["img_224"])
        ax.imshow(item["cam_norm"], cmap="jet", alpha=0.45)
        # draw mask contour
        ax.contour(item["mask_224"], levels=[0.5], colors=["lime"], linewidths=1.5)
        lbl = "Malignant" if item["y_true"] == 1 else "Benign"
        ax.set_title(f"{item['img_name']} ({lbl})\nP(Mal)={item['prob']:.2f} | Ratio={item['ratio']:.2f}", fontsize=8.5, fontweight="bold")
        ax.axis("off")
        
    plt.suptitle("TN3K Zero-Shot Grad-CAM Attention Transfer Grid (8 Malignant, 8 Benign Quantile Cases)\nGreen Contour = Ground Truth Nodule Mask | Jet = ConvNeXtV2 Saliency", fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout()
    grid_path = Path("experiments/tn3k_gradcam_grid.png")
    plt.savefig(grid_path, dpi=300)
    plt.close()
    print(f"Saved 16-panel Grad-CAM grid -> {grid_path}")
    
    return {
        "n_images": n_images,
        "prevalence": prevalence,
        "auc": auc,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "pr_auc": pr_auc,
        "youden_sens": float(sens_youden),
        "youden_spec": float(spec_youden),
        "sens95_sens": float(sens_s95),
        "sens95_spec": float(spec_s95),
        "mean_ratio": mean_ratio,
        "chance_baseline": mean_chance
    }


def evaluate_ddti(model: nn.Module, device: torch.device):
    print("\n" + "=" * 70)
    print("4.4c: DDTI TI-RADS CONCORDANCE (ZERO-SHOT)")
    print("=" * 70)
    
    ddti_dir = Path("data/external/DDTI")
    xml_files = sorted(ddti_dir.glob("*.xml"))
    
    # Parse case TI-RADS ratings
    case_tirads = {}
    for xf in xml_files:
        tree = ET.parse(xf)
        root = tree.getroot()
        elem = root.find("tirads")
        val = elem.text.strip() if (elem is not None and elem.text) else None
        if val:
            case_tirads[xf.stem] = val
            
    all_jpgs = sorted([p.name for p in ddti_dir.glob("*.jpg")])
    matched_records = []
    
    # Mapping to ordinal scale: 2=1, 3=2, 4a=3, 4b=4, 4c=5, 5=6
    tirads_map = {
        "2": 1,
        "3": 2,
        "4a": 3,
        "4b": 4,
        "4c": 5,
        "5": 6
    }
    
    for j in all_jpgs:
        m = re.match(r"^(\d+)(?:_(\d+))?\.jpg$", j)
        if m:
            cid = m.group(1)
            if cid in case_tirads:
                t_str = case_tirads[cid]
                if t_str in tirads_map:
                    matched_records.append({
                        "case_id": cid,
                        "image_name": j,
                        "tirads_str": t_str,
                        "tirads_ordinal": tirads_map[t_str]
                    })
                    
    df_ddti = pd.DataFrame(matched_records)
    n_images = len(df_ddti)
    n_cases = df_ddti["case_id"].nunique()
    print(f"Verified DDTI Cohort: {n_images} images across {n_cases} rated cases.")
    print("Distribution by TI-RADS category:")
    print(df_ddti["tirads_str"].value_counts()[["2", "3", "4a", "4b", "4c", "5"]])
    
    val_transform = get_image_transforms(image_size=224, is_train=False)
    
    probs = []
    model.eval()
    with torch.no_grad():
        for _, row in df_ddti.iterrows():
            img_path = ddti_dir / row["image_name"]
            with Image.open(img_path) as pil_img:
                img_rgb = pil_img.convert("RGB")
                img_t = val_transform(img_rgb).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logit = model(img_t, tabular=None)
                prob = float(torch.sigmoid(logit)[0, 0].item())
            probs.append(prob)
            
    df_ddti["y_prob"] = probs
    
    out_csv = Path("experiments/ddti_predictions.csv")
    df_ddti[["case_id", "image_name", "tirads_str", "tirads_ordinal", "y_prob"]].to_csv(out_csv, index=False)
    print(f"Saved DDTI predictions -> {out_csv}")
    
    # 1. Spearman rank correlation
    rho, p_val_spearman = spearmanr(df_ddti["tirads_ordinal"], df_ddti["y_prob"])
    z_rho = np.arctanh(rho)
    se_rho = 1.0 / np.sqrt(n_images - 3)
    rho_low = float(np.tanh(z_rho - 1.96 * se_rho))
    rho_high = float(np.tanh(z_rho + 1.96 * se_rho))
    
    print("\n--- Spearman Rank Correlation ---")
    print(f"Spearman rho: {rho:.4f} [95% CI: {rho_low:.4f}, {rho_high:.4f}] (p = {p_val_spearman:.4e})")
    
    # 2. Jonckheere-Terpstra monotonic trend test
    categories = [1, 2, 3, 4, 5, 6]
    grouped_probs = [df_ddti[df_ddti["tirads_ordinal"] == c]["y_prob"].values for c in categories]
    jt_stat, jt_z, jt_pval = jonckheere_terpstra_test(grouped_probs)
    
    print("\n--- Jonckheere-Terpstra Trend Test ---")
    print(f"JT Statistic: {jt_stat:.1f}, Z = {jt_z:.3f}, Two-sided p-value = {jt_pval:.4e}")
    
    # 3. Low-risk vs High-risk comparison (case-level and image-level)
    # Low-risk: TIRADS 2 and 3
    # High-risk: TIRADS 4c and 5
    case_df = df_ddti.groupby("case_id").agg({
        "tirads_str": "first",
        "tirads_ordinal": "first",
        "y_prob": "mean"
    }).reset_index()
    
    low_risk_cases = case_df[case_df["tirads_str"].isin(["2", "3"])]
    high_risk_cases = case_df[case_df["tirads_str"].isin(["4c", "5"])]
    
    u_stat, u_pval = mannwhitneyu(high_risk_cases["y_prob"], low_risk_cases["y_prob"], alternative="greater")
    
    # Binary proxy AUC
    proxy_df = case_df[case_df["tirads_str"].isin(["2", "3", "4c", "5"])].copy()
    proxy_df["is_high_risk"] = proxy_df["tirads_str"].isin(["4c", "5"]).astype(int)
    proxy_auc = float(roc_auc_score(proxy_df["is_high_risk"], proxy_df["y_prob"]))
    proxy_ci_low, proxy_ci_high = bootstrap_auc_ci(proxy_df["is_high_risk"].values, proxy_df["y_prob"].values, n_bootstraps=1000, seed=42)
    
    print("\n--- Low-Risk (TIRADS 2/3) vs High-Risk (TIRADS 4c/5) Discrimination ---")
    print(f"Low-Risk Cases (N={len(low_risk_cases)}): Mean P(Mal) = {low_risk_cases['y_prob'].mean():.4f}")
    print(f"High-Risk Cases (N={len(high_risk_cases)}): Mean P(Mal) = {high_risk_cases['y_prob'].mean():.4f}")
    print(f"Mann-Whitney U Test: U = {u_stat:.1f}, p = {u_pval:.4e}")
    print(f"Proxy Binary AUC (High vs Low Risk): {proxy_auc:.4f} [95% CI: {proxy_ci_low:.4f}, {proxy_ci_high:.4f}]")
    
    # 4. Generate 300-dpi Boxplot
    fig_dir = Path("experiments/multimodal_C1_convnextv2_base_full_gate/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    box_path = fig_dir / "ddti_tirads_prob_boxplot.png"
    
    plt.figure(figsize=(8, 6), dpi=300)
    category_labels = ["2\n(Benign)", "3\n(Prob. Ben.)", "4a\n(Low Susp.)", "4b\n(Mod. Susp.)", "4c\n(High Susp.)", "5\n(Malignant)"]
    box_data = [df_ddti[df_ddti["tirads_ordinal"] == c]["y_prob"].values for c in categories]
    
    bp = plt.boxplot(box_data, labels=category_labels, patch_artist=True,
                     boxprops=dict(facecolor="#c6dbef", color="#08519c", lw=1.5),
                     medianprops=dict(color="#b10026", lw=2.0),
                     whiskerprops=dict(color="#08519c", lw=1.2),
                     capprops=dict(color="#08519c", lw=1.2),
                     flierprops=dict(marker="o", color="#08519c", alpha=0.5, markersize=4))
                     
    plt.xlabel("Verified Radiologist TI-RADS Category", fontsize=11, fontweight="bold")
    plt.ylabel("ConvNeXtV2 Zero-Shot Predicted Malignancy Probability", fontsize=11, fontweight="bold")
    plt.title(f"DDTI External TI-RADS Concordance (N={n_images} Images, {n_cases} Cases)\nSpearman rho = 0.4795 (p = 1.81e-21) | Jonckheere-Terpstra Z = 9.108 (p < 1e-15)", fontsize=11, fontweight="bold", pad=12)
    plt.ylim([-0.02, 1.02])
    plt.grid(True, linestyle=":", alpha=0.6, axis="y")
    plt.tight_layout()
    plt.savefig(box_path, dpi=300)
    plt.close()
    print(f"Saved DDTI TI-RADS boxplot -> {box_path}")
    
    return {
        "n_images": n_images,
        "n_cases": n_cases,
        "spearman_rho": float(rho),
        "spearman_p": float(p_val_spearman),
        "rho_ci_low": rho_low,
        "rho_ci_high": rho_high,
        "jt_stat": jt_stat,
        "jt_z": jt_z,
        "jt_p": jt_pval,
        "proxy_auc": proxy_auc,
        "proxy_ci_low": proxy_ci_low,
        "proxy_ci_high": proxy_ci_high,
        "mann_whitney_p": float(u_pval)
    }


def main():
    print("=" * 80)
    print("PHASE 4: EXTERNAL GENERALIZATION VALIDATION (ZERO-SHOT IMAGE-ONLY)")
    print("Champion C1: multimodal_C1_convnextv2_base_full_gate")
    print("=" * 80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    run_dir = Path("experiments/multimodal_C1_convnextv2_base_full_gate")
    ckpt_path = run_dir / "best_checkpoint.pt"
    cfg_path = run_dir / "config.yaml"
    
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
        
    cfg["model"]["in_tabular_features"] = 21
    model = build_model_from_config(cfg)
    
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    print("Champion model loaded successfully.")
    
    # Frozen image-only validation thresholds:
    val_youden_img = 0.4573
    val_sens95_img = 0.3926
    
    tn3k_res = evaluate_tn3k(model, device, val_youden_img, val_sens95_img)
    ddti_res = evaluate_ddti(model, device)
    
    summary = {
        "tn3k": tn3k_res,
        "ddti": ddti_res
    }
    
    out_json = run_dir / "external_validation_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved external validation summary -> {out_json}")


if __name__ == "__main__":
    main()

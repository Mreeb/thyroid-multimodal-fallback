"""
Phase 4: Official Frozen Test-Set Evaluation Script
Champion C1: multimodal_C1_convnextv2_base_full_gate
Evaluates dual-mode (multimodal and image-only fallback) at both patient and image levels.
Strict zero-leakage: thresholds derived from validation set only and applied frozen to test set.
Generates:
  - test_predictions_patient.csv
  - test_predictions_image.csv
  - Publication figures (300 dpi): test_roc_curves.png, test_pr_curve.png, test_calibration_curve.png
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Ensure root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
import yaml

from src.data.dataset import TabularPreprocessor, get_image_transforms
from src.models.mil import aggregate_patient_predictions
from src.models.model import build_model_from_config
from src.utils.metrics import bootstrap_auc_ci, compute_ece


class ThyroidTestDataset(Dataset):
    """Test dataset yielding (image_tensor, tabular_vector, label, patient_id, image_name)."""
    def __init__(
        self,
        images_df: pd.DataFrame,
        patients_df: pd.DataFrame,
        preprocessor: TabularPreprocessor,
        transform=None
    ):
        self.images_df = images_df.reset_index(drop=True)
        self.transform = transform
        
        # Precompute tabular lookup indexed by patient_id
        pat_indexed = patients_df.set_index("patient_id")
        self.tabular_lookup = {}
        for pid in images_df["patient_id"].unique():
            if pid in pat_indexed.index:
                row = pat_indexed.loc[pid]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                self.tabular_lookup[pid] = torch.tensor(
                    preprocessor.transform_patient(row), dtype=torch.float32
                )
            else:
                self.tabular_lookup[pid] = torch.zeros(preprocessor.feature_dim, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.images_df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str, str]:
        row = self.images_df.iloc[idx]
        img_path = row["image_path"]
        patient_id = str(row["patient_id"])
        image_name = str(row["image_name"])
        label = float(row["is_malignant"])
        
        with Image.open(img_path) as pil_img:
            img_rgb = pil_img.convert("RGB")
            
        if self.transform is not None:
            image_tensor = self.transform(img_rgb)
        else:
            image_tensor = T.ToTensor()(img_rgb)
            
        tabular_vector = self.tabular_lookup[patient_id]
        label_tensor = torch.tensor(label, dtype=torch.float32)
        
        return image_tensor, tabular_vector, label_tensor, patient_id, image_name


def evaluate_model_on_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_tabular: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]:
    """Runs inference over loader in AMP FP16."""
    model.eval()
    all_logits = []
    all_probs = []
    all_targets = []
    all_pids = []
    all_img_names = []
    
    with torch.no_grad():
        for batch in loader:
            images, tabular, labels, pids, img_names = batch
            images = images.to(device, non_blocking=True)
            tabular_in = tabular.to(device, non_blocking=True) if use_tabular else None
            labels = labels.to(device, non_blocking=True).unsqueeze(-1)
            
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(images, tabular=tabular_in)
                probs = torch.sigmoid(logits)
                
            all_logits.extend(logits.detach().cpu().numpy().flatten().tolist())
            all_probs.extend(probs.detach().cpu().numpy().flatten().tolist())
            all_targets.extend(labels.detach().cpu().numpy().flatten().tolist())
            all_pids.extend(pids)
            all_img_names.extend(img_names)
            
    return (
        np.array(all_logits, dtype=np.float32),
        np.array(all_probs, dtype=np.float32),
        np.array(all_targets, dtype=np.float32),
        all_pids,
        all_img_names
    )


def compute_metrics_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float
) -> Dict[str, float]:
    """Computes sensitivity, specificity, PPV, NPV, TP, FP, TN, FN at a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    
    return {
        "threshold": threshold,
        "sens": sens,
        "spec": spec,
        "ppv": ppv,
        "npv": npv,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn)
    }


def plot_roc_curves(
    results: Dict[str, dict],
    save_path: str
):
    """Plots 300-dpi ROC curves comparing multimodal and image-only fallback."""
    plt.figure(figsize=(7, 6), dpi=300)
    colors = {"multimodal": "#1f77b4", "image-only": "#ff7f0e"}
    labels = {
        "multimodal": f"Multimodal (AUC = {results['multimodal']['pat_auc']:.4f} [{results['multimodal']['pat_auc_low']:.4f}, {results['multimodal']['pat_auc_high']:.4f}])",
        "image-only": f"Image-Only Fallback (AUC = {results['image-only']['pat_auc']:.4f} [{results['image-only']['pat_auc_low']:.4f}, {results['image-only']['pat_auc_high']:.4f}])"
    }
    
    for mode in ["multimodal", "image-only"]:
        y_true = results[mode]["pat_y_true"]
        y_prob = results[mode]["pat_y_prob"]
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        plt.plot(fpr, tpr, label=labels[mode], color=colors[mode], lw=2.5)
        
    plt.plot([0, 1], [0, 1], "k--", lw=1.2, label="Chance Baseline (AUC = 0.5000)")
    plt.xlim([-0.01, 1.01])
    plt.ylim([-0.01, 1.01])
    plt.xlabel("1 - Specificity (False Positive Rate)", fontsize=11, fontweight="bold")
    plt.ylabel("Sensitivity (True Positive Rate)", fontsize=11, fontweight="bold")
    plt.title("Official Test Set ROC Curves (Patient-Level, N=739)", fontsize=12, fontweight="bold", pad=12)
    plt.legend(loc="lower right", fontsize=9.5, frameon=True)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved ROC curves plot -> {save_path}")


def plot_pr_curves(
    results: Dict[str, dict],
    prevalence: float,
    save_path: str
):
    """Plots 300-dpi Precision-Recall curves with no-skill baseline."""
    plt.figure(figsize=(7, 6), dpi=300)
    colors = {"multimodal": "#1f77b4", "image-only": "#ff7f0e"}
    labels = {
        "multimodal": f"Multimodal (PR-AUC = {results['multimodal']['pat_pr_auc']:.4f})",
        "image-only": f"Image-Only Fallback (PR-AUC = {results['image-only']['pat_pr_auc']:.4f})"
    }
    
    for mode in ["multimodal", "image-only"]:
        y_true = results[mode]["pat_y_true"]
        y_prob = results[mode]["pat_y_prob"]
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        plt.plot(rec, prec, label=labels[mode], color=colors[mode], lw=2.5)
        
    plt.axhline(y=prevalence, color="r", linestyle="--", lw=1.2, label=f"No-Skill Baseline (Prevalence = {prevalence:.3f})")
    plt.xlim([-0.01, 1.01])
    plt.ylim([-0.01, 1.01])
    plt.xlabel("Recall (Sensitivity)", fontsize=11, fontweight="bold")
    plt.ylabel("Precision (PPV)", fontsize=11, fontweight="bold")
    plt.title("Official Test Set Precision-Recall Curves (Patient-Level, N=739)", fontsize=12, fontweight="bold", pad=12)
    plt.legend(loc="upper right", fontsize=9.5, frameon=True)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved PR curves plot -> {save_path}")


def plot_calibration_curves(
    results: Dict[str, dict],
    save_path: str,
    n_bins: int = 10
):
    """Plots 300-dpi reliability diagram (calibration curve)."""
    plt.figure(figsize=(7, 6), dpi=300)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    
    colors = {"multimodal": "#1f77b4", "image-only": "#ff7f0e"}
    markers = {"multimodal": "o-", "image-only": "s-"}
    
    for mode in ["multimodal", "image-only"]:
        y_true = results[mode]["pat_y_true"]
        y_prob = results[mode]["pat_y_prob"]
        ece = results[mode]["pat_ece"]
        
        bin_confs = []
        bin_accs = []
        for i in range(n_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]
            in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper) if i > 0 else (y_prob >= bin_lower) & (y_prob <= bin_upper)
            if np.sum(in_bin) > 0:
                bin_accs.append(np.mean(y_true[in_bin]))
                bin_confs.append(np.mean(y_prob[in_bin]))
                
        plt.plot(bin_confs, bin_accs, markers[mode], color=colors[mode], lw=2, markersize=6,
                 label=f"{mode.capitalize()} (ECE = {ece:.4f})")
        
    plt.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")
    plt.xlim([-0.01, 1.01])
    plt.ylim([-0.01, 1.01])
    plt.xlabel("Mean Predicted Probability", fontsize=11, fontweight="bold")
    plt.ylabel("Observed Malignancy Fraction", fontsize=11, fontweight="bold")
    plt.title("Official Test Set Reliability Diagram (Patient-Level, 10 Bins)", fontsize=12, fontweight="bold", pad=12)
    plt.legend(loc="upper left", fontsize=9.5, frameon=True)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved Calibration plot -> {save_path}")


def main():
    print("=" * 80)
    print("PHASE 4: FROZEN OFFICIAL TEST-SET BENCHMARK EVALUATION")
    print("Champion: C1 (multimodal_C1_convnextv2_base_full_gate)")
    print("=" * 80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Execution Device: {device}")
    
    # Paths
    run_dir = Path("experiments/multimodal_C1_convnextv2_base_full_gate")
    config_path = run_dir / "config.yaml"
    ckpt_path = run_dir / "best_checkpoint.pt"
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
        
    # 1. Load Datasets
    patients_df = pd.read_parquet("data/model_table_patients_clean.parquet")
    images_raw_df = pd.read_parquet("data/model_table_images.parquet")
    split_df = pd.read_parquet("data/split_assignment.parquet")
    
    # Merge split assignment with image table to ensure all 2,094 test images
    images_df = images_raw_df.merge(split_df[["patient_id", "split_final"]], on="patient_id", how="left")
    
    train_pats = patients_df[patients_df["split_final"] == "train"].copy()
    test_pats = patients_df[patients_df["split_final"] == "test"].copy()
    test_images = images_df[images_df["split_final"] == "test"].copy().sort_values(["patient_id", "image_name"]).reset_index(drop=True)
    
    n_test_patients = len(test_pats)
    n_test_images = len(test_images)
    n_test_malig = int(test_pats["is_malignant"].sum())
    test_prevalence = n_test_malig / n_test_patients
    
    print(f"Official Test Cohort: {n_test_patients} patients, {n_test_images} ultrasound images.")
    print(f"Malignancy count: {n_test_malig} / {n_test_patients} ({test_prevalence * 100:.2f}%)")
    
    # 2. Strict Zero-Leakage Preprocessor
    print("\nFitting TabularPreprocessor strictly on training cohort (zero leakage from test)...")
    preprocessor = TabularPreprocessor(tabular_subset="full")
    preprocessor.fit(train_pats)
    
    # 3. Test DataLoader
    val_transform = get_image_transforms(image_size=224, is_train=False)
    test_dataset = ThyroidTestDataset(
        images_df=test_images,
        patients_df=test_pats,
        preprocessor=preprocessor,
        transform=val_transform
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # 4. Load Model
    print(f"\nBuilding model and restoring checkpoint from {ckpt_path}...")
    cfg["model"]["in_tabular_features"] = preprocessor.feature_dim
    model = build_model_from_config(cfg)
    
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    best_epoch = checkpoint.get("epoch", 5)
    print(f"Loaded checkpoint successfully from epoch {best_epoch}.")
    
    # 5. Val-derived frozen thresholds
    # Read from validation predictions
    val_pat_df = pd.read_csv(run_dir / "val_predictions_patient.csv")
    val_mm = val_pat_df[val_pat_df["mode"] == "multimodal"]
    val_img = val_pat_df[val_pat_df["mode"] == "image-only"]
    
    fpr_mm, tpr_mm, thresh_mm = roc_curve(val_mm["y_true"], val_mm["y_prob"])
    j_mm = tpr_mm - fpr_mm
    idx_j_mm = np.argmax(j_mm)
    val_thresh_youden_mm = float(thresh_mm[idx_j_mm])
    idx_95_mm = np.where(tpr_mm >= 0.95)[0][0]
    val_thresh_sens95_mm = float(thresh_mm[idx_95_mm])
    
    fpr_img, tpr_img, thresh_img = roc_curve(val_img["y_true"], val_img["y_prob"])
    j_img = tpr_img - fpr_img
    idx_j_img = np.argmax(j_img)
    val_thresh_youden_img = float(thresh_img[idx_j_img])
    idx_95_img = np.where(tpr_img >= 0.95)[0][0]
    val_thresh_sens95_img = float(thresh_img[idx_95_img])
    
    print("\nFrozen Validation Operating Thresholds:")
    print(f"  Multimodal: Youden J Thresh = {val_thresh_youden_mm:.4f}, Sens>=95% Thresh = {val_thresh_sens95_mm:.4f}")
    print(f"  Image-Only: Youden J Thresh = {val_thresh_youden_img:.4f}, Sens>=95% Thresh = {val_thresh_sens95_img:.4f}")
    
    # 6. Run Dual-Mode Evaluation on Test Set
    modes = ["multimodal", "image-only"]
    results = {}
    
    all_patient_records = []
    all_image_records = []
    
    for mode in modes:
        use_tab = (mode == "multimodal")
        print(f"\nRunning test set inference in '{mode}' mode...")
        img_logits, img_probs, img_targets, img_pids, img_names = evaluate_model_on_loader(
            model=model, loader=test_loader, device=device, use_tabular=use_tab
        )
        
        # Image-level metrics
        img_auc = float(roc_auc_score(img_targets, img_probs))
        img_pr_auc = float(average_precision_score(img_targets, img_probs))
        img_ece = float(compute_ece(img_targets, img_probs))
        img_ci_low, img_ci_high = bootstrap_auc_ci(img_targets, img_probs, n_bootstraps=1000, seed=42)
        
        # Patient-level aggregation (mean MIL)
        pat_probs, pat_targets, pat_pids = aggregate_patient_predictions(
            img_pids, img_logits, img_probs, img_targets, method="mean"
        )
        
        pat_auc = float(roc_auc_score(pat_targets, pat_probs))
        pat_pr_auc = float(average_precision_score(pat_targets, pat_probs))
        pat_ece = float(compute_ece(pat_targets, pat_probs))
        pat_ci_low, pat_ci_high = bootstrap_auc_ci(pat_targets, pat_probs, n_bootstraps=1000, seed=42)
        
        # Select frozen thresholds
        youden_thresh = val_thresh_youden_mm if mode == "multimodal" else val_thresh_youden_img
        sens95_thresh = val_thresh_sens95_mm if mode == "multimodal" else val_thresh_sens95_img
        
        pat_youden_metrics = compute_metrics_at_threshold(pat_targets, pat_probs, youden_thresh)
        pat_sens95_metrics = compute_metrics_at_threshold(pat_targets, pat_probs, sens95_thresh)
        
        results[mode] = {
            "pat_auc": pat_auc,
            "pat_auc_low": pat_ci_low,
            "pat_auc_high": pat_ci_high,
            "pat_pr_auc": pat_pr_auc,
            "pat_ece": pat_ece,
            "pat_youden_metrics": pat_youden_metrics,
            "pat_sens95_metrics": pat_sens95_metrics,
            "pat_y_true": pat_targets,
            "pat_y_prob": pat_probs,
            "pat_pids": pat_pids,
            "img_auc": img_auc,
            "img_auc_low": img_ci_low,
            "img_auc_high": img_ci_high,
            "img_pr_auc": img_pr_auc,
            "img_ece": img_ece,
            "img_y_true": img_targets,
            "img_y_prob": img_probs,
            "img_pids": img_pids,
            "img_names": img_names
        }
        
        # Collect prediction records
        for pid, yt, yp in zip(pat_pids, pat_targets, pat_probs):
            all_patient_records.append({
                "patient_id": pid,
                "y_true": int(yt),
                "y_prob": float(yp),
                "mode": mode,
                "split": "test",
                "run_name": "multimodal_C1_convnextv2_base_full_gate",
                "epoch_of_checkpoint": best_epoch
            })
            
        for iname, pid, yt, yp in zip(img_names, img_pids, img_targets, img_probs):
            all_image_records.append({
                "image_id": iname,
                "patient_id": pid,
                "y_true": int(yt),
                "y_prob": float(yp),
                "mode": mode,
                "split": "test",
                "run_name": "multimodal_C1_convnextv2_base_full_gate",
                "epoch_of_checkpoint": best_epoch
            })
            
    # 7. Save Prediction CSVs
    test_pat_df = pd.DataFrame(all_patient_records)
    test_img_df = pd.DataFrame(all_image_records)
    
    test_pat_csv = run_dir / "test_predictions_patient.csv"
    test_img_csv = run_dir / "test_predictions_image.csv"
    
    test_pat_df.to_csv(test_pat_csv, index=False)
    test_img_df.to_csv(test_img_csv, index=False)
    print(f"\nSaved patient test predictions ({len(test_pat_df)} rows) -> {test_pat_csv}")
    print(f"Saved image test predictions ({len(test_img_df)} rows) -> {test_img_csv}")
    
    # 8. Generate 300-DPI Publication Figures
    roc_fig_path = fig_dir / "test_roc_curves.png"
    pr_fig_path = fig_dir / "test_pr_curve.png"
    cal_fig_path = fig_dir / "test_calibration_curve.png"
    
    plot_roc_curves(results, str(roc_fig_path))
    plot_pr_curves(results, test_prevalence, str(pr_fig_path))
    plot_calibration_curves(results, str(cal_fig_path))
    
    # 9. Print Complete Results Summary
    print("\n" + "=" * 80)
    print("FINAL TEST-SET EVALUATION RESULTS (N=739 patients, 2,094 images, Prevalence = 47.77%)")
    print("=" * 80)
    
    for mode in modes:
        res = results[mode]
        ym = res["pat_youden_metrics"]
        sm = res["pat_sens95_metrics"]
        print(f"\n--- MODE: {mode.upper()} ---")
        print(f"Patient-Level AUC:        {res['pat_auc']:.4f} (95% CI: [{res['pat_auc_low']:.4f}, {res['pat_auc_high']:.4f}])")
        print(f"Patient-Level PR-AUC:     {res['pat_pr_auc']:.4f}")
        print(f"Patient-Level ECE:        {res['pat_ece']:.4f}")
        print(f"Val-Derived Youden Thresh: {ym['threshold']:.4f}")
        print(f"  Test Sensitivity:       {ym['sens']:.4f} ({ym['tp']}/{ym['tp'] + ym['fn']})")
        print(f"  Test Specificity:       {ym['spec']:.4f} ({ym['tn']}/{ym['tn'] + ym['fp']})")
        print(f"  Test PPV:               {ym['ppv']:.4f} ({ym['tp']}/{ym['tp'] + ym['fp']})")
        print(f"  Test NPV:               {ym['npv']:.4f} ({ym['tn']}/{ym['tn'] + ym['fn']})")
        print(f"Val-Derived Sens>=95% Thresh: {sm['threshold']:.4f}")
        print(f"  Test Sensitivity:       {sm['sens']:.4f} ({sm['tp']}/{sm['tp'] + sm['fn']})")
        print(f"  Test Specificity (Sens@95 Spec): {sm['spec']:.4f} ({sm['tn']}/{sm['tn'] + sm['fp']})")
        print(f"Image-Level AUC:          {res['img_auc']:.4f} (95% CI: [{res['img_auc_low']:.4f}, {res['img_auc_high']:.4f}])")
        print(f"Image-Level PR-AUC:       {res['img_pr_auc']:.4f}")
        print(f"Image-Level ECE:          {res['img_ece']:.4f}")
        
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE.")
    print("=" * 80)


if __name__ == "__main__":
    main()

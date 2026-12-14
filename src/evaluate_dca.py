"""
Task 4.3: Decision Curve Analysis (DCA) & Biopsy Reduction Simulation
Compares:
  - Champion C1 (multimodal)
  - TIRADS-only baseline (Logistic Regression trained strictly on train split)
  - Treat-All (biopsy everyone)
  - Treat-None (biopsy no one)

Generates:
  - 300-dpi publication figure: experiments/multimodal_C1_convnextv2_base_full_gate/figures/dca_curve.png
  - Simulation results: experiments/multimodal_C1_convnextv2_base_full_gate/dca_results.json
"""

import json
import os
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def compute_net_benefit(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Computes Net Benefit across a range of decision threshold probabilities."""
    n = len(y_true)
    net_benefits = []
    for pt in thresholds:
        if pt >= 1.0:
            net_benefits.append(0.0)
            continue
        y_pred = (y_prob >= pt).astype(int)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        weight = pt / (1.0 - pt)
        nb = (tp / n) - (fp / n) * weight
        net_benefits.append(nb)
    return np.array(net_benefits)


def main():
    print("=" * 80)
    print("TASK 4.3: DECISION CURVE ANALYSIS & BIOPSY REDUCTION SIMULATION")
    print("Champion C1 vs TIRADS-Only Baseline")
    print("=" * 80)
    
    # 1. Load Data
    patients_df = pd.read_parquet("data/model_table_patients_clean.parquet")
    train_pats = patients_df[patients_df["split_final"] == "train"].copy().reset_index(drop=True)
    test_pats = patients_df[patients_df["split_final"] == "test"].copy().reset_index(drop=True)
    
    pred_path = Path("experiments/multimodal_C1_convnextv2_base_full_gate/test_predictions_patient.csv")
    if not pred_path.exists():
        print(f"Error: {pred_path} does not exist yet. Run evaluate_test.py first.")
        return
        
    c1_preds = pd.read_csv(pred_path)
    c1_mm = c1_preds[c1_preds["mode"] == "multimodal"].copy()
    
    # Ensure aligned ordering by patient_id with 8-digit zfill
    test_pats["patient_id_str"] = test_pats["patient_id"].astype(str).str.zfill(8)
    c1_mm["patient_id_str"] = c1_mm["patient_id"].astype(str).str.zfill(8)
    
    merged = test_pats.merge(c1_mm[["patient_id_str", "y_prob"]], on="patient_id_str", how="inner")
    if len(merged) != len(test_pats):
        print(f"Warning: merged count {len(merged)} != test patients count {len(test_pats)}")
        
    y_test = merged["is_malignant"].values.astype(np.float32)
    c1_probs = merged["y_prob"].values.astype(np.float32)
    n_test = len(y_test)
    n_malig = int(y_test.sum())
    prevalence = n_malig / n_test
    
    # 2. Train TIRADS-only baseline on train split and predict test set
    print("\nFitting TIRADS-only Logistic Regression on train split (zero leakage from test)...")
    X_train_tirads = train_pats[["tirads"]].values.astype(np.float32)
    y_train = train_pats["is_malignant"].values.astype(np.float32)
    
    clf_tirads = LogisticRegression(class_weight="balanced", random_state=42)
    clf_tirads.fit(X_train_tirads, y_train)
    
    X_test_tirads = merged[["tirads"]].values.astype(np.float32)
    tirads_probs = clf_tirads.predict_proba(X_test_tirads)[:, 1]
    
    # 3. Decision Curve Analysis across threshold range 0.01 to 0.50
    thresholds = np.linspace(0.01, 0.50, 100)
    
    nb_c1 = compute_net_benefit(y_test, c1_probs, thresholds)
    nb_tirads = compute_net_benefit(y_test, tirads_probs, thresholds)
    
    # Treat-all: biopsy everyone
    # nb_all = (n_malig / n_test) - ((n_test - n_malig) / n_test) * (pt / (1 - pt))
    nb_all = prevalence - (1.0 - prevalence) * (thresholds / (1.0 - thresholds))
    # Treat-none: biopsy nobody
    nb_none = np.zeros_like(thresholds)
    
    # 4. Plot 300-dpi publication DCA figure
    fig_dir = Path("experiments/multimodal_C1_convnextv2_base_full_gate/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    dca_plot_path = fig_dir / "dca_curve.png"
    
    plt.figure(figsize=(7.5, 6), dpi=300)
    plt.plot(thresholds, nb_c1, label="Proposed Model (Multimodal)", color="#1f77b4", lw=2.5)
    plt.plot(thresholds, nb_tirads, label="TI-RADS-Only Baseline", color="#ff7f0e", lw=2.0, linestyle="-.")
    plt.plot(thresholds, nb_all, label="Treat All (Biopsy Everyone)", color="#7f7f7f", lw=1.5, linestyle="--")
    plt.plot(thresholds, nb_none, label="Treat None (Biopsy Nobody)", color="black", lw=1.2, linestyle=":")
    
    # Clinical decision bounds
    y_min = -0.05
    y_max = max(np.max(nb_c1) * 1.1, prevalence * 1.05)
    plt.ylim([y_min, y_max])
    plt.xlim([0.01, 0.50])
    
    plt.xlabel("Threshold Probability (Clinical Decision Threshold)", fontsize=11, fontweight="bold")
    plt.ylabel("Net Benefit", fontsize=11, fontweight="bold")
    plt.title("Decision Curve Analysis (Official Test Set, N=739)", fontsize=12, fontweight="bold", pad=12)
    plt.legend(loc="upper right", fontsize=10, frameon=True)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(dca_plot_path, dpi=300)
    plt.close()
    print(f"Saved DCA plot -> {dca_plot_path}")
    
    # 5. Biopsy Reduction Simulation
    # Standard practice: Biopsy all nodules with ACR-TIRADS >= 4
    tirads_scores = merged["tirads"].values
    std_biopsy_mask = (tirads_scores >= 4)
    std_total_biopsies = int(np.sum(std_biopsy_mask))
    std_benign_biopsies = int(np.sum(std_biopsy_mask & (y_test == 0)))
    std_malig_detected = int(np.sum(std_biopsy_mask & (y_test == 1)))
    std_sensitivity = std_malig_detected / n_malig
    std_benign_biopsy_rate = std_benign_biopsies / (n_test - n_malig)
    
    # Champion C1 at frozen val-derived 95%-sensitivity threshold (0.1756)
    c1_thresh_95 = 0.1756
    c1_biopsy_mask = (c1_probs >= c1_thresh_95)
    c1_total_biopsies = int(np.sum(c1_biopsy_mask))
    c1_benign_biopsies = int(np.sum(c1_biopsy_mask & (y_test == 0)))
    c1_malig_detected = int(np.sum(c1_biopsy_mask & (y_test == 1)))
    c1_sensitivity = c1_malig_detected / n_malig
    c1_benign_biopsy_rate = c1_benign_biopsies / (n_test - n_malig)
    
    abs_benign_reduction = std_benign_biopsies - c1_benign_biopsies
    rel_benign_reduction = (abs_benign_reduction / std_benign_biopsies) * 100.0
    
    abs_total_reduction = std_total_biopsies - c1_total_biopsies
    rel_total_reduction = (abs_total_reduction / std_total_biopsies) * 100.0
    
    print("\n" + "=" * 80)
    print("BIOPSY REDUCTION SIMULATION RESULTS (Official Test Set, N=739 patients)")
    print("=" * 80)
    print("Standard Clinical Guideline: Biopsy all ACR-TIRADS >= 4 nodules")
    print(f"  Total Biopsies:       {std_total_biopsies} / {n_test} ({std_total_biopsies / n_test * 100:.2f}%)")
    print(f"  Benign Biopsies:      {std_benign_biopsies} / {n_test - n_malig} ({std_benign_biopsy_rate * 100:.2f}%)")
    print(f"  Malignancies Caught:  {std_malig_detected} / {n_malig} (Sensitivity = {std_sensitivity * 100:.2f}%)")
    print("\nChampion C1 at Val-Derived 95%-Sensitivity Operating Point (Threshold = 0.1756):")
    print(f"  Total Biopsies:       {c1_total_biopsies} / {n_test} ({c1_total_biopsies / n_test * 100:.2f}%)")
    print(f"  Benign Biopsies:      {c1_benign_biopsies} / {n_test - n_malig} ({c1_benign_biopsy_rate * 100:.2f}%)")
    print(f"  Malignancies Caught:  {c1_malig_detected} / {n_malig} (Sensitivity = {c1_sensitivity * 100:.2f}%)")
    print("\nImpact on Invasive Procedures:")
    print(f"  Absolute Benign Biopsy Reduction:  {abs_benign_reduction} fewer unnecessary biopsies")
    print(f"  Relative Benign Biopsy Reduction:  {rel_benign_reduction:.2f}% reduction in benign biopsies")
    print(f"  Absolute Total Biopsy Reduction:   {abs_total_reduction} fewer overall procedures ({rel_total_reduction:.2f}%)")
    print(f"  Malignancy Sensitivity Retained:   {c1_sensitivity * 100:.2f}% (vs Standard {std_sensitivity * 100:.2f}%)")
    
    results = {
        "cohort_size": n_test,
        "n_malignant": n_malig,
        "n_benign": n_test - n_malig,
        "prevalence": float(prevalence),
        "standard_guideline": {
            "rule": "ACR-TIRADS >= 4",
            "total_biopsies": std_total_biopsies,
            "benign_biopsies": std_benign_biopsies,
            "malignancies_detected": std_malig_detected,
            "sensitivity": float(std_sensitivity),
            "benign_biopsy_rate": float(std_benign_biopsy_rate)
        },
        "champion_c1": {
            "operating_threshold": c1_thresh_95,
            "total_biopsies": c1_total_biopsies,
            "benign_biopsies": c1_benign_biopsies,
            "malignancies_detected": c1_malig_detected,
            "sensitivity": float(c1_sensitivity),
            "benign_biopsy_rate": float(c1_benign_biopsy_rate)
        },
        "reductions": {
            "absolute_benign_biopsy_reduction": abs_benign_reduction,
            "relative_benign_biopsy_reduction_pct": float(rel_benign_reduction),
            "absolute_total_biopsy_reduction": abs_total_reduction,
            "relative_total_biopsy_reduction_pct": float(rel_total_reduction)
        }
    }
    
    out_json = Path("experiments/multimodal_C1_convnextv2_base_full_gate/dca_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved DCA results -> {out_json}")


if __name__ == "__main__":
    main()

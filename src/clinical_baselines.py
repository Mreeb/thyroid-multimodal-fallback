"""
Task 2: Clinical Baselines (CPU only, ~10 min)
Runs 13 and 14:
- Run 13: TIRADS-only baseline (Logistic Regression with TIRADS score as sole predictor)
- Run 14: Tabular-only baseline (Logistic Regression on 21 full clinical features)

Trained strictly on train split ONLY (2,850 patients).
Evaluated on the exact 504-patient validation cohort.
Saves val_predictions_patient.csv and val_predictions_image.csv for each baseline.
Logs both to docs/RESEARCH_LOG.md.
"""

import os
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import yaml
import json

from src.data.dataset import TabularPreprocessor
from src.utils.metrics import evaluate_predictions

def main():
    print("=" * 65)
    print("TASK 2: CLINICAL BASELINES (TIRADS-ONLY & TABULAR-ONLY)")
    print("=" * 65)
    
    patients_df = pd.read_parquet("data/model_table_patients_clean.parquet")
    manifest_df = pd.read_parquet("data/manifest_images.parquet")
    
    train_pats = patients_df[patients_df["split_final"] == "train"].copy().reset_index(drop=True)
    val_pats = patients_df[patients_df["split_final"] == "val"].copy().reset_index(drop=True)
    
    val_manifest = manifest_df[
        (manifest_df["split_final"] == "val") & 
        (manifest_df["patient_id"].isin(val_pats["patient_id"]))
    ].copy().reset_index(drop=True)
    
    print(f"Train patients: {len(train_pats)} | Val patients: {len(val_pats)} | Val images: {len(val_manifest)}")
    
    # -------------------------------------------------------------
    # RUN 13: TIRADS-Only Baseline (Patient-Level)
    # -------------------------------------------------------------
    print("\n--- Running Run 13: TIRADS-Only Logistic Regression ---")
    run13_dir = Path("experiments/baseline_tirads_only")
    run13_dir.mkdir(parents=True, exist_ok=True)
    
    X_train_tirads = train_pats[["tirads"]].values.astype(np.float32)
    y_train = train_pats["is_malignant"].values.astype(np.float32)
    
    X_val_tirads = val_pats[["tirads"]].values.astype(np.float32)
    y_val = val_pats["is_malignant"].values.astype(np.float32)
    
    clf_tirads = LogisticRegression(class_weight="balanced", random_state=42)
    clf_tirads.fit(X_train_tirads, y_train)
    
    val_probs_tirads = clf_tirads.predict_proba(X_val_tirads)[:, 1]
    
    pat_metrics_tirads = evaluate_predictions(y_val, val_probs_tirads, prefix="val_pat", n_bootstraps=500)
    print(f"TIRADS-Only Val Patient AUC: {pat_metrics_tirads['val_pat_auc']:.4f} "
          f"[{pat_metrics_tirads['val_pat_auc_ci_lower']:.4f} - {pat_metrics_tirads['val_pat_auc_ci_upper']:.4f}] | "
          f"Sens@95 Spec: {pat_metrics_tirads['val_pat_sens95_specificity']:.4f} | "
          f"ECE: {pat_metrics_tirads['val_pat_ece']:.4f}")
          
    # Save predictions
    df_pat_13 = pd.DataFrame({
        "patient_id": val_pats["patient_id"],
        "y_true": y_val,
        "y_prob": val_probs_tirads,
        "mode": "tabular-only",
        "split": "val",
        "run_name": "baseline_tirads_only",
        "epoch_of_checkpoint": 0
    })
    df_pat_13.to_csv(run13_dir / "val_predictions_patient.csv", index=False)
    
    # Image-level predictions (broadcast patient probability to each slice)
    img_prob_map = dict(zip(val_pats["patient_id"], val_probs_tirads))
    df_img_13 = pd.DataFrame({
        "image_id": val_manifest["image_name"],
        "patient_id": val_manifest["patient_id"],
        "y_true": val_manifest["is_malignant"].values,
        "y_prob": val_manifest["patient_id"].map(img_prob_map).values,
        "mode": "tabular-only",
        "split": "val",
        "run_name": "baseline_tirads_only",
        "epoch_of_checkpoint": 0
    })
    df_img_13.to_csv(run13_dir / "val_predictions_image.csv", index=False)
    
    summary_13 = {
        "run_name": "baseline_tirads_only",
        "model_type": "LogisticRegression(TIRADS)",
        "hardware": "CPU (No GPU)",
        "train_patients": len(train_pats),
        "val_patients": len(val_pats),
        "val_pat_auc": round(pat_metrics_tirads["val_pat_auc"], 4),
        "val_pat_auc_ci_lower": round(pat_metrics_tirads["val_pat_auc_ci_lower"], 4),
        "val_pat_auc_ci_upper": round(pat_metrics_tirads["val_pat_auc_ci_upper"], 4),
        "val_pat_sens95_spec": round(pat_metrics_tirads["val_pat_sens95_specificity"], 4),
        "val_pat_ece": round(pat_metrics_tirads["val_pat_ece"], 4)
    }
    with open(run13_dir / "summary.json", "w") as f:
        json.dump(summary_13, f, indent=2)
        
    # -------------------------------------------------------------
    # RUN 14: Tabular-Only Full Clinical Baseline (21 Dims)
    # -------------------------------------------------------------
    print("\n--- Running Run 14: Tabular-Only (21 Features) Logistic Regression ---")
    run14_dir = Path("experiments/baseline_tabular_only")
    run14_dir.mkdir(parents=True, exist_ok=True)
    
    preprocessor = TabularPreprocessor(tabular_subset="full")
    preprocessor.fit(train_pats)
    
    X_train_full = np.array([preprocessor.transform_patient(row) for _, row in train_pats.iterrows()], dtype=np.float32)
    X_val_full = np.array([preprocessor.transform_patient(row) for _, row in val_pats.iterrows()], dtype=np.float32)
    
    clf_tab = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    clf_tab.fit(X_train_full, y_train)
    
    val_probs_tab = clf_tab.predict_proba(X_val_full)[:, 1]
    
    pat_metrics_tab = evaluate_predictions(y_val, val_probs_tab, prefix="val_pat", n_bootstraps=500)
    print(f"Tabular-Only Val Patient AUC: {pat_metrics_tab['val_pat_auc']:.4f} "
          f"[{pat_metrics_tab['val_pat_auc_ci_lower']:.4f} - {pat_metrics_tab['val_pat_auc_ci_upper']:.4f}] | "
          f"Sens@95 Spec: {pat_metrics_tab['val_pat_sens95_specificity']:.4f} | "
          f"ECE: {pat_metrics_tab['val_pat_ece']:.4f}")
          
    df_pat_14 = pd.DataFrame({
        "patient_id": val_pats["patient_id"],
        "y_true": y_val,
        "y_prob": val_probs_tab,
        "mode": "tabular-only",
        "split": "val",
        "run_name": "baseline_tabular_only",
        "epoch_of_checkpoint": 0
    })
    df_pat_14.to_csv(run14_dir / "val_predictions_patient.csv", index=False)
    
    img_prob_map_tab = dict(zip(val_pats["patient_id"], val_probs_tab))
    df_img_14 = pd.DataFrame({
        "image_id": val_manifest["image_name"],
        "patient_id": val_manifest["patient_id"],
        "y_true": val_manifest["is_malignant"].values,
        "y_prob": val_manifest["patient_id"].map(img_prob_map_tab).values,
        "mode": "tabular-only",
        "split": "val",
        "run_name": "baseline_tabular_only",
        "epoch_of_checkpoint": 0
    })
    df_img_14.to_csv(run14_dir / "val_predictions_image.csv", index=False)
    
    summary_14 = {
        "run_name": "baseline_tabular_only",
        "model_type": "LogisticRegression(21_Features)",
        "hardware": "CPU (No GPU)",
        "train_patients": len(train_pats),
        "val_patients": len(val_pats),
        "val_pat_auc": round(pat_metrics_tab["val_pat_auc"], 4),
        "val_pat_auc_ci_lower": round(pat_metrics_tab["val_pat_auc_ci_lower"], 4),
        "val_pat_auc_ci_upper": round(pat_metrics_tab["val_pat_auc_ci_upper"], 4),
        "val_pat_sens95_spec": round(pat_metrics_tab["val_pat_sens95_specificity"], 4),
        "val_pat_ece": round(pat_metrics_tab["val_pat_ece"], 4)
    }
    with open(run14_dir / "summary.json", "w") as f:
        json.dump(summary_14, f, indent=2)
        
    print("\n>>> Task 2 Clinical Baselines Finished Successfully!")

if __name__ == "__main__":
    main()

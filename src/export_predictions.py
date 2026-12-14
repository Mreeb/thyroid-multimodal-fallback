"""
Task 1a: Fast, robust prediction export for all experimental runs.
Evaluates best_checkpoint.pt for all 10 core benchmark runs on the deterministic
504-patient validation split (seed 42), and smoke test on its 200-patient sample.
Exports:
  - val_predictions_patient.csv
  - val_predictions_image.csv
Verifies patient AUC against summary.json within +/- 0.001.
"""

import json
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from src.data.dataset import build_dataloaders
from src.models.model import build_model_from_config
from src.train import evaluate_validation, seed_everything

MAIN_RUNS = [
    {"dir": "experiments/bakeoff_convnextv2_base_fcmae_ft_in22k_in1k_imgonly", "is_multi": False, "tab_sub": "full"},
    {"dir": "experiments/bakeoff_resnet50_imgonly", "is_multi": False, "tab_sub": "full"},
    {"dir": "experiments/bakeoff_vit_base_patch14_dinov2_lvd142m_imgonly", "is_multi": False, "tab_sub": "full"},
    {"dir": "experiments/bakeoff_vit_base_patch16_dinov3_lvd1689m_imgonly", "is_multi": False, "tab_sub": "full"},
    {"dir": "experiments/multimodal_B1_convnextv2_base_demo_gate", "is_multi": True, "tab_sub": "demo"},
    {"dir": "experiments/multimodal_B2_vit_base_patch16_dinov3_demo_gate", "is_multi": True, "tab_sub": "demo"},
    {"dir": "experiments/multimodal_C1_convnextv2_base_full_gate", "is_multi": True, "tab_sub": "full"},
    {"dir": "experiments/multimodal_C2_convnextv2_base_full_concat", "is_multi": True, "tab_sub": "full"},
    {"dir": "experiments/multimodal_C3_vit_base_patch16_dinov3_full_gate", "is_multi": True, "tab_sub": "full"},
    {"dir": "experiments/multimodal_C4_vit_base_patch16_dinov3_full_concat", "is_multi": True, "tab_sub": "full"},
]

def run_export():
    print("=" * 65)
    print("TASK 1a: EXPORTING PREDICTION CSVs & VERIFYING AUCs")
    print("=" * 65)
    
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # 1. Build validation dataloaders for the 504-patient validation split
    loaders = {}
    for subset in ["full", "demo"]:
        _, v_loader, prep = build_dataloaders(
            manifest_path="data/manifest_images.parquet",
            patients_path="data/model_table_patients_clean.parquet",
            image_size=224,
            batch_size=16,
            num_workers=4,
            pin_memory=True,
            tabular_subset=subset,
            seed=42
        )
        loaders[subset] = (v_loader, prep)
        
    # Smoke test loader
    _, smoke_loader, smoke_prep = build_dataloaders(
        manifest_path="data/manifest_images.parquet",
        patients_path="data/model_table_patients_clean.parquet",
        image_size=224,
        batch_size=16,
        num_workers=4,
        pin_memory=True,
        sample_patients=200,
        tabular_subset="full",
        seed=42
    )
    
    # Process 10 Main Benchmark Runs
    for r in MAIN_RUNS:
        run_path = Path(r["dir"])
        run_name = run_path.name
        ckpt_file = run_path / "best_checkpoint.pt"
        cfg_file = run_path / "config.yaml"
        summary_file = run_path / "summary.json"
        
        print(f"\nProcessing: {run_name}")
        with open(cfg_file, "r") as f:
            cfg = yaml.safe_load(f)
        with open(summary_file, "r") as f:
            summary = json.load(f)
            
        expected_auc = summary["best_val_pat_auc"]
        checkpoint = torch.load(ckpt_file, map_location=device)
        epoch_of_ckpt = checkpoint.get("epoch", summary.get("best_epoch", -1))
        
        val_loader, preprocessor = loaders[r["tab_sub"]]
        cfg["model"]["in_tabular_features"] = preprocessor.feature_dim
        
        model = build_model_from_config(cfg)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        
        pos_weight = torch.tensor([cfg.get("training", {}).get("pos_weight", 2.8255)], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        
        pat_dfs = []
        img_dfs = []
        
        if not r["is_multi"]:
            _, img_m, pat_m, preds = evaluate_validation(
                model=model, loader=val_loader, criterion=criterion, device=device,
                use_tabular=False, mil_method="mean", n_bootstraps=100
            )
            recomputed_auc = pat_m["val_pat_auc"]
            
            p_df = pd.DataFrame(preds["patient"])
            p_df["mode"] = "image-only"
            p_df["split"] = "val"
            p_df["run_name"] = run_name
            p_df["epoch_of_checkpoint"] = epoch_of_ckpt
            pat_dfs.append(p_df)
            
            i_df = pd.DataFrame(preds["image"])
            i_df["mode"] = "image-only"
            i_df["split"] = "val"
            i_df["run_name"] = run_name
            i_df["epoch_of_checkpoint"] = epoch_of_ckpt
            img_dfs.append(i_df)
        else:
            # Mode (a): Multimodal
            _, img_mm, pat_mm, preds_mm = evaluate_validation(
                model=model, loader=val_loader, criterion=criterion, device=device,
                use_tabular=True, mil_method="mean", n_bootstraps=100
            )
            recomputed_auc = pat_mm["val_pat_auc"]
            
            p_mm = pd.DataFrame(preds_mm["patient"])
            p_mm["mode"] = "multimodal"
            p_mm["split"] = "val"
            p_mm["run_name"] = run_name
            p_mm["epoch_of_checkpoint"] = epoch_of_ckpt
            pat_dfs.append(p_mm)
            
            i_mm = pd.DataFrame(preds_mm["image"])
            i_mm["mode"] = "multimodal"
            i_mm["split"] = "val"
            i_mm["run_name"] = run_name
            i_mm["epoch_of_checkpoint"] = epoch_of_ckpt
            img_dfs.append(i_mm)
            
            # Mode (b): Image-only fallback
            _, img_img, pat_img, preds_img = evaluate_validation(
                model=model, loader=val_loader, criterion=criterion, device=device,
                use_tabular=False, mil_method="mean", n_bootstraps=100
            )
            p_img = pd.DataFrame(preds_img["patient"])
            p_img["mode"] = "image-only"
            p_img["split"] = "val"
            p_img["run_name"] = run_name
            p_img["epoch_of_checkpoint"] = epoch_of_ckpt
            pat_dfs.append(p_img)
            
            i_img = pd.DataFrame(preds_img["image"])
            i_img["mode"] = "image-only"
            i_img["split"] = "val"
            i_img["run_name"] = run_name
            i_img["epoch_of_checkpoint"] = epoch_of_ckpt
            img_dfs.append(i_img)
            
        diff = abs(recomputed_auc - expected_auc)
        print(f"  Summary AUC: {expected_auc:.4f} | Recomputed: {recomputed_auc:.4f} | Diff: {diff:.6f}")
        if diff > 0.001:
            raise ValueError(f"Mismatch in {run_name}! Diff {diff:.4f} > 0.001")
        print("  [PASS] Recomputed AUC matches summary.json within tolerance.")
        
        final_pat = pd.concat(pat_dfs, ignore_index=True)
        final_pat[["patient_id", "y_true", "y_prob", "mode", "split", "run_name", "epoch_of_checkpoint"]].to_csv(
            run_path / "val_predictions_patient.csv", index=False
        )
        
        final_img = pd.concat(img_dfs, ignore_index=True)
        final_img[["image_id", "patient_id", "y_true", "y_prob", "mode", "split", "run_name", "epoch_of_checkpoint"]].to_csv(
            run_path / "val_predictions_image.csv", index=False
        )
        print(f"  Successfully saved {run_path}/val_predictions_patient.csv and val_predictions_image.csv")
        
    # Smoke test run
    smoke_path = Path("experiments/smoke_test_200p_2ep")
    print(f"\nProcessing: {smoke_path.name}")
    with open(smoke_path / "config.yaml") as f:
        s_cfg = yaml.safe_load(f)
    s_ckpt = torch.load(smoke_path / "best_checkpoint.pt", map_location=device)
    s_cfg["model"]["in_tabular_features"] = smoke_prep.feature_dim
    s_model = build_model_from_config(s_cfg)
    s_model.load_state_dict(s_ckpt["model_state_dict"])
    s_model.to(device)
    s_model.eval()
    criterion = nn.BCEWithLogitsLoss()
    _, s_img, s_pat, s_preds = evaluate_validation(s_model, smoke_loader, criterion, device, use_tabular=True, mil_method="mean", n_bootstraps=100)
    
    p_df = pd.DataFrame(s_preds["patient"])
    p_df["mode"] = "multimodal"
    p_df["split"] = "val"
    p_df["run_name"] = smoke_path.name
    p_df["epoch_of_checkpoint"] = s_ckpt.get("epoch", 2)
    p_df[["patient_id", "y_true", "y_prob", "mode", "split", "run_name", "epoch_of_checkpoint"]].to_csv(
        smoke_path / "val_predictions_patient.csv", index=False
    )
    
    i_df = pd.DataFrame(s_preds["image"])
    i_df["mode"] = "multimodal"
    i_df["split"] = "val"
    i_df["run_name"] = smoke_path.name
    i_df["epoch_of_checkpoint"] = s_ckpt.get("epoch", 2)
    i_df[["image_id", "patient_id", "y_true", "y_prob", "mode", "split", "run_name", "epoch_of_checkpoint"]].to_csv(
        smoke_path / "val_predictions_image.csv", index=False
    )
    print(f"  Saved {smoke_path} predictions CSVs.")
    
    print("\n>>> All 11 run directories have val_predictions_patient.csv and val_predictions_image.csv!")

if __name__ == "__main__":
    run_export()

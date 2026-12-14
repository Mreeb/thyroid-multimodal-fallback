"""
Task 3: MIL Arm D Training Engine (Attention-Pooled Patient-Level Model)
Run: multimodal_D1_convnextv2_base_full_gate_attnMIL
Backbone: ConvNeXtV2-Base
Fusion: Gated Vector Fusion
Tabular: Full Clinical (21 dims)
Modality Dropout: p = 0.25
Loss computed strictly on attention-pooled patient representation!
Effective batch size: 64 patients (grad_accum_steps = 64 / batch_size = 64)
Evaluated dual-mode (multimodal + image-only) on val, saving prediction CSVs.
"""

import copy
import json
import os
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from src.data.patient_bag_dataset import build_patient_bag_dataloaders
from src.models.patient_mil_net import ThyroidPatientMILNet
from src.train import seed_everything
from src.utils.metrics import evaluate_predictions

def custom_collate(batch):
    return batch[0] # Single patient bag

@torch.no_grad()
def evaluate_patient_mil(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_tabular: bool = True,
    n_bootstraps: int = 500
):
    model.eval()
    total_loss = 0.0
    pat_probs = []
    pat_targets = []
    pat_ids = []
    
    img_probs = []
    img_targets = []
    img_names_list = []
    img_pids = []
    
    for item in val_loader:
        images = item["images"].to(device, non_blocking=True) # (K, 3, H, W)
        tabular = item["tabular"].to(device, non_blocking=True) if use_tabular else None # (1, 21)
        label = item["label"].to(device, non_blocking=True) # (1,)
        pid = item["patient_id"]
        img_names = item["image_names"]
        
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits, attn_scores = model(images, tabular=tabular)
            loss = criterion(logits.squeeze(-1), label)
            prob = torch.sigmoid(logits).item()
            
        total_loss += loss.item()
        pat_probs.append(prob)
        pat_targets.append(label.item())
        pat_ids.append(pid)
        
        # Broadcast patient prob to all slices (or weight by attention score)
        for name in img_names:
            img_probs.append(prob)
            img_targets.append(label.item())
            img_names_list.append(name)
            img_pids.append(pid)
            
    avg_loss = total_loss / max(1, len(val_loader))
    targets_np = np.array(pat_targets, dtype=np.float32)
    probs_np = np.array(pat_probs, dtype=np.float32)
    
    pat_metrics = evaluate_predictions(targets_np, probs_np, prefix="val_pat", n_bootstraps=n_bootstraps)
    
    img_targets_np = np.array(img_targets, dtype=np.float32)
    img_probs_np = np.array(img_probs, dtype=np.float32)
    img_metrics = evaluate_predictions(img_targets_np, img_probs_np, prefix="val_img", n_bootstraps=n_bootstraps)
    
    preds_data = {
        "patient": {
            "patient_id": pat_ids,
            "y_true": pat_targets,
            "y_prob": pat_probs
        },
        "image": {
            "image_id": img_names_list,
            "patient_id": img_pids,
            "y_true": img_targets,
            "y_prob": img_probs
        }
    }
    
    return avg_loss, img_metrics, pat_metrics, preds_data

def train_arm_d():
    print("=" * 65)
    print("PHASE 3 TASK 3: MIL ARM D PATIENT-LEVEL TRAINING")
    print("=" * 65)
    
    seed = 42
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    run_name = "multimodal_D1_convnextv2_base_full_gate_attnMIL"
    exp_dir = Path("experiments") / run_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Dataloaders
    train_dataset, val_dataset, preprocessor = build_patient_bag_dataloaders(
        manifest_path="data/manifest_images.parquet",
        patients_path="data/model_table_patients_clean.parquet",
        image_size=224,
        num_workers=2
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=1, shuffle=True, num_workers=2,
        collate_fn=custom_collate, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False, num_workers=2,
        collate_fn=custom_collate, pin_memory=True
    )
    
    print(f"Train patients: {len(train_dataset)} | Val patients: {len(val_dataset)}")
    
    # 2. Model
    model = ThyroidPatientMILNet(
        encoder_name="convnextv2_base.fcmae_ft_in22k_in1k",
        pretrained=True,
        in_tabular_features=preprocessor.feature_dim,
        d_tab=128,
        d_common=256,
        modality_dropout_p=0.25,
        dropout=0.2
    )
    model.to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: ConvNeXtV2-Base Gated Attn-MIL | Params: {param_count:,}")
    
    # 3. Training config
    epochs = 20
    early_stopping_patience = 8
    lr = 1e-4
    pos_weight = torch.tensor([2.8255], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    
    grad_accum_steps = 64 # 64 patients per effective update
    
    best_val_pat_auc = 0.0
    patience_counter = 0
    best_metrics = {}
    history = []
    epoch_times = []
    
    metrics_file = exp_dir / "metrics.jsonl"
    if metrics_file.exists():
        metrics_file.unlink()
        
    start_train_time = time.time()
    
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        
        for step, item in enumerate(train_loader):
            images = item["images"].to(device, non_blocking=True) # (K, 3, H, W)
            tabular = item["tabular"].to(device, non_blocking=True) # (1, 21)
            label = item["label"].to(device, non_blocking=True) # (1,)
            
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits, _ = model(images, tabular=tabular)
                loss = criterion(logits.squeeze(-1), label)
                loss_scaled = loss / grad_accum_steps
                
            scaler.scale(loss_scaled).backward()
            
            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                
            train_loss += loss.item()
            
        train_loss /= len(train_loader)
        scheduler.step()
        
        # Validation Evaluation
        val_loss, img_m, pat_m, preds_data = evaluate_patient_mil(
            model=model, val_loader=val_loader, criterion=criterion, device=device,
            use_tabular=True, n_bootstraps=100
        )
        
        t_epoch = time.time() - t0
        epoch_times.append(t_epoch)
        cur_auc = pat_m["val_pat_auc"]
        cur_sens95_spec = pat_m["val_pat_sens95_specificity"]
        
        log_entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_pat_auc": round(cur_auc, 4),
            "val_pat_auc_ci_lower": round(pat_m["val_pat_auc_ci_lower"], 4),
            "val_pat_auc_ci_upper": round(pat_m["val_pat_auc_ci_upper"], 4),
            "val_pat_sens95_spec": round(cur_sens95_spec, 4),
            "val_img_auc": round(img_m["val_img_auc"], 4),
            "epoch_sec": round(t_epoch, 2),
            "lr": round(optimizer.param_groups[0]["lr"], 6)
        }
        history.append(log_entry)
        with open(metrics_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")
            
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Val Pat AUC: {cur_auc:.4f} [{pat_m['val_pat_auc_ci_lower']:.4f} - {pat_m['val_pat_auc_ci_upper']:.4f}] | "
              f"Sens@95 Spec: {cur_sens95_spec:.4f} | {t_epoch:.1f}s")
              
        if cur_auc > best_val_pat_auc:
            best_val_pat_auc = cur_auc
            patience_counter = 0
            best_metrics = copy.deepcopy(log_entry)
            
            # Save checkpoint
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_pat_auc": cur_auc,
                "best_metrics": best_metrics
            }, exp_dir / "best_checkpoint.pt")
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"[Early Stopping] Triggered at epoch {epoch}")
                break
                
    total_time = time.time() - start_train_time
    avg_epoch = float(np.mean(epoch_times))
    
    summary = {
        "run_name": run_name,
        "encoder_name": "convnextv2_base.fcmae_ft_in22k_in1k",
        "pooling": "AttentionPooling",
        "fusion": "gate",
        "param_count": param_count,
        "best_epoch": best_metrics.get("epoch", -1),
        "best_val_pat_auc": best_val_pat_auc,
        "val_pat_auc_ci_lower": best_metrics.get("val_pat_auc_ci_lower", 0.0),
        "val_pat_auc_ci_upper": best_metrics.get("val_pat_auc_ci_upper", 0.0),
        "val_pat_sens95_spec": best_metrics.get("val_pat_sens95_spec", 0.0),
        "total_time_sec": round(total_time, 2),
        "avg_epoch_sec": round(avg_epoch, 2),
        "exp_dir": str(exp_dir)
    }
    with open(exp_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
        
    # Config file save
    cfg_record = {
        "encoder": {"name": "convnextv2_base.fcmae_ft_in22k_in1k", "pretrained": True},
        "model": {"in_tabular_features": preprocessor.feature_dim, "d_tab": 128, "d_common": 256, "modality_dropout_p": 0.25},
        "fusion": {"type": "gate"},
        "mil": {"pooling": "attention"},
        "training": {"epochs": 20, "early_stopping_patience": 8, "lr": 1e-4, "pos_weight": 2.8255}
    }
    with open(exp_dir / "config.yaml", "w") as f:
        yaml.dump(cfg_record, f, default_flow_style=False)
        
    # Dual-mode evaluation on best checkpoint
    print("\nRunning Final Dual-Mode Evaluation on Best Checkpoint...")
    best_ckpt = torch.load(exp_dir / "best_checkpoint.pt", map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()
    
    # 1. Multimodal mode
    _, img_m_mm, pat_m_mm, preds_mm = evaluate_patient_mil(model, val_loader, criterion, device, use_tabular=True, n_bootstraps=500)
    # 2. Image-only fallback
    _, img_m_img, pat_m_img, preds_img = evaluate_patient_mil(model, val_loader, criterion, device, use_tabular=False, n_bootstraps=500)
    
    best_epoch = best_ckpt["epoch"]
    
    # Export CSVs
    p_mm_df = pd.DataFrame(preds_mm["patient"])
    p_mm_df["mode"] = "multimodal"
    p_mm_df["split"] = "val"
    p_mm_df["run_name"] = run_name
    p_mm_df["epoch_of_checkpoint"] = best_epoch
    
    p_img_df = pd.DataFrame(preds_img["patient"])
    p_img_df["mode"] = "image-only"
    p_img_df["split"] = "val"
    p_img_df["run_name"] = run_name
    p_img_df["epoch_of_checkpoint"] = best_epoch
    
    combined_pat = pd.concat([p_mm_df, p_img_df], ignore_index=True)
    combined_pat[["patient_id", "y_true", "y_prob", "mode", "split", "run_name", "epoch_of_checkpoint"]].to_csv(
        exp_dir / "val_predictions_patient.csv", index=False
    )
    
    i_mm_df = pd.DataFrame(preds_mm["image"])
    i_mm_df["mode"] = "multimodal"
    i_mm_df["split"] = "val"
    i_mm_df["run_name"] = run_name
    i_mm_df["epoch_of_checkpoint"] = best_epoch
    
    i_img_df = pd.DataFrame(preds_img["image"])
    i_img_df["mode"] = "image-only"
    i_img_df["split"] = "val"
    i_img_df["run_name"] = run_name
    i_img_df["epoch_of_checkpoint"] = best_epoch
    
    combined_img = pd.concat([i_mm_df, i_img_df], ignore_index=True)
    combined_img[["image_id", "patient_id", "y_true", "y_prob", "mode", "split", "run_name", "epoch_of_checkpoint"]].to_csv(
        exp_dir / "val_predictions_image.csv", index=False
    )
    
    print("\n>>> D1 Final Dual-Mode Evaluation Metrics:")
    print(f"  Multimodal Val Patient AUC: {pat_m_mm['val_pat_auc']:.4f} [{pat_m_mm['val_pat_auc_ci_lower']:.4f} - {pat_m_mm['val_pat_auc_ci_upper']:.4f}] | Sens@95 Spec: {pat_m_mm['val_pat_sens95_specificity']:.4f}")
    print(f"  Image-Only Val Patient AUC: {pat_m_img['val_pat_auc']:.4f} [{pat_m_img['val_pat_auc_ci_lower']:.4f} - {pat_m_img['val_pat_auc_ci_upper']:.4f}] | Sens@95 Spec: {pat_m_img['val_pat_sens95_specificity']:.4f}")
    print(f"  CSVs saved to {exp_dir}")

if __name__ == "__main__":
    train_arm_d()

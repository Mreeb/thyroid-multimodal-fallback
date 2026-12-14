import os
"""
Phase 3: Training & Validation Loop Module
Features:
- Deterministic seeding (seed 42)
- BCEWithLogitsLoss with train-fold pos_weight
- AdamW + CosineAnnealingLR
- Native PyTorch Mixed Precision (AMP FP16 for Turing RTX 3000)
- Gradient accumulation (effective batch 64)
- Automated CUDA OOM fallback (retries with batch_size 8 + grad_accum 8)
- Patient-level early stopping on Val Patient AUC
- Structured logging to experiments/<run_name>/ (config.yaml, metrics.jsonl, best_checkpoint.pt)
- Official test split strictly excluded from training and model selection
"""

import copy
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from src.data.dataset import build_dataloaders
from src.models.model import build_model_from_config, ThyroidMultiModalNet
from src.models.mil import aggregate_patient_predictions
from src.utils.metrics import evaluate_predictions


def seed_everything(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    grad_accum_steps: int = 4,
    use_tabular: bool = True
) -> float:
    model.train()
    total_loss = 0.0
    num_samples = 0
    
    optimizer.zero_grad(set_to_none=True)
    
    for step, batch in enumerate(loader):
        images, tabular, labels = batch[0], batch[1], batch[2]
        pids = batch[3]
        images = images.to(device, non_blocking=True)
        tabular_in = tabular.to(device, non_blocking=True) if use_tabular else None
        labels = labels.to(device, non_blocking=True).unsqueeze(-1)
        
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(images, tabular=tabular_in)
            loss = criterion(logits, labels)
            loss_scaled = loss / grad_accum_steps
            
        scaler.scale(loss_scaled).backward()
        
        if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            
        bs = images.size(0)
        total_loss += loss.item() * bs
        num_samples += bs
        
    return total_loss / max(1, num_samples)


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_tabular: bool = True,
    mil_method: str = "mean",
    n_bootstraps: int = 500
) -> Tuple[float, Dict[str, float], Dict[str, float]]:
    model.eval()
    total_loss = 0.0
    num_samples = 0
    
    all_logits = []
    all_probs = []
    all_targets = []
    all_pids = []
    all_img_names = []
    
    for batch in loader:
        images, tabular, labels = batch[0], batch[1], batch[2]
        pids = batch[3]
        img_names = batch[4] if len(batch) > 4 else pids
        
        images = images.to(device, non_blocking=True)
        tabular_in = tabular.to(device, non_blocking=True) if use_tabular else None
        labels = labels.to(device, non_blocking=True).unsqueeze(-1)
        
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(images, tabular=tabular_in)
            loss = criterion(logits, labels)
            probs = torch.sigmoid(logits)
            
        bs = images.size(0)
        total_loss += loss.item() * bs
        num_samples += bs
        
        all_logits.extend(logits.detach().cpu().numpy().tolist())
        all_probs.extend(probs.detach().cpu().numpy().tolist())
        all_targets.extend(labels.detach().cpu().numpy().tolist())
        all_pids.extend(pids)
        all_img_names.extend(img_names)
        
    avg_loss = total_loss / max(1, num_samples)
    
    img_logits = np.array(all_logits, dtype=np.float32)
    img_probs = np.array(all_probs, dtype=np.float32)
    img_targets = np.array(all_targets, dtype=np.float32)
    
    # 1. Image-level metrics
    img_metrics = evaluate_predictions(
        img_targets, img_probs, prefix="val_img", n_bootstraps=n_bootstraps
    )
    
    # 2. Patient-level metrics (MIL aggregation)
    pat_probs, pat_targets, unique_pids = aggregate_patient_predictions(
        all_pids, img_logits, img_probs, img_targets, method=mil_method
    )
    pat_metrics = evaluate_predictions(
        pat_targets, pat_probs, prefix="val_pat", n_bootstraps=n_bootstraps
    )
    
    pred_data = {
        "patient": {
            "patient_id": unique_pids,
            "y_true": pat_targets.tolist(),
            "y_prob": pat_probs.tolist()
        },
        "image": {
            "image_id": all_img_names,
            "patient_id": all_pids,
            "y_true": img_targets.squeeze().tolist(),
            "y_prob": img_probs.squeeze().tolist()
        }
    }
    
    return avg_loss, img_metrics, pat_metrics, pred_data


def run_training_experiment(
    cfg: Dict[str, Any],
    run_name: Optional[str] = None,
    image_only_override: bool = False,
    sample_patients: Optional[int] = None,
    max_epochs_override: Optional[int] = None
) -> Dict[str, Any]:
    """Runs training with automatic OOM recovery."""
    try:
        return _run_training_worker(
            cfg=cfg,
            run_name=run_name,
            image_only_override=image_only_override,
            sample_patients=sample_patients,
            max_epochs_override=max_epochs_override
        )
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if "out of memory" in str(e).lower():
            print(f"\n[CUDA OOM DETECTED] Encountered Out-of-Memory error on GPU: {e}")
            print("[OOM FALLBACK ACTIVATED] Retrying with batch_size=8 and grad_accum_steps=8...")
            torch.cuda.empty_cache()
            
            # Create fallback config
            fallback_cfg = copy.deepcopy(cfg)
            fallback_cfg["data"]["batch_size"] = 8
            fallback_cfg["training"]["grad_accum_steps"] = 8
            
            return _run_training_worker(
                cfg=fallback_cfg,
                run_name=f"{run_name}_oom_fallback" if run_name else None,
                image_only_override=image_only_override,
                sample_patients=sample_patients,
                max_epochs_override=max_epochs_override
            )
        else:
            raise e


def _run_training_worker(
    cfg: Dict[str, Any],
    run_name: Optional[str] = None,
    image_only_override: bool = False,
    sample_patients: Optional[int] = None,
    max_epochs_override: Optional[int] = None
) -> Dict[str, Any]:
    seed = cfg.get("seed", 42)
    seed_everything(seed)
    
    device_str = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    
    data_cfg = cfg.get("data", {})
    training_cfg = cfg.get("training", {})
    encoder_cfg = cfg.get("encoder", {})
    model_cfg = cfg.get("model", {})
    mil_cfg = cfg.get("mil", {})
    
    encoder_name = encoder_cfg.get("name", "resnet50")
    if run_name is None:
        safe_enc = encoder_name.replace("/", "_").replace(".", "_")
        mode_str = "imgonly" if image_only_override else "multi"
        run_name = f"{safe_enc}_{mode_str}_seed{seed}"
        
    exp_dir = Path(training_cfg.get("exp_dir", "experiments")) / run_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config copy
    with open(exp_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False)
        
    # Build Dataloaders
    batch_size = data_cfg.get("batch_size", 16)
    image_size = data_cfg.get("image_size", 224)
    num_workers = data_cfg.get("num_workers", 4)
    pin_memory = data_cfg.get("pin_memory", True)
    tabular_subset = model_cfg.get("tabular_subset", "full")
    
    train_loader, val_loader, preprocessor = build_dataloaders(
        manifest_path=data_cfg.get("manifest_path", "data/manifest_images.parquet"),
        patients_path=data_cfg.get("patients_path", "data/model_table_patients_clean.parquet"),
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        sample_patients=sample_patients,
        tabular_subset=tabular_subset,
        seed=seed
    )
    
    # Auto-adjust in_tabular_features from preprocessor
    cfg["model"]["in_tabular_features"] = preprocessor.feature_dim
    
    # Build Model
    if image_only_override:
        cfg["model"]["modality_dropout_p"] = 1.0
        use_tabular = False
    else:
        use_tabular = True
        
    model = build_model_from_config(cfg)
    model.to(device)
    
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[Run: {run_name}] Model: {encoder_name} | Params: {param_count:,} | Device: {device}")
    
    # Loss, Optimizer, Scheduler, Scaler
    pos_weight_val = training_cfg.get("pos_weight", 2.8255)
    pos_weight = torch.tensor([pos_weight_val], device=device, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    lr = float(training_cfg.get("lr", 1e-4))
    weight_decay = float(training_cfg.get("weight_decay", 1e-2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    epochs = max_epochs_override if max_epochs_override is not None else training_cfg.get("epochs", 15)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    
    grad_accum_steps = training_cfg.get("grad_accum_steps", 4)
    early_stopping_patience = training_cfg.get("early_stopping_patience", 8)
    mil_method = mil_cfg.get("pooling", "mean")
    
    best_val_auc = -1.0
    patience_counter = 0
    best_metrics = {}
    history = []
    
    metrics_file = exp_dir / "metrics.jsonl"
    if metrics_file.exists():
        metrics_file.unlink()
        
    start_train_time = time.time()
    epoch_times = []
    
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            grad_accum_steps=grad_accum_steps,
            use_tabular=use_tabular
        )
        
        scheduler.step()
        
        val_loss, img_metrics, pat_metrics, pred_data = evaluate_validation(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_tabular=use_tabular,
            mil_method=mil_method
        )
        
        t_epoch = time.time() - t0
        epoch_times.append(t_epoch)
        
        cur_auc = pat_metrics["val_pat_auc"]
        cur_sens95_spec = pat_metrics["val_pat_sens95_specificity"]
        
        log_entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_pat_auc": round(cur_auc, 4),
            "val_pat_auc_ci_lower": round(pat_metrics["val_pat_auc_ci_lower"], 4),
            "val_pat_auc_ci_upper": round(pat_metrics["val_pat_auc_ci_upper"], 4),
            "val_pat_sens95_spec": round(cur_sens95_spec, 4),
            "val_img_auc": round(img_metrics["val_img_auc"], 4),
            "epoch_sec": round(t_epoch, 2),
            "lr": round(optimizer.param_groups[0]["lr"], 6)
        }
        
        history.append(log_entry)
        with open(metrics_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")
            
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Val Pat AUC: {cur_auc:.4f} [{pat_metrics['val_pat_auc_ci_lower']:.4f} - {pat_metrics['val_pat_auc_ci_upper']:.4f}] | "
              f"Sens@95 Spec: {cur_sens95_spec:.4f} | {t_epoch:.1f}s")
              
        # Early stopping on Val Patient AUC
        if cur_auc > best_val_auc:
            best_val_auc = cur_auc
            patience_counter = 0
            best_metrics = copy.deepcopy(log_entry)
            best_metrics.update(pat_metrics)
            best_metrics.update(img_metrics)
            
            # Save best checkpoint
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_pat_auc": cur_auc,
                "config": cfg
            }, exp_dir / "best_checkpoint.pt")
            
            # Save predictions CSVs for the best checkpoint
            mode_label = "image-only" if (not use_tabular) else "multimodal"
            pat_df = pd.DataFrame(pred_data["patient"])
            pat_df["mode"] = mode_label
            pat_df["split"] = "val"
            pat_df["run_name"] = run_name
            pat_df["epoch_of_checkpoint"] = epoch
            pat_df[["patient_id", "y_true", "y_prob", "mode", "split", "run_name", "epoch_of_checkpoint"]].to_csv(
                exp_dir / "val_predictions_patient.csv", index=False
            )
            
            img_df = pd.DataFrame(pred_data["image"])
            img_df["mode"] = mode_label
            img_df["split"] = "val"
            img_df["run_name"] = run_name
            img_df["epoch_of_checkpoint"] = epoch
            img_df[["image_id", "patient_id", "y_true", "y_prob", "mode", "split", "run_name", "epoch_of_checkpoint"]].to_csv(
                exp_dir / "val_predictions_image.csv", index=False
            )
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"[Early Stopping] Triggered at epoch {epoch} (No improvement for {patience_counter} epochs).")
                break
                
    total_train_time = time.time() - start_train_time
    avg_epoch_time = float(np.mean(epoch_times)) if epoch_times else 0.0
    
    summary = {
        "run_name": run_name,
        "encoder_name": encoder_name,
        "param_count": param_count,
        "best_epoch": best_metrics.get("epoch", -1),
        "best_val_pat_auc": best_metrics.get("val_pat_auc", best_val_auc),
        "val_pat_auc_ci_lower": best_metrics.get("val_pat_auc_ci_lower", 0.0),
        "val_pat_auc_ci_upper": best_metrics.get("val_pat_auc_ci_upper", 0.0),
        "val_pat_sens95_spec": best_metrics.get("val_pat_sens95_spec", 0.0),
        "total_time_sec": round(total_train_time, 2),
        "avg_epoch_sec": round(avg_epoch_time, 2),
        "exp_dir": str(exp_dir)
    }
    
    with open(exp_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/resnet50.yaml")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--image_only", action="store_true")
    args = parser.parse_args()
    
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
        
    res = run_training_experiment(cfg, run_name=args.run_name, image_only_override=args.image_only)
    print("\nTraining Finished:", res)

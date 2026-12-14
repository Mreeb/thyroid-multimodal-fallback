"""
STEP 13: Run 17 (Gated Fusion without Modality Dropout) & Run 18 (C1 without TI-RADS)
Evaluates strictly on VALIDATION split (both multimodal and image-only fallback modes),
never touching the frozen test set.
"""

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import (
    TabularPreprocessor,
    ThyroidMultimodalDataset,
    build_dataloaders,
    get_image_transforms,
)
from src.delong_tests import delong_paired_test, holm_bonferroni
from src.models.model import build_model_from_config
from src.train import (
    evaluate_validation,
    run_training_experiment,
    seed_everything,
    train_one_epoch,
)


EXCLUDED_TIRADS_INDICES = [8, 9, 10, 11, 12]
EXCLUDED_TIRADS_NAMES = ["tirads_1", "tirads_2", "tirads_3", "tirads_4", "tirads_5"]


class NoTiradsTabularPreprocessor(TabularPreprocessor):
    """21-dim full clinical preprocessor with ACR TI-RADS dims (indices 8..12) removed -> 16 dims."""

    def __init__(self):
        super().__init__(tabular_subset="full")
        self.tabular_subset = "no_tirads"

    def transform_patient(self, row: pd.Series) -> np.ndarray:
        # Temporarily call parent full transform
        self.tabular_subset = "full"
        full_vec = super().transform_patient(row)
        self.tabular_subset = "no_tirads"
        keep_mask = np.ones(len(full_vec), dtype=bool)
        keep_mask[EXCLUDED_TIRADS_INDICES] = False
        return full_vec[keep_mask]

    @property
    def feature_dim(self) -> int:
        return 16


def load_c1_base_config() -> Dict[str, Any]:
    with open("experiments/multimodal_C1_convnextv2_base_full_gate/config.yaml", "r", encoding="utf-8-sig") as f:
        raw = yaml.safe_load(f)
    cfg = {k.lstrip("\ufeff"): v for k, v in raw.items()}
    cfg["seed"] = 42
    cfg["training"]["exp_dir"] = "runs"
    return cfg


def save_dual_mode_val_csvs(run_dir: Path, model: nn.Module, val_loader: DataLoader, device: torch.device) -> Dict[str, Any]:
    criterion = nn.BCEWithLogitsLoss()
    results = {}
    for mode_key, use_tab in [("multimodal", True), ("fallback", False)]:
        val_loss, img_m, pat_m, pred_data = evaluate_validation(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_tabular=use_tab,
            mil_method="mean",
            n_bootstraps=1000,
        )
        df_pat = pd.DataFrame({
            "patient_id": pred_data["patient"]["patient_id"],
            "probability": pred_data["patient"]["y_prob"],
            "label": pred_data["patient"]["y_true"],
            "split": "val",
        })
        out_csv = run_dir / f"val_predictions_patient_{mode_key}.csv"
        df_pat.to_csv(out_csv, index=False)
        results[mode_key] = {
            "val_loss": float(val_loss),
            "val_pat_auc": float(pat_m["val_pat_auc"]),
            "val_pat_auc_ci_lower": float(pat_m["val_pat_auc_ci_lower"]),
            "val_pat_auc_ci_upper": float(pat_m["val_pat_auc_ci_upper"]),
            "val_pat_ece": float(pat_m["val_pat_ece"]),
            "val_pat_youden_threshold": float(pat_m["val_pat_youden_threshold"]),
            "val_pat_youden_sensitivity": float(pat_m["val_pat_youden_sensitivity"]),
            "val_pat_youden_specificity": float(pat_m["val_pat_youden_specificity"]),
            "val_pat_sens95_threshold": float(pat_m["val_pat_sens95_threshold"]),
            "val_pat_sens95_specificity": float(pat_m["val_pat_sens95_specificity"]),
            "val_img_auc": float(img_m["val_img_auc"]),
            "csv_path": str(out_csv),
        }
    return results


def run_17_gated_nodropout() -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print("STARTING RUN 17: Gated Fusion WITHOUT Modality Dropout (p=0.0)")
    print("=" * 70)
    cfg = load_c1_base_config()
    cfg["model"]["modality_dropout_p"] = 0.0

    run_name = "run17_gated_nodropout"
    run_dir = Path("runs") / run_name
    summary = run_training_experiment(cfg=copy.deepcopy(cfg), run_name=run_name)

    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    _, val_loader, _ = build_dataloaders(
        manifest_path=cfg["data"]["manifest_path"],
        patients_path=cfg["data"]["patients_path"],
        image_size=cfg["data"]["image_size"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"],
        tabular_subset="full",
        seed=42,
    )
    model = build_model_from_config(cfg).to(device)
    ckpt = torch.load(run_dir / "best_checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    dual = save_dual_mode_val_csvs(run_dir, model, val_loader, device)
    summary["dual_mode_val"] = dual
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_18_no_tirads() -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print("STARTING RUN 18: Champion C1 WITHOUT ACR TI-RADS (16 tabular dims)")
    print("=" * 70)
    cfg = load_c1_base_config()
    cfg["model"]["in_tabular_features"] = 16
    cfg["model"]["tabular_subset"] = "no_tirads"
    cfg["model"]["excluded_tirads_indices"] = EXCLUDED_TIRADS_INDICES
    cfg["model"]["excluded_tirads_names"] = EXCLUDED_TIRADS_NAMES

    seed = 42
    seed_everything(seed)
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    run_name = "run18_no_tirads"
    run_dir = Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    data_cfg = cfg["data"]
    training_cfg = cfg["training"]
    manifest_df = pd.read_parquet(data_cfg["manifest_path"])
    patients_df = pd.read_parquet(data_cfg["patients_path"])

    train_pats = patients_df[patients_df["split_final"] == "train"].copy()
    val_pats = patients_df[patients_df["split_final"] == "val"].copy()
    train_manifest = manifest_df[(manifest_df["split_final"] == "train") & (manifest_df["patient_id"].isin(train_pats["patient_id"]))].copy()
    val_manifest = manifest_df[(manifest_df["split_final"] == "val") & (manifest_df["patient_id"].isin(val_pats["patient_id"]))].copy()

    preprocessor = NoTiradsTabularPreprocessor()
    preprocessor.fit(train_pats)
    assert preprocessor.feature_dim == 16

    train_dataset = ThyroidMultimodalDataset(train_manifest, train_pats, preprocessor, get_image_transforms(224, is_train=True))
    val_dataset = ThyroidMultimodalDataset(val_manifest, val_pats, preprocessor, get_image_transforms(224, is_train=False))

    train_loader = DataLoader(train_dataset, batch_size=data_cfg["batch_size"], shuffle=True, num_workers=data_cfg["num_workers"], pin_memory=data_cfg["pin_memory"], drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=data_cfg["batch_size"], shuffle=False, num_workers=data_cfg["num_workers"], pin_memory=data_cfg["pin_memory"], drop_last=False)

    model = build_model_from_config(cfg).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Run: {run_name}] Params: {param_count:,} | Tabular dim: {preprocessor.feature_dim}")

    pos_weight = torch.tensor([float(training_cfg["pos_weight"])], device=device, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training_cfg["lr"]), weight_decay=float(training_cfg["weight_decay"]))
    epochs = int(training_cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    grad_accum_steps = int(training_cfg["grad_accum_steps"])
    early_stopping_patience = int(training_cfg["early_stopping_patience"])

    metrics_file = run_dir / "metrics.jsonl"
    if metrics_file.exists():
        metrics_file.unlink()

    best_val_auc = -1.0
    patience_counter = 0
    best_metrics = {}
    epoch_times = []
    start_train_time = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, grad_accum_steps=grad_accum_steps, use_tabular=True)
        scheduler.step()
        val_loss, img_m, pat_m, _ = evaluate_validation(model, val_loader, criterion, device, use_tabular=True, mil_method="mean")
        t_epoch = time.time() - t0
        epoch_times.append(t_epoch)

        cur_auc = pat_m["val_pat_auc"]
        log_entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_pat_auc": round(cur_auc, 4),
            "val_pat_auc_ci_lower": round(pat_m["val_pat_auc_ci_lower"], 4),
            "val_pat_auc_ci_upper": round(pat_m["val_pat_auc_ci_upper"], 4),
            "val_pat_sens95_spec": round(pat_m["val_pat_sens95_specificity"], 4),
            "val_img_auc": round(img_m["val_img_auc"], 4),
            "epoch_sec": round(t_epoch, 2),
            "lr": round(optimizer.param_groups[0]["lr"], 6),
        }
        with open(metrics_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")

        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Pat AUC: {cur_auc:.4f}")

        if cur_auc > best_val_auc:
            best_val_auc = cur_auc
            patience_counter = 0
            best_metrics = copy.deepcopy(log_entry)
            best_metrics.update(pat_m)
            best_metrics.update(img_m)
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_pat_auc": cur_auc,
                "config": cfg,
            }, run_dir / "best_checkpoint.pt")
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"[Early Stopping] Triggered at epoch {epoch}.")
                break

    total_time = time.time() - start_train_time
    ckpt = torch.load(run_dir / "best_checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    dual = save_dual_mode_val_csvs(run_dir, model, val_loader, device)

    summary = {
        "run_name": run_name,
        "encoder_name": cfg["encoder"]["name"],
        "param_count": param_count,
        "best_epoch": best_metrics.get("epoch", -1),
        "best_val_pat_auc": float(best_metrics.get("val_pat_auc", best_val_auc)),
        "val_pat_auc_ci_lower": float(best_metrics.get("val_pat_auc_ci_lower", 0.0)),
        "val_pat_auc_ci_upper": float(best_metrics.get("val_pat_auc_ci_upper", 0.0)),
        "val_pat_sens95_spec": float(best_metrics.get("val_pat_sens95_spec", 0.0)),
        "total_time_sec": round(total_time, 2),
        "avg_epoch_sec": round(float(np.mean(epoch_times)), 2),
        "exp_dir": str(run_dir),
        "dual_mode_val": dual,
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_delong_contrasts():
    print("\n" + "=" * 70)
    print("RUNNING HOLM-CORRECTED DELONG ABLATION CONTRASTS (VALIDATION)")
    print("=" * 70)
    c1_df = pd.read_csv("experiments/multimodal_C1_convnextv2_base_full_gate/val_predictions_patient.csv")
    c1_df["patient_id"] = c1_df["patient_id"].astype(int)
    c1_mm = c1_df[c1_df["mode"] == "multimodal"].sort_values("patient_id")
    c1_fb = c1_df[c1_df["mode"] == "image-only"].sort_values("patient_id")

    r17_mm = pd.read_csv("runs/run17_gated_nodropout/val_predictions_patient_multimodal.csv").sort_values("patient_id")
    r17_fb = pd.read_csv("runs/run17_gated_nodropout/val_predictions_patient_fallback.csv").sort_values("patient_id")
    r18_mm = pd.read_csv("runs/run18_no_tirads/val_predictions_patient_multimodal.csv").sort_values("patient_id")
    r18_fb = pd.read_csv("runs/run18_no_tirads/val_predictions_patient_fallback.csv").sort_values("patient_id")

    for df in [r17_mm, r17_fb, r18_mm, r18_fb]:
        df["patient_id"] = df["patient_id"].astype(int)
        assert (df["patient_id"].values == c1_mm["patient_id"].values).all()
        assert (df["label"].values == c1_mm["y_true"].values).all()

    y_true = c1_mm["y_true"].values.astype(int)
    contrasts = [
        ("Run 17 (Multimodal) vs C1 (Multimodal)", r17_mm["probability"].values, c1_mm["y_prob"].values),
        ("Run 17 (Fallback) vs C1 (Fallback)", r17_fb["probability"].values, c1_fb["y_prob"].values),
        ("Run 18 (Multimodal) vs C1 (Multimodal)", r18_mm["probability"].values, c1_mm["y_prob"].values),
        ("Run 18 (Fallback) vs C1 (Fallback)", r18_fb["probability"].values, c1_fb["y_prob"].values),
    ]

    raw_results = []
    for name, pa, pb in contrasts:
        auc_a, auc_b, diff, ci_l, ci_u, p_val, z = delong_paired_test(y_true, pa, pb)
        raw_results.append({
            "contrast": name,
            "auc_a": float(auc_a),
            "auc_b": float(auc_b),
            "diff": float(diff),
            "ci_l": float(ci_l),
            "ci_u": float(ci_u),
            "z": float(z),
            "p_val": float(p_val),
        })

    adj_ps = holm_bonferroni([r["p_val"] for r in raw_results])
    for r, padj in zip(raw_results, adj_ps):
        r["p_holm"] = float(padj)
        r["significant_holm_05"] = bool(padj < 0.05)
        print(f"{r['contrast']}: AUC_A={r['auc_a']:.4f}, AUC_B={r['auc_b']:.4f}, diff={r['diff']:+.4f} [{r['ci_l']:+.4f}, {r['ci_u']:+.4f}], Z={r['z']:+.3f}, p_raw={r['p_val']:.4e}, p_holm={r['p_holm']:.4e}")

    with open("runs/step13_delong_results.json", "w", encoding="utf-8") as f:
        json.dump(raw_results, f, indent=2)


if __name__ == "__main__":
    if not (Path("runs/run17_gated_nodropout/summary.json").exists() and Path("runs/run17_gated_nodropout/val_predictions_patient_fallback.csv").exists()):
        s17 = run_17_gated_nodropout()
    else:
        print("Skipping Run 17 (already complete).")
    if not (Path("runs/run18_no_tirads/summary.json").exists() and Path("runs/run18_no_tirads/val_predictions_patient_fallback.csv").exists()):
        s18 = run_18_no_tirads()
    else:
        print("Skipping Run 18 (already complete).")
    run_delong_contrasts()
    print("\nSTEP 13 TRAINING & DELONG COMPLETE!")

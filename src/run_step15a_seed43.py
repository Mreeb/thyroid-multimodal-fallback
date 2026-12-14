"""
STEP 15a: Run 19 — C2 architecture (concat + modality dropout p=0.25) with seed=43.
Evaluates strictly on VALIDATION split (both multimodal and fallback modes),
never touching the frozen test set.
"""

import copy
import json
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import build_dataloaders
from src.delong_tests import delong_paired_test
from src.models.model import build_model_from_config
from src.train import evaluate_validation, run_training_experiment


def main():
    with open("experiments/multimodal_C2_convnextv2_base_full_concat/config.yaml", "r", encoding="utf-8-sig") as f:
        raw = yaml.safe_load(f)
    cfg = {k.lstrip("\ufeff"): v for k, v in raw.items()}
    cfg["seed"] = 43
    cfg["training"]["exp_dir"] = "runs"

    run_name = "run19_c2_seed43"
    run_dir = Path("runs") / run_name
    summary = run_training_experiment(cfg=copy.deepcopy(cfg), run_name=run_name)

    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    _, val_loader, prep = build_dataloaders(
        manifest_path=cfg["data"]["manifest_path"],
        patients_path=cfg["data"]["patients_path"],
        image_size=cfg["data"]["image_size"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"],
        tabular_subset="full",
        seed=43,
    )
    cfg["model"]["in_tabular_features"] = prep.feature_dim
    model = build_model_from_config(cfg).to(device)
    ckpt = torch.load(run_dir / "best_checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    criterion = nn.BCEWithLogitsLoss()
    dual = {}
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
        dual[mode_key] = {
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

    summary["dual_mode_val"] = dual

    # DeLong comparison vs C2 (seed 42)
    c2_df = pd.read_csv("experiments/multimodal_C2_convnextv2_base_full_concat/val_predictions_patient.csv")
    c2_df["patient_id"] = c2_df["patient_id"].astype(int)
    delong_vs_c2 = {}
    for mode_key, c2_mode in [("multimodal", "multimodal"), ("fallback", "image-only")]:
        c2_sub = c2_df[c2_df["mode"] == c2_mode].sort_values("patient_id")
        r19_sub = pd.read_csv(run_dir / f"val_predictions_patient_{mode_key}.csv").sort_values("patient_id")
        r19_sub["patient_id"] = r19_sub["patient_id"].astype(int)
        assert (r19_sub["patient_id"].values == c2_sub["patient_id"].values).all()
        auc_a, auc_b, diff, ci_l, ci_u, p_val, z = delong_paired_test(
            c2_sub["y_true"].values.astype(int),
            r19_sub["probability"].values,
            c2_sub["y_prob"].values,
        )
        delong_vs_c2[mode_key] = {
            "auc_run19": float(auc_a),
            "auc_c2_seed42": float(auc_b),
            "diff": float(diff),
            "ci_l": float(ci_l),
            "ci_u": float(ci_u),
            "z": float(z),
            "p_val": float(p_val),
        }
    summary["delong_vs_c2_seed42"] = delong_vs_c2

    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== RUN 19 COMPLETE ===")
    print("Multimodal:", dual["multimodal"])
    print("Fallback:  ", dual["fallback"])
    print("DeLong vs C2 (seed 42):", delong_vs_c2)


if __name__ == "__main__":
    main()

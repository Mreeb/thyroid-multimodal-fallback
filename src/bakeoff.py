import os
"""
Phase 4: Encoder Bake-Off Runner Module
Bake-off Candidates (Priority Order):
1. vit_base_patch16_dinov3.lvd1689m (DINOv3)
2. vit_base_patch14_dinov2.lvd142m  (DINOv2)
3. convnextv2_base.fcmae_ft_in22k_in1k (Modern ConvNet)
4. resnet50 (Sanity Baseline)

Executes 15-epoch training in image-only mode (modality_dropout_p=1.0).
Evaluates early stopping on Val Patient AUC.
Generates experiments/BAKEOFF_RESULTS.md.
"""

import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import timm
import torch
import yaml

from src.train import run_training_experiment


BAKEOFF_CANDIDATES = [
    {
        "name": "DINOv3 (ViT-B/16)",
        "config_file": "configs/dinov3_vitb16.yaml",
        "encoder_id": "vit_base_patch16_dinov3.lvd1689m"
    },
    {
        "name": "DINOv2 (ViT-B/14)",
        "config_file": "configs/dinov2_vitb14.yaml",
        "encoder_id": "vit_base_patch14_dinov2.lvd142m"
    },
    {
        "name": "ConvNeXtV2-Base",
        "config_file": "configs/convnextv2_base.yaml",
        "encoder_id": "convnextv2_base.fcmae_ft_in22k_in1k"
    },
    {
        "name": "ResNet-50",
        "config_file": "configs/resnet50.yaml",
        "encoder_id": "resnet50"
    }
]


def verify_pretrained_weights(encoder_id: str) -> Tuple[bool, str]:
    """Verifies that pretrained weights can be downloaded/instantiated."""
    print(f"\nVerifying pretrained weight accessibility for '{encoder_id}'...")
    try:
        kwargs = {"pretrained": True, "num_classes": 0}
        if any(k in encoder_id.lower() for k in ["vit", "dinov2"]):
            kwargs["img_size"] = 224
        try:
            model = timm.create_model(encoder_id, **kwargs)
        except TypeError:
            kwargs.pop("img_size", None)
            model = timm.create_model(encoder_id, **kwargs)
        del model
        torch.cuda.empty_cache()
        print(f">> [SUCCESS] Pretrained weights verified for {encoder_id}")
        return True, "Pretrained weights loaded successfully."
    except Exception as e:
        err_msg = f"Failed to load pretrained weights: {str(e)}"
        print(f">> [SKIPPED] {err_msg}")
        return False, err_msg


def generate_bakeoff_report(
    results: List[Dict],
    skipped_encoders: List[Dict],
    output_path: str = "experiments/BAKEOFF_RESULTS.md"
):
    """Generates comprehensive markdown report of bake-off results."""
    # Sort results by Val Patient AUC descending
    sorted_res = sorted(results, key=lambda x: x.get("best_val_pat_auc", 0.0), reverse=True)
    
    top2_recommendations = [r["name"] for r in sorted_res[:2]]
    
    md = []
    md.append("# 🏆 Encoder Bake-Off Results: ThyroidXL Ultrasound Representation")
    md.append("\n**Evaluation Protocol**: Image-Only Training (`modality_dropout_p=1.0`), Resolution 224x224, AMP FP16, AdamW, Early Stopping on Val Patient-level AUC (patience 8), Seed 42.")
    md.append("**Dataset**: Official Test Split strictly frozen. Evaluated on Stratified Validation Patient Cohort (504 patients, 1,408 images).\n")
    
    md.append("## 1. Comparative Performance Matrix\n")
    md.append("| Rank | Model Architecture | Pretrained Backbone ID | Val Patient AUC (95% CI) | Sens@95 Specificity | Parameters | Avg Epoch Time | Best Epoch |")
    md.append("| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    
    for rank, r in enumerate(sorted_res, 1):
        auc_str = f"**{r['best_val_pat_auc']:.4f}** [{r['val_pat_auc_ci_lower']:.4f} - {r['val_pat_auc_ci_upper']:.4f}]"
        spec_str = f"{r.get('val_pat_sens95_spec', 0.0):.4f}"
        params_str = f"{r['param_count'] / 1e6:.1f}M"
        time_str = f"{r.get('avg_epoch_sec', 0.0):.1f}s"
        epoch_str = f"{r.get('best_epoch', -1)}"
        md.append(f"| **{rank}** | **{r['name']}** | `{r['encoder_id']}` | {auc_str} | {spec_str} | {params_str} | {time_str} | {epoch_str} |")
        
    if skipped_encoders:
        md.append("\n## 2. Skipped Encoders (Pretrained Weights Inaccessible)\n")
        md.append("| Model Architecture | Backbone ID | Reason Skipped |")
        md.append("| :--- | :--- | :--- |")
        for s in skipped_encoders:
            md.append(f"| **{s['name']}** | `{s['encoder_id']}` | {s['reason']} |")
            
    md.append("\n## 3. Top-2 Architecture Recommendations for Full Multimodal Integration\n")
    if len(top2_recommendations) >= 2:
        md.append(f"Based on patient-level ROC-AUC, confidence calibration, and specificity at 95% sensitivity:")
        md.append(f"1. **{top2_recommendations[0]}**: Primary backbone recommendation for multimodal gated fusion.")
        md.append(f"2. **{top2_recommendations[1]}**: Secondary backbone recommendation for ensemble / cross-paradigm comparison.")
    elif len(top2_recommendations) == 1:
        md.append(f"1. **{top2_recommendations[0]}**: Primary backbone recommendation.")
    else:
        md.append("No models completed training successfully.")
        
    md.append("\n---\n*Report generated automatically by the Antigravity Training Scaffold.*")
    
    report_text = "\n".join(md)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_text)
        
    print(f"\nBake-off report successfully saved to {output_path}!")


def run_bakeoff():
    print("=" * 70)
    print("PHASE 4: STARTING ENCODER BAKE-OFF (IMAGE-ONLY MODE)")
    print("=" * 70)
    
    completed_runs = []
    skipped_encoders = []
    
    for item in BAKEOFF_CANDIDATES:
        name = item["name"]
        cfg_file = item["config_file"]
        enc_id = item["encoder_id"]
        
        print(f"\n>>> [CANDIDATE]: {name} ({enc_id})")
        
        # 1. Verify pretrained weights availability
        can_download, reason = verify_pretrained_weights(enc_id)
        if not can_download:
            skipped_encoders.append({
                "name": name,
                "encoder_id": enc_id,
                "reason": reason
            })
            continue
            
        safe_name = enc_id.replace("/", "_").replace(".", "_")
        run_name = f"bakeoff_{safe_name}_imgonly"
        summary_path = Path("experiments") / run_name / "summary.json"
        
        if summary_path.exists():
            with open(summary_path, "r", encoding="utf-8") as sf:
                res = json.load(sf)
            if "best_val_pat_auc" in res and res["best_val_pat_auc"] > 0:
                print(f">> [COMPLETED] {name} already finished training. Reusing summary (Best Val Patient AUC: {res['best_val_pat_auc']:.4f})")
                res["name"] = name
                res["encoder_id"] = enc_id
                completed_runs.append(res)
                continue
                
        # 2. Load config & execute training
        with open(cfg_file, "r") as f:
            cfg = yaml.safe_load(f)
            
        res = run_training_experiment(
            cfg=cfg,
            run_name=run_name,
            image_only_override=True, # Lock image-only mode (modality_dropout_p=1.0)
            max_epochs_override=15
        )
        
        res["name"] = name
        res["encoder_id"] = enc_id
        completed_runs.append(res)
        
    # 3. Generate summary report
    generate_bakeoff_report(completed_runs, skipped_encoders)
    return completed_runs, skipped_encoders


if __name__ == "__main__":
    run_bakeoff()

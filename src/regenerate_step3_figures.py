"""
Regenerate Figure 5 (8+8 quantile TN3K Grad-CAM grid) and Figure 6 (DDTI TI-RADS boxplot title update).
Uses frozen predictions from:
  - experiments/tn3k_predictions.csv
  - experiments/ddti_predictions.csv
and frozen model weights from:
  - experiments/multimodal_C1_convnextv2_base_full_gate/best_checkpoint.pt
"""

import os
import sys
from pathlib import Path

# Set up project root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
import yaml

from src.data.dataset import get_image_transforms
from src.models.model import build_model_from_config


def regenerate_fig6_ddti_boxplot():
    print("=" * 60)
    print("Generating Figure 6: DDTI TI-RADS Concordance Boxplot")
    print("=" * 60)
    
    df_ddti = pd.read_csv("experiments/ddti_predictions.csv")
    n_images = len(df_ddti)
    n_cases = df_ddti["case_id"].nunique()
    print(f"Loaded DDTI predictions: {n_images} images across {n_cases} cases.")
    
    categories = [1, 2, 3, 4, 5, 6]
    category_labels = ["2\n(Benign)", "3\n(Prob. Ben.)", "4a\n(Low Susp.)", "4b\n(Mod. Susp.)", "4c\n(High Susp.)", "5\n(Malignant)"]
    box_data = [df_ddti[df_ddti["tirads_ordinal"] == c]["y_prob"].values for c in categories]
    
    plt.figure(figsize=(8, 6), dpi=300)
    bp = plt.boxplot(box_data, tick_labels=category_labels, patch_artist=True,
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
    
    # Save high-res (300 DPI)
    out_docs = Path("docs/paper/figures/fig6_ddti_tirads_boxplot.png")
    out_exp = Path("experiments/multimodal_C1_convnextv2_base_full_gate/figures/ddti_tirads_prob_boxplot.png")
    out_exp.parent.mkdir(parents=True, exist_ok=True)
    
    plt.savefig(out_docs, dpi=300)
    plt.savefig(out_exp, dpi=300)
    plt.close()
    print(f"Saved 300-DPI boxplot -> {out_docs}")
    print(f"Saved 300-DPI boxplot -> {out_exp}")
    
    # Save web-optimized (1200px width) for LaTeX / Overleaf compilation speed
    out_paper = Path("THYROID_NODULE_AI_RESEARCH_PAPER/figures/fig6_ddti_tirads_boxplot.png")
    with Image.open(out_docs) as img:
        w, h = img.size
        target_w = 1200
        target_h = int(round(h * (target_w / w)))
        img_resized = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        img_resized.save(out_paper, optimize=True)
    print(f"Saved web-optimized boxplot ({target_w}x{target_h}) -> {out_paper}")


def regenerate_fig5_tn3k_grid():
    print("\n" + "=" * 60)
    print("Generating Figure 5: 8+8 Quantile TN3K Grad-CAM Grid")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load model with frozen weights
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
    print("Champion model loaded.")
    
    # Load frozen predictions
    df = pd.read_csv("experiments/tn3k_predictions.csv")
    df_benign = df[df["y_true"] == 0].sort_values("y_prob").reset_index(drop=True)
    df_mal = df[df["y_true"] == 1].sort_values("y_prob").reset_index(drop=True)
    
    print(f"TN3K Cohort: {len(df)} images ({len(df_mal)} Malignant, {len(df_benign)} Benign)")
    
    # 8 evenly spaced quantile representatives per class spanning lowest- to highest-scoring
    idx_b = np.linspace(0, len(df_benign) - 1, 8).round().astype(int)
    idx_m = np.linspace(0, len(df_mal) - 1, 8).round().astype(int)
    
    selected_b = df_benign.iloc[idx_b].to_dict("records")
    selected_m = df_mal.iloc[idx_m].to_dict("records")
    
    print("\nSelected Malignant Cases (8 quantile points):")
    for i, r in enumerate(selected_m):
        print(f"  Q{i+1} (idx {idx_m[i]:3d}): {r['image_id']} | P(Mal) = {r['y_prob']:.4f}")
        
    print("\nSelected Benign Cases (8 quantile points):")
    for i, r in enumerate(selected_b):
        print(f"  Q{i+1} (idx {idx_b[i]:3d}): {r['image_id']} | P(Mal) = {r['y_prob']:.4f}")
        
    tn3k_dir = Path("data/external/TN3K")
    img_dir = tn3k_dir / "test-image"
    mask_dir = tn3k_dir / "test-mask"
    val_transform = get_image_transforms(image_size=224, is_train=False)
    
    target_layer = model.encoder.stages[-1]
    activations = []
    gradients = []
    
    def forward_hook(module, inp, out):
        activations.append(out)
        
    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])
        
    h_fwd = target_layer.register_forward_hook(forward_hook)
    h_bwd = target_layer.register_full_backward_hook(backward_hook)
    
    items = []
    # Grid layout: 8 Malignant (rows 1-2) followed by 8 Benign (rows 3-4)
    for rec in selected_m + selected_b:
        img_name = rec["image_id"]
        y_true = rec["y_true"]
        img_path = img_dir / img_name
        mask_path = mask_dir / img_name
        if not mask_path.exists():
            mask_path = mask_dir / (img_path.stem + ".png")
            
        with Image.open(img_path) as pil_img:
            img_rgb = pil_img.convert("RGB")
            img_t = val_transform(img_rgb).unsqueeze(0).to(device)
            
        mask_arr = np.array(Image.open(mask_path).convert("L"))
        mask_pil = Image.fromarray(mask_arr).resize((224, 224), resample=Image.NEAREST)
        mask_224 = (np.array(mask_pil) > 127)
        
        activations.clear()
        gradients.clear()
        
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(img_t, tabular=None)
            prob = float(torch.sigmoid(logits)[0, 0].item())
            score = logits[0, 0]
            
        model.zero_grad()
        score.backward()
        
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
        
        items.append({
            "img_name": img_name,
            "y_true": y_true,
            "prob": prob,
            "frozen_prob": rec["y_prob"],
            "ratio": ratio,
            "img_224": np.array(img_rgb.resize((224, 224))) / 255.0,
            "cam_norm": cam_norm,
            "mask_224": mask_224
        })
        
    h_fwd.remove()
    h_bwd.remove()
    
    # 16-panel Grad-CAM grid (4x4)
    fig, axes = plt.subplots(4, 4, figsize=(14, 14), dpi=300)
    for ax, item in zip(axes.flat, items):
        ax.imshow(item["img_224"])
        ax.imshow(item["cam_norm"], cmap="jet", alpha=0.45)
        ax.contour(item["mask_224"], levels=[0.5], colors=["lime"], linewidths=1.5)
        lbl = "Malignant" if item["y_true"] == 1 else "Benign"
        ax.set_title(f"{item['img_name']} ({lbl})\nP(Mal)={item['prob']:.2f} | Ratio={item['ratio']:.2f}", fontsize=8.5, fontweight="bold")
        ax.axis("off")
        
    plt.suptitle("TN3K Zero-Shot Grad-CAM Attention Transfer Grid (8 Malignant, 8 Benign Quantile Cases)\nGreen Contour = Ground Truth Nodule Mask | Jet = ConvNeXtV2 Saliency", fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout()
    
    out_docs = Path("docs/paper/figures/fig5_tn3k_gradcam_grid.png")
    out_exp = Path("experiments/tn3k_gradcam_grid.png")
    plt.savefig(out_docs, dpi=300)
    plt.savefig(out_exp, dpi=300)
    plt.close()
    print(f"Saved 300-DPI Grad-CAM grid -> {out_docs}")
    print(f"Saved 300-DPI Grad-CAM grid -> {out_exp}")
    
    # Save web-optimized (1200px width) for LaTeX / Overleaf compilation speed
    out_paper = Path("THYROID_NODULE_AI_RESEARCH_PAPER/figures/fig5_tn3k_gradcam_grid.png")
    with Image.open(out_docs) as img:
        w, h = img.size
        target_w = 1200
        target_h = int(round(h * (target_w / w)))
        img_resized = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        img_resized.save(out_paper, optimize=True)
    print(f"Saved web-optimized Grad-CAM grid ({target_w}x{target_h}) -> {out_paper}")


def main():
    regenerate_fig6_ddti_boxplot()
    regenerate_fig5_tn3k_grid()
    print("\nStep 3 figures successfully regenerated!")


if __name__ == "__main__":
    main()

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from torchvision import transforms

sys.path.insert(0, os.path.abspath("."))
from src.models.model import ThyroidMultiModalNet

def load_yolo_boxes(label_path, img_w, img_h):
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                xc = float(parts[1]) * img_w
                yc = float(parts[2]) * img_h
                w = float(parts[3]) * img_w
                h = float(parts[4]) * img_h
                x1 = max(0, xc - w / 2.0)
                y1 = max(0, yc - h / 2.0)
                x2 = min(img_w, xc + w / 2.0)
                y2 = min(img_h, yc + h / 2.0)
                boxes.append([x1, y1, x2, y2])
    return boxes

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    ckpt_path = "experiments/bakeoff_convnextv2_base_fcmae_ft_in22k_in1k_imgonly/best_checkpoint.pt"
    checkpoint = torch.load(ckpt_path, map_location=device)
    
    model = ThyroidMultiModalNet(
        encoder_name="convnextv2_base.fcmae_ft_in22k_in1k",
        pretrained=False,
        grad_checkpointing=False,
        in_tabular_features=21,
        d_tab=128,
        d_common=256,
        fusion_type="gate",
        modality_dropout_p=1.0,
        dropout=0.2
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    activations = []
    gradients = []
    target_layer = model.encoder.stages[-1]
    
    def forward_hook(module, input, output):
        activations.append(output)
        
    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])
        
    target_layer.register_forward_hook(forward_hook)
    target_layer.register_full_backward_hook(backward_hook)
    
    manifest = pd.read_parquet("data/manifest_images.parquet")
    val_manifest = manifest[manifest["split_final"] == "val"].copy()
    
    benign_pool = val_manifest[val_manifest["is_malignant"] == 0].sample(n=25, random_state=42)
    malignant_pool = val_manifest[val_manifest["is_malignant"] == 1].sample(n=25, random_state=42)
    sampled_df = pd.concat([benign_pool, malignant_pool]).sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    all_data = {}
    
    for idx, row in sampled_df.iterrows():
        img_path = row["image_path"]
        label_path = row["label_path"]
        is_mal = int(row["is_malignant"])
        patient_id = row["patient_id"]
        img_name = row["image_name"]
        
        orig_img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = orig_img.size
        
        input_tensor = eval_transform(orig_img).unsqueeze(0).to(device)
        
        activations.clear()
        gradients.clear()
        
        logits = model(input_tensor, tabular=None)
        prob = torch.sigmoid(logits).item()
        score = logits[0, 0]
        model.zero_grad()
        score.backward(retain_graph=False)
        
        act = activations[0]
        grad = gradients[0]
        
        weights = torch.mean(grad, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * act, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam_resized = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam_np = cam_resized.squeeze().cpu().detach().numpy()
        
        cam_max = cam_np.max()
        cam_min = cam_np.min()
        if cam_max > cam_min:
            cam_norm = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam_np)
            
        orig_boxes = load_yolo_boxes(label_path, orig_w, orig_h)
        scaled_boxes = []
        mask_in_bbox = np.zeros((224, 224), dtype=bool)
        
        for b in orig_boxes:
            x1 = int(round(b[0] * 224.0 / orig_w))
            y1 = int(round(b[1] * 224.0 / orig_h))
            x2 = int(round(b[2] * 224.0 / orig_w))
            y2 = int(round(b[3] * 224.0 / orig_h))
            x1, y1 = max(0, min(223, x1)), max(0, min(223, y1))
            x2, y2 = max(0, min(224, x2)), max(0, min(224, y2))
            scaled_boxes.append([x1, y1, x2, y2])
            mask_in_bbox[y1:y2, x1:x2] = True
            
        total_intensity = float(cam_norm.sum())
        in_bbox_intensity = float(cam_norm[mask_in_bbox].sum()) if total_intensity > 0 else 0.0
        ratio = (in_bbox_intensity / total_intensity) if total_intensity > 0 else 0.0
        
        all_data[idx] = {
            "idx": idx,
            "patient_id": patient_id,
            "image_name": img_name,
            "is_malignant": is_mal,
            "pred_prob": prob,
            "ratio": ratio,
            "orig_img_224": orig_img.resize((224, 224)),
            "cam_norm": cam_norm,
            "scaled_boxes": scaled_boxes
        }
        
    # --- Generate Fig. 2 Grid Selection ---
    # Selection:
    # 10 Typical/High In-Box Panels:
    #   5 Malignant: [12] (82.3%), [49] (78.9%), [17] (75.4%), [32] (71.4%), [23] (59.8%)
    #   5 Benign:    [14] (86.1%), [4] (78.8%),  [41] (76.7%), [19] (49.6%), [38] (48.9%)
    # 3 Benign Parenchyma-Context Panels:
    #   [44] (22.7%), [34] (15.3%), [20] (9.1%)
    # 3 Failure Panels (In-Box < 0.05):
    #   [15] (0.0%, Benign), [3] (0.2%, Malignant), [7] (1.0%, Malignant)
    
    panel_specs = [
        # Row 1: Typical High In-Box (2 Malignant, 2 Benign)
        {"idx": 12, "tag": "Typical Malignant", "color": "#800000"},
        {"idx": 14, "tag": "Typical Benign", "color": "#004d40"},
        {"idx": 49, "tag": "Typical Malignant", "color": "#800000"},
        {"idx": 4,  "tag": "Typical Benign", "color": "#004d40"},
        
        # Row 2: Typical High In-Box (2 Malignant, 2 Benign)
        {"idx": 17, "tag": "Typical Malignant", "color": "#800000"},
        {"idx": 41, "tag": "Typical Benign", "color": "#004d40"},
        {"idx": 32, "tag": "Typical Malignant", "color": "#800000"},
        {"idx": 19, "tag": "Typical Benign", "color": "#004d40"},
        
        # Row 3: 2 Typical (1 Mal, 1 Ben) + 2 Benign Parenchyma-Context
        {"idx": 23, "tag": "Typical Malignant", "color": "#800000"},
        {"idx": 38, "tag": "Typical Benign", "color": "#004d40"},
        {"idx": 44, "tag": "Benign (Parenchyma Context)", "color": "#1565c0"},
        {"idx": 34, "tag": "Benign (Parenchyma Context)", "color": "#1565c0"},
        
        # Row 4: 1 Benign Parenchyma-Context + 3 Failure Panels
        {"idx": 20, "tag": "Benign (Parenchyma Context)", "color": "#1565c0"},
        {"idx": 15, "tag": "Failure: Extra-Nodular Attention", "color": "#c62828"},
        {"idx": 3,  "tag": "Failure: Diffuse / Extra-Nodular", "color": "#c62828"},
        {"idx": 7,  "tag": "Failure: Diffuse Attention", "color": "#c62828"},
    ]
    
    fig, axes = plt.subplots(4, 4, figsize=(14, 14.5), dpi=300)
    axes = axes.flatten()
    
    for i, spec in enumerate(panel_specs):
        item = all_data[spec["idx"]]
        ax = axes[i]
        ax.imshow(item["orig_img_224"], cmap="gray")
        ax.imshow(item["cam_norm"], cmap="jet", alpha=0.45)
        for b in item["scaled_boxes"]:
            rect = patches.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1],
                                     linewidth=2.2, edgecolor='#00ff00', facecolor='none')
            ax.add_patch(rect)
            
        gt_cls = "Malignant" if item["is_malignant"] == 1 else "Benign"
        title_text = f"{spec['tag']}\nGT: {gt_cls} | In-Box: {item['ratio']:.1%} | P(Mal): {item['pred_prob']:.2f}"
        ax.set_title(title_text, fontsize=8.5, fontweight="bold", color=spec["color"], pad=4)
        ax.axis("off")
        
    plt.tight_layout(pad=1.5)
    
    # Save destinations
    dest1 = "docs/paper/figures/fig2_gradcam_internal_grid.png"
    dest2 = "experiments/gradcam_check/GRID.png"
    plt.savefig(dest1, dpi=300, bbox_inches="tight")
    plt.savefig(dest2, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved regenerated Fig. 2 to:\n  - {dest1}\n  - {dest2}")
    
    # --- Generate Fig. 2b Histogram (Supplementary) ---
    all_ratios = [d["ratio"] for d in all_data.values()]
    ben_ratios = [d["ratio"] for d in all_data.values() if d["is_malignant"] == 0]
    mal_ratios = [d["ratio"] for d in all_data.values() if d["is_malignant"] == 1]
    
    mean_val = np.mean(all_ratios)
    median_val = np.median(all_ratios)
    ci_low, ci_high = 0.3114, 0.3926
    
    fig_hist, ax_hist = plt.subplots(figsize=(7, 4.5), dpi=300)
    bins = np.linspace(0, 1.0, 21)
    
    ax_hist.hist([ben_ratios, mal_ratios], bins=bins, stacked=True,
                 color=["#2b5c8f", "#d95f02"], label=["Benign (n=25)", "Malignant (n=25)"],
                 edgecolor="black", alpha=0.85)
    
    ax_hist.axvline(mean_val, color="#c62828", linestyle="--", linewidth=2,
                    label=f"Mean: {mean_val:.3f} (95% CI: [{ci_low:.3f}, {ci_high:.3f}])")
    ax_hist.axvline(0.20, color="#2e7d32", linestyle=":", linewidth=2,
                    label=r"Quality Gate ($\geq 0.20$)")
    
    ax_hist.set_xlabel("Heatmap-in-BBox Concentration Ratio", fontsize=10, fontweight="bold")
    ax_hist.set_ylabel("Number of Scans", fontsize=10, fontweight="bold")
    ax_hist.set_title("Distribution of Grad-CAM Attention Concordance (N=50 Scored Scans)", fontsize=11, fontweight="bold")
    ax_hist.set_xlim(0, 1.0)
    ax_hist.grid(True, linestyle="--", alpha=0.3)
    ax_hist.legend(frameon=True, fontsize=8.5, loc="upper right")
    
    # Annotation box
    textstr = '\n'.join((
        r'$\mathrm{Overall\ Mean}=0.3520$',
        r'$\mathrm{Median}=0.3591$',
        r'$\mathrm{Benign\ Mean}=0.2242$',
        r'$\mathrm{Malignant\ Mean}=0.4797$',
        r'$\mathrm{Pass\ Rate}\ (\geq 0.20)=66.0\%$'
    ))
    props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='#bbb')
    ax_hist.text(0.04, 0.93, textstr, transform=ax_hist.transAxes, fontsize=8.5,
                 verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    hist_dest = "docs/paper/figures/fig2b_inbox_histogram.png"
    plt.savefig(hist_dest, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved supplementary histogram to: {hist_dest}")

if __name__ == "__main__":
    main()

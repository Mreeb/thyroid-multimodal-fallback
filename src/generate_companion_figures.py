import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import shutil

sys.path.insert(0, os.path.abspath("."))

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

def generate_fig2_companions():
    print("Generating Figure 2 companion images (Original & Ground Truth)...")
    manifest = pd.read_parquet("data/manifest_images.parquet")
    val_manifest = manifest[manifest["split_final"] == "val"].copy()
    
    benign_pool = val_manifest[val_manifest["is_malignant"] == 0].sample(n=25, random_state=42)
    malignant_pool = val_manifest[val_manifest["is_malignant"] == 1].sample(n=25, random_state=42)
    sampled_df = pd.concat([benign_pool, malignant_pool]).sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    all_data = {}
    for idx, row in sampled_df.iterrows():
        img_path = row["image_path"]
        label_path = row["label_path"]
        is_mal = int(row["is_malignant"])
        patient_id = row["patient_id"]
        img_name = row["image_name"]
        
        orig_img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = orig_img.size
        
        orig_boxes = load_yolo_boxes(label_path, orig_w, orig_h)
        scaled_boxes = []
        for b in orig_boxes:
            x1 = int(round(b[0] * 224.0 / orig_w))
            y1 = int(round(b[1] * 224.0 / orig_h))
            x2 = int(round(b[2] * 224.0 / orig_w))
            y2 = int(round(b[3] * 224.0 / orig_h))
            x1, y1 = max(0, min(223, x1)), max(0, min(223, y1))
            x2, y2 = max(0, min(224, x2)), max(0, min(224, y2))
            scaled_boxes.append([x1, y1, x2, y2])
            
        all_data[idx] = {
            "idx": idx,
            "patient_id": patient_id,
            "image_name": img_name,
            "is_malignant": is_mal,
            "orig_img_224": orig_img.resize((224, 224)),
            "scaled_boxes": scaled_boxes
        }
        
    panel_specs = [
        {"idx": 12, "tag": "Typical Malignant", "color": "#800000"},
        {"idx": 14, "tag": "Typical Benign", "color": "#004d40"},
        {"idx": 49, "tag": "Typical Malignant", "color": "#800000"},
        {"idx": 4,  "tag": "Typical Benign", "color": "#004d40"},
        {"idx": 17, "tag": "Typical Malignant", "color": "#800000"},
        {"idx": 41, "tag": "Typical Benign", "color": "#004d40"},
        {"idx": 32, "tag": "Typical Malignant", "color": "#800000"},
        {"idx": 19, "tag": "Typical Benign", "color": "#004d40"},
        {"idx": 23, "tag": "Typical Malignant", "color": "#800000"},
        {"idx": 38, "tag": "Typical Benign", "color": "#004d40"},
        {"idx": 44, "tag": "Benign (Parenchyma Context)", "color": "#1565c0"},
        {"idx": 34, "tag": "Benign (Parenchyma Context)", "color": "#1565c0"},
        {"idx": 20, "tag": "Benign (Parenchyma Context)", "color": "#1565c0"},
        {"idx": 15, "tag": "Failure: Extra-Nodular", "color": "#c62828"},
        {"idx": 3,  "tag": "Failure: Diffuse / Extra-Nodular", "color": "#c62828"},
        {"idx": 7,  "tag": "Failure: Diffuse Attention", "color": "#c62828"},
    ]
    
    # 1. Image 1: Fig 2 Original Images (Clean B-mode ultrasound, no annotations)
    fig_orig, axes_orig = plt.subplots(4, 4, figsize=(14, 14.5), dpi=300)
    for i, spec in enumerate(panel_specs):
        item = all_data[spec["idx"]]
        ax = axes_orig.flat[i]
        ax.imshow(item["orig_img_224"], cmap="gray")
        gt_cls = "Malignant" if item["is_malignant"] == 1 else "Benign"
        title_text = f"{spec['tag']}\nGT: {gt_cls} | Original Ultrasound"
        ax.set_title(title_text, fontsize=8.5, fontweight="bold", color=spec["color"], pad=4)
        ax.axis("off")
    plt.suptitle("ThyroidXL Validation Set: 16 Original B-Mode Ultrasound Scans (Corresponding to Fig. 2)", 
                 fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout(pad=1.5)
    p_orig2 = Path("docs/paper/figures/fig2_original_grid.png")
    plt.savefig(p_orig2, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p_orig2}")
    
    # 2. Image 2: Fig 2 Ground Truth (B-mode ultrasound + Green Radiologist Bounding Box)
    fig_gt, axes_gt = plt.subplots(4, 4, figsize=(14, 14.5), dpi=300)
    for i, spec in enumerate(panel_specs):
        item = all_data[spec["idx"]]
        ax = axes_gt.flat[i]
        ax.imshow(item["orig_img_224"], cmap="gray")
        for b in item["scaled_boxes"]:
            rect = patches.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1],
                                     linewidth=2.2, edgecolor='#00ff00', facecolor='none')
            ax.add_patch(rect)
        gt_cls = "Malignant" if item["is_malignant"] == 1 else "Benign"
        title_text = f"{spec['tag']}\nGT: {gt_cls} | Radiologist BBox (Green)"
        ax.set_title(title_text, fontsize=8.5, fontweight="bold", color=spec["color"], pad=4)
        ax.axis("off")
    plt.suptitle("ThyroidXL Validation Set: 16 Ultrasound Scans with Ground Truth Radiologist Bounding Boxes", 
                 fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout(pad=1.5)
    p_gt2 = Path("docs/paper/figures/fig2_ground_truth_grid.png")
    plt.savefig(p_gt2, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p_gt2}")

def generate_fig5_companions():
    print("Generating Figure 5 companion images (Original & Ground Truth)...")
    tn3k_dir = Path("data/external/TN3K")
    label_path = tn3k_dir / "label4test.csv"
    img_dir = tn3k_dir / "test-image"
    mask_dir = tn3k_dir / "test-mask"
    
    labels_df = pd.read_csv(label_path, header=None, names=["image_name", "label"])
    
    # Load first 16 images matching Fig 5 exactly
    tn3k_items = []
    for idx in range(16):
        row = labels_df.iloc[idx]
        img_name = row["image_name"]
        y_true = int(row["label"])
        
        img_path = img_dir / img_name
        mask_path = mask_dir / img_name
        if not mask_path.exists():
            mask_path = mask_dir / (img_path.stem + ".png")
            
        img_pil = Image.open(img_path).convert("RGB")
        mask_pil = Image.open(mask_path).convert("L")
        
        img_224 = np.array(img_pil.resize((224, 224), Image.BILINEAR))
        mask_224 = np.array(mask_pil.resize((224, 224), Image.NEAREST)) > 127
        
        tn3k_items.append({
            "img_name": img_name,
            "y_true": y_true,
            "img_224": img_224,
            "mask_224": mask_224
        })
        
    # 3. Image 3: Fig 5 Original Images (Clean B-mode ultrasound, no annotations)
    fig_orig, axes_orig = plt.subplots(4, 4, figsize=(14, 14), dpi=300)
    for ax, item in zip(axes_orig.flat, tn3k_items):
        ax.imshow(item["img_224"])
        lbl = "Malignant" if item["y_true"] == 1 else "Benign"
        ax.set_title(f"{item['img_name']} ({lbl})\nRaw Ultrasound Image", fontsize=8.5, fontweight="bold")
        ax.axis("off")
    plt.suptitle("TN3K External Benchmark: 16 Original B-Mode Ultrasound Scans (Corresponding to Fig. 5)", 
                 fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout()
    p_orig5 = Path("docs/paper/figures/fig5_original_grid.png")
    plt.savefig(p_orig5, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p_orig5}")
    
    # 4. Image 4: Fig 5 Ground Truth (B-mode ultrasound + Green Radiologist Mask Contour)
    fig_gt, axes_gt = plt.subplots(4, 4, figsize=(14, 14), dpi=300)
    for ax, item in zip(axes_gt.flat, tn3k_items):
        ax.imshow(item["img_224"])
        ax.contour(item["mask_224"], levels=[0.5], colors=["#00ff00"], linewidths=1.8)
        lbl = "Malignant" if item["y_true"] == 1 else "Benign"
        ax.set_title(f"{item['img_name']} ({lbl})\nGround Truth Mask Contour (Green)", fontsize=8.5, fontweight="bold", color="darkgreen")
        ax.axis("off")
    plt.suptitle("TN3K External Benchmark: 16 Ultrasound Scans with Ground Truth Radiologist Mask Contours", 
                 fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout()
    p_gt5 = Path("docs/paper/figures/fig5_ground_truth_grid.png")
    plt.savefig(p_gt5, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {p_gt5}")

def main():
    generate_fig2_companions()
    generate_fig5_companions()
    print("All 4 companion images generated successfully!")

if __name__ == "__main__":
    main()

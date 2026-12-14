import os
import sys
from pathlib import Path
import random
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

def main():
    random.seed(42)
    np.random.seed(42)
    
    tn3k_dir = Path("data/external/TN3K")
    label_path = tn3k_dir / "label4test.csv"
    img_dir = tn3k_dir / "test-image"
    mask_dir = tn3k_dir / "test-mask"
    
    df = pd.read_csv(label_path, header=None, names=["image_name", "label"])
    print(f"Total TN3K test images in {label_path}: {len(df)}")
    
    # Sample 5 random test images
    sample_rows = df.sample(n=5, random_state=42).reset_index(drop=True)
    
    fig, axes = plt.subplots(5, 3, figsize=(14, 20), dpi=200)
    
    print("\n" + "="*80)
    print("5 RANDOM TN3K TEST IMAGES: SHAPE, RANGE & REGISTRATION AUDIT")
    print("="*80)
    
    for i, row in sample_rows.iterrows():
        img_name = row["image_name"]
        label = row["label"]
        label_str = "Malignant" if label == 1 else "Benign"
        
        img_path = img_dir / img_name
        mask_path = mask_dir / img_name
        if not mask_path.exists():
            mask_path = mask_dir / (img_path.stem + ".png")
            
        img_pil = Image.open(img_path)
        mask_pil = Image.open(mask_path)
        
        img_arr = np.array(img_pil)
        mask_arr = np.array(mask_pil)
        
        print(f"\n[Sample {i+1}] File: {img_name} | Class: {label_str}")
        print(f"  • Image path:        {img_path}")
        print(f"  • Image shape:       {img_arr.shape} (H x W x C) | dtype: {img_arr.dtype} | min: {img_arr.min()}, max: {img_arr.max()}")
        print(f"  • Mask path:         {mask_path}")
        print(f"  • Mask shape:        {mask_arr.shape} (H x W)     | dtype: {mask_arr.dtype} | min: {mask_arr.min()}, max: {mask_arr.max()}")
        
        h_match = (img_arr.shape[0] == mask_arr.shape[0])
        w_match = (img_arr.shape[1] == mask_arr.shape[1])
        print(f"  • Shape Match:       Height match = {h_match}, Width match = {w_match}")
        
        mask_binary = (mask_arr > 127).astype(np.uint8)
        mask_area_pixels = int(mask_binary.sum())
        total_pixels = int(mask_binary.shape[0] * mask_binary.shape[1])
        mask_area_pct = (mask_area_pixels / total_pixels) * 100.0
        print(f"  • Nodule Mask Area:  {mask_area_pixels} px / {total_pixels} px ({mask_area_pct:.2f}% of image frame)")
        
        # Calculate bounding box of the mask
        y_indices, x_indices = np.where(mask_binary > 0)
        if len(y_indices) > 0:
            ymin, ymax = y_indices.min(), y_indices.max()
            xmin, xmax = x_indices.min(), x_indices.max()
            bbox_str = f"BBox: [ymin={ymin}, ymax={ymax}, xmin={xmin}, xmax={xmax}]"
        else:
            bbox_str = "No active mask pixels"
        print(f"  • Mask Coordinates:  {bbox_str}")
        
        # Also check 224x224 resized shapes
        img_224 = img_pil.resize((224, 224), Image.BILINEAR)
        mask_224 = mask_pil.resize((224, 224), Image.NEAREST)
        img_224_arr = np.array(img_224)
        mask_224_arr = np.array(mask_224) > 127
        print(f"  • Resized (224x224): Image shape = {img_224_arr.shape}, Mask shape = {mask_224_arr.shape}")
        print(f"  • Resized Mask Area: {mask_224_arr.sum()} px / {224*224} px ({mask_224_arr.sum()/(224*224)*100:.2f}%)")

        # Plot Col 1: Native Raw Image
        ax_img = axes[i, 0]
        if len(img_arr.shape) == 2:
            ax_img.imshow(img_arr, cmap="gray")
        else:
            ax_img.imshow(img_arr)
        ax_img.set_title(f"[Sample {i+1}] Raw Image: {img_name}\nShape: {img_arr.shape} ({label_str})", fontsize=9.5, fontweight="bold")
        ax_img.axis("off")
        
        # Plot Col 2: Native Binary Mask
        ax_mask = axes[i, 1]
        ax_mask.imshow(mask_binary, cmap="gray")
        ax_mask.set_title(f"Ground Truth Binary Mask\nShape: {mask_arr.shape} ({mask_area_pct:.1f}% area)", fontsize=9.5, fontweight="bold")
        ax_mask.axis("off")
        
        # Plot Col 3: Side-by-side Overlay
        ax_overlay = axes[i, 2]
        if len(img_arr.shape) == 2:
            ax_overlay.imshow(img_arr, cmap="gray")
        else:
            ax_overlay.imshow(img_arr)
        ax_overlay.contour(mask_binary, levels=[0.5], colors=["#00ff00"], linewidths=2.2)
        ax_overlay.set_title(f"Overlay: Image + Green Contour\nRegistration Verification", fontsize=9.5, fontweight="bold", color="darkgreen")
        ax_overlay.axis("off")
        
    plt.tight_layout()
    out_plot = Path("experiments/tn3k_mask_inspection.png")
    plt.savefig(out_plot, dpi=200, bbox_inches="tight")
    plt.close()
    print("\n" + "="*80)
    print(f"Saved 5-sample side-by-side verification plot -> {out_plot}")
    print("="*80)

if __name__ == "__main__":
    main()

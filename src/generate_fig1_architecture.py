"""
Generate Figure 1 architecture diagram with precise geometric layout,
ensuring ZERO text overflow, perfect spacing, and publication aesthetics.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

def draw_architecture():
    fig = plt.figure(figsize=(15.5, 8.8), dpi=300)
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    # Color Palette - Professional IEEE Biomedical Palette
    c_img_bg = '#f0f9ff'
    c_img_border = '#0284c7'
    c_img_text = '#0369a1'
    
    c_tab_bg = '#fffbeb'
    c_tab_border = '#d97706'
    c_tab_text = '#b45309'
    
    c_dropout_bg = '#fef3c7'
    c_dropout_border = '#f59e0b'
    
    c_gate_bg = '#f0fdf4'
    c_gate_border = '#16a34a'
    c_gate_text = '#15803d'
    
    c_head_bg = '#faf5ff'
    c_head_border = '#9333ea'
    c_head_text = '#7e22ce'
    
    c_banner_bg = '#f8fafc'
    c_banner_border = '#64748b'

    fig.patch.set_facecolor('#ffffff')

    # -------------------------------------------------------------
    # 0. Header & Title Block
    # -------------------------------------------------------------
    ax.text(50, 97.5, "Fault-Tolerant Gated Multimodal Architecture (Proposed Model, C1)", 
            ha='center', va='center', fontsize=14, fontweight='bold', color='#0f172a', fontfamily='sans-serif')
    ax.text(50, 94.2, "Dual-Stream Encoding with Modality Dropout ($p=0.25$) and Dynamic Vector Gating for Seamless Triage Fallback", 
            ha='center', va='center', fontsize=9.8, fontstyle='italic', color='#475569', fontfamily='sans-serif')
    ax.plot([3, 97], [92.0, 92.0], color='#cbd5e1', lw=1.2)

    # -------------------------------------------------------------
    # 1. STREAM A: VISION STREAM (ConvNeXtV2-Base)
    # -------------------------------------------------------------
    # Vision Input Box: x in [3.0, 17.5], width=14.5, center=10.25
    box_img_in = FancyBboxPatch((3.0, 62), 14.5, 24, boxstyle="round,pad=0.5", fc=c_img_bg, ec=c_img_border, lw=2)
    ax.add_patch(box_img_in)
    ax.text(10.25, 82.5, "Ultrasound Input", ha='center', va='center', fontsize=10, fontweight='bold', color=c_img_text)
    ax.text(10.25, 77.5, "Thyroid B-Mode Scan\n(Transverse / Longitudinal)", ha='center', va='center', fontsize=7.8, color='#334155', linespacing=1.2)
    
    badge_img = FancyBboxPatch((4.5, 64), 11.5, 9, boxstyle="round,pad=0.3", fc='#ffffff', ec=c_img_border, lw=1, ls=':')
    ax.add_patch(badge_img)
    ax.text(10.25, 70.0, r"$\mathbf{X}_{\mathrm{img}} \in \mathbb{R}^{3 \times 224 \times 224}$", ha='center', va='center', fontsize=8, color='#0369a1')
    ax.text(10.25, 66.0, "Grayscale Replicated", ha='center', va='center', fontsize=7.2, fontstyle='italic', color='#64748b')

    # Arrow from Input to Backbone
    arrow_v1 = FancyArrowPatch((18.0, 74), (22.0, 74), arrowstyle='-|>', mutation_scale=15, color=c_img_border, lw=2)
    ax.add_patch(arrow_v1)

    # Vision Encoder Box: x in [22.5, 45.0], width=22.5, center=33.75
    box_encoder = FancyBboxPatch((22.5, 59.5), 22.5, 28, boxstyle="round,pad=0.6", fc=c_img_bg, ec=c_img_border, lw=2.2)
    ax.add_patch(box_encoder)
    ax.text(33.75, 84.0, "Vision Encoder: ConvNeXtV2-Base", ha='center', va='center', fontsize=10, fontweight='bold', color=c_img_text)
    ax.text(33.75, 78.5, "FCMAE Pretrained (ImageNet-22k → 1k)\n$7 \\times 7$ Depthwise Convolutions + GRN Blocks\nGlobal Average Pooling (GAP)", 
            ha='center', va='center', fontsize=7.8, color='#334155', linespacing=1.35)
    
    badge_v_out = FancyBboxPatch((24.0, 61.5), 19.5, 12, boxstyle="round,pad=0.4", fc='#ffffff', ec=c_img_border, lw=1.2)
    ax.add_patch(badge_v_out)
    ax.text(33.75, 69.5, r"Latent Pool: $\mathbf{z}_{\mathrm{img}} \in \mathbb{R}^{1024}$", ha='center', va='center', fontsize=8.2, fontweight='bold', color='#0f172a')
    ax.text(33.75, 65.0, r"$\mathbf{h}_{\mathrm{img}} = \mathbf{W}_{\mathrm{img}}\mathbf{z}_{\mathrm{img}} + \mathbf{b}_{\mathrm{img}} \;\in\; \mathbb{R}^{256}$", 
            ha='center', va='center', fontsize=8.5, color=c_img_text, fontweight='bold')

    # -------------------------------------------------------------
    # 2. STREAM B: TABULAR STREAM (Clinical Metadata MLP)
    # -------------------------------------------------------------
    # Tabular Input Box: x in [3.0, 17.5], width=14.5, center=10.25
    box_tab_in = FancyBboxPatch((3.0, 20.0), 14.5, 28, boxstyle="round,pad=0.5", fc=c_tab_bg, ec=c_tab_border, lw=2)
    ax.add_patch(box_tab_in)
    ax.text(10.25, 44.5, "Clinical Metadata", ha='center', va='center', fontsize=10, fontweight='bold', color=c_tab_text)
    ax.text(10.25, 40.0, r"$\mathbf{x}_{\mathrm{tab}} \in \mathbb{R}^{21}$ Features", ha='center', va='center', fontsize=8.2, fontweight='bold', color='#0f172a')
    
    metadata_items = (
        "• Patient Age + Impute Flag\n"
        "• Sex (One-Hot Encoded, 2 Dims)\n"
        "• Width, Height, AR, TTW Flag\n"
        "• Anatomic Position (8 Dims)\n"
        "• ACR TI-RADS Level (5 Dims)"
    )
    ax.text(10.25, 29.5, metadata_items, ha='center', va='center', fontsize=7.2, color='#451a03', linespacing=1.3)

    # Arrow to Tabular MLP
    arrow_t1 = FancyArrowPatch((18.0, 34), (22.0, 34), arrowstyle='-|>', mutation_scale=15, color=c_tab_border, lw=2)
    ax.add_patch(arrow_t1)

    # Tabular MLP Box: x in [22.5, 45.0], width=22.5, center=33.75
    box_mlp = FancyBboxPatch((22.5, 20.0), 22.5, 28, boxstyle="round,pad=0.6", fc=c_tab_bg, ec=c_tab_border, lw=2.2)
    ax.add_patch(box_mlp)
    ax.text(33.75, 44.5, "Tabular Branch (2-Layer MLP)", ha='center', va='center', fontsize=10, fontweight='bold', color=c_tab_text)
    
    mlp_layers = (
        "Linear ($21 \\to 256$) + LayerNorm + GELU\n"
        "Dropout ($p = 0.2$)\n"
        "Linear ($256 \\to 128$) + LayerNorm + GELU\n"
        "Dropout ($p = 0.2$)"
    )
    ax.text(33.75, 37.0, mlp_layers, ha='center', va='center', fontsize=7.5, color='#334155', linespacing=1.3)

    badge_t_out = FancyBboxPatch((23.5, 21.5), 20.5, 7.5, boxstyle="round,pad=0.3", fc='#ffffff', ec=c_tab_border, lw=1.2)
    ax.add_patch(badge_t_out)
    ax.text(33.75, 26.8, r"Latent: $\mathbf{z}_{\mathrm{tab}} \in \mathbb{R}^{128}$", ha='center', va='center', fontsize=7.5, color='#0f172a')
    ax.text(33.75, 23.5, r"$\mathbf{h}_{\mathrm{tab}} = \mathbf{W}_{\mathrm{tab}}\mathbf{z}_{\mathrm{tab}} + \mathbf{b}_{\mathrm{tab}} \;\in\; \mathbb{R}^{256}$", 
            ha='center', va='center', fontsize=8, fontweight='bold', color=c_tab_text)

    # -------------------------------------------------------------
    # 3. MODALITY DROPOUT (Training & Fallback Guard)
    # -------------------------------------------------------------
    arrow_t2 = FancyArrowPatch((45.5, 34), (49.0, 34), arrowstyle='-|>', mutation_scale=15, color=c_tab_border, lw=2)
    ax.add_patch(arrow_t2)

    # Dropout Box: x in [49.5, 61.5], width=12.0, center=55.5
    box_dropout = FancyBboxPatch((49.5, 22.5), 12.0, 23, boxstyle="round,pad=0.5", fc=c_dropout_bg, ec=c_dropout_border, lw=1.8, ls='--')
    ax.add_patch(box_dropout)
    ax.text(55.5, 42.0, "Modality Dropout", ha='center', va='center', fontsize=9, fontweight='bold', color='#92400e')
    ax.text(55.5, 38.5, "Bernoulli Switch", ha='center', va='center', fontsize=7.8, color='#b45309')
    
    dropout_desc = (
        "Training ($p_{\\mathrm{drop}} = 0.25$):\n"
        r"$\tilde{\mathbf{h}}_{\mathrm{tab}} = \mathbf{0}$ with prob 0.25" "\n"
        r"$\tilde{\mathbf{h}}_{\mathrm{tab}} = \mathbf{h}_{\mathrm{tab}}$ with prob 0.75" "\n\n"
        "Fallback (No Metadata):\n"
        r"$\tilde{\mathbf{h}}_{\mathrm{tab}} = \mathbf{0}$ (Deterministic)"
    )
    ax.text(55.5, 29.5, dropout_desc, ha='center', va='center', fontsize=6.8, color='#78350f', linespacing=1.2)

    # -------------------------------------------------------------
    # 4. GATED FUSION MODULE
    # -------------------------------------------------------------
    # Box Gate: x in [64.0, 79.5], width=15.5, center=71.75
    # Vision path: from (45.5, 68) -> (71.75, 68) -> (71.75, 60.5)
    ax.plot([45.5, 71.75, 71.75], [68.0, 68.0, 61.0], color=c_img_border, lw=2.2)
    arrow_v_fusion = FancyArrowPatch((71.75, 61.0), (71.75, 59.0), arrowstyle='-|>', mutation_scale=15, color=c_img_border, lw=2.2)
    ax.add_patch(arrow_v_fusion)
    ax.text(57.5, 70.0, r"$\mathbf{h}_{\mathrm{img}} \in \mathbb{R}^{256}$", ha='center', va='center', fontsize=8.2, fontweight='bold', color=c_img_text)

    # Tabular path: from (61.8, 34) -> (71.75, 34) -> (71.75, 38.0)
    ax.plot([61.8, 71.75, 71.75], [34.0, 34.0, 37.5], color=c_tab_border, lw=2.2)
    arrow_t_fusion = FancyArrowPatch((71.75, 37.5), (71.75, 39.5), arrowstyle='-|>', mutation_scale=15, color=c_tab_border, lw=2.2)
    ax.add_patch(arrow_t_fusion)
    ax.text(67.0, 31.5, r"$\tilde{\mathbf{h}}_{\mathrm{tab}} \in \mathbb{R}^{256}$", ha='center', va='center', fontsize=8.2, fontweight='bold', color=c_tab_text)

    # Gated Fusion Unit Container: x in [64.0, 79.5], y in [40.0, 58.5]
    box_gate = FancyBboxPatch((64.0, 40.0), 15.5, 18.5, boxstyle="round,pad=0.5", fc=c_gate_bg, ec=c_gate_border, lw=2.2)
    ax.add_patch(box_gate)
    ax.text(71.75, 55.5, "Gated Fusion Unit", ha='center', va='center', fontsize=10, fontweight='bold', color=c_gate_text)

    gate_eqs = (
        r"$\mathbf{g} = \sigma\left(\mathbf{W}_g [\mathbf{h}_{\mathrm{img}} \,\|\, \tilde{\mathbf{h}}_{\mathrm{tab}}] + \mathbf{b}_g\right)$" "\n"
        r"$\mathbf{g} \in [0, 1]^{256}$ (Vector Gate)" "\n"
        r"$\mathbf{h}_{\mathrm{fused}} = \mathbf{g} \odot \mathbf{h}_{\mathrm{img}} + (1 - \mathbf{g}) \odot \tilde{\mathbf{h}}_{\mathrm{tab}}$"
    )
    ax.text(71.75, 49.0, gate_eqs, ha='center', va='center', fontsize=7.2, color='#14532d', linespacing=1.3)

    badge_fallback = FancyBboxPatch((65.0, 41.0), 13.5, 4.0, boxstyle="round,pad=0.2", fc='#ffffff', ec=c_gate_border, lw=1)
    ax.add_patch(badge_fallback)
    ax.text(71.75, 43.0, r"If Tabular Missing: $\mathbf{h}_{\mathrm{fused}} = \mathbf{h}_{\mathrm{img}}$", 
            ha='center', va='center', fontsize=7.5, fontweight='bold', color='#15803d')

    # -------------------------------------------------------------
    # 5. CONNECTION BETWEEN GATE AND CLASSIFIER HEAD
    # Generous gap from 79.8 to 86.0 (length 6.2 units)
    # -------------------------------------------------------------
    arrow_gate_out = FancyArrowPatch((79.8, 49.25), (85.8, 49.25), arrowstyle='-|>', mutation_scale=16, color=c_gate_border, lw=2.4)
    ax.add_patch(arrow_gate_out)
    
    # Placed clearly ABOVE the arrow in the center of the gap (x=82.9, y=52.25) with a white protective pill
    badge_fused_wire = FancyBboxPatch((80.6, 50.8), 4.6, 2.9, boxstyle="round,pad=0.2", fc='#ffffff', ec=c_gate_border, lw=1)
    ax.add_patch(badge_fused_wire)
    ax.text(82.9, 52.25, r"$\mathbf{h}_{\mathrm{fused}} \in \mathbb{R}^{256}$", ha='center', va='center', fontsize=7.2, fontweight='bold', color=c_gate_text)

    # -------------------------------------------------------------
    # 6. CLASSIFICATION HEAD: x in [86.2, 97.2], width=11.0, center=91.7
    # -------------------------------------------------------------
    box_head = FancyBboxPatch((86.2, 38.0), 11.0, 22.5, boxstyle="round,pad=0.5", fc=c_head_bg, ec=c_head_border, lw=2.2)
    ax.add_patch(box_head)
    ax.text(91.7, 57.5, "Classifier Head", ha='center', va='center', fontsize=10, fontweight='bold', color=c_head_text)
    
    head_layers = (
        "Dropout ($p = 0.2$)\n"
        "Linear ($256 \\to 1$)\n"
        "Sigmoid Activation"
    )
    ax.text(91.7, 51.5, head_layers, ha='center', va='center', fontsize=7.5, color='#334155', linespacing=1.25)

    badge_pred = FancyBboxPatch((87.2, 42.5), 9.0, 5.0, boxstyle="round,pad=0.3", fc='#ffffff', ec='#b91c1c', lw=1.5)
    ax.add_patch(badge_pred)
    ax.text(91.7, 45.0, r"$\hat{y} \in [0, 1]$", ha='center', va='center', fontsize=9, fontweight='bold', color='#b91c1c')
    ax.text(91.7, 39.5, "Malignancy Risk", ha='center', va='center', fontsize=8, fontweight='bold', color='#b91c1c')

    # -------------------------------------------------------------
    # 7. BOTTOM BANNER: DUAL DEPLOYMENT CAPABILITY
    # -------------------------------------------------------------
    box_banner = FancyBboxPatch((3.0, 2.5), 94.2, 14.5, boxstyle="round,pad=0.6", fc=c_banner_bg, ec=c_banner_border, lw=1.6)
    ax.add_patch(box_banner)
    
    ax.text(50, 14.2, "DUAL OPERATIONAL DEPLOYMENT MODES (A Single Set of Frozen Trained Weights)", 
            ha='center', va='center', fontsize=10.2, fontweight='bold', color='#0f172a')
    
    # Mode A Card (Left)
    card_a = FancyBboxPatch((5.0, 4.2), 43.5, 7.8, boxstyle="round,pad=0.4", fc='#ffffff', ec='#0284c7', lw=1.3)
    ax.add_patch(card_a)
    ax.text(26.75, 9.7, "Mode A: Multimodal Clinic Mode (Ultrasound + 21 Tabular Features)", 
            ha='center', va='center', fontsize=8.2, fontweight='bold', color='#0369a1')
    ax.text(26.75, 6.2, "Official Test AUC: 0.9671 [0.9551, 0.9771] | PR-AUC: 0.9604 | ECE: 0.0172\nHigh-precision diagnostic setting when complete structured records are available.", 
            ha='center', va='center', fontsize=7.2, color='#334155', linespacing=1.2)

    # Mode B Card (Right)
    card_b = FancyBboxPatch((51.5, 4.2), 43.5, 7.8, boxstyle="round,pad=0.4", fc='#ffffff', ec='#16a34a', lw=1.3)
    ax.add_patch(card_b)
    ax.text(73.25, 9.7, "Mode B: Triage Fallback Mode (Ultrasound Only, Tabular Withheld)", 
            ha='center', va='center', fontsize=8.2, fontweight='bold', color='#15803d')
    ax.text(73.25, 6.2, "Official Test AUC: 0.9389 [0.9226, 0.9535] | PR-AUC: 0.9318 | ECE: 0.0346\nDeterministic zero-crash fallback for rapid triage without collapse (Concat: 0.5169).", 
            ha='center', va='center', fontsize=7.2, color='#334155', linespacing=1.2)

    plt.tight_layout()
    
    dest = Path("docs/paper/figures/fig1_architecture.png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(dest, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    print(f"Successfully generated Figure 1 at {dest} (300 DPI)")

if __name__ == "__main__":
    draw_architecture()

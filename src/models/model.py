"""
Phase 2: Multimodal Architecture Module
ThyroidMultiModalNet:
- Config-driven timm vision backbone with gradient checkpointing support.
- 2-layer tabular MLP (LayerNorm + GELU + Dropout).
- Gated fusion (learned vector gate) and Concat fusion ablation.
- Modality Dropout: zeros tabular representation with probability modality_dropout_p
  during training; operates seamlessly in multimodal or image-only mode during inference.
"""

from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
import timm


class TabularBranch(nn.Module):
    """2-layer MLP with LayerNorm, GELU, and Dropout."""
    def __init__(self, in_features: int = 21, d_tab: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, d_tab * 2),
            nn.LayerNorm(d_tab * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_tab * 2, d_tab),
            nn.LayerNorm(d_tab),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ThyroidMultiModalNet(nn.Module):
    """
    Multimodal Network fusing Ultrasound Imaging + Tabular Clinical Features.
    
    Supported backbones:
    - vit_base_patch16_dinov3.lvd1689m
    - vit_base_patch14_dinov2.lvd142m
    - convnextv2_base.fcmae_ft_in22k_in1k
    - resnet50
    """
    def __init__(
        self,
        encoder_name: str = "resnet50",
        pretrained: bool = True,
        grad_checkpointing: bool = False,
        in_tabular_features: int = 21,
        d_tab: int = 128,
        d_common: int = 256,
        fusion_type: str = "gate", # 'gate' or 'concat'
        modality_dropout_p: float = 0.25,
        dropout: float = 0.2
    ):
        super().__init__()
        self.encoder_name = encoder_name
        self.fusion_type = fusion_type.lower()
        self.modality_dropout_p = modality_dropout_p
        
        # 1. Vision Backbone via timm
        enc_kwargs = {"pretrained": pretrained, "num_classes": 0}
        if any(k in encoder_name.lower() for k in ["vit", "dinov2"]):
            enc_kwargs["img_size"] = 224
        try:
            self.encoder = timm.create_model(encoder_name, **enc_kwargs)
        except TypeError:
            enc_kwargs.pop("img_size", None)
            self.encoder = timm.create_model(encoder_name, **enc_kwargs)
        
        if grad_checkpointing:
            try:
                self.encoder.set_grad_checkpointing(True)
                print(f"[Model] Enabled gradient checkpointing on {encoder_name}")
            except Exception as e:
                print(f"[Model] Warning: set_grad_checkpointing not supported on {encoder_name}: {e}")
                
        d_img = self.encoder.num_features
        self.d_img = d_img
        self.d_tab = d_tab
        self.d_common = d_common
        
        # 2. Tabular Branch
        self.tabular_branch = TabularBranch(
            in_features=in_tabular_features,
            d_tab=d_tab,
            dropout=dropout
        )
        
        # Projections to common dimension
        self.proj_img = nn.Linear(d_img, d_common) if d_img != d_common else nn.Identity()
        self.proj_tab = nn.Linear(d_tab, d_common) if d_tab != d_common else nn.Identity()
        
        # 3. Fusion Mechanism
        if self.fusion_type == "gate":
            # Gated vector fusion: g = sigmoid(W [h_img, h_tab] + b)
            self.gate_net = nn.Sequential(
                nn.Linear(d_common * 2, d_common),
                nn.Sigmoid()
            )
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(d_common, 1)
            )
        elif self.fusion_type == "concat":
            # Plain concatenation ablation
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(d_common * 2, 1)
            )
        else:
            raise ValueError(f"Unknown fusion_type '{fusion_type}'. Supported: 'gate', 'concat'")

    def forward(
        self,
        image: torch.Tensor,
        tabular: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass supporting multimodal AND image-only modes.
        
        Args:
            image: (B, 3, H, W) ultrasound scan tensor.
            tabular: (B, D_tab_in) tabular vector or None.
            
        Returns:
            logits: (B, 1) raw classification logits.
        """
        # 1. Vision feature extraction
        z_img = self.encoder(image) # (B, d_img)
        h_img = self.proj_img(z_img) # (B, d_common)
        
        # 2. Handle Modality Dropout & Tabular Absence
        use_tabular = tabular is not None
        
        if self.training and use_tabular:
            # Drop tabular branch with probability modality_dropout_p during training
            if torch.rand(1).item() < self.modality_dropout_p:
                use_tabular = False
                
        if use_tabular:
            z_tab = self.tabular_branch(tabular) # (B, d_tab)
            h_tab = self.proj_tab(z_tab) # (B, d_common)
        else:
            h_tab = torch.zeros_like(h_img)
            
        # 3. Fusion & Classification
        if self.fusion_type == "gate":
            if use_tabular:
                # Compute learned gate weights
                gate_input = torch.cat([h_img, h_tab], dim=-1)
                g = self.gate_net(gate_input) # (B, d_common) in [0, 1]
                fused = g * h_img + (1.0 - g) * h_tab
            else:
                # Image-only: gate is effectively 1.0
                fused = h_img
            logits = self.classifier(fused)
            
        elif self.fusion_type == "concat":
            fused = torch.cat([h_img, h_tab], dim=-1)
            logits = self.classifier(fused)
            
        return logits


def build_model_from_config(cfg: Dict[str, Any]) -> ThyroidMultiModalNet:
    """Builds ThyroidMultiModalNet from configuration dictionary."""
    model_cfg = cfg.get("model", {})
    encoder_cfg = cfg.get("encoder", {})
    fusion_cfg = cfg.get("fusion", {})
    
    model = ThyroidMultiModalNet(
        encoder_name=encoder_cfg.get("name", "resnet50"),
        pretrained=encoder_cfg.get("pretrained", True),
        grad_checkpointing=encoder_cfg.get("grad_checkpointing", False),
        in_tabular_features=model_cfg.get("in_tabular_features", 21),
        d_tab=model_cfg.get("d_tab", 128),
        d_common=model_cfg.get("d_common", 256),
        fusion_type=fusion_cfg.get("type", "gate"),
        modality_dropout_p=model_cfg.get("modality_dropout_p", 0.25),
        dropout=model_cfg.get("dropout", 0.2)
    )
    return model

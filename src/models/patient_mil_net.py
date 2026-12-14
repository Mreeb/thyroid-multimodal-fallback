"""
Phase 3 Task 3: Patient-Level Multi-Instance Learning (MIL) Architecture
ThyroidPatientMILNet:
- Encodes all ultrasound slices for a patient with ConvNeXtV2-Base.
- Uses learned Gated Attention Pooling over slice representations to form patient-level visual embedding.
- Fuses patient visual embedding with 21-dim tabular clinical features via learned Gated Vector Fusion.
- Trains with Modality Dropout (p=0.25) directly on the patient-level loss!
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import timm

from src.models.mil import AttentionPooling
from src.models.model import TabularBranch

class ThyroidPatientMILNet(nn.Module):
    def __init__(
        self,
        encoder_name: str = "convnextv2_base.fcmae_ft_in22k_in1k",
        pretrained: bool = True,
        in_tabular_features: int = 21,
        d_tab: int = 128,
        d_common: int = 256,
        modality_dropout_p: float = 0.25,
        dropout: float = 0.2
    ):
        super().__init__()
        self.encoder_name = encoder_name
        self.modality_dropout_p = modality_dropout_p
        
        # 1. Vision Backbone (extracts slice features)
        self.encoder = timm.create_model(encoder_name, pretrained=pretrained, num_classes=0)
        d_img = self.encoder.num_features
        self.d_img = d_img
        self.d_common = d_common
        
        # Linear projection to common dim
        self.proj_img = nn.Linear(d_img, d_common) if d_img != d_common else nn.Identity()
        
        # 2. Gated Attention Pooling across slices for a patient
        self.mil_pool = AttentionPooling(dim=d_common, hidden_dim=128)
        
        # 3. Tabular Branch
        self.tabular_branch = TabularBranch(in_features=in_tabular_features, d_tab=d_tab, dropout=dropout)
        self.proj_tab = nn.Linear(d_tab, d_common) if d_tab != d_common else nn.Identity()
        
        # 4. Gated Vector Fusion
        self.gate_net = nn.Sequential(
            nn.Linear(d_common * 2, d_common),
            nn.Sigmoid()
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_common, 1)
        )

    def forward(
        self,
        images: torch.Tensor,
        tabular: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for a single patient's bag of slices.
        Args:
            images: (K, 3, H, W) tensor of K ultrasound slices for one patient (K in [1, 10]).
            tabular: (1, D_tab) tabular vector or None.
        Returns:
            logits: (1, 1) patient-level malignancy logit.
            attn_weights: (K,) attention weights assigned to each slice.
        """
        # 1. Extract slice features
        z_slices = self.encoder(images) # (K, d_img)
        h_slices = self.proj_img(z_slices) # (K, d_common)
        
        # 2. Attention pooling across slices
        h_pat_img, attn_scores = self.mil_pool(h_slices) # (1, d_common), (K,)
        
        # 3. Handle Modality Dropout
        use_tabular = tabular is not None
        if self.training and use_tabular:
            if torch.rand(1).item() < self.modality_dropout_p:
                use_tabular = False
                
        if use_tabular:
            if tabular.dim() == 1:
                tabular = tabular.unsqueeze(0)
            z_tab = self.tabular_branch(tabular)
            h_tab = self.proj_tab(z_tab)
        else:
            h_tab = torch.zeros_like(h_pat_img)
            
        # 4. Gated fusion
        if use_tabular:
            gate_input = torch.cat([h_pat_img, h_tab], dim=-1)
            g = self.gate_net(gate_input)
            fused = g * h_pat_img + (1.0 - g) * h_tab
        else:
            fused = h_pat_img
            
        logits = self.classifier(fused) # (1, 1)
        return logits, attn_scores

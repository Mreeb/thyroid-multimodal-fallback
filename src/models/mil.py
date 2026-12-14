"""
Phase 2: MIL / Multi-View Pooling Module
Provides patient-level aggregation over multi-slice ultrasound predictions.
Supports:
- "mean": average of logits (or probabilities) across images for each patient.
- "max": maximum logit across images for each patient.
- "attention": learned attention-weighted pooling over slice representations.
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


class AttentionPooling(nn.Module):
    """Gated Attention Pooling mechanism for multi-instance slice representations."""
    def __init__(self, dim: int, hidden_dim: int = 128):
        super().__init__()
        self.attention_v = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.Tanh()
        )
        self.attention_u = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.Sigmoid()
        )
        self.attention_w = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (num_slices, dim)
        v = self.attention_v(x)
        u = self.attention_u(x)
        weights = self.attention_w(v * u) # (num_slices, 1)
        scores = torch.softmax(weights, dim=0) # (num_slices, 1)
        pooled = torch.sum(scores * x, dim=0, keepdim=True) # (1, dim)
        return pooled, scores.squeeze(-1)


def aggregate_patient_predictions(
    patient_ids: List[str],
    logits: np.ndarray,
    probs: np.ndarray,
    targets: np.ndarray,
    method: str = "mean"
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Aggregates per-image logits/probabilities to patient-level for validation/test evaluation.
    
    Returns:
        patient_probs: (num_unique_patients,)
        patient_targets: (num_unique_patients,)
        unique_pids: List[str]
    """
    df = pd.DataFrame({
        "patient_id": patient_ids,
        "logit": logits.squeeze(),
        "prob": probs.squeeze(),
        "target": targets.squeeze()
    })
    
    unique_pids = []
    agg_probs = []
    agg_targets = []
    
    # Group by patient_id
    grouped = df.groupby("patient_id")
    for pid, group in grouped:
        unique_pids.append(pid)
        # All slices for a patient share the same clinical ground truth label
        true_label = group["target"].iloc[0]
        agg_targets.append(true_label)
        
        if method == "mean":
            # Average probabilities (or sigmoid of mean logit)
            p_val = group["prob"].mean()
        elif method == "max":
            # Max probability across views
            p_val = group["prob"].max()
        else:
            p_val = group["prob"].mean()
            
        agg_probs.append(p_val)
        
    return np.array(agg_probs, dtype=np.float32), np.array(agg_targets, dtype=np.float32), unique_pids

"""
Phase 3: Metrics Harness Module
Computes:
- ROC-AUC with bootstrap 95% Confidence Intervals
- Sensitivity & Specificity at optimal Youden threshold
- Specificity at fixed 95%-sensitivity operating point
- Expected Calibration Error (ECE)
Evaluated at BOTH image level and patient level.
"""

from typing import Dict, Tuple
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Computes Expected Calibration Error (ECE) with equal-width probability bins."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
        
    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper) if i > 0 else (y_prob >= bin_lower) & (y_prob <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(y_true[in_bin])
            avg_confidence_in_bin = np.mean(y_prob[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    return float(ece)


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstraps: int = 500,
    ci: float = 0.95,
    seed: int = 42
) -> Tuple[float, float]:
    """Computes non-parametric bootstrap confidence intervals for ROC-AUC."""
    rng = np.random.RandomState(seed)
    bootstrapped_scores = []
    n = len(y_true)
    
    for _ in range(n_bootstraps):
        indices = rng.randint(0, n, n)
        y_b = y_true[indices]
        p_b = y_prob[indices]
        if len(np.unique(y_b)) < 2:
            continue
        try:
            score = roc_auc_score(y_b, p_b)
            bootstrapped_scores.append(score)
        except Exception:
            continue
            
    if len(bootstrapped_scores) < 10:
        return 0.0, 1.0
        
    alpha = (1.0 - ci) / 2.0
    lower = float(np.percentile(bootstrapped_scores, 100 * alpha))
    upper = float(np.percentile(bootstrapped_scores, 100 * (1.0 - alpha)))
    return lower, upper


def compute_operating_points(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """
    Computes Youden optimal threshold and fixed 95%-sensitivity operating point.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    
    # 1. Optimal Youden J threshold (max TPR - FPR)
    j_scores = tpr - fpr
    best_idx = np.argmax(j_scores)
    youden_thresh = float(thresholds[best_idx])
    youden_sens = float(tpr[best_idx])
    youden_spec = float(1.0 - fpr[best_idx])
    
    # 2. Fixed 95% sensitivity operating point
    # Find operating point where sensitivity (TPR) is >= 0.95
    idx_95 = np.where(tpr >= 0.95)[0]
    if len(idx_95) > 0:
        # Choose highest threshold (closest to 0.95) among those >= 0.95
        op_idx = idx_95[0]
        sens_at_95 = float(tpr[op_idx])
        spec_at_95 = float(1.0 - fpr[op_idx])
        thresh_at_95 = float(thresholds[op_idx])
    else:
        sens_at_95 = float(tpr[-1])
        spec_at_95 = float(1.0 - fpr[-1])
        thresh_at_95 = float(thresholds[-1])
        
    return {
        "youden_threshold": youden_thresh,
        "youden_sensitivity": youden_sens,
        "youden_specificity": youden_spec,
        "sens95_threshold": thresh_at_95,
        "sens95_sensitivity": sens_at_95,
        "sens95_specificity": spec_at_95
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    prefix: str = "val",
    n_bootstraps: int = 500
) -> Dict[str, float]:
    """Comprehensive evaluation dictionary for a set of predictions."""
    y_true = np.asarray(y_true, dtype=np.float32)
    y_prob = np.asarray(y_prob, dtype=np.float32)
    
    if len(np.unique(y_true)) < 2:
        auc = 0.5
        ci_low, ci_high = 0.5, 0.5
        op_metrics = {
            "youden_threshold": 0.5, "youden_sensitivity": 0.0, "youden_specificity": 0.0,
            "sens95_threshold": 0.5, "sens95_sensitivity": 0.0, "sens95_specificity": 0.0
        }
    else:
        auc = float(roc_auc_score(y_true, y_prob))
        ci_low, ci_high = bootstrap_auc_ci(y_true, y_prob, n_bootstraps=n_bootstraps)
        op_metrics = compute_operating_points(y_true, y_prob)
        
    ece = compute_ece(y_true, y_prob)
    
    metrics = {
        f"{prefix}_auc": auc,
        f"{prefix}_auc_ci_lower": ci_low,
        f"{prefix}_auc_ci_upper": ci_high,
        f"{prefix}_ece": ece,
        f"{prefix}_youden_threshold": op_metrics["youden_threshold"],
        f"{prefix}_youden_sensitivity": op_metrics["youden_sensitivity"],
        f"{prefix}_youden_specificity": op_metrics["youden_specificity"],
        f"{prefix}_sens95_threshold": op_metrics["sens95_threshold"],
        f"{prefix}_sens95_sensitivity": op_metrics["sens95_sensitivity"],
        f"{prefix}_sens95_specificity": op_metrics["sens95_specificity"]
    }
    return metrics
